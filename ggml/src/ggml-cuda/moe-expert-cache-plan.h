#pragma once

// Pure-C++ deterministic helpers for the MoE L1 expert-cache layer slot planner
// (MOE_EXPERT_CACHE_SIZING) and decode/MTP cross-token routing deduplication
// (MOE_EXPERT_CACHE_DEDUP).  Kept free of CUDA/HIP headers so CPU unit tests
// can exercise the exact production algorithms without initializing a GPU.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <queue>
#include <utility>
#include <vector>

static inline int64_t moe_cache_plan_min_i64(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t moe_cache_plan_max_i64(int64_t a, int64_t b) { return a > b ? a : b; }

// SIZING is default-on (kill switch MOE_EXPERT_CACHE_SIZING=0 restores uniform);
// DEDUP stays opt-in (default off) pending the devremap wiring follow-up (#584).
static constexpr bool moe_cache_sizing_default = true;
static constexpr bool moe_cache_dedup_default  = false;
// #11c Identity Graduation Pass defaults (MOE_EXPERT_CACHE_SIZING_PROMOTE_ID / _MAX_LOSS_PP).
static constexpr bool   moe_cache_promote_id_default           = true;
static constexpr double moe_cache_promote_max_loss_pp_default  = 0.15;

struct moe_cache_layer_plan_input {
    int                   layer     = -1;
    int                   n_experts = 0;
    int                   uniform_s = 0;  // legacy uniform slot count for this layer
    int                   min_s     = 0;  // floor slots guaranteed to this layer (<= cap_s)
    int                   max_s     = 0;  // optional upper cap (0 => default identity-preserving cap)
    std::vector<int64_t>  dev_bytes;      // [n_dev] per-slot byte cost on each device owning this layer
    std::vector<uint64_t> heat;           // [n_experts] decode prior counts for this layer
};

struct moe_cache_layer_plan_result {
    bool             applied          = false;
    std::vector<int> slots;                // [layers.size()] planned slots per layer
    int              min_slots        = 0;
    int              med_slots        = 0;
    int              max_slots        = 0;
    int              n_identity       = 0; // layers at full residency (slots == n_experts)
    int              n_promoted       = 0; // non-legacy layers graduated to full identity
    double           promote_loss_pp  = 0.0; // net average prior mass change from graduation
    bool             promote_enabled  = false;
    double           uniform_mass_pct = 0.0;
    double           planned_mass_pct = 0.0;
};

// Greedy marginal-mass-per-byte per-layer slot allocation.
//
// Each layer's routing frequencies sorted descending are non-increasing, so greedily awarding
// the next slot to the layer with maximum marginal hit probability per byte
// (P_L[rank] / sum_d dev_bytes[L][d]) is optimal for the relaxed single-budget fractional
// problem and a deterministic heuristic once integer slots, floors/caps, heterogeneous
// `dev_bytes` and multi-device `-sm tensor` budgets are combined (a multi-dimensional
// knapsack; under `-sm layer` each device has its own independent 1-D budget).  Subject to:
//   - per-device byte budgets `dev_budget[d]`,
//   - per-layer floor `min_s <= slots[L] <= cap_s` (decode/verify floor and sticky floors),
//   - identity-state tracking: by default a layer that legacy uniform sizing leaves partial
//     (`uniform_s < n_experts`) is capped at `n_experts - 1` and a layer legacy places at
//     full residency (`uniform_s >= n_experts`) stays at `n_experts`.  With `promote_id`
//     enabled, the artificial `n_experts - 1` cap is lifted and a deterministic graduation
//     pass may donate cold tail slots from non-identity donors to finish full-residency
//     layers already near full residency (>= 80% of `n_experts` after the greedy heap)
//     while keeping every per-device byte budget non-negative, every donor at or above its
//     floor, and cumulative average prior-mass loss within `max_loss_pp`,
//   - cross-role / cross-device uniformity within each layer.
//
// Returns `applied = false` (leaving legacy uniform sizing untouched) if fewer than 2 layers
// are eligible (unless `promote_id` allows a single graduation candidate), all layers already
// fit at full residency, no layer has non-zero prior mass, or the floors exceed any device budget.
static inline moe_cache_layer_plan_result moe_cache_plan_marginal_slots(
        const std::vector<moe_cache_layer_plan_input> & layers,
        const std::vector<int64_t> &                    dev_budget,
        bool                                            promote_id = false,
        double                                          max_loss_pp = moe_cache_promote_max_loss_pp_default) {
    moe_cache_layer_plan_result res;
    if (!(max_loss_pp >= 0.0)) {
        max_loss_pp = 0.0;   // NaN, negative, and -inf all fall back to strict zero-loss
    }
    const size_t n_layers = layers.size();
    const size_t n_dev    = dev_budget.size();
    if (n_layers == 0 || n_dev == 0 || (n_layers < 2 && !promote_id)) {
        return res;
    }

    bool any_short = false;
    bool any_heat  = false;
    std::vector<int>                  cur_slots(n_layers, 0);
    std::vector<int>                  layer_cap(n_layers, 0);
    std::vector<int>                  layer_floor(n_layers, 0);
    std::vector<int64_t>              remain(dev_budget.begin(), dev_budget.end());
    std::vector<int64_t>              total_slot_bytes(n_layers, 0);
    std::vector<std::vector<double>>  sorted_prob(n_layers);
    std::vector<bool>                 has_heat(n_layers, false);

    for (size_t i = 0; i < n_layers; ++i) {
        const auto & L = layers[i];
        if (L.n_experts <= 0 || L.uniform_s <= 0 || L.dev_bytes.size() != n_dev) {
            return res;
        }
        int64_t sb = 0;
        for (size_t d = 0; d < n_dev; ++d) {
            if (L.dev_bytes[d] < 0) {
                return res;
            }
            sb += L.dev_bytes[d];
        }
        if (sb <= 0) {
            return res;
        }
        total_slot_bytes[i] = sb;

        const bool legacy_identity = L.uniform_s >= L.n_experts;
        int cap_s   = L.n_experts;
        int floor_s = L.n_experts;
        if (!legacy_identity) {
            any_short = true;
            const int id_cap = L.n_experts > 1 ? (L.n_experts - 1) : L.n_experts;
            if (promote_id) {
                cap_s = L.max_s > 0
                      ? (int) moe_cache_plan_min_i64((int64_t) L.max_s, (int64_t) L.n_experts)
                      : L.n_experts;
            } else {
                cap_s = L.max_s > 0
                      ? (int) moe_cache_plan_min_i64((int64_t) L.max_s, (int64_t) id_cap)
                      : id_cap;
            }
            if (cap_s < 1) {
                cap_s = 1;
            }
            floor_s = (int) moe_cache_plan_max_i64(
                    1, moe_cache_plan_min_i64((int64_t) L.min_s, (int64_t) cap_s));
        }
        layer_cap[i] = cap_s;
        layer_floor[i] = floor_s;
        cur_slots[i] = floor_s;
        for (size_t d = 0; d < n_dev; ++d) {
            const int64_t need = (int64_t) floor_s * L.dev_bytes[d];
            if (need > remain[d]) {
                return res;  // floor infeasible against budget; fail soft to uniform
            }
            remain[d] -= need;
        }

        uint64_t htot = 0;
        if ((int) L.heat.size() == L.n_experts) {
            for (uint64_t v : L.heat) {
                htot += v;
            }
        }
        sorted_prob[i].resize((size_t) L.n_experts, 0.0);
        if (htot > 0) {
            any_heat    = true;
            has_heat[i] = true;
            std::vector<uint64_t> sh(L.heat.begin(), L.heat.end());
            std::sort(sh.begin(), sh.end(), std::greater<uint64_t>());
            const double inv = 1.0 / (double) htot;
            for (int r = 0; r < L.n_experts; ++r) {
                sorted_prob[i][(size_t) r] = (double) sh[(size_t) r] * inv;
            }
        } else {
            const double uni_p = 1.0 / (double) L.n_experts;
            for (int r = 0; r < L.n_experts; ++r) {
                sorted_prob[i][(size_t) r] = uni_p;
            }
        }
    }

    if (!any_short || !any_heat) {
        return res;
    }

    auto can_fit_one = [&](size_t i) -> bool {
        if (cur_slots[i] >= layer_cap[i]) {
            return false;
        }
        for (size_t d = 0; d < n_dev; ++d) {
            if (layers[i].dev_bytes[d] > remain[d]) {
                return false;
            }
        }
        return true;
    };

    struct heap_item {
        double gain;
        int    cur_s;
        int    layer_id;
        size_t idx;
    };
    struct heap_cmp {
        bool operator()(const heap_item & a, const heap_item & b) const {
            if (a.gain != b.gain) {
                return a.gain < b.gain;  // max-heap by marginal hit prob per byte
            }
            if (a.cur_s != b.cur_s) {
                return a.cur_s > b.cur_s;  // tie-break: spread tied/zero-tail slots evenly across layers
            }
            return a.layer_id > b.layer_id;  // deterministic tie-break: lower layer ID first
        }
    };

    std::priority_queue<heap_item, std::vector<heap_item>, heap_cmp> pq;
    for (size_t i = 0; i < n_layers; ++i) {
        if (can_fit_one(i)) {
            const double gain = sorted_prob[i][(size_t) cur_slots[i]] / (double) total_slot_bytes[i];
            pq.push({ gain, cur_slots[i], layers[i].layer, i });
        }
    }

    while (!pq.empty()) {
        const heap_item top = pq.top();
        pq.pop();
        const size_t i = top.idx;
        if (!can_fit_one(i)) {
            continue;
        }
        for (size_t d = 0; d < n_dev; ++d) {
            remain[d] -= layers[i].dev_bytes[d];
        }
        cur_slots[i]++;
        if (can_fit_one(i)) {
            const double gain = sorted_prob[i][(size_t) cur_slots[i]] / (double) total_slot_bytes[i];
            pq.push({ gain, cur_slots[i], layers[i].layer, i });
        }
    }

    // Identity graduation pass: after greedy marginal allocation, spend leftover budget and
    // donate the coldest tail slots from non-identity layers to finish the cheapest candidates.
    // Donor selection uses the same marginal prior mass per byte metric as the heap above;
    // all byte transfers and remaining budgets are tracked with exact int64_t arithmetic.
    // Only layers already at >= 80% of n_experts are eligible recipients, so a sparse prior
    // with zero-mass tail experts cannot drain donors across large residency gaps.
    double total_loss_pp = 0.0;
    if (promote_id && any_short) {
        struct grad_candidate {
            size_t idx;
            int    need;
            int    layer_id;
            double remaining_mass;
        };
        std::vector<grad_candidate> candidates;
        for (size_t i = 0; i < n_layers; ++i) {
            if (layer_cap[i] < layers[i].n_experts || cur_slots[i] >= layers[i].n_experts) {
                continue;
            }
            if ((int64_t) cur_slots[i] * 5 < (int64_t) layers[i].n_experts * 4) {
                continue;
            }
            grad_candidate c;
            c.idx            = i;
            c.need           = layers[i].n_experts - cur_slots[i];
            c.layer_id       = layers[i].layer;
            c.remaining_mass = 0.0;
            for (int s = cur_slots[i]; s < layers[i].n_experts; ++s) {
                c.remaining_mass += sorted_prob[i][(size_t) s];
            }
            candidates.push_back(c);
        }
        std::sort(candidates.begin(), candidates.end(), [](const grad_candidate & a, const grad_candidate & b) {
            if (a.need != b.need) {
                return a.need < b.need;
            }
            if (a.remaining_mass != b.remaining_mass) {
                return a.remaining_mass > b.remaining_mass;
            }
            return a.layer_id < b.layer_id;
        });

        const double loss_eps_pp = 1e-9;
        std::vector<int> removed(n_layers, 0);
        for (const grad_candidate & cand : candidates) {
            const size_t r = cand.idx;
            const auto & R = layers[r];
            const int need = R.n_experts - cur_slots[r];
            if (need <= 0 || layer_cap[r] < R.n_experts) {
                continue;
            }

            std::fill(removed.begin(), removed.end(), 0);
            std::vector<int64_t> trial_remain(remain.begin(), remain.end());
            std::vector<int64_t> req(n_dev, 0);
            bool req_ok = true;
            for (size_t d = 0; d < n_dev; ++d) {
                if (R.dev_bytes[d] > 0 && (int64_t) need > INT64_MAX / R.dev_bytes[d]) {
                    req_ok = false;
                    break;
                }
                req[d] = (int64_t) need * R.dev_bytes[d];
            }
            if (!req_ok) {
                continue;
            }

            auto covered = [&]() -> bool {
                for (size_t d = 0; d < n_dev; ++d) {
                    if (trial_remain[d] < req[d]) {
                        return false;
                    }
                }
                return true;
            };

            double lost_mass = 0.0;
            bool donation_ok = true;
            while (!covered()) {
                int    best       = -1;
                double best_ratio = 0.0;
                int    best_left  = 0;
                for (size_t i = 0; i < n_layers; ++i) {
                    if (i == r || cur_slots[i] >= layers[i].n_experts) {
                        continue;
                    }
                    const int left = cur_slots[i] - removed[i];
                    if (left <= layer_floor[i]) {
                        continue;
                    }
                    // Only bytes that reduce a currently unmet device requirement count as useful
                    // progress, capped at the remaining deficit.  A layer with no bytes on any
                    // deficit device has useful_bytes == 0 and can never be drained (innocent-device
                    // guard), while the capped denominator prefers donors that actually close the gap
                    // and prevents a tiny deficit on one device from justifying large healthy-device
                    // donations.
                    int64_t useful_bytes = 0;
                    for (size_t d = 0; d < n_dev; ++d) {
                        if (trial_remain[d] < req[d] && layers[i].dev_bytes[d] > 0) {
                            const int64_t deficit = req[d] - trial_remain[d];
                            useful_bytes += layers[i].dev_bytes[d] < deficit
                                          ? layers[i].dev_bytes[d] : deficit;
                        }
                    }
                    if (useful_bytes <= 0) {
                        continue;
                    }
                    const double ratio = sorted_prob[i][(size_t) (left - 1)] / (double) useful_bytes;
                    if (best < 0 || ratio < best_ratio ||
                        (ratio == best_ratio &&
                         (left > best_left ||
                          (left == best_left && layers[i].layer > layers[(size_t) best].layer)))) {
                        best = (int) i;
                        best_ratio = ratio;
                        best_left = left;
                    }
                }
                if (best < 0) {
                    donation_ok = false;
                    break;
                }
                const size_t bi = (size_t) best;
                const int slot_idx = cur_slots[bi] - removed[bi] - 1;
                lost_mass += sorted_prob[bi][(size_t) slot_idx];
                removed[bi]++;
                for (size_t d = 0; d < n_dev; ++d) {
                    const int64_t add = layers[bi].dev_bytes[d];
                    if (add > 0 && trial_remain[d] > INT64_MAX - add) {
                        donation_ok = false;
                        break;
                    }
                    trial_remain[d] += add;
                }
                if (!donation_ok) {
                    break;
                }
            }
            if (!donation_ok) {
                continue;
            }

            double gained_mass = 0.0;
            for (int s = cur_slots[r]; s < R.n_experts; ++s) {
                gained_mass += sorted_prob[r][(size_t) s];
            }
            const double net_loss_delta_pp = 100.0 * (lost_mass - gained_mass) / (double) n_layers;
            const double next_loss_pp = total_loss_pp + net_loss_delta_pp;
            if (next_loss_pp > max_loss_pp + loss_eps_pp) {
                continue;
            }

            for (size_t d = 0; d < n_dev; ++d) {
                remain[d] = trial_remain[d] - req[d];
            }
            for (size_t i = 0; i < n_layers; ++i) {
                cur_slots[i] -= removed[i];
            }
            cur_slots[r] = R.n_experts;
            total_loss_pp = next_loss_pp;
        }
    }

    // Compute summary statistics and expected decode-band mass coverage on the prior.
    std::vector<int> sorted_s(cur_slots.begin(), cur_slots.end());
    std::sort(sorted_s.begin(), sorted_s.end());

    int    n_ident     = 0;
    int    n_promoted  = 0;
    int    n_heat_lay  = 0;
    double uni_mass    = 0.0;
    double plan_mass   = 0.0;
    for (size_t i = 0; i < n_layers; ++i) {
        if (cur_slots[i] >= layers[i].n_experts) {
            n_ident++;
            if (layers[i].uniform_s < layers[i].n_experts) {
                n_promoted++;
            }
        }
        if (has_heat[i]) {
            n_heat_lay++;
            const int u_lim = (int) moe_cache_plan_min_i64((int64_t) layers[i].uniform_s, (int64_t) layers[i].n_experts);
            const int p_lim = (int) moe_cache_plan_min_i64((int64_t) cur_slots[i],        (int64_t) layers[i].n_experts);
            for (int r = 0; r < u_lim; ++r) {
                uni_mass += sorted_prob[i][(size_t) r];
            }
            for (int r = 0; r < p_lim; ++r) {
                plan_mass += sorted_prob[i][(size_t) r];
            }
        }
    }

    bool any_changed = false;
    for (size_t i = 0; i < n_layers; ++i) {
        const int uniform_eff = (int) moe_cache_plan_min_i64(
                (int64_t) layers[i].uniform_s, (int64_t) layers[i].n_experts);
        if (cur_slots[i] != uniform_eff) {
            any_changed = true;
            break;
        }
    }
    if (!any_changed) {
        return res;   // planner ran but did not redistribute: keep the uniform path/label
    }

    res.applied          = true;
    res.slots            = std::move(cur_slots);
    res.min_slots        = sorted_s.front();
    res.med_slots        = sorted_s[sorted_s.size() / 2];
    res.max_slots        = sorted_s.back();
    res.n_identity       = n_ident;
    res.n_promoted       = n_promoted;
    res.promote_loss_pp  = total_loss_pp;
    res.promote_enabled  = promote_id;
    res.uniform_mass_pct = n_heat_lay > 0 ? 100.0 * uni_mass  / (double) n_heat_lay : 0.0;
    res.planned_mass_pct = n_heat_lay > 0 ? 100.0 * plan_mass / (double) n_heat_lay : 0.0;
    return res;
}


// ---- Shadow SIZING=0 accounting helpers (used by settle_decide_locked, alloc_all_locked, moe_cache_rearm) ----

struct moe_cache_shadow_evict_entry {
    int  device           = -1;
    int  expert_bytes     = 0;
    int  prev_slots       = 0;  // SIZING=1 slots before stand-down
    int  shadow_cur_slots = 0;  // shadow SIZING=0 slots (0 => not tracked)
    bool stood_down       = false;
};

// Shadow SIZING=0 effective slot count per table for the `settle_decide_locked` demand gate.
// Stood-down tables contribute byte credit to their own (device, expert_bytes) class; a
// stood-down table is marked shadow-evicted (0) only when that class's credit covers its full
// shadow byte cost.  Credits never cross expert_bytes classes, and an insufficient remainder is
// discarded rather than partially crediting the table.
static inline std::vector<int> moe_cache_shadow_eff_slots(
        const std::vector<moe_cache_shadow_evict_entry> & entries) {
    std::map<std::pair<int, int64_t>, int64_t> credit;
    for (const auto & e : entries) {
        if (e.stood_down && e.prev_slots > 0 && e.expert_bytes > 0) {
            credit[std::make_pair(e.device, (int64_t) e.expert_bytes)] +=
                    (int64_t) e.prev_slots * (int64_t) e.expert_bytes;
        }
    }
    std::vector<int> eff(entries.size(), 0);
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto & e = entries[i];
        if (!e.stood_down) {
            eff[i] = e.shadow_cur_slots;
            continue;
        }
        if (e.shadow_cur_slots <= 0 || e.expert_bytes <= 0) {
            eff[i] = 0;
            continue;
        }
        const auto    key  = std::make_pair(e.device, (int64_t) e.expert_bytes);
        auto          it   = credit.find(key);
        const int64_t sh_b = (int64_t) e.shadow_cur_slots * (int64_t) e.expert_bytes;
        if (it != credit.end() && it->second >= sh_b) {
            it->second -= sh_b;
            eff[i] = 0;
        } else {
            eff[i] = e.shadow_cur_slots;
            if (it != credit.end()) {
                it->second = 0;  // discard insufficient remainder; never cross-credit another table
            }
        }
    }
    return eff;
}

// Clamp the shadow SIZING=0 slot/settle targets after a re-arm allocation shortfall
// (`0 <= got < want`).  Only a shadow-touched layer is clamped; an untouched shadow state is
// preserved.  This is a conservative approximation on shortfall paths (the legacy target can
// differ from the SIZING=1 target), not a proof of exact equality.
static inline bool moe_cache_shadow_apply_rearm_shortfall(
        bool   shadow_touched,
        int    want,
        int    got,
        int &  shadow_cur_slots,
        int &  shadow_settle_slots) {
    if (!shadow_touched || want <= 0) {
        return false;
    }
    if (got < 0) {
        got = 0;
    }
    if (got >= want) {
        return false;
    }
    if (shadow_cur_slots > got) {
        shadow_cur_slots = got;
    }
    if (shadow_settle_slots > got) {
        shadow_settle_slots = got;
    }
    return true;
}

// Conservative shadow SIZING=0 slot estimate after `alloc_all_locked`'s initial allocation.
// - Without marginal planning the shadow is exactly the achieved uniform allocation (including
//   any uniform shortfall).
// - With marginal planning, keep the pre-plan uniform estimate unless THIS layer's allocation
//   fell short of its plan request; then clamp to the achieved count (never above it).
static inline int moe_cache_shadow_alloc_slots(
        int  shadow_uniform,
        int  achieved_slots,
        int  plan_requested,
        bool plan_applied) {
    if (achieved_slots < 0) {
        achieved_slots = 0;
    }
    if (!plan_applied) {
        return achieved_slots;
    }
    if (plan_requested > 0 && achieved_slots < plan_requested) {
        return shadow_uniform < achieved_slots ? shadow_uniform : achieved_slots;
    }
    return shadow_uniform;
}

// Teardown census label: never report `marginal` when the planner did not apply.
static inline const char * moe_cache_sizing_label(bool sizing_applied) {
    return sizing_applied ? "marginal" : "uniform";
}


// First-appearance order-preserving deduplication of routed expert IDs across a decode/MTP batch.
// Uses a generation-stamped array (`seen`, `gen`) to avoid per-call heap allocations or O(E) clears.
static inline void moe_cache_dedup_ids(
        const int32_t *         raw,
        int64_t                 n_raw,
        int                     n_experts,
        std::vector<uint32_t> & seen,
        uint32_t &              gen,
        std::vector<int32_t> &  out) {
    out.clear();
    if (raw == nullptr || n_raw <= 0 || n_experts <= 0) {
        return;
    }
    if ((int) seen.size() != n_experts) {
        seen.assign((size_t) n_experts, 0);
        gen = 0;
    }
    if (++gen == 0) {
        std::fill(seen.begin(), seen.end(), 0u);
        gen = 1;
    }
    out.reserve((size_t) n_raw);
    for (int64_t i = 0; i < n_raw; ++i) {
        const int32_t e = raw[i];
        if (e >= 0 && e < n_experts && seen[(size_t) e] != gen) {
            seen[(size_t) e] = gen;
            out.push_back(e);
        }
    }
}

static inline void moe_cache_dedup_ids(
        const std::vector<int32_t> & raw,
        int                          n_experts,
        std::vector<uint32_t> &      seen,
        uint32_t &                   gen,
        std::vector<int32_t> &       out) {
    moe_cache_dedup_ids(raw.data(), (int64_t) raw.size(), n_experts, seen, gen, out);
}

// Legacy `settle_slots_locked` proportional scaling formula, factored into a pure helper so both
// the shadow SIZING=0 state machine and fallback re-arm execute the exact same arithmetic.
static inline int moe_cache_shadow_settle_slots(
        int    base,
        int    max_exp,
        size_t avail_now,
        size_t ref_avail,
        bool   asked_less,
        bool   settle_allow) {
    if (!settle_allow || base <= 0 || max_exp <= 0 || ref_avail == 0 || avail_now <= ref_avail || asked_less) {
        return base;
    }
    const double ratio = (double) avail_now / (double) ref_avail;
    int want = (int) ((double) base * ratio);
    if (want > max_exp) {
        want = max_exp;
    }
    return want > base ? want : base;
}

// Pure `settle_decide_locked` coverage-gain demand gate helper.  Used by CPU property tests to
// mirror `settle_decide_locked` exactly against shadow legacy slot counts.
static inline bool moe_cache_shadow_settle_decide_gain(
        const std::vector<std::vector<uint64_t>> & layer_heats,
        const std::vector<int> &                   layer_n_experts,
        const std::vector<int> &                   layer_eff_slots,
        double                                     ratio,
        double                                     min_gain_pp,
        double *                                   out_gain_pp = nullptr) {
    if (out_gain_pp != nullptr) {
        *out_gain_pp = 0.0;
    }
    if (ratio <= 1.0 || layer_heats.size() != layer_n_experts.size() ||
        layer_heats.size() != layer_eff_slots.size()) {
        return false;
    }
    std::vector<uint64_t> mass;
    uint64_t total    = 0;
    int64_t  k_sized  = 0;
    int64_t  k_target = 0;
    for (size_t i = 0; i < layer_heats.size(); ++i) {
        const int ne = layer_n_experts[i];
        if (ne <= 0 || (int) layer_heats[i].size() != ne) {
            continue;
        }
        for (uint64_t v : layer_heats[i]) {
            mass.push_back(v);
            total += v;
        }
        const int s = layer_eff_slots[i] > 0 ? layer_eff_slots[i] : 0;
        k_sized += s;
        int want = (int) ((double) s * ratio);
        if (want > ne) {
            want = ne;
        }
        k_target += want;
    }
    if (total == 0 || mass.empty() || k_target <= k_sized) {
        return false;
    }
    std::sort(mass.begin(), mass.end(), std::greater<uint64_t>());
    auto coverage = [&](int64_t k) -> double {
        if (k > (int64_t) mass.size()) {
            k = (int64_t) mass.size();
        }
        uint64_t got = 0;
        for (int64_t j = 0; j < k; ++j) {
            got += mass[(size_t) j];
        }
        return 100.0 * (double) got / (double) total;
    };
    const double gain = coverage(k_target) - coverage(k_sized);
    if (out_gain_pp != nullptr) {
        *out_gain_pp = gain;
    }
    return gain >= min_gain_pp;
}

struct moe_cache_rearm_layer_input {
    int                   layer               = -1;
    int                   n_experts           = 0;
    bool                  stood_down          = false; // any table in layer currently has slots == 0
    int                   cur_slots           = 0;     // min live t.slots across layer (0 if stood_down)
    int                   sizing_slots        = 0;     // g_rearm_slots[layer] (initial achieved)
    int                   settle_slots        = -1;    // g_settle_slots[layer] (sticky PR-1 floor, -1 if unset)
    size_t                settle_avail        = 0;     // g_settle_avail[layer] (capacity PR-1 last settled at)
    // Shadow SIZING=0 state for this layer:
    int                   shadow_rearm_slots  = 0;     // legacy uniform g_rearm_slots[layer]
    int                   shadow_settle_slots = -1;    // legacy g_settle_slots[layer]
    int                   shadow_cur_slots    = 0;     // legacy live t.slots (for intact tables)
    size_t                shadow_settle_avail = 0;     // legacy g_settle_avail[layer]
    // Live post-drop capacity info for this layer's devices:
    size_t                avail_now           = 0;     // min_d(avail_now_raw[d])
    size_t                ref_sizing          = 0;     // min_d(g_size_avail[d])
    bool                  asked_less          = false; // any owning device has g_size_request < g_size_avail
    bool                  all_slab            = false; // every owning device has slab sizing state
    int                   min_rep_floor       = 0;     // needs_rep_guard floor for demoted promoted layers (0 = none)
    std::vector<int64_t>  dev_bytes;                   // [n_dev] per-slot byte cost per device
    std::vector<uint64_t> heat;                        // [n_experts] live decode prior
};

struct moe_cache_rearm_layer_decision {
    int    layer              = -1;
    bool   touch              = false; // layer must be re-armed in this drop
    bool   shadow_touch       = false; // shadow SIZING=0 state also re-arms this layer
    int    want_slots         = 0;     // target slots (matches the shadow identity partition when in sync)
    bool   shadow_is_identity = false; // true iff SIZING=0 leaves this layer at slots == n_experts
    bool   promote_identity   = false; // true iff PROMOTE_ID keeps/graduates this layer at n_experts
    int    next_shadow_cur    = 0;     // updated shadow cur_slots after this drop
    int    next_shadow_settle = -1;    // updated shadow settle_slots after this drop
    size_t next_shadow_avail  = 0;     // updated shadow settle_avail after this drop
};

struct moe_cache_rearm_plan_result {
    bool                                        marginal_applied = false;
    bool                                        all_shadow_full  = false;
    bool                                        all_identity     = false;
    int                                         n_identity       = 0;
    int                                         n_promoted       = 0;
    moe_cache_layer_plan_result                 plan_stats;
    std::vector<moe_cache_rearm_layer_decision> layers;
};

// Re-arm planner driven by the shadow SIZING=0 state.
//
// Pass 1 advances the shadow SIZING=0 state machine (same formulas as legacy `moe_cache_rearm` /
// `settle_slots_locked`) for every eligible layer to derive
// `shadow_is_identity[i] = (shadow_target[i] >= n_experts)`.
// Pass 2 partitions eligible layers by `shadow_is_identity[i]`:
//   - `shadow_is_identity == true`  -> assigned `want_slots = n_experts` (touched if `cur_slots < n_experts`
//     or `stood_down`), matching Mode A when the shadow state tracks legacy.
//   - `shadow_is_identity == false` -> redistributed via `moe_cache_plan_marginal_slots` with `cap_s = n_experts - 1`
//     (and if marginal planning fails soft for any reason, fallback `moe_cache_shadow_settle_slots` is also
//     clamped to `<= n_experts - 1`), matching Mode B when the shadow state tracks legacy.
//
// With `promote_id` enabled, the artificial cap is lifted: layers already promoted to full identity
// (`cur_slots`/`sizing_slots`/`settle_slots == n_experts`) stay in the identity partition, and the
// marginal/graduation planner may promote additional non-identity layers when the remaining budget
// (including donated cold tail slots) allows.  With `promote_id == false` this function is bit-for-bit
// identical to the legacy shadow partition and `<= n_experts - 1` clamp.
//
// Parity with SIZING=0 is conditional: it assumes the allocation fits without shortfall and the
// shadow model tracks the actual stood-down set and capacity trajectory.  Shortfall paths clamp
// the shadow targets conservatively (see `moe_cache_shadow_apply_rearm_shortfall`).
static inline moe_cache_rearm_plan_result moe_cache_plan_rearm_step(
        const std::vector<moe_cache_rearm_layer_input> & layers,
        const std::vector<int64_t> &                     dev_budget,
        bool                                             steady_rearm,
        bool                                             settle_allow,
        bool                                             arena_sizing,
        bool                                             heat_on,
        bool                                             promote_id = false,
        double                                           max_loss_pp = moe_cache_promote_max_loss_pp_default) {
    moe_cache_rearm_plan_result res;
    const size_t n = layers.size();
    const size_t n_dev = dev_budget.size();
    res.layers.resize(n);
    if (n == 0) {
        return res;
    }

    // Pass 1: mirror the shadow SIZING=0 formulas of legacy `moe_cache_rearm`.
    std::vector<int> shadow_target(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const auto & L = layers[i];
        auto & D = res.layers[i];
        D.layer = L.layer;

        const int sh_cur_eff = L.stood_down ? 0 : L.shadow_cur_slots;
        const int sh_base = L.shadow_settle_slots > 0
                          ? L.shadow_settle_slots
                          : (L.stood_down
                                 ? L.shadow_rearm_slots
                                 : (L.shadow_rearm_slots > sh_cur_eff ? L.shadow_rearm_slots : sh_cur_eff));
        const size_t sh_ref = L.shadow_settle_avail > 0 ? L.shadow_settle_avail : L.ref_sizing;
        const int sh_want = (steady_rearm && L.all_slab)
                          ? moe_cache_shadow_settle_slots(
                                sh_base, L.n_experts, L.avail_now, sh_ref, L.asked_less, settle_allow)
                          : sh_base;
        const bool sh_touch = L.stood_down ||
                              (steady_rearm && sh_cur_eff > 0 && sh_cur_eff < L.n_experts && sh_want > sh_base);
        D.shadow_touch = sh_touch;
        if (sh_touch) {
            shadow_target[i]     = sh_want;
            D.next_shadow_cur    = sh_want;
            D.next_shadow_settle = sh_want;
            // Mirror legacy `settle_slots_locked` (`moe-expert-cache.cu:9742-9744, 9776`):
            // when `!steady_rearm || !settle_allow` (or non-slab), `g_settle_probe_avail` is
            // NOT updated to `avail_now`, so `g_settle_avail[L]` keeps its previous value.
            D.next_shadow_avail  = (steady_rearm && L.all_slab && settle_allow) ? L.avail_now : L.shadow_settle_avail;
        } else {
            shadow_target[i]     = sh_cur_eff;
            D.next_shadow_cur    = sh_cur_eff;
            D.next_shadow_settle = L.shadow_settle_slots;
            D.next_shadow_avail  = L.shadow_settle_avail;
        }
        D.shadow_is_identity = (L.n_experts > 0 && shadow_target[i] >= L.n_experts);

        if (!arena_sizing) {
            D.touch      = sh_touch;
            D.want_slots = sh_touch ? sh_want : sh_cur_eff;
        }
    }
    if (!arena_sizing) {
        return res;
    }

    // Pass 2: partition by the shadow identity state, extended by already-promoted identities
    // when PROMOTE_ID is enabled.
    std::vector<int64_t> remain_budget(dev_budget.begin(), dev_budget.end());
    std::vector<size_t>  non_ident_idx;
    std::vector<size_t>  slab_promoted_candidates;
    std::vector<bool>    demoted_promoted(n, false);
    bool                 any_non_ident_growth = false;
    int                  n_shadow_identity    = 0;
    int                  n_promoted_fixed     = 0;

    for (size_t i = 0; i < n; ++i) {
        const auto & L = layers[i];
        auto & D = res.layers[i];
        if (D.shadow_is_identity) {
            n_shadow_identity++;
            D.want_slots = L.n_experts;
            D.touch      = L.stood_down || (L.cur_slots < L.n_experts);
            if (L.dev_bytes.size() == n_dev) {
                for (size_t d = 0; d < n_dev; ++d) {
                    const int64_t need = (int64_t) L.n_experts * L.dev_bytes[d];
                    remain_budget[d] = remain_budget[d] > need ? remain_budget[d] - need : 0;
                }
            }
        } else if (promote_id && L.n_experts > 0 &&
                   (L.cur_slots >= L.n_experts || L.sizing_slots >= L.n_experts ||
                    (L.settle_slots >= 0 && L.settle_slots >= L.n_experts))) {
            if (!L.all_slab) {
                // Non-slab (e.g. Windows WDDM) has no slab budget accounting and its
                // dev_budget_plan is zero; an already-promoted table must never be
                // compared against that zero budget or torn down.
                n_promoted_fixed++;
                D.want_slots       = L.n_experts;
                D.touch            = L.stood_down || (L.cur_slots < L.n_experts);
                D.promote_identity = true;
            } else {
                slab_promoted_candidates.push_back(i);
            }
        } else {
            non_ident_idx.push_back(i);
            const size_t ref = L.settle_avail > 0 ? L.settle_avail : L.ref_sizing;
            if (steady_rearm && L.all_slab && !L.asked_less && ref > 0 && L.avail_now > ref) {
                any_non_ident_growth = true;
            }
        }
    }

    // Already-promoted slab layers stay in the identity partition only while the post-drop
    // slab budget holds the full promoted set.  On a capacity shrink they move into the
    // planner/fallback pool (floors lowered to 1) so the normal marginal allocation can
    // degrade them gracefully instead of forcing an over-committed full identity set.
    // Non-slab promoted layers were already fixed above without touching remain_budget.
    bool   promoted_fit   = true;
    double promote_scale  = 1.0;
    if (!slab_promoted_candidates.empty()) {
        std::vector<int64_t> promoted_need(n_dev, 0);
        for (size_t idx : slab_promoted_candidates) {
            const auto & L = layers[idx];
            if (L.dev_bytes.size() != n_dev) {
                promoted_fit = false;
                promote_scale = 0.0;
                continue;
            }
            for (size_t d = 0; d < n_dev; ++d) {
                if (L.dev_bytes[d] < 0 ||
                    (L.dev_bytes[d] > 0 && (int64_t) L.n_experts > (INT64_MAX - promoted_need[d]) / L.dev_bytes[d])) {
                    promoted_fit = false;
                    promote_scale = 0.0;
                    continue;
                }
                promoted_need[d] += (int64_t) L.n_experts * L.dev_bytes[d];
            }
        }
        for (size_t d = 0; d < n_dev; ++d) {
            if (promoted_need[d] > remain_budget[d]) {
                promoted_fit = false;
                if (promoted_need[d] > 0) {
                    double s = (double) remain_budget[d] / (double) promoted_need[d];
                    if (s < promote_scale) {
                        promote_scale = s;
                    }
                }
            }
        }
        if (promoted_fit) {
            for (size_t idx : slab_promoted_candidates) {
                const auto & L = layers[idx];
                auto & D = res.layers[idx];
                n_promoted_fixed++;
                D.want_slots       = L.n_experts;
                D.touch            = L.stood_down || (L.cur_slots < L.n_experts);
                D.promote_identity = true;
                for (size_t d = 0; d < n_dev; ++d) {
                    const int64_t need = (int64_t) L.n_experts * L.dev_bytes[d];
                    remain_budget[d] = remain_budget[d] > need ? remain_budget[d] - need : 0;
                }
            }
        } else {
            if (promote_scale < 0.0) {
                promote_scale = 0.0;
            }
            for (size_t idx : slab_promoted_candidates) {
                demoted_promoted[idx] = true;
                non_ident_idx.push_back(idx);
            }
        }
    }

    if (non_ident_idx.empty()) {
        res.all_identity    = true;
        res.all_shadow_full = n_promoted_fixed == 0 && n_shadow_identity == (int) n;
        res.n_identity      = (int) n;
        res.n_promoted      = n_promoted_fixed;
        return res;
    }

    // Try marginal-mass redistribution among non-identity layers.  With promote_id the cap is
    // n_experts and the graduation pass can promote layers; otherwise the legacy cap is exact.
    const bool can_promote_single = promote_id && non_ident_idx.size() == 1;
    const bool normal_plan = steady_rearm && settle_allow && heat_on && any_non_ident_growth && n_dev > 0 &&
                             (non_ident_idx.size() >= 2 || can_promote_single);
    const bool shrink_plan = promote_id && !promoted_fit && heat_on && n_dev > 0 && !non_ident_idx.empty();
    if (normal_plan || shrink_plan) {
        std::vector<moe_cache_layer_plan_input> plan_in;
        std::vector<int>                        sticky_floors;
        plan_in.reserve(non_ident_idx.size());
        sticky_floors.reserve(non_ident_idx.size());
        bool inputs_ok = true;
        for (size_t idx : non_ident_idx) {
            const auto & L = layers[idx];
            if (!L.all_slab || L.n_experts <= 0 || L.dev_bytes.size() != n_dev) {
                inputs_ok = false;
                break;
            }
            const int cap_id = (promote_id || L.n_experts <= 1) ? L.n_experts : (L.n_experts - 1);
            const int cur_eff = L.stood_down ? 0 : L.cur_slots;
            int sticky = demoted_promoted[idx] ? 0 : (L.settle_slots > 0
                       ? L.settle_slots
                       : (cur_eff > L.sizing_slots ? cur_eff : L.sizing_slots));
            if (sticky > cap_id) {
                sticky = cap_id;
            }
            if (sticky < 1) {
                sticky = 1;
            }
            if (demoted_promoted[idx]) {
                int rep_floor = L.min_rep_floor;
                if (rep_floor < 0) {
                    rep_floor = 0;
                }
                const int rep_cap = L.n_experts > 1 ? L.n_experts - 1 : L.n_experts;
                if (rep_floor > rep_cap) {
                    rep_floor = rep_cap;
                }
                if (rep_floor > cap_id) {
                    rep_floor = cap_id;
                }
                if (sticky < rep_floor) {
                    sticky = rep_floor;
                }
            }
            int sh_u = shadow_target[idx];
            if (sh_u > cap_id) {
                sh_u = cap_id;
            }
            if (sh_u < 1) {
                sh_u = 1;
            }
            moe_cache_layer_plan_input inp;
            inp.layer     = L.layer;
            inp.n_experts = L.n_experts;
            inp.uniform_s = sh_u;   // strictly < n_experts (when n_experts > 1)
            inp.min_s     = sticky; // sticky floor (never ratchets down)
            inp.max_s     = cap_id;
            inp.dev_bytes = L.dev_bytes;
            inp.heat      = L.heat;
            plan_in.push_back(std::move(inp));
            sticky_floors.push_back(sticky);
        }
        if (inputs_ok) {
            const moe_cache_layer_plan_result pr = moe_cache_plan_marginal_slots(
                    plan_in, remain_budget, promote_id, max_loss_pp);
            if (pr.applied) {
                res.marginal_applied = true;
                res.plan_stats       = pr;
                for (size_t k = 0; k < non_ident_idx.size(); ++k) {
                    const size_t idx = non_ident_idx[k];
                    const auto & L   = layers[idx];
                    auto & D         = res.layers[idx];
                    const int cap_id = (promote_id || L.n_experts <= 1) ? L.n_experts : (L.n_experts - 1);
                    int want = pr.slots[k] > sticky_floors[k] ? pr.slots[k] : sticky_floors[k];
                    if (want > cap_id) {
                        want = cap_id;
                    }
                    const int cur_eff = L.stood_down ? 0 : L.cur_slots;
                    D.want_slots = want;
                    D.touch      = L.stood_down || (demoted_promoted[idx] ? (want != cur_eff) : (want > cur_eff));
                    D.promote_identity = promote_id && !D.shadow_is_identity && L.n_experts > 0 &&
                                         want >= L.n_experts;
                }
                int total_ident = 0;
                int total_promoted = 0;
                for (size_t i = 0; i < n; ++i) {
                    const auto & D = res.layers[i];
                    if (D.shadow_is_identity || D.promote_identity) {
                        total_ident++;
                    }
                    if (D.promote_identity) {
                        total_promoted++;
                    }
                }
                res.n_identity = total_ident;
                res.n_promoted = total_promoted;
                return res;
            }
        }
    }

    // Fallback for non-identity layers when marginal planning did not apply (no growth, !settle_allow,
    // infeasible single-device shrink floor, < 2 non-identity layers, or no prior): keep sticky counts /
    // legacy proportional growth, clamped to <= n_experts - 1 unless promote_id lifted the cap.
    for (size_t idx : non_ident_idx) {
        const auto & L   = layers[idx];
        auto & D         = res.layers[idx];
        const int cap_id = (promote_id || L.n_experts <= 1) ? L.n_experts : (L.n_experts - 1);
        const int cur_eff = L.stood_down ? 0 : L.cur_slots;
        int base = L.settle_slots > 0
                 ? L.settle_slots
                 : (L.stood_down ? L.sizing_slots : (L.sizing_slots > cur_eff ? L.sizing_slots : cur_eff));
        if (base > cap_id) {
            base = cap_id;
        }
        const size_t ref = L.settle_avail > 0 ? L.settle_avail : L.ref_sizing;
        int want = (steady_rearm && L.all_slab)
                 ? moe_cache_shadow_settle_slots(base, L.n_experts, L.avail_now, ref, L.asked_less, settle_allow)
                 : base;
        if (demoted_promoted[idx]) {
            int ceiling = (int) ((double) L.n_experts * promote_scale);
            if (ceiling < 1) {
                ceiling = 1;
            }
            if (ceiling > cap_id) {
                ceiling = cap_id;
            }
            if (base > ceiling) {
                base = ceiling;
            }
            if (want > ceiling) {
                want = ceiling;
            }
            int rep_floor = L.min_rep_floor;
            if (rep_floor < 0) {
                rep_floor = 0;
            }
            const int rep_cap = L.n_experts > 1 ? L.n_experts - 1 : L.n_experts;
            if (rep_floor > rep_cap) {
                rep_floor = rep_cap;
            }
            if (rep_floor > cap_id) {
                rep_floor = cap_id;
            }
            if (want < rep_floor) {
                want = rep_floor;
            }
        }
        if (want > cap_id) {
            want = cap_id;
        }
        D.want_slots = want;
        D.touch      = L.stood_down || (demoted_promoted[idx]
                        ? (want != cur_eff) : (want > base && want > cur_eff));
        D.promote_identity = promote_id && !D.shadow_is_identity && L.n_experts > 0 &&
                             want >= L.n_experts;
    }
    int total_ident = 0;
    int total_promoted = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto & D = res.layers[i];
        if (D.shadow_is_identity || D.promote_identity) {
            total_ident++;
        }
        if (D.promote_identity) {
            total_promoted++;
        }
    }
    res.n_identity = total_ident;
    res.n_promoted = total_promoted;
    return res;
}

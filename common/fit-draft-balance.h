#pragma once

// Pure-C++ draft-aware layer balance planner for multi-GPU `-sm layer` runs.
// Kept free of ggml/llama headers so CPU unit tests can include this directly.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

struct common_fit_draft_balance_input {
    bool                 enabled               = true;
    bool                 is_layer_split        = false;
    bool                 has_draft             = false;
    bool                 explicit_tensor_split = false;
    bool                 has_host_experts      = false;
    bool                 require_draft_locality = false; // verify draft output/MTP layers stay co-located
    int                  n_layer_place         = 0;      // repeating weight layers (output unit is +1)
    int                  n_skip_nextn          = 0;      // skipped NextN layers appended to output device
    int                  draft_n_layer_place   = 0;      // draft repeating weight layers (output unit is +1)
    int                  draft_n_layer_nextn   = 0;      // draft MTP/NextN layers at end of draft_n_layer_place
    int64_t              draft_compute_cap     = 0;      // >0 caps inflated draft probe compute bytes (MTP)
    std::vector<int64_t> free_bytes;                     // [n_dev] free VRAM before target/draft load
    std::vector<int64_t> target_dense_bytes;             // [n_dev] target model bytes excluding draft/host experts
    std::vector<int64_t> host_expert_bytes;              // [n_dev] host-resident MoE expert bytes per device
    std::vector<int64_t> draft_model_bytes;              // [n_dev] draft weights bytes per device
    std::vector<int64_t> draft_context_bytes;            // [n_dev] draft KV/context bytes per device
    std::vector<int64_t> draft_compute_bytes;            // [n_dev] draft compute bytes per device
};

struct common_fit_draft_balance_result {
    bool                 applied       = false;
    int                  n_shifts      = 0;
    int64_t              min_hr_before = 0;
    int64_t              min_hr_after  = 0;
    std::vector<int>     init_counts;                    // [n_dev] loader initial unit counts (sum = n_layer_place + 1)
    std::vector<int>     counts;                         // [n_dev] balanced unit counts (output + n_skip_nextn included)
    std::vector<int64_t> headroom_before;                // [n_dev]
    std::vector<int64_t> headroom_after;                 // [n_dev]
};

// Derive MTP draft compute cap matching common_speculative_draft_n_ubatch() (default 512, 0 = uncapped).
// Returns 0 (no cap) when draft ubatch >= target ubatch or MTP_DRAFT_N_UBATCH=0.
static inline int64_t common_fit_draft_compute_cap_bytes(
        int64_t      probe_compute_bytes,
        uint32_t     target_ubatch,
        const char * env_mtp_draft_ub,
        int64_t      min_cap_bytes = 256LL * 1024LL * 1024LL) {
    if (probe_compute_bytes <= 0 || target_ubatch == 0) {
        return 0;
    }
    const int64_t raw_ub = env_mtp_draft_ub != nullptr
        ? std::atoll(env_mtp_draft_ub)
        : 512;
    if (raw_ub <= 0) {
        return 0; // uncapped: draft runs at target ubatch
    }
    const uint32_t eff_ub = (uint32_t) std::max<int64_t>(1, std::min<int64_t>(raw_ub, (int64_t) target_ubatch));
    if (eff_ub >= target_ubatch) {
        return 0;
    }
    const int64_t scaled = (probe_compute_bytes * (int64_t) eff_ub) / (int64_t) target_ubatch;
    return std::max<int64_t>(min_cap_bytes, scaled);
}

static inline std::vector<float> common_fit_normalize_splits_from_counts(const std::vector<int> & counts) {
    const size_t nd = counts.size();
    std::vector<float> splits(nd, 0.0f);
    float sum = 0.0f;
    for (size_t i = 0; i < nd; ++i) {
        sum += counts[i] > 0 ? (float) counts[i] : 0.0f;
        splits[i] = sum;
    }
    for (size_t i = 0; i < nd; ++i) {
        splits[i] = sum != 0.0f ? splits[i] / sum : float(i + 1) / float(nd);
    }
    return splits;
}

static inline std::vector<float> common_fit_normalize_splits_from_free(const std::vector<int64_t> & free_bytes) {
    const size_t nd = free_bytes.size();
    std::vector<float> splits(nd, 0.0f);
    float sum = 0.0f;
    for (size_t i = 0; i < nd; ++i) {
        sum += free_bytes[i] > 0 ? (float) free_bytes[i] : 0.0f;
        splits[i] = sum;
    }
    for (size_t i = 0; i < nd; ++i) {
        splits[i] = sum != 0.0f ? splits[i] / sum : float(i + 1) / float(nd);
    }
    return splits;
}

static inline size_t common_fit_unit_device(int ip, int n_units, const std::vector<float> & splits) {
    const size_t nd = splits.size();
    if (nd == 0 || n_units <= 0) {
        return 0;
    }
    const float pos = float(ip) / float(n_units);
    size_t dev = (size_t) (std::upper_bound(splits.begin(), splits.end(), pos) - splits.begin());
    if (dev >= nd) {
        dev = nd - 1;
    }
    return dev;
}

static inline bool common_fit_draft_locality_ok(
        int                        tgt_n_layer_place,
        int                        draft_n_layer_place,
        int                        draft_n_layer_nextn,
        bool                       shares_model,
        const std::vector<float> & init_splits,
        const std::vector<float> & prop_splits) {
    if (draft_n_layer_place <= 0) {
        return false;
    }
    const int tgt_n_units   = tgt_n_layer_place + 1;
    const int dft_n_units   = draft_n_layer_place + 1;
    const size_t tgt_out_dev = common_fit_unit_device(tgt_n_layer_place, tgt_n_units, prop_splits);
    const size_t dft_out_init = common_fit_unit_device(draft_n_layer_place, dft_n_units, init_splits);
    const size_t dft_out_prop = common_fit_unit_device(draft_n_layer_place, dft_n_units, prop_splits);

    // Draft units must never move off the probe device.  For a shared-weights (embedded) MTP head the
    // draft output IS the target output, so it must also stay on the target output's device; a separate
    // draft head is its own model laid out by the same tensor_split and may sit on a different device.
    if (dft_out_prop != dft_out_init) {
        return false;
    }
    if (shares_model && dft_out_prop != tgt_out_dev) {
        return false;
    }

    if (draft_n_layer_nextn > 0) {
        const int il_start = std::max(0, draft_n_layer_place - draft_n_layer_nextn);
        for (int il = il_start; il < draft_n_layer_place; ++il) {
            const size_t dev_init = common_fit_unit_device(il, dft_n_units, init_splits);
            const size_t dev_prop = common_fit_unit_device(il, dft_n_units, prop_splits);
            if (dev_prop != dev_init || (shares_model && dev_prop != tgt_out_dev)) {
                return false;
            }
        }
    } else {
        // Standalone draft: keep all layers on the same devices as the probe so accounting stays valid.
        for (int il = 0; il < draft_n_layer_place; ++il) {
            const size_t dev_init = common_fit_unit_device(il, dft_n_units, init_splits);
            const size_t dev_prop = common_fit_unit_device(il, dft_n_units, prop_splits);
            if (dev_prop != dev_init) {
                return false;
            }
        }
    }
    return true;
}

static inline std::vector<int> common_fit_draft_initial_counts(
        int                          n_layer_place,
        const std::vector<int64_t> & free_bytes) {
    const size_t nd = free_bytes.size();
    std::vector<int> counts(nd, 0);
    if (nd == 0 || n_layer_place <= 0) {
        return counts;
    }
    const std::vector<float> splits = common_fit_normalize_splits_from_free(free_bytes);
    const int n_units = n_layer_place + 1;
    for (int ip = 0; ip < n_units; ++ip) {
        counts[common_fit_unit_device(ip, n_units, splits)]++;
    }
    return counts;
}

static inline common_fit_draft_balance_result common_fit_draft_balance_plan(
        const common_fit_draft_balance_input & in) {
    common_fit_draft_balance_result res;
    const size_t nd = in.free_bytes.size();
    if (!in.enabled || !in.is_layer_split || !in.has_draft || in.explicit_tensor_split ||
        !in.has_host_experts || nd < 2 || in.n_layer_place < 2) {
        return res;
    }
    if (in.target_dense_bytes.size() != nd || in.host_expert_bytes.size() != nd ||
        in.draft_model_bytes.size() != nd || in.draft_context_bytes.size() != nd ||
        in.draft_compute_bytes.size() != nd) {
        return res;
    }
    if (in.draft_n_layer_place <= 0) {
        return res;
    }

    int64_t total_draft = 0;
    int64_t total_dense = 0;
    int64_t total_experts = 0;
    std::vector<int64_t> draft_bytes(nd, 0);
    std::vector<int64_t> headroom(nd, 0);
    for (size_t d = 0; d < nd; ++d) {
        int64_t dc = in.draft_compute_bytes[d] > 0 ? in.draft_compute_bytes[d] : 0;
        if (in.draft_compute_cap > 0 && dc > in.draft_compute_cap) {
            dc = in.draft_compute_cap;
        }
        const int64_t dm = in.draft_model_bytes[d] > 0 ? in.draft_model_bytes[d] : 0;
        const int64_t dk = in.draft_context_bytes[d] > 0 ? in.draft_context_bytes[d] : 0;
        draft_bytes[d] = dm + dk + dc;
        total_draft += draft_bytes[d];

        const int64_t td = in.target_dense_bytes[d] > 0 ? in.target_dense_bytes[d] : 0;
        const int64_t he = in.host_expert_bytes[d] > 0 ? in.host_expert_bytes[d] : 0;
        total_dense += td;
        total_experts += he;
        headroom[d] = in.free_bytes[d] - td - draft_bytes[d] - he;
    }

    if (total_draft <= 0 || total_experts <= 0) {
        return res;
    }

    const int64_t avg_expert_per_layer = total_experts / (int64_t) in.n_layer_place;
    const int64_t avg_dense_per_layer  = total_dense / (int64_t) (in.n_layer_place + 1);
    const int64_t shift_cost = avg_expert_per_layer + avg_dense_per_layer;
    if (shift_cost <= 0) {
        return res;
    }

    const std::vector<float> init_splits = common_fit_normalize_splits_from_free(in.free_bytes);
    std::vector<int> counts = common_fit_draft_initial_counts(in.n_layer_place, in.free_bytes);
    res.init_counts = counts;
    res.headroom_before = headroom;

    int64_t min_before = headroom[0];
    for (size_t d = 1; d < nd; ++d) {
        min_before = std::min(min_before, headroom[d]);
    }
    res.min_hr_before = min_before;

    // Shift boundary layers between adjacent devices while min pair headroom strictly increases
    // and draft output/MTP layers remain co-located with target output and probe devices.
    // Keep at least 1 unit on non-last devices and at least 2 units (1 layer + output) on the last device.
    int n_shifts = 0;
    const int max_shifts = in.n_layer_place;
    while (n_shifts < max_shifts) {
        bool moved = false;
        size_t best_src = nd;
        size_t best_dst = nd;
        int64_t best_gain = 0;
        int64_t best_pair_min = 0;

        for (size_t d = 0; d + 1 < nd; ++d) {
            const size_t pair[2][2] = { { d, d + 1 }, { d + 1, d } };
            for (int k = 0; k < 2; ++k) {
                const size_t src = pair[k][0];
                const size_t dst = pair[k][1];
                const int min_keep = (src == nd - 1) ? 2 : 1;
                if (counts[src] <= min_keep) {
                    continue;
                }
                const int64_t cur_min = std::min(headroom[src], headroom[dst]);
                const int64_t new_src = headroom[src] + shift_cost;
                const int64_t new_dst = headroom[dst] - shift_cost;
                const int64_t new_min = std::min(new_src, new_dst);
                const int64_t gain = new_min - cur_min;
                if (gain > best_gain || (gain == best_gain && gain > 0 && new_min < best_pair_min)) {
                    if (in.require_draft_locality || in.draft_n_layer_place > 0) {
                        std::vector<int> cand_counts = counts;
                        cand_counts[src]--;
                        cand_counts[dst]++;
                        const std::vector<float> cand_splits = common_fit_normalize_splits_from_counts(cand_counts);
                        if (!common_fit_draft_locality_ok(
                                in.n_layer_place, in.draft_n_layer_place, in.draft_n_layer_nextn,
                                !in.require_draft_locality, init_splits, cand_splits)) {
                            continue;
                        }
                    }
                    best_gain = gain;
                    best_pair_min = new_min;
                    best_src = src;
                    best_dst = dst;
                    moved = true;
                }
            }
        }

        if (!moved) {
            break;
        }
        counts[best_src]--;
        counts[best_dst]++;
        headroom[best_src] += shift_cost;
        headroom[best_dst] -= shift_cost;
        n_shifts++;
    }

    int64_t min_after = headroom[0];
    for (size_t d = 1; d < nd; ++d) {
        min_after = std::min(min_after, headroom[d]);
    }

    res.headroom_after = headroom;
    res.min_hr_after   = min_after;
    res.counts         = counts;
    res.n_shifts       = n_shifts;

    if (n_shifts <= 0) {
        return res;
    }

    if (in.n_skip_nextn > 0) {
        size_t id_last = nd - 1;
        while (id_last > 0 && res.counts[id_last] == 0) {
            id_last--;
        }
        res.counts[id_last] += in.n_skip_nextn;
    }

    res.applied = true;
    return res;
}

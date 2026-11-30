#pragma once

// Pure-C++ non-cliff per-layer MoE arena slot planner.
// Guarantees zero layers drop to 0 slots whenever the device budget can hold min_slots per layer.
// Plans each connected (layer, device) component independently so a shortfall on one device
// (e.g. ROCm1 under -sm layer) never shrinks layers on another device that fits 100%.
// Kept free of CUDA/HIP/ggml headers so CPU unit tests can include this directly.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct moe_arena_fit_table {
    int     device       = -1;
    int64_t expert_bytes = 0;
};

struct moe_arena_fit_layer {
    int                              layer     = -1;
    int                              n_experts = 0;
    int                              min_slots = 1;
    uint64_t                         weight    = 1;
    std::vector<moe_arena_fit_table> tables;
};

struct moe_arena_fit_result {
    bool                 all_full   = false; // every eligible layer fits at n_experts unchanged
    bool                 applied    = false; // non-cliff allocation replaced shortfall placement
    bool                 zero_drop  = false; // no eligible layer with n_experts > 0 got 0 slots
    int                  min_slots  = 0;
    int                  max_slots  = 0;
    int                  n_zero     = 0;
    std::vector<int>     slots;              // [layers.size()]
    std::vector<int64_t> used_bytes;         // [n_dev]
};

static inline int64_t moe_arena_fit_align_up(int64_t bytes, int64_t unit) {
    if (bytes <= 0 || unit <= 1) {
        return bytes > 0 ? bytes : 0;
    }
    const int64_t rem = bytes % unit;
    return rem == 0 ? bytes : (bytes + (unit - rem));
}

static inline int64_t moe_arena_fit_table_bytes(int slots, int64_t expert_bytes, int64_t slab_unit) {
    if (slots <= 0 || expert_bytes <= 0) {
        return 0;
    }
    int64_t raw = (int64_t) slots * expert_bytes;
    if (slab_unit > 1) {
        const int64_t head_pad = expert_bytes < 512 ? expert_bytes : 512;
        raw += head_pad;
    }
    return moe_arena_fit_align_up(raw, slab_unit);
}

static inline int64_t moe_arena_fit_layer_dev_bytes(
        const moe_arena_fit_layer & layer,
        int                         slots,
        int                         dev,
        int64_t                     slab_unit) {
    if (slots <= 0) {
        return 0;
    }
    int64_t total = 0;
    for (const moe_arena_fit_table & t : layer.tables) {
        if (t.device != dev || t.expert_bytes <= 0) {
            continue;
        }
        total += moe_arena_fit_table_bytes(slots, t.expert_bytes, slab_unit);
    }
    return total;
}

static inline bool moe_arena_fit_sum_and_check_subset(
        const std::vector<moe_arena_fit_layer> & layers,
        const std::vector<size_t> &              comp_layers,
        const std::vector<int> &                 slots_global,
        const std::vector<int64_t> &             dev_budget,
        const std::vector<int64_t> &             slab_unit,
        std::vector<int64_t> &                   used_out) {
    const size_t n_dev = dev_budget.size();
    used_out.assign(n_dev, 0);
    for (size_t idx : comp_layers) {
        const int s = slots_global[idx];
        if (s <= 0) {
            continue;
        }
        for (const moe_arena_fit_table & t : layers[idx].tables) {
            if (t.device < 0 || (size_t) t.device >= n_dev || t.expert_bytes <= 0) {
                continue;
            }
            const int64_t unit = (size_t) t.device < slab_unit.size() ? slab_unit[(size_t) t.device] : 0;
            const int64_t b = moe_arena_fit_table_bytes(s, t.expert_bytes, unit);
            used_out[(size_t) t.device] += b;
            if (used_out[(size_t) t.device] > dev_budget[(size_t) t.device]) {
                return false;
            }
        }
    }
    return true;
}

static inline moe_arena_fit_result moe_arena_fit_plan_noncliff(
        const std::vector<moe_arena_fit_layer> & layers,
        const std::vector<int64_t> &             dev_budget,
        const std::vector<int64_t> &             slab_unit = {}) {
    moe_arena_fit_result res;
    const size_t n_layers = layers.size();
    const size_t n_dev    = dev_budget.size();
    if (n_layers == 0 || n_dev == 0) {
        return res;
    }

    for (size_t d = 0; d < n_dev; ++d) {
        if (dev_budget[d] < 0) {
            return res;
        }
    }

    std::vector<int> full_slots(n_layers, 0);
    bool any_eligible = false;
    for (size_t i = 0; i < n_layers; ++i) {
        if (layers[i].n_experts < 0) {
            return res;
        }
        full_slots[i] = layers[i].n_experts;
        if (layers[i].n_experts > 0) {
            any_eligible = true;
        }
    }
    if (!any_eligible) {
        res.all_full = true;
        res.zero_drop = true;
        res.slots = full_slots;
        res.used_bytes.assign(n_dev, 0);
        return res;
    }

    std::vector<size_t> all_idx(n_layers);
    for (size_t i = 0; i < n_layers; ++i) {
        all_idx[i] = i;
    }
    std::vector<int64_t> used_all(n_dev, 0);
    if (moe_arena_fit_sum_and_check_subset(layers, all_idx, full_slots, dev_budget, slab_unit, used_all)) {
        res.all_full   = true;
        res.zero_drop  = true;
        res.slots      = full_slots;
        res.used_bytes = used_all;
        int mn = -1, mx = 0;
        for (size_t i = 0; i < n_layers; ++i) {
            if (layers[i].n_experts > 0) {
                if (mn < 0 || full_slots[i] < mn) mn = full_slots[i];
                if (full_slots[i] > mx) mx = full_slots[i];
            }
        }
        res.min_slots = mn < 0 ? 0 : mn;
        res.max_slots = mx;
        return res;
    }

    // Build connected components across the layer-device bipartite graph.
    std::vector<std::vector<size_t>> dev_to_layers(n_dev);
    for (size_t i = 0; i < n_layers; ++i) {
        for (const moe_arena_fit_table & t : layers[i].tables) {
            if (t.device >= 0 && (size_t) t.device < n_dev && t.expert_bytes > 0) {
                dev_to_layers[(size_t) t.device].push_back(i);
            }
        }
    }

    std::vector<int> chosen = full_slots;
    std::vector<int64_t> total_used(n_dev, 0);
    std::vector<bool> layer_seen(n_layers, false);
    std::vector<bool> dev_seen(n_dev, false);
    bool any_short = false;

    for (size_t start = 0; start < n_layers; ++start) {
        if (layer_seen[start]) {
            continue;
        }
        std::vector<size_t> comp_layers;
        std::vector<size_t> stack_l;
        stack_l.push_back(start);
        layer_seen[start] = true;
        while (!stack_l.empty()) {
            const size_t li = stack_l.back();
            stack_l.pop_back();
            comp_layers.push_back(li);
            for (const moe_arena_fit_table & t : layers[li].tables) {
                if (t.device < 0 || (size_t) t.device >= n_dev || t.expert_bytes <= 0) {
                    continue;
                }
                const size_t di = (size_t) t.device;
                if (dev_seen[di]) {
                    continue;
                }
                dev_seen[di] = true;
                for (size_t nb : dev_to_layers[di]) {
                    if (!layer_seen[nb]) {
                        layer_seen[nb] = true;
                        stack_l.push_back(nb);
                    }
                }
            }
        }

        std::vector<int64_t> comp_used(n_dev, 0);
        if (moe_arena_fit_sum_and_check_subset(layers, comp_layers, full_slots, dev_budget, slab_unit, comp_used)) {
            for (size_t d = 0; d < n_dev; ++d) {
                total_used[d] += comp_used[d];
            }
            continue;
        }
        any_short = true;

        // Try caller min_slots first, then relax to 1 slot per layer if tighter.
        std::vector<int> floor_slots = chosen;
        bool floor_ok = false;
        for (int pass = 0; pass < 2 && !floor_ok; ++pass) {
            for (size_t idx : comp_layers) {
                if (layers[idx].n_experts <= 0) {
                    floor_slots[idx] = 0;
                    continue;
                }
                const int req_min = pass == 0 ? std::max(1, layers[idx].min_slots) : 1;
                floor_slots[idx] = std::min(layers[idx].n_experts, req_min);
            }
            floor_ok = moe_arena_fit_sum_and_check_subset(layers, comp_layers, floor_slots, dev_budget, slab_unit, comp_used);
        }

        std::vector<size_t> order = comp_layers;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (layers[a].weight != layers[b].weight) {
                return layers[a].weight > layers[b].weight;
            }
            if (layers[a].layer != layers[b].layer) {
                return layers[a].layer < layers[b].layer;
            }
            return a < b;
        });

        for (size_t idx : comp_layers) {
            chosen[idx] = 0;
        }
        if (!floor_ok) {
            // Extreme tiny budget: grant 1 slot to highest-weight layers that fit.
            comp_used.assign(n_dev, 0);
            for (size_t idx : order) {
                if (layers[idx].n_experts <= 0) {
                    continue;
                }
                bool fits = true;
                std::vector<int64_t> delta(n_dev, 0);
                for (const moe_arena_fit_table & t : layers[idx].tables) {
                    if (t.device < 0 || (size_t) t.device >= n_dev || t.expert_bytes <= 0) {
                        continue;
                    }
                    const int64_t unit = (size_t) t.device < slab_unit.size() ? slab_unit[(size_t) t.device] : 0;
                    delta[(size_t) t.device] += moe_arena_fit_table_bytes(1, t.expert_bytes, unit);
                }
                for (size_t d = 0; d < n_dev; ++d) {
                    if (comp_used[d] + delta[d] > dev_budget[d]) {
                        fits = false;
                        break;
                    }
                }
                if (fits) {
                    chosen[idx] = 1;
                    for (size_t d = 0; d < n_dev; ++d) {
                        comp_used[d] += delta[d];
                    }
                }
            }
        } else {
            // Smooth proportional fill via binary search on ratio r in [0, 1].
            double lo = 0.0;
            double hi = 1.0;
            for (size_t idx : comp_layers) {
                chosen[idx] = floor_slots[idx];
            }
            std::vector<int> cand = chosen;
            std::vector<int64_t> cand_used(n_dev, 0);
            for (int it = 0; it < 64; ++it) {
                const double mid = 0.5 * (lo + hi);
                for (size_t idx : comp_layers) {
                    if (layers[idx].n_experts <= 0) {
                        cand[idx] = 0;
                        continue;
                    }
                    const int prop = (int) std::floor(mid * (double) layers[idx].n_experts);
                    cand[idx] = std::min(layers[idx].n_experts, std::max(floor_slots[idx], prop));
                }
                if (moe_arena_fit_sum_and_check_subset(layers, comp_layers, cand, dev_budget, slab_unit, cand_used)) {
                    lo = mid;
                    for (size_t idx : comp_layers) {
                        chosen[idx] = cand[idx];
                    }
                    comp_used = cand_used;
                } else {
                    hi = mid;
                }
            }
        }

        // Water-fill leftover bytes in descending weight order so no usable capacity is wasted.
        bool progressed = true;
        while (progressed) {
            progressed = false;
            for (size_t idx : order) {
                const auto & L = layers[idx];
                if (L.n_experts <= 0 || chosen[idx] >= L.n_experts) {
                    continue;
                }
                bool fits = true;
                std::vector<int64_t> new_used = comp_used;
                for (size_t d = 0; d < n_dev; ++d) {
                    const int64_t unit = d < slab_unit.size() ? slab_unit[d] : 0;
                    const int64_t cur_b = moe_arena_fit_layer_dev_bytes(L, chosen[idx], (int) d, unit);
                    const int64_t nxt_b = moe_arena_fit_layer_dev_bytes(L, chosen[idx] + 1, (int) d, unit);
                    new_used[d] += (nxt_b - cur_b);
                    if (new_used[d] > dev_budget[d]) {
                        fits = false;
                        break;
                    }
                }
                if (fits) {
                    chosen[idx]++;
                    comp_used = std::move(new_used);
                    progressed = true;
                }
            }
        }

        for (size_t d = 0; d < n_dev; ++d) {
            total_used[d] += comp_used[d];
        }
    }

    int mn = -1;
    int mx = 0;
    int nz = 0;
    for (size_t i = 0; i < n_layers; ++i) {
        if (layers[i].n_experts <= 0) {
            continue;
        }
        if (chosen[i] <= 0) {
            nz++;
        }
        if (mn < 0 || chosen[i] < mn) {
            mn = chosen[i];
        }
        if (chosen[i] > mx) {
            mx = chosen[i];
        }
    }

    res.all_full   = !any_short;
    res.applied    = any_short;
    res.slots      = std::move(chosen);
    res.used_bytes = std::move(total_used);
    res.min_slots  = mn < 0 ? 0 : mn;
    res.max_slots  = mx;
    res.n_zero     = nz;
    res.zero_drop  = (nz == 0);
    return res;
}

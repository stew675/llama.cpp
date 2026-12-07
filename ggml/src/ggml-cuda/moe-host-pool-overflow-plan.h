#pragma once

// Pure-C++ helpers for overflow-only MoE host-pool (L2) sizing (P4a).
// Kept free of CUDA/HIP headers so CPU unit tests exercise the exact production math.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// A host tensor that fits 100 % in the VRAM arena needs 0 L2 slots.  An overflowing tensor may use up to
// `n_experts` slots: the fixed L2 pool is the arena's COMPLEMENT and its exchange headroom (the sink demote
// writes arena victims into free pool slots), so capping it at the bare overflow count
// (`n_experts - arena_slots`) removes the headroom and regresses the partial-pool prefill.  The total pinned
// bytes are still bounded by the derived/explicit budget in `moe_pool_overflow_waterfill_plan` and
// `moe_pool_overflow_late_cap_plan`.
static inline int moe_pool_overflow_max_useful_plan(int n_experts, int overflow_experts) {
    if (overflow_experts <= 0 || n_experts <= 0) { return 0; }
    return n_experts;
}

// Strict remaining-budget cap for late lazy L2 allocation after stand-down/shrink or late registration.
// Honors explicit byte budgets (`MOE_HOST_POOL_MIB` / `-lme N`) AND derived budgets (`min(derived, ram_cap)`).
static inline int moe_pool_overflow_late_cap_plan(
        int wanted_slots, size_t host_bytes,
        bool budget_explicit, int64_t explicit_budget_bytes,
        int64_t derived_budget_bytes, int64_t ram_ov_cap_bytes,
        int64_t committed_overflow_bytes, int64_t ram_ov_used_bytesytes) {
    if (wanted_slots <= 0 || host_bytes == 0) { return 0; }
    int64_t ov_cap_bytes = -1;
    if (budget_explicit) {
        if (explicit_budget_bytes <= 0) { return 0; }
        ov_cap_bytes = explicit_budget_bytes;
    } else {
        if (derived_budget_bytes > 0) { ov_cap_bytes = derived_budget_bytes; }
        if (ram_ov_cap_bytes > 0 && (ov_cap_bytes < 0 || ram_ov_cap_bytes < ov_cap_bytes)) {
            ov_cap_bytes = ram_ov_cap_bytes;
        }
    }
    int out = wanted_slots;
    if (ov_cap_bytes >= 0) {
        const int64_t used  = committed_overflow_bytes > ram_ov_used_bytesytes ? committed_overflow_bytes : ram_ov_used_bytesytes;
        const int64_t spare = ov_cap_bytes - used;
        if (spare <= 0) { return 0; }
        const int64_t fit = spare / (int64_t) host_bytes;
        if (fit <= 0) { return 0; }
        if ((int64_t) out > fit) { out = (int) fit; }
    }
    return out;
}

struct moe_pool_overflow_item_t {
    size_t host_bytes = 0;
    int    max_useful = 0;
    double weight     = 0.0;
};

// Proportional water-filling redistribution across `n_ov` overflowing host tensors
// within `effective_budget` bytes, capped at `items[i].max_useful` with a 1-slot floor.
static inline void moe_pool_overflow_waterfill_plan(
        const moe_pool_overflow_item_t * items, size_t n_ov, int64_t effective_budget, int * out_slots) {
    if (items == nullptr || out_slots == nullptr || n_ov == 0) { return; }
    int64_t max_useful_total_b = 0;
    int64_t ov_floor_bytes        = 0;
    for (size_t i = 0; i < n_ov; i++) {
        out_slots[i]        = 1;
        max_useful_total_b += (int64_t) items[i].max_useful * (int64_t) items[i].host_bytes;
        ov_floor_bytes        += (int64_t) items[i].host_bytes;
    }
    if (effective_budget <= 0) { return; }
    if (max_useful_total_b <= effective_budget) {
        for (size_t i = 0; i < n_ov; i++) { out_slots[i] = items[i].max_useful; }
        return;
    }
    if (effective_budget <= ov_floor_bytes) { return; }

    std::vector<char>   capped(n_ov, 0);
    std::vector<double> frac(n_ov, 0.0);
    int64_t             rem_budget = effective_budget;

    for (size_t iter = 0; iter <= n_ov; iter++) {
        double w_sum = 0.0;
        for (size_t i = 0; i < n_ov; i++) {
            if (!capped[i]) { w_sum += items[i].weight; }
        }
        if (w_sum <= 0.0 || rem_budget <= 0) { break; }
        bool any_capped = false;
        for (size_t i = 0; i < n_ov; i++) {
            if (capped[i]) { continue; }
            const double share_b = (double) rem_budget * (items[i].weight / w_sum);
            const double cap_b   = (double) items[i].max_useful * (double) items[i].host_bytes;
            if (share_b >= cap_b) {
                out_slots[i] = items[i].max_useful;
                capped[i]    = 1;
                frac[i]      = 0.0;
                rem_budget  -= (int64_t) items[i].max_useful * (int64_t) items[i].host_bytes;
                any_capped   = true;
            }
        }
        if (!any_capped) {
            for (size_t i = 0; i < n_ov; i++) {
                if (capped[i]) { continue; }
                const double exact = ((double) rem_budget * (items[i].weight / w_sum)) / (double) items[i].host_bytes;
                int sl = (int) exact;
                if (sl < 1) { sl = 1; }
                if (sl > items[i].max_useful) { sl = items[i].max_useful; }
                out_slots[i] = sl;
                frac[i]      = exact > (double) sl ? (exact - (double) sl) : 0.0;
            }
            break;
        }
    }

    int64_t ov_used_bytes = 0;
    std::vector<size_t> order(n_ov);
    for (size_t i = 0; i < n_ov; i++) {
        ov_used_bytes  += (int64_t) out_slots[i] * (int64_t) items[i].host_bytes;
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (frac[a] != frac[b]) { return frac[a] > frac[b]; }
        if (items[a].weight != items[b].weight) { return items[a].weight > items[b].weight; }
        return a < b;
    });
    bool progress = true;
    while (progress && ov_used_bytes < effective_budget) {
        progress = false;
        for (size_t i : order) {
            if (out_slots[i] < items[i].max_useful && ov_used_bytes + (int64_t) items[i].host_bytes <= effective_budget) {
                out_slots[i]++;
                ov_used_bytes  += (int64_t) items[i].host_bytes;
                progress = true;
            }
        }
    }
    if (ov_used_bytes > effective_budget) {
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (items[a].weight != items[b].weight) { return items[a].weight < items[b].weight; }
            return a > b;
        });
        for (size_t i : order) {
            while (out_slots[i] > 1 && ov_used_bytes > effective_budget) {
                out_slots[i]--;
                ov_used_bytes -= (int64_t) items[i].host_bytes;
            }
            if (ov_used_bytes <= effective_budget) { break; }
        }
    }
}

static inline bool moe_pool_overflow_should_reset_global_plan(size_t kept_tables) {
    return kept_tables == 0;
}

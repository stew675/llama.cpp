#pragma once

// Pure-C++ helpers for standalone split-decode cold-miss peer handoff (P2b).
// Kept free of CUDA/HIP headers so CPU unit tests exercise the exact production logic.

#include <cstddef>
#include <cstdint>

static constexpr size_t MOE_SPLIT_COLD_MAX_BYTES = (size_t) 128u << 20;

static inline int moe_split_cold_popcount32_plan(uint32_t v) {
    int c = 0;
    for (; v != 0u; v &= (v - 1u)) {
        c++;
    }
    return c;
}

static inline bool moe_split_cold_geom_ok_plan(
        int split_axis, int n_slices, bool has_host, size_t host_bytes,
        size_t expert_bytes, size_t src_off, size_t host_pitch,
        int device, int max_devices) {
    if (split_axis < 0 || n_slices != 0 || !has_host || host_bytes == 0 ||
        expert_bytes == 0 || expert_bytes >= host_bytes ||
        device < 0 || device >= 32 || device >= max_devices) {
        return false;
    }
    if (split_axis == 0 && host_pitch > 0) {
        if ((host_bytes % host_pitch) != 0) {
            return false;
        }
        const size_t rows = host_bytes / host_pitch;
        if (rows == 0 || (expert_bytes % rows) != 0) {
            return false;
        }
        const size_t row_bytes = expert_bytes / rows;
        return row_bytes > 0 && src_off <= host_pitch && row_bytes <= host_pitch - src_off;
    }
    return src_off <= host_bytes && expert_bytes <= host_bytes - src_off;
}

static inline bool moe_split_cold_use_h2d_plan(bool pool_h2d, bool dev_ptr_is_null) {
    return pool_h2d || dev_ptr_is_null;
}

static inline size_t moe_split_cold_byte_cap_plan(int64_t ram_cap) {
    size_t cap = MOE_SPLIT_COLD_MAX_BYTES;
    if (ram_cap > 0 && (size_t) (ram_cap / 8) < cap) {
        cap = (size_t) (ram_cap / 8);
    }
    return cap;
}

// Size-aware growth guard: budget refusal does not poison smaller tables, and
// an allocation failure only blocks requests >= `refused_min_bytes` (0 = none).
static inline bool moe_split_cold_can_grow_plan(
        size_t want, size_t refused_min_bytes, size_t cur_live,
        size_t replace_old, size_t byte_cap) {
    if (want == 0) {
        return false;
    }
    if (refused_min_bytes > 0 && want >= refused_min_bytes) {
        return false;
    }
    const size_t base_live = cur_live >= replace_old ? (cur_live - replace_old) : 0;
    if (want > byte_cap || base_live > byte_cap - want) {
        return false;
    }
    return true;
}

static inline size_t moe_split_cold_record_alloc_fail_plan(size_t prev_min, size_t failed_want) {
    if (failed_want == 0) {
        return prev_min;
    }
    return (prev_min == 0 || failed_want < prev_min) ? failed_want : prev_min;
}

struct moe_split_cold_slot_meta {
    bool     drained   = false;
    bool     has_table = false;
    bool     has_host  = false;
    size_t   cap       = 0;
    uint32_t want_mask = 0;
    uint32_t done_mask = 0;
    uint64_t seq       = 0;
};

struct moe_split_cold_victim_plan_t {
    int idle_fit     = -1;
    int idle_small   = -1;
    int live_done    = -1;
    int live_pending = -1;
};

// Exact drained-slot selection priority for 2/3-GPU cold-miss handoff:
// idle_fit -> (caller tries lazy grow if budget allows) -> live_done -> live_pending
// (fewest unserved peers remaining, tie oldest seq).
static inline moe_split_cold_victim_plan_t moe_split_cold_pick_victim_plan(
        const moe_split_cold_slot_meta * slots, int n_slots, size_t need_bytes) {
    moe_split_cold_victim_plan_t r;
    int live_pend_rem = 33;
    for (int i = 0; i < n_slots; i++) {
        const moe_split_cold_slot_meta & s = slots[i];
        if (!s.drained) {
            continue;
        }
        if (!s.has_table) {
            if (s.has_host && s.cap >= need_bytes) {
                if (r.idle_fit < 0 || s.seq < slots[r.idle_fit].seq) {
                    r.idle_fit = i;
                }
            } else if (r.idle_small < 0) {
                r.idle_small = i;
            }
        } else if (s.has_host && s.cap >= need_bytes) {
            const uint32_t unserved = s.want_mask & ~s.done_mask;
            if (unserved == 0u) {
                if (r.live_done < 0 || s.seq < slots[r.live_done].seq) {
                    r.live_done = i;
                }
            } else {
                const int rem = moe_split_cold_popcount32_plan(unserved);
                if (r.live_pending < 0 || rem < live_pend_rem ||
                    (rem == live_pend_rem && s.seq < slots[r.live_pending].seq)) {
                    r.live_pending = i;
                    live_pend_rem  = rem;
                }
            }
        }
    }
    return r;
}

static inline bool moe_split_cold_should_reset_global_plan(size_t kept_tables) {
    return kept_tables == 0;
}

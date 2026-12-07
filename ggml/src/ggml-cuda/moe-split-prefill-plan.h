#pragma once

// Pure-C++ helpers for split-aware MoE prefill staging (P1).
// Kept free of CUDA/HIP headers so CPU unit tests exercise the exact production logic.

#include <cstddef>
#include <cstdint>
#include <limits>

struct moe_split_slice_geom_t {
    bool   ok        = false;
    bool   unsplit   = false;
    bool   do2d      = false;
    bool   batch_2d  = false;
    size_t rows      = 0;
    size_t row_bytes = 0;
};

// Unified geometry classifier for unsplit and `-sm tensor` sliced MoE tables
// (`split_axis == 0/1`, `n_slices == 0`), including uneven multi-GPU splits.
// Axis-0 slices require exact divisibility (`host_bytes % host_pitch == 0` and
// `host_pitch * rows == host_bytes`), matching sink and split-cold validators.
static inline moe_split_slice_geom_t moe_split_slice_geom_plan(
        int n_slices, int split_axis, size_t host_bytes, size_t expert_bytes,
        size_t src_off, size_t host_pitch, bool allow_sliced) {
    moe_split_slice_geom_t g;
    if (n_slices != 0 || host_bytes == 0 || expert_bytes == 0 ||
        src_off > host_bytes || expert_bytes > host_bytes - src_off) {
        return g;
    }
    if (split_axis < 0 && host_pitch == 0 && src_off == 0 && host_bytes == expert_bytes) {
        g.ok      = true;
        g.unsplit = true;
        return g;
    }
    if (!allow_sliced || (split_axis != 0 && split_axis != 1)) {
        return g;
    }
    if (split_axis == 0 && host_pitch != 0) {
        if ((host_bytes % host_pitch) != 0) {
            return g;
        }
        const size_t rows      = host_bytes / host_pitch;
        const size_t row_bytes = rows > 0 ? (expert_bytes / rows) : 0;
        if (rows == 0 || row_bytes == 0 ||
            row_bytes * rows != expert_bytes ||
            src_off > host_pitch || row_bytes > host_pitch - src_off ||
            host_pitch * rows != host_bytes) {
            return g;
        }
        g.ok        = true;
        g.do2d      = true;
        g.batch_2d  = true;
        g.rows      = rows;
        g.row_bytes = row_bytes;
        return g;
    }
    if (host_pitch != 0) {
        return g;
    }
    g.ok = true;
    return g;
}

// 14-bit SDMA hardware 2D copy height ceiling.
static constexpr size_t MOE_SPLIT_MAX_SDMA_2D_HEIGHT = 16384u;

// Maximum number of whole `rows`-tall experts that fit in one hardware SDMA 2D transfer.
static inline size_t moe_sdma_2d_batch_step_plan(
        size_t rows, size_t max_h = MOE_SPLIT_MAX_SDMA_2D_HEIGHT) {
    if (rows == 0 || max_h == 0 || rows > max_h) {
        return 0;
    }
    return max_h / rows;
}

// Overflow-safe span computation for set_tensor_2d_async ZC-L1 invalidation.
// When `out_overflow` is set, the caller must invalidate the entire device.
static inline size_t moe_set_tensor_2d_span_bytes_plan(
        uintptr_t base_addr, size_t offset, size_t size, size_t n_copies,
        size_t stride_tensor, bool * out_overflow) {
    if (out_overflow != nullptr) {
        *out_overflow = false;
    }
    if (n_copies == 0 || size == 0) {
        return 0;
    }
    const uintptr_t max_ptr = std::numeric_limits<uintptr_t>::max();
    const size_t    max_sz  = std::numeric_limits<size_t>::max();
    if (offset > max_ptr - base_addr) {
        if (out_overflow != nullptr) {
            *out_overflow = true;
        }
        return max_sz;
    }
    const size_t max_tail = max_sz - size;
    if (n_copies > 1u && stride_tensor > max_tail / (n_copies - 1u)) {
        if (out_overflow != nullptr) {
            *out_overflow = true;
        }
        return max_sz;
    }
    const size_t span = (n_copies - 1u) * stride_tensor + size;
    if (span == max_sz) {
        if (out_overflow != nullptr) {
            *out_overflow = true;
        }
    }
    return span;
}

// Overflow-safe saturating overlap test for prefill_l1_invalidate_range_locked().
static inline bool moe_prefill_l1_range_overlaps_plan(
        int entry_dev, uintptr_t entry_lo, size_t entry_bytes,
        int dev, uintptr_t lo, size_t bytes) {
    if (entry_dev != dev) {
        return false;
    }
    const uintptr_t max_ptr = std::numeric_limits<uintptr_t>::max();
    const size_t    max_sz  = std::numeric_limits<size_t>::max();
    if (bytes == max_sz) {
        return true;
    }
    const size_t    span  = bytes > 0 ? bytes : 1u;
    const size_t    espan = entry_bytes > 0 ? entry_bytes : 1u;
    const uintptr_t hi    = span > max_ptr - lo ? max_ptr : lo + span;
    const uintptr_t ehi   = espan > max_ptr - entry_lo ? max_ptr : entry_lo + espan;
    return (entry_lo < hi) && (lo < ehi);
}

static inline bool moe_prefill_should_reset_global_plan(size_t kept_tables) {
    return kept_tables == 0;
}

#pragma once

// Pure-C++ helpers for split-aware two-tier MoE span-ring sizing and budget enforcement (P3a).
// Kept free of CUDA/HIP headers so CPU unit tests exercise the exact production invariants.

#include <cstddef>
#include <cstdint>
#include <limits>

static constexpr int MOE_SPAN_RING_MAX             = 32;
static constexpr int MOE_SPAN_RING_SPLIT_LARGE     = 16;
static constexpr int MOE_SPAN_RING_SPLIT_COMPACT   = 64;
static constexpr int MOE_SPAN_RING_UNSPLIT_LARGE   = 16;
static constexpr int MOE_SPAN_RING_UNSPLIT_COMPACT = 64;
static constexpr int MOE_SPAN_RING_CAP =
    ((MOE_SPAN_RING_SPLIT_LARGE + MOE_SPAN_RING_SPLIT_COMPACT) >
     (MOE_SPAN_RING_UNSPLIT_LARGE + MOE_SPAN_RING_UNSPLIT_COMPACT))
        ? (MOE_SPAN_RING_SPLIT_LARGE + MOE_SPAN_RING_SPLIT_COMPACT)
        : (MOE_SPAN_RING_UNSPLIT_LARGE + MOE_SPAN_RING_UNSPLIT_COMPACT);

static_assert(MOE_SPAN_RING_CAP >= MOE_SPAN_RING_MAX,
              "MOE_SPAN_RING_CAP must hold uniform ring");
static_assert(MOE_SPAN_RING_SPLIT_LARGE * 4 + MOE_SPAN_RING_SPLIT_COMPACT <= MOE_SPAN_RING_MAX * 4,
              "split two-tier span ring must fit within the 32 * full_span pinned budget");
static_assert(MOE_SPAN_RING_UNSPLIT_LARGE * 4 + MOE_SPAN_RING_UNSPLIT_COMPACT <= MOE_SPAN_RING_MAX * 4,
              "unsplit two-tier span ring must fit within the 32 * full_span pinned budget");

// Total pinned-byte budget ceiling (`32 * full_alloc`, saturating on overflow).
static inline size_t moe_span_ring_budget_bytes_plan(size_t full_alloc) {
    if (full_alloc == 0) { return 0; }
    const size_t max_sz = std::numeric_limits<size_t>::max();
    if (full_alloc > max_sz / (size_t) MOE_SPAN_RING_MAX) { return max_sz; }
    return full_alloc * (size_t) MOE_SPAN_RING_MAX;
}

// Classify an allocated entry's physical tier strictly from its actual `raw_bytes` against `compact_alloc`.
static inline bool moe_span_ring_reclassify_compact_plan(
        size_t raw_bytes, size_t compact_alloc, bool two_tier) {
    return two_tier && compact_alloc > 0 && raw_bytes > 0 && raw_bytes <= compact_alloc;
}

// Verify whether (re)allocating an entry from `cur_entry_raw_bytes` to `want_bytes` keeps the ring's
// total pinned bytes within `32 * full_alloc`.  Shrinking or same-size reuse never increases pinned RAM.
static inline bool moe_span_ring_budget_allows_plan(
        size_t total_raw_bytes, size_t cur_entry_raw_bytes, size_t want_bytes, size_t full_alloc) {
    if (want_bytes <= cur_entry_raw_bytes) { return true; }
    const size_t budget = moe_span_ring_budget_bytes_plan(full_alloc);
    if (budget == 0) { return false; }
    const size_t net_add = want_bytes - cur_entry_raw_bytes;
    return total_raw_bytes <= budget && net_add <= budget - total_raw_bytes;
}

// Two-tier growth gate: enforces both the <= 128 unit cap (`n_large * 4 + n_compact <= 32 * 4`),
// the per-tier cap (`lo_large_cap` / `lo_compact_cap`), AND the exact `<= 32 * full_alloc` byte ceiling.
static inline bool moe_span_ring_can_grow_tier_plan(
        int used, int n_large, int n_compact, int lo_large_cap, int lo_compact_cap,
        bool grow_compact, size_t total_raw_bytes, size_t want_bytes, size_t full_alloc) {
    if (used < 0 || used >= MOE_SPAN_RING_CAP) { return false; }
    if (n_large < 0 || n_compact < 0) { return false; }
    const int add_units = grow_compact ? 1 : 4;
    if (n_large * 4 + n_compact + add_units > MOE_SPAN_RING_MAX * 4) { return false; }
    if (grow_compact) {
        if (n_compact >= lo_compact_cap) { return false; }
    } else {
        if (n_large >= lo_large_cap) { return false; }
    }
    return moe_span_ring_budget_allows_plan(total_raw_bytes, 0, want_bytes, full_alloc);
}

// Allow promoting an idle compact entry to large ONLY when a model reload filled all `MOE_SPAN_RING_CAP`
// slots with smaller buffers (`n_large < lo_large_cap`) and total pinned bytes stay <= `32 * full_alloc`.
static inline bool moe_span_ring_can_promote_compact_plan(
        int n_large, int lo_large_cap, size_t total_raw_bytes,
        size_t cur_raw_bytes, size_t want_bytes, size_t full_alloc) {
    if (n_large < 0 || n_large >= lo_large_cap) { return false; }
    return moe_span_ring_budget_allows_plan(total_raw_bytes, cur_raw_bytes, want_bytes, full_alloc);
}

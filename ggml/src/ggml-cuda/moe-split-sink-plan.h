#pragma once

// Pure-C++ helpers for unified split-aware shared L2 eviction sink (P2a).
// Kept free of CUDA/HIP headers so CPU unit tests exercise the exact production logic.

#include <cstddef>
#include <cstdint>

static constexpr int MOE_SINK_POST_EV_RING    = 8;
static constexpr int MOE_SINK_MAX_DEV_STREAMS = 8;

static inline bool moe_sink_slice_geom_ok_plan(
        int n_slices, size_t pool_host_bytes, size_t host_bytes, size_t expert_bytes,
        int device, int max_devices, size_t src_off, int split_axis, size_t host_pitch,
        size_t * out_rows, size_t * out_row_bytes) {
    if (out_rows != nullptr) {
        *out_rows = 0;
    }
    if (out_row_bytes != nullptr) {
        *out_row_bytes = 0;
    }
    if (n_slices != 0 || pool_host_bytes == 0 || host_bytes != pool_host_bytes ||
        expert_bytes == 0 || expert_bytes >= host_bytes ||
        device < 0 || device >= 32 || device >= max_devices ||
        src_off > host_bytes || expert_bytes > host_bytes - src_off) {
        return false;
    }
    if (split_axis == 1) {
        return host_pitch == 0;
    }
    if (split_axis == 0 && host_pitch != 0 && (host_bytes % host_pitch) == 0) {
        const size_t rows      = host_bytes / host_pitch;
        const size_t row_bytes = rows > 0 ? (expert_bytes / rows) : 0;
        if (rows == 0 || row_bytes == 0 || row_bytes * rows != expert_bytes ||
            src_off > host_pitch || row_bytes > host_pitch - src_off ||
            host_pitch * rows != host_bytes) {
            return false;
        }
        if (out_rows != nullptr) {
            *out_rows = rows;
        }
        if (out_row_bytes != nullptr) {
            *out_row_bytes = row_bytes;
        }
        return true;
    }
    return false;
}

struct moe_sink_slice_meta {
    int    device       = -1;
    int    split_axis   = -1;
    size_t src_off      = 0;
    size_t expert_bytes = 0;
    size_t host_pitch   = 0;
    size_t rows         = 0;
    size_t row_bytes    = 0;
};

struct moe_sink_coverage_result_t {
    bool valid    = true;
    bool complete = false;
};

// Verify that participating device slices are non-overlapping, share axis/pitch,
// and cover 100% of `pool_host_bytes` contiguously (supports uneven 3-GPU splits).
static inline moe_sink_coverage_result_t moe_sink_evaluate_coverage_plan(
        const moe_sink_slice_meta * slices, int n_devs, int split_axis,
        size_t host_pitch, size_t pool_host_bytes) {
    moe_sink_coverage_result_t res;
    if (n_devs <= 0 || n_devs > 32) {
        res.valid = false;
        return res;
    }
    struct span_t { size_t start, end; };
    span_t spans[32];
    size_t total_expert_bytes = 0;
    for (int i = 0; i < n_devs; i++) {
        const moe_sink_slice_meta & s = slices[i];
        if (s.split_axis != split_axis || s.host_pitch != host_pitch) {
            res.valid = false;
            return res;
        }
        const size_t len = (split_axis == 0) ? s.row_bytes : s.expert_bytes;
        spans[i].start = s.src_off;
        spans[i].end   = s.src_off + len;
        total_expert_bytes += s.expert_bytes;
    }
    for (int i = 1; i < n_devs; i++) {
        const span_t key = spans[i];
        int j = i - 1;
        while (j >= 0 && spans[j].start > key.start) {
            spans[j + 1] = spans[j];
            j--;
        }
        spans[j + 1] = key;
    }
    size_t covered    = 0;
    bool   contiguous = true;
    for (int i = 0; i < n_devs; i++) {
        if (i > 0 && spans[i].start < spans[i - 1].end) {
            res.valid = false;
            return res;
        }
        if (spans[i].start != covered) {
            contiguous = false;
        }
        covered = spans[i].end;
    }
    const size_t target_end = (split_axis == 0) ? host_pitch : pool_host_bytes;
    res.complete = (n_devs >= 2) && contiguous && (covered == target_end) &&
                   (total_expert_bytes == pool_host_bytes);
    return res;
}

static inline int moe_sink_partial_cap_plan(int slots, int max_cap) {
    if (slots < 2 || max_cap <= 0) {
        return 0;
    }
    const int q = slots / 4;
    const int c = q > 1 ? q : 1;
    return c < max_cap ? c : max_cap;
}

static inline uint64_t moe_sink_stale_age_plan(int cap, size_t n_slices) {
    const uint64_t n_devs = n_slices > 2u ? (uint64_t) n_slices : 2u;
    const uint64_t a      = (uint64_t) (cap > 0 ? cap : 0) * 2u * n_devs;
    const uint64_t b      = 32u * n_devs;
    return a > b ? a : b;
}

static inline bool moe_sink_retire_blocks_lru_plan(
        uint32_t retire_mask, uint64_t rcall, uint64_t demote_calls,
        uint64_t stale_age, bool waiting_peer_active) {
    if (retire_mask == 0u) {
        return false;
    }
    const bool fresh = (demote_calls >= rcall) && ((demote_calls - rcall) < stale_age);
    return fresh && waiting_peer_active;
}

struct moe_sink_ring_entry_meta {
    uint64_t epoch = 0;
    bool     valid = false;
    bool     ready = false;
};

struct moe_sink_dev_stream_meta {
    bool                     dirty = false;
    moe_sink_ring_entry_meta ring[MOE_SINK_POST_EV_RING] = {};
};

// Choose a free (invalid or already-signaled) ring slot without overwriting any
// still-pending event, preventing host-ahead NotReady starvation.
static inline int moe_sink_ring_pick_slot_plan(const moe_sink_ring_entry_meta * ring, int n_ring) {
    for (int i = 0; i < n_ring; i++) {
        if (!ring[i].valid) {
            return i;
        }
    }
    for (int i = 0; i < n_ring; i++) {
        if (ring[i].ready) {
            return i;
        }
    }
    return -1;
}

// A stream is post-compute drained past `evict_epoch` only when clean and at
// least one valid ring event recorded at `epoch > evict_epoch` has signaled.
static inline bool moe_sink_stream_ring_drained_plan(
        uint64_t evict_epoch, const moe_sink_dev_stream_meta & ss) {
    if (ss.dirty) {
        return false;
    }
    for (int i = 0; i < MOE_SINK_POST_EV_RING; i++) {
        if (ss.ring[i].valid && ss.ring[i].ready && ss.ring[i].epoch > evict_epoch) {
            return true;
        }
    }
    return false;
}

// Device-global full-Meta-split post-compute drain gate.
// Never treats a null/unseen stream (`n_streams <= 0`) as ready.
// Requires every observed stream on the device to hold a signaled event > `evict_epoch`.
static inline bool moe_sink_dev_post_compute_drained_plan(
        uint64_t evict_epoch, uint64_t dev_epoch, bool dev_dirty,
        int stream_overflow, int n_streams, const moe_sink_dev_stream_meta * streams) {
    if (dev_dirty || stream_overflow != 0 || dev_epoch <= evict_epoch) {
        return false;
    }
    if (n_streams <= 0 || streams == nullptr) {
        return false;
    }
    for (int s = 0; s < n_streams; s++) {
        if (!moe_sink_stream_ring_drained_plan(evict_epoch, streams[s])) {
            return false;
        }
    }
    return true;
}

static inline bool moe_sink_post_compute_drained_plan(
        uint32_t wait_epoch_mask, int max_devices,
        const uint64_t * evict_epoch, const uint64_t * dev_epoch,
        const bool * dev_dirty, const int * stream_overflow,
        const int * n_streams, const moe_sink_dev_stream_meta * const * streams_by_dev) {
    for (int d = 0; d < max_devices && d < 32; d++) {
        if ((wait_epoch_mask & (1u << d)) == 0u) {
            continue;
        }
        if (!moe_sink_dev_post_compute_drained_plan(
                evict_epoch[d], dev_epoch[d], dev_dirty[d],
                stream_overflow[d], n_streams[d], streams_by_dev[d])) {
            return false;
        }
    }
    return true;
}

// Copy-failure release gate: state 3 -> 0 may execute immediately only when
// nothing was queued, no peer slice is attached, AND all drain checks pass.
static inline bool moe_sink_can_release_on_copy_fail_plan(
        bool any_queued, uint32_t pe_mask, bool slot_drained,
        bool cold_drained, bool post_compute_drained) {
    if (any_queued || pe_mask != 0u) {
        return false;
    }
    return slot_drained && cold_drained && post_compute_drained;
}

static inline bool moe_sink_should_reset_global_plan(size_t kept_tables) {
    return kept_tables == 0;
}

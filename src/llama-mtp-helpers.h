#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

// Pure C++ helpers for MTP draft device-resident state ping-pong (M4-D).
// Kept free of ggml/llama headers so host unit tests can include this directly.

static inline int32_t mtp_draft_write_slot(int32_t step) {
    return step & 1;
}

static inline int32_t mtp_draft_read_slot(int32_t step) {
    return (step & 1) ^ 1;
}

static inline int32_t mtp_draft_row_idx(int32_t slot, int32_t n_seq, int32_t seq_id) {
    if (slot < 0 || slot > 1 || n_seq <= 0 || seq_id < 0 || seq_id >= n_seq) {
        return -1;
    }
    return slot * n_seq + seq_id;
}

// M4-D: the draft output device and the target output device are compatible when they are the same
// device handle, or both are Meta (tensor-split) wrappers over the same ordered list of simple
// devices.  Under `-sm tensor` the target and a separate `-md` MTP model each own a Meta wrapper
// (ggml_backend_meta_device() keys on the model's split-state userdata), so pointer identity alone
// rejected a compatible split.
static inline bool mtp_draft_dev_h_devices_compatible(
        bool same_handle,
        bool dft_is_meta,
        size_t dft_n_devs,
        bool tgt_is_meta,
        size_t tgt_n_devs,
        bool simple_devs_equal) {
    if (same_handle) {
        return true;
    }
    if (!dft_is_meta || !tgt_is_meta) {
        return false;
    }
    return dft_n_devs > 0 && dft_n_devs == tgt_n_devs && simple_devs_equal;
}

static inline bool mtp_draft_dev_h_eligible(
        bool env_enabled,
        bool chain_heads,
        bool is_mem_shared,
        bool same_device,
        bool buf_ready) {
    return env_enabled && !chain_heads && !is_mem_shared && same_device && buf_ready;
}

// Pure C++ helpers for MTP-CHAIN Phase 1 exact 0-ULP greedy device argmax + WDDM-flushed mapped poll.
// Active only when p_min <= 0.0f so zero expf/softmax work or top_k partial_sort is needed.

// Layout shared with ggml/src/ggml-cuda/mtp-greedy.cu (16 bytes, mapped pinned host memory).
// One slot per launch lane: a single-device launch has one lane over the whole vocabulary; a
// `-sm tensor` launch has one lane per simple device, each scanning its own vocabulary slice with
// `id` holding the GLOBAL token id.  The kernel writes the raw lane result (no finalize); the host
// merges the lanes with `mtp_greedy_merge_lanes()` (strict lowest-global-id tie-break).
struct mtp_greedy_host_slot {
    volatile int32_t  id;       // best token id (global), -1 if none
    volatile float    max_val;  // best raw logit value
    volatile uint32_t seq;      // publication sequence
    volatile uint32_t any_bad;  // 1 if a NaN or +Inf was seen
};
static_assert(sizeof(mtp_greedy_host_slot) == 16, "mtp_greedy_host_slot must be 16 bytes");
static_assert(offsetof(mtp_greedy_host_slot, id)      == 0,  "id offset mismatch");
static_assert(offsetof(mtp_greedy_host_slot, max_val) == 4,  "max_val offset mismatch");
static_assert(offsetof(mtp_greedy_host_slot, seq)     == 8,  "seq offset mismatch");
static_assert(offsetof(mtp_greedy_host_slot, any_bad) == 12, "any_bad offset mismatch");

struct mtp_greedy_acc {
    float   max_val;
    int32_t best_id;
    int32_t any_bad; // 1 if NaN or +infinity encountered
};

static inline mtp_greedy_acc mtp_greedy_acc_init() {
    mtp_greedy_acc a;
    a.max_val = -INFINITY;
    a.best_id = -1;
    a.any_bad = 0;
    return a;
}

static inline void mtp_greedy_acc_update(mtp_greedy_acc & a, float val, int32_t idx) {
    if (std::isnan(val) || val == INFINITY) {
        a.any_bad = 1;
        return;
    }
    if (a.best_id < 0 || val > a.max_val || (val == a.max_val && idx < a.best_id)) {
        a.max_val = val;
        a.best_id = idx;
    }
}

static inline mtp_greedy_acc mtp_greedy_acc_merge(const mtp_greedy_acc & a, const mtp_greedy_acc & b) {
    if (a.best_id < 0) {
        mtp_greedy_acc r = b;
        r.any_bad |= a.any_bad;
        return r;
    }
    if (b.best_id < 0) {
        mtp_greedy_acc r = a;
        r.any_bad |= b.any_bad;
        return r;
    }
    mtp_greedy_acc r;
    r.any_bad = a.any_bad | b.any_bad;
    if (b.max_val > a.max_val || (b.max_val == a.max_val && b.best_id < a.best_id)) {
        r.max_val = b.max_val;
        r.best_id = b.best_id;
    } else {
        r.max_val = a.max_val;
        r.best_id = a.best_id;
    }
    return r;
}

static inline void mtp_greedy_finalize(const mtp_greedy_acc & a, int32_t * out_id, float * out_p_top1) {
    const bool valid = a.any_bad == 0 && a.best_id >= 0 && std::isfinite(a.max_val);
    if (valid) {
        *out_id     = a.best_id;
        *out_p_top1 = 1.0f;
    } else {
        *out_id     = -1;
        *out_p_top1 = 0.0f;
    }
}

// Maximum number of greedy argmax lanes: one per simple device of a `-sm tensor` split.
static constexpr size_t MTP_GREEDY_MAX_LANES = 16;

// One piece of the Meta split plan of the logits tensor (the same geometry the host readback uses).
struct mtp_greedy_split_piece {
    int32_t  device;
    uint64_t dst_off;   // byte offset inside the full logits row
    uint64_t size;      // slice byte length
    uint64_t n_rows;
    bool     mirrored;
};

// One greedy lane's geometry: this device's slice covers the global token ids [col_base, col_base+ncols).
struct mtp_greedy_lane_span {
    int32_t device;
    int32_t col_base;
    int32_t ncols;
};

// Map the split plan of a single-row F32 logits tensor [n_vocab, 1] onto greedy lanes:
//   - a MIRRORED tensor is one lane over the whole row on its named device;
//   - a plain split is one lane per device piece, in ascending order and covering [0, n_vocab)
//     exactly (no gap, no overlap; `col_base` is the global token id the lane starts at).
// Returns false (caller keeps the raw-logits fallback) when the geometry is not a clean single-row
// coverage: n_rows != 1, a gap/overlap, a non-4-byte-aligned window, > lanes_max lanes, or a
// vocabulary outside the int32 column bound the kernel works in.
static inline bool mtp_greedy_lane_spans(
        const mtp_greedy_split_piece * pieces, size_t n_pieces,
        int64_t n_vocab, int64_t n_rows,
        mtp_greedy_lane_span * lanes, size_t lanes_max, size_t * out_n_lanes) {
    if (n_vocab <= 0 || n_rows != 1 || pieces == nullptr || n_pieces == 0 || lanes == nullptr ||
            out_n_lanes == nullptr || n_vocab > (int64_t) INT32_MAX - 16384) {
        return false;
    }
    *out_n_lanes = 0;
    if (n_pieces == 1 && pieces[0].mirrored) {
        if (pieces[0].n_rows != 1 || pieces[0].size != (uint64_t) n_vocab * sizeof(float)) {
            return false;
        }
        lanes[0] = { pieces[0].device, 0, (int32_t) n_vocab };
        *out_n_lanes = 1;
        return true;
    }
    if (n_pieces > lanes_max) {
        return false;
    }
    int64_t next_col = 0;
    for (size_t i = 0; i < n_pieces; ++i) {
        const mtp_greedy_split_piece & p = pieces[i];
        if (p.mirrored || p.n_rows != 1 || p.device < 0) {
            return false;
        }
        if (p.size == 0 || p.size % sizeof(float) != 0 || p.dst_off % sizeof(float) != 0) {
            return false;
        }
        const int64_t col_base = (int64_t) (p.dst_off / sizeof(float));
        const int64_t ncols    = (int64_t) (p.size / sizeof(float));
        if (col_base != next_col || col_base + ncols > n_vocab || ncols > (int64_t) INT32_MAX - 16384) {
            return false;
        }
        lanes[i] = { p.device, (int32_t) col_base, (int32_t) ncols };
        next_col = col_base + ncols;
    }
    if (next_col != n_vocab) {
        return false;
    }
    *out_n_lanes = n_pieces;
    return true;
}

// Merge per-lane exact greedy results and finalize with the single-device validity rule: valid
// only when no lane saw NaN/+Inf, some lane found a token, and the max is finite; else id = -1 /
// p_top1 = 0 (host fallback).  `mtp_greedy_acc_merge` keeps the strict lowest-id tie-break, so a
// partitioned vocabulary gives the exact same 0-ULP result as one pass over the full row.
static inline void mtp_greedy_merge_lanes(
        const mtp_greedy_acc * lanes, size_t n_lanes,
        int32_t * out_id, float * out_p_top1) {
    mtp_greedy_acc total = mtp_greedy_acc_init();
    for (size_t i = 0; i < n_lanes; ++i) {
        total = mtp_greedy_acc_merge(total, lanes[i]);
    }
    mtp_greedy_finalize(total, out_id, out_p_top1);
}

// Guard against invalid/NaN/Inf fast-greedy results or unexpected positive p_min.
static inline bool mtp_dev_greedy_needs_fallback(int32_t id, float p_top1, float p_min) {
    if (id < 0 || !std::isfinite(p_top1) || p_top1 < 0.0f || p_top1 > 1.0f + 1e-4f) {
        return true;
    }
    if (p_min > 0.0f && p_top1 < p_min + 1e-4f) {
        return true;
    }
    return false;
}

static inline bool mtp_dev_greedy_eligible(
        bool env_enabled,
        bool chain_heads,
        bool is_mem_shared,
        int32_t n_drafting,
        bool has_result_q,
        float temp,
        float p_min,
        bool has_sampler_constraints,
        bool ready) {
    return env_enabled && !chain_heads && !is_mem_shared &&
           n_drafting == 1 && !has_result_q && temp <= 0.0f &&
           p_min <= 0.0f && !has_sampler_constraints && ready;
}

#pragma once

#include <stdint.h>

// Pure decision plan for host-weight MUL_MAT_ID split merging in `ggml_backend_sched_split_graph`.
// Kept header-only with zero ggml runtime dependencies so host unit tests can verify every
// boundary condition directly under strict Release warning flags.

struct ggml_sched_moe_split_input {
    bool         is_mul_mat_id;         // node->op == GGML_OP_MUL_MAT_ID
    bool         offload_ok;            // ggml_backend_offload_op(backend, node)
    bool         prefill_merge_enabled; // GGML_SCHED_PREFILL_MOE_MERGE != 0 (default true)
    bool         dup_split_enabled;     // GGML_SCHED_MOE_DUP_SPLIT != 0 (default true)
    bool         staged_here;           // src weight is already in split->inputs (PR #186)
    bool         ids_computed_in_split; // routing ids root is in split's prior nodes (Issue #129)
    int64_t      n_tokens;              // node->ne[2]
    int64_t      cache_band;            // sched_moe_cache_band(backend)
    int          node_layer;            // moe_name_layer(src), or -1 if unnamed
    int          cur_moe_layer;         // layer owned by current split, or -1
    const void * node_src1;             // node->src[1] (activation input, pre-rewrite)
    const void * node_src2;             // node->src[2] (routing ids, pre-rewrite)
    const void * cur_moe_src1;          // first routed op's src[1] in current split, or nullptr
    const void * cur_moe_src2;          // first routed op's src[2] in current split, or nullptr
};

struct ggml_sched_moe_split_decision {
    bool need_new_split;
    int  next_moe_layer;
};

static inline ggml_sched_moe_split_decision ggml_sched_decide_moe_host_weight_split(
        const ggml_sched_moe_split_input & in) {
    // Non-MUL_MAT_ID or non-offloadable host weight: start a new split so prior weight memory is reused.
    if (!in.is_mul_mat_id || !in.offload_ok) {
        return { true, -1 };
    }

    const bool in_decode_band = in.n_tokens <= in.cache_band;
    const bool same_layer     = in.cur_moe_layer >= 0 && in.node_layer >= 0 && in.node_layer == in.cur_moe_layer;
    const bool dup_blocked    = in.dup_split_enabled && in.staged_here;

    // Prefill band (T > cache_band): opt-out kill switch restores legacy per-op splitting.  Checked
    // before the Issue #129 early return so the decision is exactly the pre-patch `{true, -1}` in
    // every prefill state, including a routed op whose ids are computed in the same split.
    if (!in_decode_band && !in.prefill_merge_enabled) {
        return { true, -1 };
    }

    // Issue #129: routing ids computed inside this split are uninitialised when split inputs are copied.
    if (in.ids_computed_in_split) {
        return { true, in.node_layer };
    }

    if (in_decode_band) {
        // Decode/verify band (T <= cache_band): keep one layer's routed ops together unless starting
        // a new layer or re-staging a weight already present in this split (PR #186).
        if (!same_layer || dup_blocked) {
            return { true, in.node_layer };
        }
        return { false, -1 };
    }

    // Prefill up+gate pair merge: merge ONLY a same-layer routed op that uses a distinct weight
    // tensor (!dup_blocked) and shares both activation input (src1) and routing ids (src2) with
    // the split's first routed op.  Keeping `down` (different src1 = SwiGLU output) in its own
    // split unlocks exact INT8-WMMA gate+up+SwiGLU fusion (`ggml_cuda_mul_mat_q_pair_try_fuse`)
    // without tripling overflow staging VRAM or changing split count mid-run.
    const bool pair_partner = same_layer && !dup_blocked &&
        in.node_src1 != nullptr && in.node_src2 != nullptr &&
        in.node_src1 == in.cur_moe_src1 && in.node_src2 == in.cur_moe_src2;

    if (pair_partner) {
        return { false, -1 };
    }

    return { true, in.node_layer };
}

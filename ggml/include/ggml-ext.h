#pragma once

// Delivery-only ggml API (ggml-ext.h).  Kept out of ggml.h so a recut that
// touches these declarations does not invalidate every translation unit.
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

    // sequence parallelism: record the FULL token count of a MUL_MAT whose activation is a
    // token-split slice.  Kernel-family dispatch floors (MMB min_t, ...) key on the token count, and
    // the sliced op has to choose the same family the full batch would.  0 = no hint (use the tensor).
    GGML_API void ggml_mul_mat_set_full_tokens(
            struct ggml_tensor * a,
            int32_t               n_tokens);

    // Frontend hint: attention ops are distributed across devices (tensor split / tensor parallel).
    // The CUDA/HIP FA chooser uses it to select an RDNA WMMA ncols2 that is per-GPU-bandwidth
    // friendly instead of compute-optimal for a whole card.  Set once per context; default false.
    GGML_API void ggml_set_fa_tensor_parallel(bool enable);

    GGML_API bool ggml_get_fa_tensor_parallel(void);

    // kq mask derived from compact state: when cell_pos/tok_lo/tok_hi are given, the mask tensor
    // may be NULL and each cell's value is derived in the kernel as
    // (the three inputs are FLASH_ATTN_EXT src[GGML_FA_EXT_SRC_KQ_DERIVED_*], i.e. the top of the
    //  src range -- see the allocation policy next to GGML_MAX_SRC)
    //     cell_pos[cell] >= tok_lo[token] && cell_pos[cell] <= tok_hi[token]  ->  0.0f, else -INF
    // with cell_pos == INT32_MIN marking a cell that is always dropped (empty or foreign).
    // cell_pos is I32[n_kv], tok_lo/tok_hi are I32[n_tps] - the same row order the mask would use.
    GGML_API void ggml_flash_attn_ext_add_kq_derived(
            struct ggml_tensor * a,
            struct ggml_tensor * cell_pos,
            struct ggml_tensor * tok_lo,
            struct ggml_tensor * tok_hi);

    // the graph's leaf count: the scheduler's per-tensor tables are indexed for nodes AND leafs
    GGML_API int                   ggml_graph_n_leafs(struct ggml_cgraph * cgraph);

    // Tensor-split (meta backend) hint for a VIEW or RESHAPE whose split dim cannot be read from its strides, e.g. a
    // head axis with an outer repeat axis between it and the token axis: the result is split along `dim`.  Stored in
    // an op_params slot the op does not use; inert for every other backend.  ggml_get_split_hint returns -1 if unset.
    GGML_API void ggml_set_split_hint(struct ggml_tensor * tensor, int dim);
    GGML_API int  ggml_get_split_hint(const struct ggml_tensor * tensor);

#ifdef __cplusplus
}
#endif

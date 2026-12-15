#pragma once

// Delivery-only ggml API (ggml-ext.h).  Kept out of ggml.h so a recut that
// touches these declarations does not invalidate every translation unit.
#include "ggml.h"

// Forward declaration so this narrow header can name a backend device without pulling in the hub header.
struct ggml_backend_device;

// Extra FLASH_ATTN_EXT / LIGHTNING_INDEXER_TOPK src slots (delivery-only, top of the range).
#define GGML_FA_EXT_SRC_SPARSE_TOPK        11
#define GGML_IDX_TOPK_SRC_KQ_DERIVED_CELL_POS 4
#define GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_LO   5
#define GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_HI   6
#ifdef __cplusplus
static_assert(GGML_FA_EXT_SRC_SPARSE_TOPK < GGML_MAX_SRC,
              "the delivery's FLASH_ATTN_EXT slots must stay inside GGML_MAX_SRC");
static_assert(GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_HI < GGML_MAX_SRC,
              "the delivery's LIGHTNING_INDEXER_TOPK slots must stay inside GGML_MAX_SRC");
#endif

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

    // Direct top_k -> sparse union+per-query membership (no dense [n_kv, T] mask).
    GGML_API void ggml_flash_attn_ext_set_sparse_topk(
            struct ggml_tensor * a,
            struct ggml_tensor * top_k);

    // Filtered/streamed lightning indexer + exact top-k.  Same inputs as ggml_lightning_indexer
    // plus k; result [k, n_batch, 1, ne3] I32.  The full [n_kv, n_batch] F32 score matrix is
    // never materialised by the candidate path.
    GGML_API struct ggml_tensor * ggml_lightning_indexer_top_k(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * weights,
            struct ggml_tensor  * mask,
            int                   top_k);

    // Diagnostic configuration: sample stride, sample-rank margin (0 = auto) and candidate capacity
    // per row (0 = auto).
    GGML_API void ggml_lightning_indexer_top_k_set_config(
            struct ggml_tensor * a,
            int32_t              sample_stride,
            int32_t              sample_margin,
            int32_t              cand_cap);

    // Replace the packed mask with the compact per-cell visibility state (cell_pos [n_kv],
    // tok_lo/tok_hi [n_tokens]) used by the FA derived mask; detaches also the packed mask.
    GGML_API void ggml_lightning_indexer_top_k_add_kq_derived(
            struct ggml_tensor * a,
            struct ggml_tensor * cell_pos,
            struct ggml_tensor * tok_lo,
            struct ggml_tensor * tok_hi);

    // The same for the dense ggml_lightning_indexer (the slots are LIGHTNING_INDEXER_TOPK's), one stream.
    GGML_API void ggml_lightning_indexer_add_kq_derived(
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

    // wip/slab-draft-aux-reserve: MoE expert cache preflight with an AUTHORITATIVE (derived) slab auxiliary
    // reserve.  `aux_reserve_bytes` comes from the target+draft context derivation (`common`), not from the
    // flat weights-inclusive model-load default, and the slab must keep it against any later coarse preflight
    // (a separate draft model's own load).  Backends without a cache, or without a derived-capable preflight,
    // fall back to `ggml_backend_dev_moe_cache_preflight`.
    GGML_API bool ggml_backend_dev_moe_cache_preflight_derived(
            struct ggml_backend_device * dev,
            size_t host_expert_bytes,
            size_t aux_reserve_bytes,
            size_t max_host_table_bytes);

#ifdef __cplusplus
}
#endif

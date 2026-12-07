#pragma once

// Delivery-only ggml API (ggml-qsa.h).  Kept out of ggml.h so a recut that
// touches these declarations does not invalidate every translation unit.
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

    // qwen4exp QSA sparse attention: attend only over the cells that the
    // indexer's top-k names, instead of the whole KV cache.  The mask is the
    // base kq_mask and is gathered in-kernel at the idx positions.
    GGML_API struct ggml_tensor * ggml_flash_attn_qsa(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * idx,
            struct ggml_tensor  * mask,
            float                 scale,
            float                 logit_softcap,
            struct ggml_tensor  * cell_vis,
            struct ggml_tensor  * q_vis);

    GGML_API void ggml_flash_attn_qsa_set_packed(
            struct ggml_tensor * a,
            struct ggml_tensor * packed_keys,
            struct ggml_tensor * packed_values);

    GGML_API void ggml_flash_attn_qsa_set_prec(
            struct ggml_tensor * a,
            enum ggml_prec       prec);

    GGML_API enum ggml_prec ggml_flash_attn_qsa_get_prec(
            const struct ggml_tensor * a);

    // wip/kv-residency (TODO #118) B-A: give the sparse reader a SEPARATE K/V position list, so the
    // cells' K/V can live in a compact page pool while the mask / visibility keys stay indexed by
    // the original cell number.  `kv_idx` has idx's shape and type; NULL = K/V at idx (the shipped
    // behaviour, byte-identical).
    GGML_API void ggml_flash_attn_qsa_set_kv_idx(
            struct ggml_tensor * a,
            struct ggml_tensor * kv_idx);

    // issue #445: the per-token cell column of the derived visibility.  `cell_vis` is
    // [n_kv, n_col, n_stream] and n_col is the number of DISTINCT SEQUENCES of the ubatch: a unified
    // cache (`--kv-unified`) holds every sequence of the batch in one stream, so which cells belong to
    // a token's own sequence is a per-SEQUENCE property and one row per stream cannot express it.
    // `q_vis_col` is [n_tps, n_stream] I32 and names the token's column; NULL = a one-sequence batch
    // (column 0, the pre-#445 form, byte-identical).
    GGML_API void ggml_flash_attn_qsa_set_vis_col(
            struct ggml_tensor * a,
            struct ggml_tensor * q_vis_col);

    // wip/kv-residency (TODO #118) B-A step 2: resolve a QSA selection through a page table.
    //
    // The attention KV lives in two places: `mirror_k`/`mirror_v` are the AUTHORITATIVE,
    // cell-indexed copies (pinned host memory, one full cache each), and `pool_k`/`pool_v` are a
    // compact device pool of `n_pages` pages of `page_cells` cells each.  `tbl[block]` is the page
    // table (the slot holding that block, or -1) and `inv[slot]` its inverse (-1 when the slot is
    // free).  For every selected cell id in `ids` this op
    //   * writes its POOL position into dst (the K/V position list the reader uses),
    //   * claims a slot for a block that is not resident (evicting the slot's previous block),
    //   * and copies the claimed page (and every page a cell in `wids` was just written to) from
    //     the mirror into the pool.
    // The writers write the mirror only, so no invalidation is ever needed: a page that receives a
    // write is re-filled from the mirror here, and a miss is filled from the mirror before the
    // attention reads it.  `ctr` is a 4-int device counter (claim cursor, miss count, fills, ids).
    // `wids` is the I64 cell list the batch just wrote (NULL = no dirty pages).
    GGML_API struct ggml_tensor * ggml_kv_pool(
            struct ggml_context * ctx,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * tbl,
            struct ggml_tensor  * inv,
            struct ggml_tensor  * ctr,
            struct ggml_tensor  * mirror_k,
            struct ggml_tensor  * mirror_v,
            struct ggml_tensor  * pool_k,
            struct ggml_tensor  * pool_v,
            struct ggml_tensor  * wids,
            struct ggml_tensor  * use);

    // ours: the attendance pool's DROP form (same op, op param 1 = 1).  A batch that writes the KV mirror
    // without resolving through the pool (a prefill chunk, a dense-arm batch) leaves any resident copy of the
    // pages it wrote stale; this unmaps them (tbl[cell / page_cells] = -1), so the next resolve claims them
    // again and fills them from the mirror.  `wids` is the I64/I32 cell list the batch wrote.
    GGML_API struct ggml_tensor * ggml_kv_pool_drop(
            struct ggml_context * ctx,
            struct ggml_tensor  * wids,
            struct ggml_tensor  * tbl,
            int                   page_cells);

    // the page size in cells (one QSA indexer block); stored in the op params
    GGML_API void ggml_kv_pool_set_page(
            struct ggml_tensor * a,
            int                   page_cells);

    // fused expand + mask + top-k for the indexer: value[c] = score[cell_blk[c]] + additive[c]
    // src0: block scores [n_blocks, n_tps, n_stream] F32
    // src1: cell -> block map [n_kv, n_stream] I32
    // src2: per-cell additive [n_kv, n_tps, n_stream] F16 or F32 (attention mask or bias), or
    //       NULL when the additive is derived from src3/src4 (see below)
    // src3: per-cell positions [n_kv, n_col, n_stream] I32, or NULL (derived visibility: the position
    //       of the cell in that sequence column, -1 for an empty or foreign cell; the kernel then
    //       adds 0 for a visible cell and -INFINITY for a hidden one, replacing src2).  n_col is the
    //       number of distinct sequences of the ubatch (1 for the single-sequence case).
    // src4: per-token query positions [n_tps, n_stream] I32, or NULL (required with src3)
    // src5: per-block bias state [n_blocks, n_stream] I32, or NULL (derived per-block bias: -1 for
    //       a block that is not complete for this stream, INT32_MAX for the spare block holding
    //       the unpooled tail cells, else the position of the block's first cell; the caller must
    //       then NOT add the per-block bias into score0 itself)
    // src6: per-token tail start [n_tps, n_stream] I32, or NULL (required with src5)
    // src8: per-token src3 COLUMN [n_tps, n_stream] I32, or NULL (issue #445: a batch with more than
    //       one sequence indexes src3 per sequence, so each token reads the cells of its own one)
    // k:   number of top cells to return
    GGML_API struct ggml_tensor * ggml_indexer_top_k(
            struct ggml_context * ctx,
            struct ggml_tensor  * score,
            struct ggml_tensor  * cell_blk,
            struct ggml_tensor  * additive,
            struct ggml_tensor  * cell_pos,
            struct ggml_tensor  * q_pos,
            struct ggml_tensor  * blk_idx,
            struct ggml_tensor  * blk_tail,
            struct ggml_tensor  * blk_cells,
            int                   k);

    // issue #445: the per-token column into `cell_pos` (see ggml_flash_attn_qsa_set_vis_col).
    GGML_API void ggml_indexer_top_k_set_vis_col(
            struct ggml_tensor * a,
            struct ggml_tensor * q_col);

    // Fused indexer block-pool + rms-norm (qwen4exp QSA): replaces the per-op chain
    // get_rows(blk_cells) -> r-slice sum -> scale(1/r) -> rms_norm for the per-token
    // decode indexer path.  src0 = raw indexer cache [idx_dim, n_kv, n_stream],
    // src1 = blk_cells [r*n_blocks, n_stream], src2 = rms-norm weights [idx_dim];
    // dst = [idx_dim, n_blocks*n_stream, 1], byte-identical to the per-op chain.


    // Fused indexer block pool -> norm -> rope -> score (qwen4exp QSA decode): ONE op
    // replaces the per-token chain get_rows -> pool -> scale -> rms_norm -> rope_multi
    // -> score mul_mat -> relu -> head-sum -> bias add.  src0 = raw indexer cache view
    // [idx_dim, n_kv, n_stream], src1 = blk_cells [r*n_blocks, n_stream],
    // src2 = blk_pos [4*n_blocks*n_stream], src3 = rotated/normed indexer query
    // [idx_dim, n_idx_h*n_tps, n_stream], src4 = norm weights [idx_dim],
    // src5 = per-block bias [n_blocks, n_tps, n_stream] or NULL (the derived-bias verify
    // band adds it in the top-k instead); n_tps = query tokens per stream (1..8, the
    // decode/verify band); the remaining args replicate the ggml rope call's parameters.
    // dst = [n_blocks, n_tps, n_stream], byte-identical to the per-op chain's score.
    // The cache key types the fused indexer ops accept: F32/BF16/F16 natively and Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL
    // through ggml's own dequantizers (the same values the per-op chain's get_rows produces).  One predicate for the
    // constructors, the CUDA kernels' _supported checks and the memory layer's derived-cache pool.
    GGML_API bool ggml_indexer_key_type_supported(enum ggml_type type);

    GGML_API struct ggml_tensor * ggml_indexer_score(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * blk_cells,
            struct ggml_tensor  * blk_pos,
            struct ggml_tensor  * q,
            struct ggml_tensor  * w,
            struct ggml_tensor  * bias,
            int                   n_tps,
            int                   r,
            float                 eps,
            int                   n_dims,
            const int           * sections,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow,
            // derived-cache path (optional, pass NULL for both): src6 = the incremental
            // block-vector pool view [idx_dim, n_blocks, n_stream] (rows < the limit
            // hold pre-normed+rotated vectors and are dotted directly instead of being
            // pooled from the raw cache), src7 = I32 [2*n_stream] host range leaf with
            // the per-stream derived limit in rows [n_stream, 2*n_stream).
            struct ggml_tensor  * pool,
            struct ggml_tensor  * rng);

    // Incremental derived-cache fill (qwen4exp QSA decode waste fix): ONE op computes the
    // pooled + rms-normed + ROTATED vector of the blocks in the per-step range [from, lim)
    // (src5 = I32 [2*n_stream] host leaf, from in rows [0, n_stream), lim in
    // [n_stream, 2*n_stream)) and writes them into the pool view `dst` (src6).  The kernel
    // replicates ggml_indexer_score's pool/norm/rope F32 arithmetic byte-exactly, so a pool
    // row equals what the score would pool from the raw cache - the byte-toggle contract.
    // src0 = raw indexer cache view, src1 = blk_cells, src2 = blk_pos, src3 = norm weights,
    // src4 = the range leaf; the rope parameters follow ggml_indexer_score.
    GGML_API struct ggml_tensor * ggml_indexer_fill(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * blk_cells,
            struct ggml_tensor  * blk_pos,
            struct ggml_tensor  * w,
            struct ggml_tensor  * rng,
            struct ggml_tensor  * pool,
            int                   r,
            float                 eps,
            int                   n_dims,
            const int           * sections,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

#ifdef __cplusplus
}
#endif

#pragma once

#include "llama-memory-hybrid.h"

#include <array>
#include <limits>
#include <map>
#include <memory>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                 bool       rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
                            /* wip/kv-residency B-A: the attention cache may take the attendance pool */
                     bool   kv_pool = false,
                     int32_t kv_pool_cells = 0,

                            /* K/V of the sparse attention layers in a mapped file in this dir */
               const char * attn_mmap_dir = nullptr,
    const layer_filter_cb & filter_attn_mmap = nullptr);

    // Defined out of line because kpool_layout is incomplete here.
    ~llama_memory_hybrid_idx();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // Parking (llama_memory_seq_park).  The indexer cache is a cell-for-cell mirror of the attention cache - cell j
    // is the same token in both, and the model asserts that the two ranges agree - so a park has to move both or
    // neither.  can_park() asks both caches; seq_park() moves both and refuses (leaving everything where it is) when
    // they no longer mirror each other, which sends the caller to its save-and-clear fallback.
    bool can_park() const;
    bool seq_park(llama_seq_id seq_id, bool park);

    bool can_compact(llama_seq_id seq_id) const;
    bool seq_compact(llama_seq_id seq_id);

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;

    // Most pools the layout can hold, the graph reserve is made for it.
    // A stream of N cells gives N / kpool pools while each cell has one sequence. Sequences that share cells
    // (seq_cp in a unified cache, tokens of several sequences) each list the shared pools: then it is per sequence.
    uint32_t kpool_n_max() const;

    // Set when kpool_n_max() grew: the context must reserve its worst-case graph again.
    bool kpool_reserve_stale() const { return kpool_stale; }
    void kpool_reserve_done() { kpool_stale = false; }

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }
    // incremental block-vector cache access: the F32 pool tensor of indexer layer `il`
    // (nullptr when the model has no indexer); view [idx_dim x n_blocks x ns] over cache
    // streams [s0, s0+ns) (the same stream window get_k/get_v view for this ubatch),
    // n_blocks = ceil(n_kv/ratio), rows [0, watermark) valid
    ggml_tensor * get_pool(ggml_context * ctx, int32_t il, uint32_t n_blocks, uint32_t s0, uint32_t ns) const;

    // fill the per-step derived-cache host leaves: fill range [from, to) with the score limit == to.
    // n_bid = count of full blocks per stream (from set_input_qsa's grouping).  Called by the const
    // set_input_qsa when the derived pool fill is live this step (advance = true); incremental = false
    // forces a full [0, n_bid) refill without advancing the watermark (e.g. ranked 2D / multi-seq / non-monotonic).
    void qsa_derived_limits(int32_t * dst_fill_from, int32_t * dst_limit, int n_stream, uint32_t strm0,
                            uint32_t ratio, const uint32_t * n_bid, bool advance, bool incremental = true) const;

    // block-compressed sparse attention (qwen4exp QSA) over the cells of the indexer cache.
    // Blocks cut the position line, not the cell array, so no caller assumes a contiguous layout:
    //   cell_blk  I32 [n_kv, ns]           block each cell belongs to
    //   blk_cells I32 [ratio*n_blocks, ns] cells making up each block
    //   blk_pos   I32 [4*n_blocks*ns]      mrope position rows of each block's first token
    //   bias      F32 [n_kv, n_tokens/ns, ns] -inf where invisible, large where always visible
    // blk_bias asks for the bias per block instead: [n_blocks, n_tokens/ns, ns]
    // the caller then adds the attention mask, the only part of the bias that varies within a block
    //
    // The per-cell half (the attention mask) has a derived form too, gated by qwen4exp:
    //   cell_vis  I32 [n_kv, n_col, ns]  a cell's compaction key per SEQUENCE COLUMN, -1 for an empty
    //                                    cell or one that column's sequence does not own
    //   q_vis     I32 [n_tokens/ns, ns]  the query token's own compaction key
    //   q_vis_col I32 [n_tokens/ns, ns]  the query token's cell_vis column (null: column 0)
    // A cell is visible to a token iff `0 <= cell_vis[cell, col, s] <= q_vis[token, s]`, which is the
    // mask's predicate without its causal clause.  n_col is the number of DISTINCT SEQUENCES of the
    // ubatch and not the stream count: a unified cache (`--kv-unified`) puts every sequence of the
    // batch in ONE stream, so the cells a token may read are a per-sequence property (issue #445 --
    // before the column axis, every token of a multi-sequence ubatch was given the FIRST token's
    // sequence, so each sequence but the first read another sequence's context).
    //
    // blk_idx/blk_tail are the compact (derived) alternative to the bias tensor: they let the
    // top-k derive the per-block half of the bias in-kernel from 4 bytes per block instead of
    // n_tokens/ns.  blk_idx is -1 for a block that is not complete for this stream, INT32_MAX
    // for the spare block holding the unpooled tail cells, else the position of the block's
    // first cell; blk_tail holds the per-token tail start.  The per-sequence half of the bias
    // is not folded in: the visibility (the attention mask, or the derived cell positions)
    // already drops every cell of a foreign block, so the values stay identical.  A caller
    // passing blk_idx must not add the bias into the block score itself.
    void set_input_qsa(ggml_tensor * cell_blk, ggml_tensor * blk_cells, ggml_tensor * blk_pos,
                       ggml_tensor * bias, ggml_tensor * blk_idx, ggml_tensor * blk_tail,
                       ggml_tensor * cell_vis, ggml_tensor * q_vis, ggml_tensor * q_vis_col,
                       const llama_ubatch * ubatch, uint32_t ratio,
                       bool blk_bias,
                       int32_t * dst_derived_from = nullptr,
                       int32_t * dst_derived_lim  = nullptr) const;

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    // whether the indexer cache still holds the attention cache's cells, (position, cell) pair for pair
    bool attn_idx_in_step(llama_seq_id seq_id) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();
    //
    // incremental block-vector cache ("derived cache", qwen4exp QSA decode waste fix)
    //
    // One F32 [indexer_head_size x ceil(kv_size/ratio) x n_stream] tensor per indexer layer
    // holding the pooled + rms-normed + ROTATED vector of each FULL block, computed once when
    // the block completes instead of re-pooling the raw cache every decode token.  Lifecycle =
    // a per-layer host watermark: rows [0, watermark) are valid; any sequence mutation drops the
    // watermarks (the rows are never read above the watermark, so nothing needs memsetting).
    // The graph ops (fill + the derived score path) receive the range via per-step host leaves;
    // set_input_qsa fills them and advances the watermarks (decode-only, env-gated).
    struct llama_mem_pool_layer {
        uint32_t il;                  // model layer id (dense-attention, indexer-carrying)
        uint32_t ratio;               // compress ratio of this layer (blocks = ceil(kv_size/ratio))
        ggml_tensor * pool = nullptr; // F32 [idx_dim, n_blocks, n_stream]
    };

    // per-layer derived tensors + the contexts/buffers owning their memory
    std::vector<llama_mem_pool_layer> pool_layers;
    std::vector<ggml_context_ptr>      pool_ctxs;
    std::vector<ggml_backend_buffer_ptr> pool_bufs;

    // watermark per pool layer (rows [0, wm) are valid); decode advances it, seq ops drop it
    // mutable: set_input_qsa (const) advances it on the decode append path
    mutable std::vector<uint32_t> pool_wm;

    // per (ratio, cache stream): the last position each full block (row) covers, as set_input_qsa last
    // grouped the single stream; empty = unknown (ranked/image or multi-sequence grouping).  A tail edit
    // at p0 then keeps the rows that end before p0 instead of dropping the whole pool, which MTP verify
    // (a seq_rm after every rejected draft) would otherwise turn into a full re-fill per step.
    mutable std::map<std::pair<uint32_t, uint32_t>, std::vector<int32_t>> pool_blk_end;

    void pool_invalidate_from(llama_seq_id seq_id, llama_pos p0);

    // the derived path is decode-only; ON by default, GGML_CUDA_QSA_INDEXER_CACHE=0 disables
    // (the constructor overwrites this from the env)
    bool derived_enabled = false;

    void pool_invalidate_all();
    void pool_create(const llama_model & model, const layer_filter_cb & filter_idx);

    // true when the sequences pass the pool bound of unshared cells with these ubatches, kpool_n_max() grows then
    bool kpool_shared_update(const std::vector<llama_ubatch> & ubatches);

    bool kpool_shared = false; // kpool_n_max() is per sequence
    bool kpool_stale  = false;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    class kpool_access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;

    private:
        friend class llama_memory_hybrid_idx_context;

        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd);

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status get_status() const override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // first cache stream of the current ubatch (get_k/get_v's sinfo.s0 view offset)
    uint32_t get_stream0() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr) const;
    // Cells the QSA block metadata must cover.  The KV view is sized by OCCUPIED cells, but blocks
    // are keyed by POSITION, and a cache whose positions run ahead of its cells has blocks past that
    // view: the MTP draft context never receives the cells an M-RoPE image pins to one position, so
    // after an image its highest position leads its cell count by the image's grid size.  Sizing the
    // block tensors from get_n_kv() then makes the fill walk past the window (assert / corrupt read);
    // use max(get_n_kv(), highest stored position + 1), padded to 256 like get_n_kv() so graph reuse
    // keeps its cadence.  (Ported from the other solution's b0f31f587.)
    uint32_t qsa_n_kv_window() const;

    // [QSA_SCORE_BOUNDS] precondition for trimming the indexer scorer to the columns a query strip
    // can actually see: one sequence whose occupied cache cells carry unique non-negative positions
    // (so the complete blocks are enumerated in ascending logical block order and a block's ordinal
    // cannot exceed its logical block number).  M-RoPE images pin several cells to one position, so
    // they fail the uniqueness check and stay unbounded.
    bool qsa_position_prefix(const llama_ubatch & ubatch) const;

    // [QSA_SCORE_BOUNDS] per query strip, the number of leading score columns the strip can see
    // (the complete-block ordinals that are fully inside its causal prefix, plus the incomplete
    // tail block the fused top-k carries as cells), or an empty vector when the bound does not
    // apply.  `strip` is in tokens, `budget` = indexer_top_k / ratio.
    std::vector<int64_t> qsa_score_key_limits(const llama_ubatch & ubatch, int64_t n_blocks,
            int64_t strip, uint32_t ratio, int64_t budget) const;

    void set_input_qsa(ggml_tensor * cell_blk, ggml_tensor * blk_cells, ggml_tensor * blk_pos,
                       ggml_tensor * bias, ggml_tensor * blk_idx, ggml_tensor * blk_tail,
                       ggml_tensor * cell_vis, ggml_tensor * q_vis, ggml_tensor * q_vis_col,
                       const llama_ubatch * ubatch, uint32_t ratio,
                       bool blk_bias,
                       int32_t * dst_derived_from = nullptr,
                       int32_t * dst_derived_lim  = nullptr) const;

    // F32 derived-cache view of indexer layer `il` ([idx_dim x n_blocks x ns]) over the ubatch's
    // cache streams [get_stream0(), get_stream0() + get_n_stream()); nullptr when the model
    // carries no indexer or the layer is not a pool layer
    ggml_tensor * get_pool(ggml_context * ctx, int32_t il, uint32_t n_blocks) const;

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;
    // first cache stream of each ubatch (the slot info's s0, matching get_k/get_v's view window)
    const std::vector<uint32_t> s0_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // update context only: the pool bound grew, see llama_memory_hybrid_idx::kpool_reserve_stale
    const bool reserve_stale = false;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();
};

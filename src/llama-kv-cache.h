#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false,
        // set to false for keys-only caches (e.g. the qwen4exp QSA indexer store):
        // no V tensor is allocated, and no V-side op may be issued against the cache
                         bool   v_enabled = true,
        // wip/kv-residency (TODO #118) B-A: may this cache take the ATTENDANCE POOL
        // (`--kv-region-pool`)?  Only a cache whose decode read is the sparse QSA arm can use it;
        // the MTP draft's attention is dense, so the draft cache must not take it.
                         bool   kv_pool_capable = false,
        // ...and the pool's size request in CELLS per layer (-1 = auto, 0 = off, N = N cells).  A number
        // is `--kv-attendance-pool` (on/off); the pool is sized below from the model's indexer geometry
        // it yet, so `auto` does not take the pool -- it says so once at startup).
                        int32_t kv_pool_cells = -1,
        // the cache is a TRUNCATING window (the MTP drafter's, see llama-ext.h): `n_swa` is a lossy bound on
        // what the drafter may keep, not a mask the model depends on, so `find_slot` may make it a TRUE ring
        // by evicting the sequence's oldest cells when position-based reclaim cannot place the batch
        // (issue #297).  false for every other cache, INCLUDING a model's own sliding-window attention,
        // where a cell inside the window must never be reused.
                         bool   swa_ring = false,

        // keep the K/V of the filtered layers (all if filter_mmap is null) in a file in this dir, mapped to host memory
                 const char *   mmap_dir = nullptr,
        const layer_filter_cb & filter_mmap = nullptr);

    ~llama_kv_cache();

    // the K/V of layer il are in the file-backed host buffer
    bool layer_in_file(int32_t il) const { return kv_file_layers.count(il) > 0; }

    // t (or the tensor it views) is in a --kv-offload-dir file, also in a no-alloc load
    static bool tensor_in_file(const ggml_tensor * t);

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    // wip/kv-residency (TODO #117): map the growable KV region so the first `n_kv` cells of every KV tensor are
    // backed by physical memory.  `n_kv` must be the value the graph views use -- the PADDED one from
    // `get_n_kv()` -- because a kernel that reads a cell above the mapped extent faults the GPU rather than
    // returning an error.  A no-op unless the KV is region-backed (LLAMA_KV_REGION).
    void grow_regions(uint32_t n_kv, uint32_t n_kv_used, uint32_t first_written = UINT32_MAX) const;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    // seq_rm's scan for one sequence, bounded by the parked region -- patch-restructure T5, moved into
    // `llama-kv-region.cpp`.  Returns the lowest freed cell, or `cells.size()` when nothing was freed.
    uint32_t seq_rm_scan(llama_kv_cells & cells, llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;

    // parking (unified cache only): the cells of an idle sequence move to the top of the cache, stacked below the
    // sequences parked before it, and new cells are only taken below the lowest parked cell.  get_n_kv() stops below it
    // too, so a sequence in the low cells attends over the same range, at the same cell indices, as in a cache that
    // holds nothing else -- its results do not depend on what is parked.  seq_unpark() moves a parked sequence back
    // to the lowest free run.  Both return false, changing nothing, when the move is not possible (not unified, the
    // cells are shared or not contiguous, no room).  The K/V data are copied on the device.
    bool seq_park  (llama_seq_id seq_id);
    bool seq_unpark(llama_seq_id seq_id);
    bool seq_parked(llama_seq_id seq_id) const;

    // compaction (unified cache only): move the cells of an unparked sequence into the low cells [0, n) in
    // position order, removing holes and the history-dependent offset a concurrent neighbour left behind.
    // The sequence keeps every (position, value) pair; only the cell indices change.  Returns false, changing
    // nothing, when the target range is not clear or the sequence's cells cannot be moved.
    bool can_compact(llama_seq_id seq_id) const;
    bool seq_compact(llama_seq_id seq_id);

    // cells [0, n) hold seq_id alone in position order (the layout seq_compact produces): one pass over the cell
    // arrays instead of walks of the position set; n is the sequence's cell count
    bool seq_is_compact(llama_seq_id seq_id, uint32_t n) const;

    // whether this cache supports parking at all: one stream, cells it does not share, V not transposed, no sliding window
    bool can_park() const;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
    // the placement walk that method starts from (pool mirror / windowed / plain) -- patch-restructure T5, moved
    // into `llama-kv-region.cpp`
    std::map<ggml_backend_buffer_type_t, size_t> kv_memory_breakdown() const;

    // wip/kv-residency (TODO #118) B-A: the attendance pool's device VRAM and pinned host mirror bytes
    void kv_pool_bytes(size_t & vram, size_t & ram) const override;

    uint32_t n_layers_in_file() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    // see swa_keep_all
    void set_swa_keep_all(bool value) { swa_keep_all = value; }

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;

    // wip/kv-residency (TODO #118) B2: is this cache's KV STREAMING at the extent `n_kv` -- i.e. is a
    // resident window active and has the used extent passed it, so that the tail of every tensor lives in
    // pinned host RAM?  A read of a spilled cell comes over the PCIe link (~55 GB/s) instead of VRAM
    // (~565 GB/s), which is what makes the attention ARM worth switching (a streamed cache prefers the
    // sparse QSA decode, a resident one the dense arm; wip/kv-residency/B1-STRATA-PLAN.md §3.2).
    bool is_streaming(uint32_t n_kv) const;

    // wip/adaptive-kv-stream-comparison (DESIGN-overlapped-kv.md §2.5): this cache is WINDOWED, so a spilled
    // prefix can be prefetched into a device staging ring.  False for every cache that is not windowed (and for
    // an active attendance pool), so the graph's declare hook is unreachable on a default run.
    bool kv_stage_active() const;

    // wip/kv-residency (TODO #118) B-A: the ATTENDANCE POOL.
    //
    // The attention KV is kept twice: the MIRROR (`layers[].k`/`v`, pinned host memory, authoritative and
    // cell-indexed -- every existing path, the writers included, works on it unchanged) and a compact
    // DEVICE POOL of `n_pages` pages of `page_cells` cells each (`page_cells` == one indexer block, so the
    // selection's own granularity), with a page table `tbl[block] -> slot`.  A decode step resolves its
    // selection through the table (`build_kv_pool_resolve`): the missed pages are copied from the mirror,
    // and the reader gathers K/V at the pool slots (`ggml_flash_attn_qsa_set_kv_idx`).  See
    // `wip/kv-residency/BA-POOL-DESIGN.md`; the writer rule (mirror always, no invalidation ever) is in
    // `ggml/src/ggml-cuda/kv-pool.cu`.
    bool has_kv_pool() const;
    uint32_t kv_pool_page_cells() const;
    // the block count one selection can span, i.e. the widest pool a single attention row needs
    uint32_t kv_pool_blocks_per_row() const;
    // may a resolve of `n_rows` selections be served without evicting a page it just claimed?
    bool kv_pool_serves(uint32_t n_rows) const;
    // the compact pool's K/V views (same 4-D layout as get_k/get_v, over the pool's cells)
    ggml_tensor * get_k_pool(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v_pool(ggml_context * ctx, int32_t il) const;
    // the page-table resolve for one layer's selection: dst = the selected cells' POOL positions
    ggml_tensor * build_kv_pool_resolve(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * wids, int32_t il) const;
    // ours: unmap the pool pages of the cells a non-resolving batch wrote (see llama_kv_cache_context)
    ggml_tensor * build_kv_pool_drop(ggml_context * ctx, ggml_tensor * wids, int32_t il) const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo, uint32_t n_tokens) const;

    // the UNPADDED extent: the cells that exist (the windowed KV's spill boundary follows this)
    uint32_t get_n_kv_used(const slot_info & sinfo) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;
    // find_slot's ring scan and the truncating-window fallback -- patch-restructure T5, moved into
    // `llama-kv-region.cpp`; `head_cur` and `idxs` are in/out, false = nothing could be placed.  `func` is the
    // CALLER's name, so the lines it logs keep naming `find_slot`.
    bool find_slot_ring(const llama_ubatch & ubatch, llama_seq_id seq_id, const llama_kv_cells & cells,
            uint32_t n_cells, uint32_t n_test, uint32_t n_tokens, bool cont, uint32_t & head_cur,
            std::vector<uint32_t> & idxs, const char * func) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    // multi-stream KV cache support (LLAMA_KQ_MASK_DERIVED_MULTISTREAM, on unless 0)
    static bool kq_mask_derived_multistream_enabled() {
        static const bool enabled = [] {
            const char * e = getenv("LLAMA_KQ_MASK_DERIVED_MULTISTREAM");
            return e == nullptr || atoi(e) != 0;
        }();
        return enabled;
    }

    // llama_memory_i: the graph entries (nodes + leafs) the Hadamard rotation adds to every graph
    uint32_t graph_extra_entries() const override;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // pools of kpool consecutive tokens of a sequence, in the order of their positions, for a pooled indexer (hy_v4_flash)
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // V3 derived kq mask: true when the packed mask for this batch can be replaced by the compact
    // per-cell state (see set_input_kq_derived).  The predicate is exactly the shape the phase-1
    // host oracle proved bit-exact against the packed fill - extend it only with new coverage.
    bool kq_mask_derivable(const llama_ubatch & ubatch, const slot_info * sinfo = nullptr) const;

    // the derived kq mask over several sequences (LLAMA_KQ_MASK_DERIVED_MULTISEQ, on unless 0): each sequence of the
    // batch gets its own position range, so it needs every cell to carry at most one of `seqs` and every position below
    // the range stride (see kq_mask_derivable_seqs in the .cpp)
    static bool kq_mask_derived_multiseq_enabled();
    // a batch of several sequences takes the derived form only above this many tokens: the multi-slot verify batches below
    // it (2 x 6, 4 x 6, 2 x 16 rows) keep the packed mask, whose few MiB the reserve covers, and the per-ubatch checks
    static constexpr uint32_t KQ_DERIVED_MULTISEQ_MIN_TOKENS = 32;
    bool kq_mask_derivable_seqs(const llama_seq_id * seqs, uint32_t n_seqs, llama_pos pos_max) const;
    void set_input_kq_derived(
            ggml_tensor * cell_pos, ggml_tensor * tok_lo, ggml_tensor * tok_hi,
            const llama_ubatch * ubatch, bool causal_attn) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // collect cell indices in [0, n_kv) for seq_id with position in [p0, p1)
    void get_cells_in_pos_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // env: LLAMA_KV_N_PAD_PREFILL (0 when inactive).  The per-allocation floor itself is upstream's
    // hardcoded 256 now (#31200 removed the n_pad parameter); this is the prefill-only widening.
    const uint32_t n_pad_prefill = 0;
    // full-size SWA cache (--swa-full): do not recycle or skip cells outside the window, the attention mask still uses n_swa
    bool swa_keep_all = false;

    // SWA
    const uint32_t n_swa = 0;

    // is `n_swa` a lossy bound of a truncating window cache (`find_slot` may evict the oldest cells)?
    // false for a model's own sliding-window attention: there a cell inside the window is still attended
    const bool swa_ring = false;

    // the ring eviction above is reported ONCE (INFO, then DEBUG): it explains why a draft batch evicted
    // cells the position window still held, which is the issue #297 shape, and it must be visible without
    // `-lv 4` the first time it happens to a run
    mutable bool swa_ring_reported = false;

    const bool is_indexer = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // K/V of the sparse attention layers in a file mapped to host memory (--kv-offload-dir)
    struct kv_file_map {
        void * addr = nullptr;
        size_t size = 0;
        int    fd   = -1;
        ~kv_file_map();
    };
    std::unique_ptr<kv_file_map> kv_file;
    std::set<int32_t>            kv_file_layers;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // wip/kv-residency (TODO #117): is a buffer of this cache backed by a growable VMM region (provider P1)?
    // Set once at construction from the backend's answer, and `grow_regions()` is then called with the extent
    // the graph is about to read/write (the padded n_kv -- what must be MAPPED) and with the used extent (what
    // EXISTS -- the windowed KV's spill boundary follows that, issue #314 F7).  Zero cost (and no proc lookup)
    // when the feature is off.
    bool kv_region = false;

    // wip/kv-residency (TODO #118) A2/A3: the windowed KV's resident window, in CELLS (0 = no window).
    // `memory_breakdown()` reports only the resident part against the device buffer type, because that is
    // all the buffer ever COMMITS -- the rest is pinned host memory.
    size_t kv_resident_cells = 0;

    // wip/kv-residency (TODO #118) B-A: the attendance pool (see has_kv_pool()).  `pool_layers` is
    // parallel to `layers`; `layers[].k`/`v` are the MIRROR in this mode.
    struct kv_pool_layer {
        ggml_tensor * pool_k = nullptr;   // [n_embd_k_gqa, page_cells*n_pages]  device
        ggml_tensor * pool_v = nullptr;
        ggml_tensor * tbl    = nullptr;   // I32 [n_blocks]  block -> slot | -1
        ggml_tensor * inv    = nullptr;   // I32 [n_pages]   slot -> block | -1
        ggml_tensor * use    = nullptr;   // I32 [n_pages]   the epoch that last marked the slot in use
        ggml_tensor * ctr    = nullptr;   // I32 [12 + n_pages + 256] this layer's DEVICE counter block
    };
    std::vector<kv_pool_layer> pool_layers;
    // ONE counter block per DEVICE (claim cursor, epoch, miss list, ...): a resolve node runs on the device
    // its layer is on, so its sources must all be there -- a single block for the whole cache would put every
    // other device's node in a cross-device graph that no backend claims (r213).
    std::vector<std::pair<ggml_backend_dev_t, ggml_tensor *>> pool_ctrs;
    uint32_t kv_pool_page       = 0;       // page size in cells (0 = pool off)
    uint32_t kv_pool_n_pages    = 0;
    uint32_t kv_pool_n_blocks   = 0;
    uint32_t kv_pool_blocks_row = 0;       // blocks one selection can span
    // the pinned host MIRROR's buffer types, ONE PER DEVICE the cache's layers are on: `memory_breakdown()`
    // charges their bytes to the host bucket (only the compact device pool above is VRAM), which is what
    // `--fit` needs to size a context around the pool
    std::vector<ggml_backend_buffer_type_t> pool_mirror_bufts;

    // drop every residency claim (the pages stay valid copies, they just stop being authoritative for
    // their block).  Needed by any path that rewrites cells in place WITHOUT going through the writers:
    // the K-shift (rope/per-token moves) and a state restore.
    void kv_pool_invalidate();
    // The window / attendance-pool placement, decided once at construction.  Moved out of the constructor into
    // `llama-kv-region.cpp` by patch-restructure T5: the constructor keeps one call line, and a re-base re-places
    // that line instead of re-resolving the feature.
    void kv_window_setup(uint32_t kv_size, ggml_type type_k, ggml_type type_v, bool no_alloc,
                         bool offload, uint32_t n_layer, const layer_filter_cb & filter, bool v_enabled,
                         bool kv_pool_capable, int32_t kv_pool_cells);

    // The constructor's per-layer splices, all four moved into `llama-kv-region.cpp` by patch-restructure T5: the
    // windowed buffer type, the pool's pinned host mirror (the one dependency that is not a member is the
    // constructor's per-buffer-type context factory, passed as `ctx_for`), the compact pool + page table +
    // counter block of one layer, and the tables'/counters' initialisation with the pool's census.  `func` is the
    // CALLER's name, so the lines they log keep naming the constructor.
    void kv_region_buft_pick(ggml_backend_dev_t dev, ggml_backend_buffer_type_t & buft, const char * func);
    ggml_context * kv_pool_mirror_setup(uint32_t il, ggml_context * ctx,
            const std::function<ggml_context * (ggml_backend_buffer_type_t)> & ctx_for,
            ggml_backend_dev_t & dev_layer);
    void kv_pool_layer_tables(ggml_context * ctx, uint32_t il, ggml_type type_k, ggml_type type_v,
            uint32_t n_embd_k_gqa, uint32_t n_embd_v_gqa, ggml_backend_dev_t dev_layer, bool has_v,
            const char * name_tag);
    void kv_pool_init_tables(bool no_alloc, const char * func);

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // parked sequences (stream 0 of a unified cache): [first cell, last cell + 1), see seq_park()
    std::map<llama_seq_id, std::pair<uint32_t, uint32_t>> parked;

    // the lowest parked cell, or the cache size
    uint32_t park_bound() const;

    // drops parked entries whose sequence is gone and narrows the others to the cells they still hold
    void park_refresh();

    // moves cells [src, src + n) to [dst, dst + n) on stream 0, K/V data and cell state, overlap-safe
    void park_move(uint32_t src, uint32_t dst, uint32_t n);

    // move the cells src[k] of stream 0 to dst + k, in any order, through host memory
    void cells_move(const std::vector<uint32_t> & src, uint32_t dst);

    // moves the parked sequences up so that they sit together at the top of the cache, in their order: a sequence that
    // leaves the stack would otherwise leave a hole that the next one to come down cannot use
    void park_compact();

    // the parking entry points the upstream methods call -- patch-restructure T5, all three moved into
    // `llama-kv-region.cpp`: bookkeeping after a removal/keep, a copy touching the parked cells (parking is given
    // up: the copied range must not hide cells), and a batch that holds a parked sequence (same).
    void park_refresh_if_any();
    void park_give_up_copy (llama_seq_id seq_id_src, llama_seq_id seq_id_dst);
    void park_give_up_batch(const std::vector<llama_ubatch> & ubatches, const char * func);

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_rows() const;
    uint32_t get_n_stream() const;

    // wip/kv-residency (TODO #118) B2: see llama_kv_cache::is_streaming
    bool is_streaming(uint32_t n_kv_asked) const;

    // wip/adaptive-kv-stream-comparison: this cache is windowed, so its spill can be staged (§2.5)
    bool kv_stage_active() const override;

    // wip/kv-residency (TODO #118) B-A: see llama_kv_cache::has_kv_pool
    bool has_kv_pool() const;
    // the K/V views of the compact pool (same 4-D layout as get_k/get_v, n_kv = the pool's cells)
    ggml_tensor * get_k_pool(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v_pool(ggml_context * ctx, int32_t il) const;
    // emit the page-table resolve for this layer's selection: dst = the selected cells' POOL positions.
    // `ids` is the selection (cell ids, the shape indexer_top_k returns), `wids` the cells this batch just
    // WROTE (the pages holding them are re-filled from the mirror), or nullptr.
    ggml_tensor * build_kv_pool_resolve(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * wids, int32_t il) const;
    bool kv_pool_serves(uint32_t n_rows) const;
    // ours: unmap the pool pages of the cells `wids` (a batch that did not resolve through the pool) wrote; nullptr
    // when there is nothing to do (no pool, LLAMA_KV_POOL_DROP=0)
    ggml_tensor * build_kv_pool_drop(ggml_context * ctx, ggml_tensor * wids, int32_t il) const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // V3 derived kq mask - see llama_kv_cache::kq_mask_derivable
    bool kq_mask_derivable(const llama_ubatch & ubatch) const;
    void set_input_kq_derived(
            ggml_tensor * cell_pos, ggml_tensor * tok_lo, ggml_tensor * tok_hi,
            const llama_ubatch * ubatch, bool causal_attn) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};

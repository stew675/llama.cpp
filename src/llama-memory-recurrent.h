#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// The deep replay form (port of rdna-lab D169 v2.2): a replay rollback deeper than this is only reachable through
// the long n-gram draft request (`llama_context_params::n_rs_seq_replay`, LLAMA_NGRAM_V2_REPLAY=1 in common) or the
// test/diagnostic knobs, since common clamps every model drafter to 15.  Above it, and only there, so that the
// MTP / DFlash depths keep their exact graphs and state bytes:
//   - a ubatch that keeps nothing pending reads the pending gdn inputs from the cache instead of gathering a copy
//     of all n_rs_seq + 1 slots (llm_build_delta_net_base::build_recurrent_attn_replay);
//   - a saved state carries only the live part of a replay row: the conv window plus the columns of the rs_pend
//     pending tokens, and the same slots of the pending inputs (state_write_data / state_read_data).
static constexpr uint32_t LLAMA_RS_REPLAY_DEEP_ABOVE = 15;

// [TAG_RECURRENT_REPLAY] Which ubatch stays pending so that seq_rm can roll it back (a "keep" ubatch: its inputs are
// stored, and the gdn op runs it on the sequential kernel). One rule for llama_memory_recurrent::find_slot and the
// graph (llm_build_delta_net_base), which must agree.
//   - up to the model drafters' depth (n_rs_seq <= LLAMA_RS_REPLAY_DEEP_ABOVE): every ubatch of 2..n_rs_seq + 1
//     tokens per sequence, as before;
//   - the deep form (long n-gram drafts): only a ubatch whose every token wants its logits, i.e. a verify. A prefill
//     chunk of 2..n_rs_seq + 1 tokens (the server's prompt tail, a 42-token first chunk) is not a draft and is never
//     rolled back by seq_rm, so it keeps the plain kernels: chunked with the sequential tail above 16 rows, the same
//     arithmetic as with replay off. Arming the deep depth therefore changes nothing until a draft is verified.
static inline bool llama_rs_replay_keep(uint32_t n_rs_seq, const llama_ubatch & ubatch) {
    const uint32_t n = ubatch.n_seq_tokens;
    if (n < 2 || n > n_rs_seq + 1) {
        return false;
    }
    if (n_rs_seq <= LLAMA_RS_REPLAY_DEEP_ABOVE) {
        return true;
    }
    if (ubatch.output == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (!ubatch.output[i]) {
            return false;
        }
    }
    return true;
}

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                     bool       rs_replay,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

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

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // deferred commit: keep one state plane plus the inputs of the last ubatch, replay the accepted part in the next ubatch
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_ssm_scan)
        uint32_t rs_max = 0;

        // rs_replay: valid tokens in the pending rows, and the pending tokens the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    // rs_replay pending gdn inputs: k, v, and the gates then the betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

private:
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    // rs_pend: the pending tokens of every written cell in data order (the live ranges of the deep replay form)
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges,
            const std::vector<uint32_t> & rs_pend = {}) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);

    // the deep replay form (LLAMA_RS_REPLAY_DEEP_ABOVE): states carry the live ranges of the replay rows only
    bool rs_live_only(const ggml_tensor * t) const;
    // the live byte ranges {offset in the row, size} of one row of a replay tensor with n_kept pending tokens:
    // kind 0 = the conv history r, 1 = the PLE history p, 2 = pending k or v, 3 = pending gates then betas
    void rs_live_ranges(const ggml_tensor * t, int kind, uint32_t n_kept, std::vector<std::pair<size_t, size_t>> & out) const;
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;
    bool     get_rs_in_place() const; // every state of the ubatch is read from its own cell

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    ggml_tensor * get_spk_l (int32_t il) const;
    ggml_tensor * get_spv_l (int32_t il) const;
    ggml_tensor * get_spgb_l(int32_t il) const;

    int32_t s_copy(int i) const;

    // rollback snapshots per cell, and the source cell of cell head + i without its rollback (plane 0)
    uint32_t get_n_rs_seq() const;
    int32_t  s_src(int i) const;
    // upstream's replay engine (off by default here, D102/TODO #401)
    bool     get_rs_replay() const;
    bool     get_rs_snapshots() const; // rollback keeps per-seq snapshots: the states are never in place
    uint32_t get_rs_rep(int i) const; // pending tokens replayed by ubatch seq i

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};

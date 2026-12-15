#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;
class llama_kv_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    // WIP r42 (TODO #42): free the scheduler's compute buffers so the next graph re-reserves them from
    // that graph (the buffers are otherwise grow-only).  Used to release a wide-prefill layout before
    // the MoE expert cache arena is sized.
    void drop_compute_buffers();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_prefill_lanes() const; // halo-hybrid: 1, or 2 with two-lane prefill
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    uint32_t get_embeddings_n_embd() const;   // the row width of the embeddings last extracted (see `embd_row`)
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    // see llama_dfly_draft()
    bool dfly_draft(std::vector<llama_dfly_request> & requests, int32_t n_draft);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_nextn_from(llama_seq_id seq_id, llama_pos pos);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    bool set_embeddings_layer_inp_attn(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // M4-D: device-resident 2-slot ping-pong h_nextn buffer for MTP draft steps
    bool mtp_draft_dev_h_init(bool enable);
    bool mtp_draft_dev_h_same_device(const llama_context * ctx_tgt) const;
    bool mtp_draft_dev_h_set_rows(int64_t row0, int64_t n_rows, const float * data);
    bool mtp_draft_dev_h_set_mode(bool active, int32_t write_slot);

    // MTP-CHAIN Phase 1: exact 0-ULP greedy device argmax + WDDM-flushed mapped-memory poll
    bool mtp_dev_greedy_init(bool enable);
    bool mtp_dev_greedy_set_mode(bool active);
    bool mtp_dev_greedy_poll(int32_t * out_id, float * out_p_top1);
    bool mtp_dev_greedy_fallback_topk(int32_t row, int32_t k, llama_token * out_id, float * out_p_top1);
    bool mtp_dev_greedy_try_launch(ggml_tensor * t_logits, ggml_backend_sched_t sched_x, bool active);
    bool mtp_dev_greedy_fallback_arm(ggml_tensor * t_logits, int64_t n_outputs_prev);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    int32_t set_mtp_draft_full(bool full);
    bool    mtp_draft_vocab_contains(llama_token id) const;
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    // halo-hybrid: the first half of process_ubatch (apply memory, build or reuse the graph, allocate it on
    // the lane's scheduler, set the inputs) without computing it. lane 0 is the main scheduler, lane 1 the
    // second prefill lane. Compute with graph_compute (lane 0) or graph_compute_pair (both).
    llm_graph_result * prepare_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret,
                               int   lane);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);

    // the backend that owns a state tensor's buffer (nullptr if none).  Fold (r96, PR #189).
    ggml_backend_t state_backend(const ggml_tensor * t);

    // The batched state copy's DESTINATION: one PACKED pinned region per simple device of a `-sm tensor` split, and
    // ONE region on the output device's own pinned host type when the output is not a split (`-sm layer`, one GPU) --
    // r96's single region is region 0 of this set and there is no second destination path (r498, `TODO` #395).  Every
    // device otherwise reads into one device's allocation at that allocation's row pitch, and that pitch is what makes
    // each device's slice of a row a strided copy -- and a strided device->host copy the one thing that must never
    // become a 2-D D2H on ROCm (INVARIANTS r364).  Both outcomes use the same machinery: the split's plan gives one
    // slice per row-block copy, a non-split flush is one whole-window slice per window (`n_rows == 1`).
    struct state_stage_window {                    // one window of a batched copy: the split plan's unit
        ggml_tensor * tensor;
        size_t        offset;                      // into the tensor
        size_t        size;                        // bytes
    };
    size_t  state_stage_dev_count() const;         // simple devices of the split; 1 when the output is not a split
    // ONE row-block copy of one window, as the split plan names it, plus where it sits in its own device's region:
    // the destination pitch is `size`, so the copy is tight whenever the source pitch is too.
    struct state_stage_slice {
        size_t window;      // index into the flush's windows
        size_t device;      // simple device that reads it
        size_t src_off;     // in that device's own slice of the tensor
        size_t src_pitch;
        size_t dst_off;     // in the caller's window
        size_t dst_pitch;
        size_t size;        // bytes per row
        size_t n_rows;
        size_t pack_off;    // where the run sits in that device's region
        bool   mirrored;    // replicated on every device: a write must reach all of them (a read needs one)
    };
    // Resolve one flush: the plan's slices (in WINDOW order, so a copy group's slices are contiguous), the bytes each
    // device must hold, the READER of every slice (the simple backend and the simple tensor its `device` names, or the
    // window's own backend when the output is not a split), and the (grow-only) regions sized for them.  False =
    // decline -- an unusable plan, a plan that does not add up, a window whose buffer this split cannot read, or a
    // region that could not be allocated -- and the caller then takes the per-tensor path
    // (`ggml_backend_tensor_get_n` / `set_n`).  The readers are resolved BEFORE anything is allocated precisely so
    // that a declining shape (a CPU-buffer KV window under `-nkvo`, any mixed-buffer flush) pays no pinned memory for
    // a set it will not use.
    bool    state_stage_dev_begin(const std::vector<state_stage_window> & wins,
                                  std::vector<state_stage_slice> & slices, std::vector<size_t> & needs,
                                  std::vector<ggml_backend_t> & readers,
                                  std::vector<ggml_tensor *> & simple_tensors,
                                  bool alloc_regions = true);
    uint8_t * state_stage_dev(size_t j, size_t size);   // grow-only region j, at least `size` bytes
    // events for the pipelined batched state copies (llama_state_pipe_groups): one per group, created on first use
    static constexpr size_t n_state_pipe_events = 8;
    ggml_backend_event_t state_pipe_event(ggml_backend_t backend, size_t group);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    // wip/kv-residency (TODO #118) B-A: the attendance pool's device VRAM and pinned host mirror bytes
    void kv_pool_bytes(size_t & vram, size_t & ram) const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;
    llama_test_moe_cache_host_info   moe_cache_host_info() const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span, ggml_backend_sched_t sched_res);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    // sched_x: the scheduler that owns the graph; lane 1 of the two-lane prefill passes its own sched,
    //   otherwise the context's own (nullptr).
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens,
                              ggml_backend_sched_t sched_x = nullptr);

    // pinned host rows the *host* layer-input extraction reads (allocated on first use, issue #240)
    bool layer_inp_host_reserve();

    // the pinned host buffer type the output buffer (and the host layer-input rows) are allocated from
    ggml_backend_buffer_type_t output_host_buft() const;

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;
public:
private:
    // pinned host rows of the host layer-input extraction path (issue #240: allocated on first use only, so a
    // context that never extracts does not reserve n_embd x n_batch floats of pinned memory per enabled layer)
    ggml_backend_buffer_ptr    buf_layer_inp;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    // sched: the scheduler the graph is allocated in, nullptr for the main one
    ggml_status graph_compute(ggml_cgraph * gf, bool batched, ggml_backend_sched_t sched = nullptr);

    // halo-hybrid: compute the graphs prepared on both lanes with their splits interleaved
    ggml_status graph_compute_pair(bool batched);
    ggml_backend_sched_t lane_sched(int lane) const;
    llm_graph_result *   lane_res(int lane);

    // reserve a graph with a dummy ubatch of the specified size
    // packed_kq_mask: build the measure graph with the packed kq mask even when the derived form is
    //   enabled, so the reserved buffers cover a batch the derived form cannot serve (see the note in
    //   graph_reserve).  Pass kq_mask_packed_reachable() for a worst-case reserve; the fused-op
    //   support probes must NOT set it - they verify the derived form is present in the graph.
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr,
        bool packed_kq_mask = false, bool reserve_injection = false, int lane = 0);

    // true when a batch the derived kq mask cannot serve is reachable at runtime, i.e. when the
    // compute reserve must be sized for the packed mask - see the definition for the full reasoning
    bool kq_mask_packed_reachable() const;

    // TODO #96: the width of the decode/verify layout the slab must keep always-resident.
    // `cparams.n_rs_seq + 1` is the CORRECTNESS bound (the widest per-seq batch a partial rollback can land
    // in) and is set from the UNCLAMPED speculator config, because whether the draft may stay wide is
    // decided after the context exists.  The layout this run will actually issue is capped by the MoE
    // expert cache's verify band when the arena is live (`common` clamps a draftless speculator to
    // `band - 1`), and reserving the unclamped width would take ~5 GiB of arena for a verify the band
    // forbids.  Returns `cparams.n_rs_seq + 1` when there is no band (no arena: nothing to reserve for).
    uint32_t verify_batch_width() const;

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    struct gf_res_arena;

    // the arena of the graphs with the topology of params, see gf_res_arena
    gf_res_arena & get_gf_res_prev(const llm_graph_params & params);

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                      int          lane = 0,
            ggml_backend_sched_t   sched = nullptr) const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // swap the second scheduler (and its graph-reuse state) in or out of `sched`, creating it on first use
    void sched_alt_select(bool alt);

    // The Meta backend keeps, per (buffer, view slot), a rotating pair of view containers, and a graph must be
    // built AND resolved under the same slot (see `g_meta_view_slot` in ggml-backend-meta.cpp).  Each CONTEXT
    // owns a pair -- `meta_slot_base` and `meta_slot_base + 1` -- from a process-wide counter assigned once at
    // construction, so the identity is a context and never a role: a target plus a drafter is two contexts, and
    // a role-derived slot (`alt ? 1 : 0`) makes them share one pair.  `alt` picks which of the pair: this
    // context's main scheduler or its second one.
    //
    // Contract: a llama_context is never inside two graphs at once, so its two slots suffice; what must be
    // unique per context is the SLOT IDENTITY.  Bound on every path that can build, reserve or resolve a graph,
    // on the thread that does it (`sched_reserve`, `sched_alt_select`, `graph_compute`).
    //
    // `LLAMA_META_VIEW_SLOT_ROLE=1` is the BUG-REPRODUCTION arm (a diagnostic, never a configuration): it posts
    // the pre-fix role-derived slot (`alt ? 1 : 0`), which makes a target and its draft share one pair again, so
    // a gate can prove its own arm is not vacuous without holding a pre-fix build (`scripts/gate-meta-slot.sh`).
    int  meta_slot_pair = -1;   // the pair this context holds, -1 before/after the holding
    int  meta_slot_base = 0;    // = 2 * meta_slot_pair, i.e. the context's two view slots
    void meta_bind_view_slot(bool alt) const {
        static const bool role_slot = [] {
            const char * e = getenv("LLAMA_META_VIEW_SLOT_ROLE");
            return e != nullptr && atoi(e) != 0;
        }();
        ggml_backend_meta_set_view_slot(role_slot ? (alt ? 1 : 0) : meta_slot_base + (alt ? 1 : 0));
    }

    // whether this ubatch is the draft context's second graph (the draft step) rather than its ingest /
    // KV-injection graph; the batch kind, not `n_outputs`, is the discriminator for DFlash/DFlash2
    bool sched_alt_for(const llama_ubatch & ubatch) const;

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // build the graph of a dummy ubatch of the specified size, without passing it to the scheduler
    ggml_cgraph * graph_build_reserve(uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx,
        bool packed_kq_mask = false, bool reserve_injection = false, int lane = 0);

    // use the requested activation type (BF16) if the model, its devices and every op of the reserve graphs support it, else F32
    void resolve_act_type(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    // MTP draft vocabulary subset used by this context's graphs (nullptr = full vocabulary)
    std::shared_ptr<const llama_mtp_draft_vocab> mtp_draft;
    bool mtp_draft_full = false; // llama_set_mtp_draft_full: score with the full head despite the subset

    llama_memory_ptr memory;
    llama_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][embd_row])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // the row width `embd` was last filled at: the GRAPH TENSOR's width, not `n_embd_out()`.  A model whose
    // graph embeds at `n_embd` while declaring a wider output (qwen4exp/hc: `dsv4_hc_mult x n_embd`, 10 240 vs
    // 2 560) has the two differ, and the row stride of the packed output, `get_embeddings_ith()`'s offset and
    // `output_reorder()`'s swap must all use the width that was actually read (TODO #394).
    size_t embd_row = 0;

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};
    llama_pos          embd_nextn_from[LLAMA_MAX_SEQ] = {};   // set_embeddings_nextn_from: rows below are not read back

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        // per sequence, the node count of the backend sampler chain the compute buffers were last reserved with
        // (llama_sampler_backend_n_nodes()).  A reserve is the only thing that recomputes graph_max_nodes(), which
        // sizes the graph's node capacity (llm_graph_result::max_nodes -> ggml_new_graph_custom), the scheduler's
        // node/leaf arrays and the compute-metadata arena, so a sequence that later gets a WIDER chain than this
        // was reserved with has to reserve again.  A chain of the same or a smaller size cannot grow any of them.
        std::map<llama_seq_id, uint32_t> reserved;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    // WIP r42 (TODO #42): previous ubatch size, used to detect the prefill -> decode transition and
    // release the wide-prefill compute buffer before the MoE expert cache arena is sized.
    uint32_t n_tokens_prev = 0;

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;
    ggml_backend_sched_ptr sched_lane; // halo-hybrid: second scheduler (own compute buffers) for two-lane prefill
    bool                   lanes_sync_pending = false; // halo-hybrid: a lane pair is in flight; drain before a graph that skips prepare_ubatch

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    // The MTP draft context alternates a no-output ingest graph and a 1-token draft-step graph every cycle; with
    // one scheduler each switch re-splits and re-allocates the graph.  The graphs with outputs run on a second
    // scheduler, so both stay allocated and are reused.  It is swapped into `sched` only while a decode or encode
    // runs (LLAMA_DRAFT_SCHED2=0: off).  A DFlash/DFlash2 draft alternates unlike graphs that BOTH have no
    // outputs (a KV injection and a noise block whose lattice comes from h_nextn), so there the batch kind picks
    // the slot - see `sched_alt_for()`.
    ggml_backend_sched_ptr sched_alt;
    bool                   sched_alt_in_use = false;

    bool sched_need_reserve = true;

    // issue #238: latched by decode() when a 2-D (M-RoPE) batch actually arrives on a context that did not
    // declare one (cparams.kq_mask_pos_2d), so the packed kq mask is reserved from then on - see
    // kq_mask_packed_reachable()
    bool kq_mask_pos_2d_seen = false;

    // latched by decode() when a batch of several sequences arrives that the derived kq mask cannot serve (a cell shared
    // between two of them, a token in several, a position past the stride - llama_kv_cache::kq_mask_derivable_seqs), so
    // the packed kq mask is reserved from then on - see kq_mask_packed_reachable()
    bool kq_mask_multiseq_seen = false;

    // the attention KV caches the derived kq mask is decided on: the cache itself, the attention part of a hybrid memory, or
    // both caches of an iSWA memory; empty for any other memory.  Resolved on the first call (see the .cpp)
    const std::vector<llama_kv_cache *> & kq_mask_kvs() const;
    mutable bool kq_mask_kvs_done = false;
    mutable std::vector<llama_kv_cache *> kq_mask_kvs_store;

    // the last result of resolve_act_type(), it is logged again only when it changes
    std::string act_type_msg;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // the per-device regions above, grown independently and kept (one region per simple device of the split; region 0
    // is the only one when the output is not a split).  Fold (r96, PR #189) retained, r498 single-region removal.
    std::vector<ggml_backend_buffer_ptr> buf_state_stage_dev;
    // one warning per CONTEXT (not per flush): a decline is a property of the shape, so a 100-window save must not
    // print 100 identical lines -- but a second context on a second shape still gets its own
    bool state_stage_dev_warned = false;
    std::vector<std::pair<ggml_backend_t, std::array<ggml_backend_event_t, n_state_pipe_events>>> state_pipe_evs;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // The arenas of the most recently used graph topologies (llm_graph_params::allow_reuse), up to gf_res_max of them.
    // Each one keeps its graph and, through the graph, its CUDA graphs. When all are taken, the least recently used
    // arena takes the new topology. An arena for ubatches smaller than n_ubatch also gets its own scheduler, which
    // shares the compute buffers of the main one, so alternating ubatch shapes (speculative decoding, several
    // sequences) keep their graphs allocated and reuse them instead of rebuilding and re-splitting them at every
    // change. Full ubatches (prefill) use the main scheduler.
    struct gf_res_arena {
        llm_graph_result_ptr   res;
        ggml_backend_sched_ptr sched;             // created on first use, kept when the arena takes a new topology
        ggml_backend_sched_t   sched_owner = nullptr; // the top-level scheduler (active `sched`) the arena's graph belongs to
        bool                   on_main   = false; // the last graph of res was allocated in the main scheduler
        bool                   allocated = false; // res is allocated in that scheduler
        uint64_t               last_used = 0;
    };
    std::vector<gf_res_arena> gf_res_prev;
    llm_graph_result_ptr gf_res_prev_lane;   // halo-hybrid: the reuse state of the second prefill lane
    llm_graph_result_ptr gf_res_reserve;

    // each arena costs host memory and the creation of its scheduler, more of them do not give more reuse when the
    // sequences of the ubatches keep changing
    static constexpr size_t gf_res_max = 16;

    uint64_t gf_res_tick = 0;

    // the arenas get their own schedulers, false when the main scheduler pipelines consecutive ubatches over several
    // devices, or when its compute buffers cannot keep the graphs of several schedulers (-sm tensor: a reset of the meta
    // buffers frees the state of their tensors)
    bool gf_res_scheds = true;

    // the graph allocated in the main scheduler
    llm_graph_result * gf_res_prev_active = nullptr;
    llm_graph_result * gf_res_prev_active_alt = nullptr; // the reuse state of the scheduler not in `sched`
    llm_graph_result * gf_res_prev_active_lane = nullptr; // halo-hybrid: the reuse state of the second prefill lane

    // the graph of the last computed ubatch, on any scheduler
    llm_graph_result * gf_res_last = nullptr;

    // forget which graphs are allocated, after the graph results were reset
    void gf_res_invalidate();

    // DFly2 draft context: the target state that its graph reads and the inputs of the next block
    std::unique_ptr<llama_dfly_inputs> dfly_inputs;

    // checks that the context can be the target of this draft and fills dfly_inputs, throws otherwise
    void dfly_init(llama_context * target);

    // DFly2 target context: the number of attached drafts and the output rows that a block can start from
    uint32_t n_dfly = 0;

    // host copy of the output rows of one ubatch
    struct dfly_rows {
        std::vector<float> hidden;               // [n_embd, n_outputs]
        std::vector<std::vector<int32_t>> cells; // per cparams.dfly_layers [top_k, n_outputs], empty below top_k
    };

    struct dfly_output {
        std::shared_ptr<dfly_rows> rows;
        int64_t i;     // row of this output
        bool selected; // false if the output saw all the cells of its sequence
    };

    // The verifier can reject a different suffix for each sequence.
    // Keep the output rows by position until the next draft sees the rolled-back cache.
    std::map<llama_seq_id, std::map<llama_pos, dfly_output>> dfly_outputs;

    void dfly_capture(const llama_ubatch & ubatch, const llm_graph_result & res);

    // Fills row with the state that a block at pos of the sequence starts from and drops the other rows
    // of the sequence. Returns false if the cache of the sequence moved on from the captured rows.
    bool dfly_take(llama_seq_id seq_id, llama_pos pos, llama_dfly_inputs::row & row);

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_written_synced   = false;
    bool ev_h_nextn_read_recorded    = false;

    // M4-D: 2-slot ping-pong device buffer for MTP draft steps, F32 [n_embd_nextn, 2 * n_seq_max]
    ggml_context_ptr        ctx_h_nextn_draft_dev;
    ggml_backend_buffer_ptr buf_h_nextn_draft_dev;
    ggml_tensor *           h_nextn_draft_dev        = nullptr;
    ggml_backend_dev_t      h_nextn_draft_dev_dev    = nullptr;
    ggml_backend_t          h_nextn_draft_backend    = nullptr;
    bool                    h_nextn_draft_active     = false;
    int32_t                 h_nextn_draft_write_slot = 0;

    // MTP-CHAIN Phase 1: exact 0-ULP greedy device argmax mapped-memory poll state
    // One lane per CUDA/HIP stream: a single device is one lane over the whole row; `-sm tensor`
    // is one lane per simple device (each scans its own vocabulary slice of the Meta logits row).
    struct mtp_greedy_lane {
        ggml_backend_t     backend   = nullptr; // backend whose stream carries this lane's kernel
        ggml_backend_dev_t dev       = nullptr; // its device
        void * (* alloc_fn)(ggml_backend_t, void **) = nullptr;
        void   (* free_fn)(void *)                   = nullptr;
        bool   (* launch_fn)(ggml_backend_t, void *, const float *, int32_t, int32_t, uint32_t) = nullptr;
        void   (* flush_fn)(ggml_backend_t, void *)  = nullptr;
        void * handle    = nullptr;
        void * host_slot = nullptr;
        bool   launched  = false;
    };
    std::vector<mtp_greedy_lane> mtp_greedy_lanes;
    ggml_backend_dev_t      mtp_greedy_dev       = nullptr;
    uint32_t                mtp_greedy_seq       = 0;
    bool                    mtp_dev_greedy_active            = false;
    bool                    mtp_greedy_launched              = false;
    bool                    mtp_greedy_samplers_skipped      = false;
    bool                    mtp_greedy_fallback_warned       = false;
    std::vector<float>      mtp_greedy_fallback_buf;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // OPEN 2: per host-expert device, the size of the movable-boundary slab's WORK region as it stood right
    // after the last compute-reserve drop.  That is the narrow layout this workload settled on, and the
    // value the next pass compares the live region against to decide whether the wide reserve is being held
    // without need (see the drop decision in `process_ubatch`).  Only written when a backend reports a slab
    // (`ggml_backend_dev_slab_work_size` != 0), so it stays empty on non-slab backends.
    std::map<ggml_backend_dev_t, size_t> slab_narrow_boundary;
    // wip/slab-ring-region: the narrow (decode/verify) work floor was pinned before the first wide view
    // was placed, so the slab could carve the H2D staging ring for the first prefill (not only after the
    // first prefill -> decode transition).
    bool slab_narrow_pinned = false;
    // --bimodal: enter the complete-layer prefill layout on the next prepared ubatch.
    bool bimodal_enter_pending = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // keep only the last graph allocated, in the main scheduler: less host memory, but a rebuild at each change of the
    // ubatch shape
    // env: LLAMA_GRAPH_ARENAS_DISABLE
    bool graph_arenas_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};

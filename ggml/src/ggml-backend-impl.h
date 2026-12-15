#pragma once

// ggml-backend internal header

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    #define GGML_BACKEND_API_VERSION 3

    // The largest host-resident tensor a backend may upload ASYNCHRONOUSLY from the caller's live pointer: the
    // backend must snapshot such a copy through its own stable staging memory (the CUDA backend's pinned upload
    // ring) so the copy engine reads the snapshot, not memory the caller may rewrite as soon as the call returns.
    // Above this size a backend copies in place, so a caller that does rewrite the source -- the scheduler with a
    // CPU split's output, i.e. the token embeddings -- must not use the asynchronous path at all.  The CUDA
    // backend defines its ring limit from this value (ggml-cuda.cu, block 10), so the two cannot drift: a backend
    // that raises its ring limit raises the scheduler's gate with it.
    #define GGML_BACKEND_ASYNC_SNAPSHOT_MAX (1u << 20)

    //
    // Backend buffer type
    //

    struct ggml_backend_buffer_type_i {
        const char *          (*get_name)        (ggml_backend_buffer_type_t buft);
        // allocate a buffer of this type
        ggml_backend_buffer_t (*alloc_buffer)    (ggml_backend_buffer_type_t buft, size_t size);
        // (optional) allocate tensors from a list into a buffer of this type (defaults to alloc_buffer + linear allocator)
        ggml_backend_buffer_t (*alloc_buffer_n)  (ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
        // tensor alignment
        size_t                (*get_alignment)   (ggml_backend_buffer_type_t buft);
        // (optional) max buffer size that can be allocated (defaults to SIZE_MAX)
        size_t                (*get_max_size)    (ggml_backend_buffer_type_t buft);
        // (optional) data size needed to allocate the tensor, including padding (defaults to ggml_nbytes)
        size_t                (*get_alloc_size)  (ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
        // (optional) total data size needed to allocate the given tensors, including padding and splitting (defaults to per-tensor get_alloc_size)
        size_t                (*get_alloc_size_n)(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
        // (optional) check if tensor data is in host memory and uses standard ggml tensor layout (defaults to false)
        bool                  (*is_host)         (ggml_backend_buffer_type_t buft);
        // (optional) APPENDED, so the positional iface initializers elsewhere in the tree stay valid and
        // every backend that does not set it is zero-initialized: extra slack, in percent, added to each
        // COMPUTE buffer allocation (defaults to 0 = no size change at all).  The graph allocator sizes
        // the compute buffer from a *measure* graph, but a runtime graph can have a different live-tensor
        // set and need a little more; growing it is a free-then-allocate-larger, so it needs a contiguous
        // block BIGGER than the one just released, which fails once free VRAM belongs to a low-priority
        // cache.  A backend that can be that tight opts in so the slack is taken while memory is plentiful.
        size_t                (*get_compute_margin_pct)(ggml_backend_buffer_type_t buft);
        // (optional) APPENDED like the field above.  Allocate a buffer knowing how it will be used, so a
        // backend can pick a different allocator for the COMPUTE buffer than for model weights.  The
        // graph allocator is the only caller and it always knows the usage.  Defaults to alloc_buffer.
        ggml_backend_buffer_t (*alloc_buffer_usage)(ggml_backend_buffer_type_t buft, size_t size, enum ggml_backend_buffer_usage usage);
        // (optional) APPENDED.  Uniform chunk size, in bytes, for the COMPUTE buffer, 0 = unset.  When set
        // the graph allocator rounds each compute-buffer allocation up to whole chunks and adds ONE spare
        // chunk, so a later graph whose layout grows within that chunk does not trigger a
        // free-then-allocate-larger -- the re-alloc only fires when the layout crosses the next chunk
        // high-water mark.  That makes the dangerous free/alloc (and any arena yield it causes) rare
        // instead of per-ubatch, and the spare chunk doubles as the over-read guard at the buffer's end.
        // When 0, `get_compute_margin_pct` still applies.
        size_t                (*get_compute_chunk_bytes)(ggml_backend_buffer_type_t buft);
    };

    struct ggml_backend_buffer_type {
        struct ggml_backend_buffer_type_i  iface;
        ggml_backend_dev_t device;
        void * context;
    };

    // [TAG_ALLOC_SIZE_EXPAND]
    // returns true for ops that may require additional memory for fleeting data on some backends,
    // i.e. the backend buffer type's get_alloc_size may return more than ggml_nbytes for the output tensor
    GGML_API bool ggml_op_alloc_size_may_expand(enum ggml_op op);

    //
    // Backend buffer
    //

    // TODO: remove `set_tensor`, `get_tensor`, `set_tensor_2d`, `get_tensor_2d` and `cpy_tensor` from the buffer interface
    //       they are superseded by the `set_tensor_n`, `get_tensor_n`, `cpy_tensor_n` interface
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30881#discussion_r4400299490
    struct ggml_backend_buffer_i {
        // (optional) free the buffer
        void         (*free_buffer)  (ggml_backend_buffer_t buffer);
        // base address of the buffer
        void *       (*get_base)     (ggml_backend_buffer_t buffer);
        // (optional) initialize a tensor in the buffer (eg. add tensor extras)
        enum ggml_status (*init_tensor)(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor);
        // (optional) fill tensor data with a value, ggml_backend_tensor_memset falls back to set_tensor
        void         (*memset_tensor)(ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor,     uint8_t value, size_t offset, size_t size);
        // tensor data access
        void         (*set_tensor)   (ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
        void         (*get_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
        // (optional) 2d data copies
        void         (*set_tensor_2d)(ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        void         (*get_tensor_2d)(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

        // (optional) tensor copy: dst is in the buffer, src may be in any buffer, including buffers from a different backend (return false if not supported)
        bool         (*cpy_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst);
        // clear the entire buffer
        void         (*clear)        (ggml_backend_buffer_t buffer, uint8_t value);
        // (optional) reset any internal state due to tensor initialization, such as tensor extras
        void         (*reset)        (ggml_backend_buffer_t buffer);
        // (optional) batched tensor data copies
        void         (*set_tensor_n) (ggml_backend_buffer_t buffer,       struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
        void         (*get_tensor_n) (ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors,       void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
        // (optional) batched tensor copies: returns true if all copies were performed, false if unsupported and no copies were performed
        bool         (*cpy_tensor_n) (ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors);
        // (optional) the split plan of a window (see ggml_backend_buffer_get_tensor_split_plan in ggml-backend.h):
        // the row-block copies this buffer issues for (tensor, offset, size), one piece per copy.  A buffer that
        // leaves it NULL is read as one whole-window copy, so this is append-only and every existing backend keeps
        // its behaviour.  FIRST use: wip/state-stage-per-device, where the state path rewrites each piece's
        // destination into a region the issuing device owns (so the copy is tight) and splices afterwards.
        bool         (*get_tensor_split_plan)(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,
                                              size_t offset, size_t size, struct ggml_backend_split_piece * pieces, size_t * n_pieces);
    };

    struct ggml_backend_buffer {
        struct ggml_backend_buffer_i  iface;
        ggml_backend_buffer_type_t    buft;
        void * context;
        size_t size;
        enum ggml_backend_buffer_usage usage;
    };

    GGML_API ggml_backend_buffer_t ggml_backend_buffer_init(
                   ggml_backend_buffer_type_t buft,
            struct ggml_backend_buffer_i      iface,
                   void *                     context,
                   size_t                     size);

    // do not use directly, use ggml_backend_tensor_copy instead
    GGML_API bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst);

    // multi-buffer
    // buffer that contains a collection of buffers
    GGML_API ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers);
    GGML_API bool                  ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer);
    GGML_API void                  ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);
    GGML_API void                  ggml_backend_meta_buffer_set_usage (ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);

    //
    // Backend (meta)
    //

    GGML_API bool ggml_backend_is_meta       (ggml_backend_t backend);
    GGML_API bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf);
    GGML_API bool ggml_backend_buft_is_meta  (ggml_backend_buffer_type_t buft);
    // Optional per-buffer-type compute-buffer slack in percent; 0 when the buffer type does not opt in.
    GGML_API size_t ggml_backend_buft_get_compute_margin_pct(ggml_backend_buffer_type_t buft);
    // Allocate a buffer for the given usage; falls back to alloc_buffer when the type does not care.
    GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_usage(ggml_backend_buffer_type_t buft, size_t size, enum ggml_backend_buffer_usage usage);
    // Optional uniform COMPUTE-buffer chunk size in bytes; 0 when the type does not opt in.
    GGML_API size_t ggml_backend_buft_get_compute_chunk_bytes(ggml_backend_buffer_type_t buft);

    GGML_API size_t         ggml_backend_meta_n_backends    (ggml_backend_t meta_backend);
    GGML_API ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index);
    // One device's own slice of a meta tensor, as the backend builds it.  The pointer belongs to the meta buffer's
    // per-(tensor, device) container and stays valid while the tensor's split state does; callers outside the meta
    // backend must treat it as READ-ONLY (the meta backend itself writes through it).  It exists so a test can
    // address a device's slice directly and compare a split plan against the bytes that are really there
    // (tests/test-backend-meta-plan.cpp); the state path reads slices through the plan, not through this.
    GGML_API struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index);

    //
    // Backend (stream)
    //

    // passed to graph_optimize so the backend can add allocation dependencies:
    // if the backend executes parts of the graph out of order (e.g. on concurrent streams),
    // it must keep the affected tensors allocated until a node where execution is known to have joined
    struct ggml_backend_graph_optimize_params {
        // keep `tensor` allocated at least until `until` (a node of the same graph) has been computed
        // can be called multiple times for the same tensor: the longest lifetime applies
        void (*add_alloc_dep)(void * user_data, struct ggml_tensor * tensor, struct ggml_tensor * until);

        // reserve `nbytes` of memory in the compute buffer of the backend, e.g. for data that several nodes share
        // the memory is reserved from before `first` is computed until `last` has been computed: outside of that range the
        // allocator can give it to other tensors, so its contents do not carry over between evaluations of the graph
        // `first` and `last` are nodes of the same graph, and `last` must not come before `first` in the optimized graph
        // returns a 1-d GGML_TYPE_I8 tensor that is not a node of the graph, its data is set when the graph is allocated
        // the backend can keep references to the tensor itself until the scheduler splits the next graph
        struct ggml_tensor * (*add_scratch)(void * user_data, size_t nbytes, struct ggml_tensor * first, struct ggml_tensor * last);

        void * user_data;
        // the scheduler will run the graph in sub-graphs split at every eval-callback node, so a
        // backend optimisation that relies on state living for one whole compute (e.g. eliding a
        // producer's F32 output and re-reading it from a per-graph cache) must stand down
        bool has_eval_callback;
        // the *whole* scheduled graph.  graph_optimize is called per split, but a consumer of a
        // tensor may live in another split (the per-compute activation cache does not span splits),
        // so a backend optimisation that elides a producer's output must consult the whole graph to
        // find every consumer.  NULL means the graph is not split (full_graph == the split graph).
        const struct ggml_cgraph * full_graph;
        // Two-pass mode used by the meta (tensor-split) backend.  The meta owns the whole graph, so
        // the scheduler never calls a child backend's graph_optimize; the meta forwards it twice
        // instead -- once over the whole graph before allocation (alloc-deps only) and once per
        // per-device subgraph of simple tensors after allocation (markings only), because the marks
        // must be keyed by the tensor pointers the child's compute actually sees.  Both default to
        // false (the single-backend scheduler runs the complete pass in one call).
        bool marks_only;
        bool allocs_only;
    };

    // wip/fix-gemma-4 (TODO #77/C): one device's view of a FUSED (multi-segment) routed expert table.
    // The device's expert slot is the CONCATENATION of `len[0..n-1]` byte ranges of one host expert
    // blob, taken at `src_off[k]` (gemma4 `ffn_gate_up_exps` under `-sm tensor`, whose slot is
    // `[gate_slice | up_slice]`).  A backend that cannot express such a table leaves `n == 0`, and the
    // historical single-slice geometry (`slice_off`, `split_axis`) describes it instead.
    #define GGML_BACKEND_MOE_MAX_SLICES 8
    struct ggml_backend_moe_slice {
        size_t src_off;   // byte offset inside one host expert blob
        size_t len;       // byte length in the device expert slot (slices are concatenated in order)
    };

    struct ggml_backend_i {
        const char * (*get_name)(ggml_backend_t backend);

        void (*free)(ggml_backend_t backend);

        // (optional) asynchronous tensor data access
        void (*set_tensor_async)   (ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
        void (*get_tensor_async)   (ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
        void (*set_tensor_2d_async)(ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        void (*get_tensor_2d_async)(ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        bool (*cpy_tensor_async)(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst);

        // (optional) complete all pending operations (required if the backend supports async operations)
        void (*synchronize)(ggml_backend_t backend);

        // (optional) graph plans (not used currently)
        // compute graph with a plan
        ggml_backend_graph_plan_t (*graph_plan_create) (ggml_backend_t backend, const struct ggml_cgraph * cgraph);
        void                      (*graph_plan_free)   (ggml_backend_t backend, ggml_backend_graph_plan_t plan);
        // update the plan with a new graph - this should be faster than creating a new plan when the graph has the same topology
        void                      (*graph_plan_update) (ggml_backend_t backend, ggml_backend_graph_plan_t plan, const struct ggml_cgraph * cgraph);
        // compute the graph with the plan
        enum ggml_status          (*graph_plan_compute)(ggml_backend_t backend, ggml_backend_graph_plan_t plan);

        // compute graph (always async if supported by the backend)
        enum ggml_status          (*graph_compute)     (ggml_backend_t backend, struct ggml_cgraph * cgraph);

        // (optional) event synchronization
        // record an event on this stream
        void (*event_record)(ggml_backend_t backend, ggml_backend_event_t event);
        // wait for an event on on a different stream
        void (*event_wait)  (ggml_backend_t backend, ggml_backend_event_t event);

        // (optional) op-offload H2D staging (issue #50 WIP): overlap a whole-tensor host->device
        // weight upload with the previous split's compute.  `stage_buffer` returns a device buffer of
        // at least `size` bytes for ring `slot` (NULL on allocation failure); `stage_upload` issues the
        // host->device copy into `dst` on the backend's auxiliary copy stream, zeroes `tail_zero`
        // trailing row-padding bytes `[size, size + tail_zero)` on that same stream when non-zero
        // (so in-place consumers such as `moe_cache_pass_view` never over-read stale slot bytes), and
        // records `ev` there; `stage_wait` makes that copy stream wait for `ev` (recorded on the main
        // stream); `stage_d2d` copies the staged bytes to their destination on the main stream.  A
        // backend that does not implement these leaves all four NULL and the scheduler keeps the
        // in-order copy path.
        void * (*stage_buffer)(ggml_backend_t backend, int slot, size_t size);
        void   (*stage_upload)(ggml_backend_t backend, void * dst, const void * data, size_t size, size_t tail_zero, ggml_backend_event_t ev);
        // (optional) like `stage_upload`, but for a split upload whose device slice is strided in the
        // source weight: the device owns `n_copies` blocks of `width` bytes, `stride_src` apart, starting
        // `offset` bytes into the contiguous host source `src`.  The implementation assembles the compacted
        // slice into ring `slot` (a host gather for a small `n_copies`, else a whole-range H2D plus a device
        // 2-D compaction), zeroes `tail_zero` trailing row-padding bytes `[width * n_copies, width * n_copies
        // + tail_zero)` on the copy stream when non-zero, and records `ev` on the copy stream.  Returns false
        // if it cannot stage.
        // `src_pinned` is true when `src` is device-accessible pinned host memory (a GPU host buffer, not
        // the pageable model mmap), which lets a backend copy the strided slice directly with a 2-D H2D
        // instead of staging the whole contiguous range.
        bool   (*stage_gather)(ggml_backend_t backend, int slot, const void * src, size_t offset, size_t width, size_t stride_src, size_t n_copies, size_t tail_zero, ggml_backend_event_t ev, bool src_pinned);
        void   (*stage_wait)  (ggml_backend_t backend, ggml_backend_event_t ev);
        void   (*stage_d2d)   (ggml_backend_t backend, void * dst, const void * src, size_t size);
        // (optional) measured H2D bandwidth in GB/s (one-off calibration, cached); 0 if unknown.  The
        // scheduler uses it to pick the staging gate (a narrow link needs a wider batch).
        float  (*stage_h2d_gbps)(ggml_backend_t backend);

        // (optional) op-offload H2D staging owned by the split's backend.  The four hooks above
        // assume one destination and a device event on the split backend's device; under `-sm tensor`
        // neither exists -- one logical upload is spliced across N devices, and the split's consumers
        // read per-device "simple" tensors rather than the split tensor's `data`, so a redirect of
        // that pointer can never reach the op.  Such a backend stages the input itself instead: it is
        // called with the source `input` (a host weight) and the split input `input_cpy`, lands each
        // device's chunk in that device's own ring, and returns true; the scheduler then skips its own
        // copy path for this input.  Only consulted when the staging gate is open (the backend must
        // implement `stage_h2d_gbps` so the gate is calibrated, and must advertise this hook so the
        // scheduler does not report staging as unsupported).
        bool   (*stage_input)(ggml_backend_t backend, struct ggml_tensor * input, struct ggml_tensor * input_cpy);

        // (optional) sort/optimize the nodes in the graph
        void                      (*graph_optimize)    (ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params);

        // (optional) MoE expert cache (wip/moe-expert-cache): called by the scheduler when a
        // host-resident `MUL_MAT_ID` weight is about to be uploaded, with the *host master*
        // (`weight`), the scheduler's redirected device tensor the op will read (`weight_cpy`),
        // and a contiguous host copy of the routing (`ids`, `n_used x n_tok` int32).  This is the
        // only place both the master and the routing are available: the op-offload redirect makes
        // the op's `src0->data` point at `weight_cpy`.  Lets the backend drive its residency
        // policy, fill its own compact slots from the true master, and stage the slot-remapped
        // ids.  Returns true when it took the input over, in which case the scheduler skips its
        // own expert copy and the op reads the compact arena (via `moe_cache_get_table`).  A
        // backend that does not implement it leaves it NULL and the scheduler is unchanged.
        //
        // `slice_off`/`split_axis` describe the device's slice of the host master under `-sm tensor`
        // (wip/moe-expert-cache Phase 3): `split_axis` is the axis the master is split on (0/1, or -1
        // for an unsplit whole-expert table) and `slice_off` is the byte offset of this device's slice
        // inside one host expert blob.  When the split backend is the Meta backend it does not
        // implement the policy itself; it computes these per device from the meta split state and
        // forwards to each simple backend's hook with that device's simple tensor as `weight_cpy`.
        //
        // `slices`/`n_slices` supersede that geometry for a FUSED table whose device slot is several
        // ranges of the host expert (see `ggml_backend_moe_slice`); `n_slices == 0` means "use
        // `slice_off`/`split_axis`".  The Meta backend builds the list per device.
        bool (*moe_cache_update)(ggml_backend_t backend, const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy, const int32_t * ids, int64_t n_used, int64_t n_tok, size_t ids_nb0, size_t ids_nb1, size_t slice_off, int split_axis, const struct ggml_backend_moe_slice * slices, int n_slices);

        // wip/moe-expert-cache (session 7) identity fast path.  Return true iff this expert input is
        // cache-managed and the consumer can read the arena WITHOUT the host routing (an identity table:
        // slot == expert, raw ids).  The scheduler calls this BEFORE the ids readback; a true lets it
        // skip the readback, the full device synchronize it forces, the used-expert pruning and the
        // copy.  The Meta backend forwards to each simple backend and returns true only if every device
        // took over.
        bool (*moe_cache_take_over)(ggml_backend_t backend, const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy, int64_t n_tok);

        // wip/moe-expert-cache (B2): device-side host-weight expert gather for an offloaded `MUL_MAT_ID`
        // prefill.  Copy only the routed experts from the host master (`weight`) into the device tensor
        // the op reads (`weight_cpy`), reading the routing (`ids`, device, strided) on the device.  Lets
        // the scheduler skip the per-op ids readback + full device synchronize it forces.  `slice_off`/
        // `split_axis` are the per-device slice geometry (0/-1 for an unsplit table).  The Meta backend
        // forwards to each simple backend and returns true only if every device took it.
        // MoE expert cache: the widest routed `MUL_MAT_ID` batch (in tokens) this backend's cache takes over
        // (its decode/verify band).  The scheduler keys its band decisions (the take-over before the ids
        // readback, the per-layer split grouping and rebalance) off it.  NULL = the historical 8.
        int64_t (*moe_cache_band)(ggml_backend_t backend);
        bool (*moe_cache_gather)(ggml_backend_t backend, const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy, const struct ggml_tensor * ids, size_t slice_off, int split_axis);
        // Sync-free decode device remap (GGML_MOE_DEVREMAP): the backend turns the device routing `ids` into slot ids
        // itself, so the scheduler skips the ids readback and its synchronize.  The residency policy runs one call late
        // on the previous call's routing.  check_only: report, change nothing.  Like `moe_cache_update` the Meta backend
        // forwards it to each simple backend, with that device's simple tensors, so a tensor split gets the map too
        // (TODO #269); the per-device cold-id encoding comes from the per-device table.  Appended at the END of the
        // struct, so the other backends' positional initializers stay valid (NULL).
        bool (*moe_cache_remap)(ggml_backend_t backend, const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy, const struct ggml_tensor * ids, bool check_only);
        // wip/host-pool-speed (#131): is this routed expert table served by the bounded pinned host POOL
        // (`--host-experts pool`) rather than by a pinned master?  A pool-backed table's whole-table
        // STAGING is the slow path at every width (its source is the pageable model mapping plus the pool
        // alias), while the device gather resolves it from the two pinned tiers on the device, so the
        // scheduler sends a pool-backed table to the gather unconditionally.  A pinned master keeps the
        // staging path (the gather costs it ~47 % prefill at two devices, `wip/host-pool-speed` §18.2).
        // Answers per (table, device); NULL = unknown/false.
        bool (*moe_cache_pool_backed)(ggml_backend_t backend, const struct ggml_tensor * weight);

        // (optional) r220: `cpy_tensor_async` WITHOUT the internal destination-stream wait.  The copy is issued
        // on the SOURCE stream and `ev` (a caller-owned event) is recorded there right behind it; the caller
        // orders the consumer itself with `ggml_backend_event_wait(dst, ev)`.  Why this exists: a queued
        // `hipStreamWaitEvent` resolves against the LATEST record of its event at execution time, so the
        // per-device shared `copy_event` that `cpy_tensor_async` re-records rebinds the waits of copies that
        // are still queued and serializes independent cross-backend copies against each other (measured by
        // @slavap on a two-lane prefill: ~0 % overlap until each copy got its own event, PR #268).  With one
        // event per copy no wait is ever re-bound.  APPENDED at the very end, so the other backends' positional
        // initializers stay valid (NULL); a backend that does not implement it keeps `cpy_tensor_async`.
        bool (*cpy_tensor_async_nowait)(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst, ggml_backend_event_t ev);

        // MoE expert cache: TRUE while the cache is ENABLED on this backend, host expert tables are
        // expected on it, and the arena has not armed yet.  The scheduler reads it ONCE per graph execution
        // to decide whether to run a registration pre-pass (`moe_cache_register` below) over every split
        // before the first one computes.  Without that pre-pass the cache only learns a table from a
        // per-op hook, and a workload whose FIRST pass is wide (llama-bench `-p`, llama-perplexity, the
        // embedding tools: no <=8-token warmup) never arms the arena at all -- it then streams the ENTIRE
        // host expert set over the link on every ubatch (measured 35B-A3B Q8_0, `-ncmoe 48`, 1 GPU,
        // `-ub 512`: 438 t/s against 1194 with the arena armed); under `-sm tensor` it never arms even with
        // a warmup, because the Meta update hook declines every prefill width.
        // NULL, or false for a device with no host expert tables (dense models, `-ncmoe 0`), leaves the
        // scheduler untouched.  APPENDED so the other backends' positional initializers stay valid (NULL).
        bool (*moe_cache_pending)(ggml_backend_t backend);

        // MoE expert cache: geometry-only registration of a routed host-expert table (no routing needed,
        // idempotent).  `slice_off`/`split_axis`/`slices` are THIS device's slice geometry (0/-1/NULL for
        // an unsplit table); the Meta backend derives them per device from its split state and forwards, so
        // a tensor split registers each device's slice exactly as its update hook would.  The cache primes
        // the table and arms the arena as soon as the expected table set is complete.
        bool (*moe_cache_register)(ggml_backend_t backend, const struct ggml_tensor * weight,
                                   const struct ggml_tensor * weight_cpy, size_t slice_off, int split_axis,
                                   const struct ggml_backend_moe_slice * slices, int n_slices);

        // MoE expert cache: will the scheduler's take-over serve THIS routed host-expert input IN PLACE at
        // the width now being copied (TODO #133)?  An identity (fully resident) table's arena holds every
        // expert at its own index, so above the decode band the op can read it directly instead of the
        // scheduler staging the whole table into a ring slot and D2D-ing it into `input_cpy` -- measured on
        // three RDNA4 GPUs, 35B-A3B Q8_0 `-ncmoe 48 -ub 2048`, `-sm tensor`: 1489.6 -> 3.8 k t/s prefill.
        // Side-effect free (unlike `moe_cache_take_over`, which publishes the alias and bumps the cache's
        // write sequence, and which `moe_cache_stage_table` reads to decide whether its snapshot is stale),
        // so staging can consult it before it plans a split.  True implies the take-over in the input loop
        // below will succeed.  NULL = never in place.  APPENDED at the very end.
        bool (*moe_cache_in_place)(ggml_backend_t backend, const struct ggml_tensor * weight,
                                   const struct ggml_tensor * weight_cpy, int64_t n_tok);

        // MoE expert cache (wip/apu-expert-gtt P5): PREFILL STREAMING.  Fill the split-input copy (`weight_cpy`)
        // for a PREFILL-band routed op with the used experts of THIS ubatch, streaming only what is not already
        // resident: a D2D for every used expert the backend's own store holds, and one COALESCED storage read per
        // run of the rest.  `used` is the scheduler's own used-expert bitset of `n_expert` bits -- the SAME set
        // its used-expert copy below would copy -- so this hook never re-reads the routing and can never disagree
        // with the copy it replaces (`n_tok` is the ubatch width, for the backend's band decision).  Returns true
        // when `weight_cpy` now holds every used expert, in which case the caller MUST skip its own copy; false
        // declines (or failed part-way), and the caller's copy then overwrites the destination exactly as before
        // -- so an unimplemented, declining or failing hook can only be slower, never wrong.  APPENDED so the
        // other backends' positional initializers stay valid (NULL).
        bool (*moe_cache_prefill_stream)(ggml_backend_t backend, const struct ggml_tensor * weight,
                                         const struct ggml_tensor * weight_cpy, const void * used,
                                         int64_t n_expert, int64_t n_tok);

        // wip/flash-next-prefill: release a staging slot's memory back to where it came from (the slab's transient
        // wide band, the slab's reserved transport region, or the allocator).  The scheduler calls it at the
        // prefill -> decode transition -- a graph with no host-weight staging at all -- so the pipeline buffers hand
        // their VRAM back to the slab, and therefore to the ARENA, for decode-only operation.  APPENDED so the other
        // backends' positional initializers stay valid (NULL = the backend keeps its slots).
        void (*stage_release)(ggml_backend_t backend, int slot);

        // (optional) wip/flash-next-prefill: how much of this backend's host-resident expert set the device could
        // actually KEEP (`covered` = slots the arena/cache can hold, `host` = one copy of the set), in bytes.  The
        // transport selector needs one number: the bytes the device gather would have to pull over the link per
        // prefill ubatch, `(host - covered)`.  It is the same figure the MoE census prints as "resident <x> MiB
        // total" against the host set.  A backend that never caches reports covered = 0 (a pinned master: every
        // byte is a host read, so the staging path wins).  NULL = unknown, and the selector keeps the gather.
        //
        // `gather_read` (issue #368) is the CUMULATIVE host bytes the device gather has actually moved, so a caller
        // snapshots it and takes deltas for the per-ubatch read.  It is the MEASUREMENT the coverage model above can
        // only guess at: coverage is the capacity the arena keeps, while what the gather moves is what the routing
        // misses, and on a shape whose routing is concentrated the two differ by an order of magnitude.
        // APPENDED (not grouped with the other `moe_cache_*` hooks, where it belongs by name) because this struct's
        // positional initializers are the ABI contract: a member inserted in the MIDDLE silently shifts every row
        // after it in a backend that does not list it, and `ggml_backend_cpu_i` / `ggml_backend_rpc_interface` do
        // not.
        void (*moe_cache_residency)(ggml_backend_t backend, int64_t * covered, int64_t * host,
                                    int64_t * gather_read);

        // MoE expert cache (TODO #388): IN-PLACE consume of a STAGED host-expert table.  A transport that lands
        // each device's whole slice of a table in a ring slot (`stage_input`, the Meta backend under a
        // `-sm tensor` split) has to copy that slot into the split input before the consumer runs, because the
        // consuming routed op does not read the tensor's `data` -- it resolves the table through this cache,
        // which indexes the arena.  This hook lets the cache serve the SLOT instead: `slot` holds this device's
        // whole table slice in the table's own layout (expert `e` at `e * expert_bytes`, i.e. the arena's
        // identity geometry), so serving it is one base pointer and the copy disappears.
        //   returns  1 = registered (`slot` != NULL): the consumer serves this table from the slot for the
        //                 current graph execution, so the caller need not copy it anywhere;
        //            0 = not a cache table -- the op reads whatever the caller points the tensor at, so the
        //                 caller may consume the slot in place itself (also the answer for a `slot` == NULL
        //                 clear that found no table);
        //           -1 = the cache owns this table but `size` is not this device's whole slice in that geometry
        //                 (fused multi-range slots, a table whose slot count is not the expert count): the
        //                 caller MUST copy, exactly as before.
        // Lifetime: ONE graph execution -- register before the consuming graph is launched and clear with
        // `slot` == NULL once its launches are queued (the ring slot is only recycled after that).  A captured
        // graph bakes the address it resolves, which is why this is only reached below the staging width gate.
        // APPENDED at the very end, so the other backends' positional initializers stay valid (NULL).
        int (*moe_cache_pass_view)(ggml_backend_t backend, const struct ggml_tensor * weight,
                                   const struct ggml_tensor * weight_cpy, void * slot, size_t size);

        // MoE expert cache (GGML_SCHED_MOE_IDENTITY_NOSPLIT, default on; =0 disables): may the scheduler leave this
        // decode-band routed host weight OUT of its split inputs altogether -- no input_cpy, no per-layer split
        // boundary -- because the backend serves the op from an identity arena that reads the raw routing ids?
        // Side-effect free, like moe_cache_in_place.  A simple (non-Meta) CUDA backend answers for the whole table
        // (the geometry arguments are zero/-1/NULL); the Meta backend answers all-or-nothing across its devices,
        // deriving each device's slice geometry and passing it down: `expert_bytes`/`slice_off`/`split_axis`/
        // `host_pitch`/`slices` describe THIS device's slice of the host master (0/-1/NULL for the whole table).
        // Fused slice lists (`n_slices > 0`) are declined by the Meta hook unless explicitly supported.  False or
        // NULL = keep the normal split input copy.  The scheduler re-asks this before every compute of a collapsed
        // graph (the answer can change when an arena is released or stood down) and, on a false answer, keeps the
        // host master as src0 and renews the split graph uids so a captured graph is not replayed; the backend's
        // routed-op dispatch then stages the table per op.
        // APPENDED at the very end, so the other backends' positional initializers stay valid (NULL).
        bool (*moe_cache_identity_nosplit)(ggml_backend_t backend, const struct ggml_tensor * weight, int64_t n_tok,
                                           size_t expert_bytes, size_t slice_off, int split_axis, size_t host_pitch,
                                           const struct ggml_backend_moe_slice * slices, int n_slices);

        // Optional full-Meta-split compute scope (enter=true before subgraphs/allreduces, enter=false after).
        void (*moe_cache_split_scope)(ggml_backend_t backend, bool enter);

        // (optional) APPENDED: will this `set_tensor_async` call have copied the caller's host source into
        // backend-owned stable staging BEFORE it returns (snapshot at issue)?  A true answer lets the
        // scheduler skip the conservative split-backend synchronize for a copied host input: the caller may
        // overwrite the source as soon as the call returns.  NULL / false = the conservative reading (the
        // source stays live until the queued copy completes, so the scheduler drains the split backend).
        bool (*set_tensor_async_snapshots)(ggml_backend_t backend, const struct ggml_tensor * tensor,
                                           const void * data, size_t size);
    };


    struct ggml_backend {
        ggml_guid_t guid;
        struct ggml_backend_i iface;
        ggml_backend_dev_t device;
        void * context;
    };

    struct ggml_backend_event {
        struct ggml_backend_device * device;
        void * context;
    };

    //
    // Backend device
    //

    // Note: if additional properties are needed, we should add a struct with all of them
    //       the current functions to obtain the properties can remain, since they are more convenient for often used properties
    struct ggml_backend_device_i {
        // device name: short identifier for this device, such as "CPU" or "CUDA0"
        const char * (*get_name)(ggml_backend_dev_t dev);

        // device description: short informative description of the device, could be the model name
        const char * (*get_description)(ggml_backend_dev_t dev);

        // device memory in bytes: 0 bytes to indicate no memory to report
        void         (*get_memory)(ggml_backend_dev_t dev, size_t * free, size_t * total);

        // device type
        enum ggml_backend_dev_type (*get_type)(ggml_backend_dev_t dev);

        // device properties
        void (*get_props)(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props);

        // backend (stream) initialization
        ggml_backend_t (*init_backend)(ggml_backend_dev_t dev, const char * params);

        // preferred buffer type
        ggml_backend_buffer_type_t (*get_buffer_type)(ggml_backend_dev_t dev);

        // (optional) host buffer type (in system memory, typically this is a pinned memory buffer for faster transfers between host and device)
        ggml_backend_buffer_type_t (*get_host_buffer_type)(ggml_backend_dev_t dev);

        // (optional) buffer from pointer: create a buffer from a host pointer (useful for memory mapped models and importing data from other libraries)
        ggml_backend_buffer_t (*buffer_from_host_ptr)(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size);

        // check if the backend can compute an operation
        bool (*supports_op)(ggml_backend_dev_t dev, const struct ggml_tensor * op);

        // check if the backend can use tensors allocated in a buffer type
        bool (*supports_buft)(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft);

        // (optional) check if the backend wants to run an operation, even if the weights are allocated in an incompatible buffer
        // these should be expensive operations that may benefit from running on this backend instead of the CPU backend
        bool (*offload_op)(ggml_backend_dev_t dev, const struct ggml_tensor * op);

        // (optional) event synchronization
        ggml_backend_event_t (*event_new)         (ggml_backend_dev_t dev);
        void                 (*event_free)        (ggml_backend_dev_t dev, ggml_backend_event_t event);
        void                 (*event_synchronize) (ggml_backend_dev_t dev, ggml_backend_event_t event);

        // (optional) MoE expert cache early auto-sizing (wip/moe-cache-autosize): called once by the
        // model layer after the target context's memory is allocated and before an auxiliary (MTP draft)
        // context is created, with the bytes of host-resident expert weights on this device.  Lets a
        // backend make its auto-enable / floor decision before an auxiliary context is sized for a cache
        // that will never serve it (measured ~3.5x slower under MTP).
        bool (*moe_cache_preflight)(ggml_backend_dev_t dev, size_t host_expert_bytes, size_t aux_reserve_bytes, size_t max_host_table_bytes);

        // (optional) MoE expert cache: hold `bytes` of the free VRAM for the post-prefill compute
        // layout, so the auto-sized arena does not take the space a later compute growth needs.
        // WIP r42 (TODO #42).
        void (*moe_cache_set_reserve)(ggml_backend_dev_t dev, size_t bytes);

        // (optional) MoE expert cache: aggregate the arena's cumulative hit/miss counters (WIP r42,
        // per-turn logging).  Returns false when the cache is disabled.
        bool (*moe_cache_stats)(ggml_backend_dev_t dev, int64_t * hits, int64_t * misses, int64_t * arena_bytes);

        // (optional) OPEN 2 (TODO #42): re-arm the expert-cache arena after a compute-buffer DROP returned
        // the VRAM.  Called at the prefill -> decode transition, after the wide compute layout has been
        // released and the narrow one re-reserved, so the stood-down tables can be re-allocated (the
        // survivors were never freed).  Returns true when anything was re-armed.  Appended like the
        // fields above, so every backend that does not set it is zero-initialized.
        bool (*moe_cache_rearm)(ggml_backend_dev_t dev);

        // (optional) OPEN 2 (TODO #42): the size of this device's movable-boundary slab WORK region
        // (0 when the device has no slab).  The reserve is sized for the WIDEST graph the parameters
        // allow and the work region holds it until a drop releases it; this lets the context tell whether
        // the live region is still wider than the narrow layout the workload actually settled on, so the
        // reserve can follow the workload instead of a worst case.  Appended like the fields above, so
        // every backend that does not set it is zero-initialized.
        size_t (*slab_work_size)(ggml_backend_dev_t dev);

        // (optional) wip/fit-slab-accounting: the VRAM this device's allocator must keep free OUTSIDE the
        // movable-boundary slab (0 when there is nothing the slab cannot serve).  `--fit` reserves it as a
        // hard floor: a thin headroom corrupts, because hipBLASLt's Tensile code objects and workspace are
        // allocated from real free VRAM.  Appended like the fields above, so every backend that does not
        // set it is zero-initialized.
        size_t (*slab_headroom_bytes)(ggml_backend_dev_t dev);

        // (optional) wip/slab-ring-region: arm/disarm the allocator's reserved transport region (the staging
        // pipeline's buffers).  Armed during prefill (the region is not the arena's), disarmed at the prefill ->
        // decode transition (returned to the arena, so a decode-only stretch gets the VRAM back).  Appended like
        // the fields above, so every backend that does not set it is zero-initialized.
        void (*slab_stage_set)(ggml_backend_dev_t dev, bool arm);

        // (optional) wip/slab-ring-region: pin the always-resident narrow (decode/verify) work size, so
        // the allocator can place the transport region above it.  Appended like the fields above.
        void (*slab_narrow_floor)(ggml_backend_dev_t dev, size_t bytes);

        // (optional) wip/first-prefill-latency: reserve the wide (prefill) work region before the MoE
        // cache sizes its arena, so the load-time arena is placed above the first wide prefill's region.
        // Appended like the fields above, so backends that do not set it are zero-initialized.
        void (*slab_reserve_wide)(ggml_backend_dev_t dev, size_t bytes);

        // (optional) wip/moe-verify-fusions (narrow-2): pin the MTP draft's COMPUTE region at the top of
        // the slab's reserved VA (idempotent), so it cannot alias the target's narrow verify buffer at
        // base 0.  Appended like the fields above, so backends that do not set it are zero-initialized.
        void (*slab_narrow2_floor)(ggml_backend_dev_t dev, size_t bytes);

        // (optional) wip/moe-verify-fusions (narrow-2): route this context's COMPUTE allocations to the
        // pinned narrow-2 region (the MTP draft).  Appended like the fields above.
        void (*slab_compute_narrow2)(ggml_backend_dev_t dev, bool enable);

        // (optional) wip/host-expert-dio-cache: enable the bounded pinned host pool and register the
        // on-disk source of a host-resident expert tensor.  Routed through the device API so libllama
        // does not forward-declare a ggml-cuda symbol (issue #130).  Appended like the fields above,
        // so every backend that does not set them is zero-initialized.
        void (*moe_cache_set_host_pool)(ggml_backend_dev_t dev, bool on);
        void (*moe_cache_set_host_source)(ggml_backend_dev_t dev, const void * tensor_data, const char * path, size_t offs, int n_experts, size_t host_bytes, size_t total_bytes);

        // (optional) allocate this context's COMPUTE buffers outside the slab and without the chunk
        // quantization: for a buffer the slab never serves (the MTP draft's second scheduler).  Appended like
        // the fields above, so backends that do not set it are zero-initialized.
        void (*slab_compute_plain)(ggml_backend_dev_t dev, bool enable);

        // (optional) wip/slab-ring-region (issue #164): the size of the reserved transport region (the staging
        // pipeline's buffers), or 0 when the slab has none carved.  `llama_context` uses it to skip the narrow ->
        // wide compute-buffer drop when there is no region to arm (the drop would only churn the layout).  Appended
        // like the fields above, so every backend that does not set it is zero-initialized.
        size_t (*slab_stage_region)(ggml_backend_dev_t dev);

        // (optional) wip/slab-ring-region (issue #164): set the transport region's CAP (bytes), computed by
        // `llama_context` (1/4 of the smallest staging device's VRAM).  The caller must set it BEFORE the slab is
        // created.  Appended like the fields above.
        void (*slab_set_stage_cap)(ggml_backend_dev_t dev, size_t bytes);
        void (*slab_set_stage_unit)(ggml_backend_dev_t dev, size_t bytes);

        // (optional) issue #164: whether this device's movable-boundary slab is enabled.  `llama_context`
        // consults it before warning about a region that cannot serve a buffer.  Appended like the fields
        // above.
        bool (*slab_enabled)(ggml_backend_dev_t dev);

        // (optional) issue #164: the transport DEPTH (how many pipeline buffers the region is sized for), or 0
        // when the backend has no staging transport.  `llama_context` needs it to size the region so one staged
        // host-weight set fits per buffer.  Appended like the fields above.
        size_t (*slab_stage_slots)(ggml_backend_dev_t dev);

        // (optional) wip/host-expert-master-drop (TODO #55): the host buffer type a POOL-BACKED host
        // expert master should use (device-carrying but NOT pinned), or NULL when the backend keeps its
        // pinned host master.  With `--host-experts pool` the loader then backs host expert tensors with
        // the read-only model mapping and every GPU read is served through the bounded pinned pool.  It is
        // APPENDED at the very end (not next to the other moe_cache fields) because several backends
        // already initialize the fields above positionally -- inserting in the middle would alias their
        // entries.  Zero-initialized for backends that do not set it.
        ggml_backend_buffer_type_t (*moe_host_master_buft)(ggml_backend_dev_t dev);

        // (optional) TODO #59: the MoE expert cache's decode/verify band in tokens (the widest routed
        // `MUL_MAT_ID` batch the arena serves from VRAM), or 0 when the cache is disabled.  `common` clamps
        // the draftless (n-gram) speculators' draft length to `band - 1` so a speculative verify batch never
        // leaves the band.  APPENDED at the very end (not next to the other moe_cache fields) because
        // several backends initialize the fields above positionally -- inserting in the middle would alias
        // their entries.  Zero-initialized for backends that do not set it.
        int (*moe_cache_band)(ggml_backend_dev_t dev);

        // (optional) r143: the model that registered this device's host-resident expert tables is being
        // freed, so drop them before its host masters go (`llama_model_free`).  Without it the deferred
        // arena sizing -- which fills EVERY registered table -- reads a freed master: a host memcpy SIGSEGV
        // in `fill_slot_from_host` (measured: Flash-Next GSQ, 2 GPU `-sm layer -ts 59,41 -ncmoe 24`, the
        // second llama-bench test, which reloads the model because its params differ).  APPENDED at the very
        // end for the positional-initializer reason above; zero-initialized for backends that do not set it.
        void (*moe_cache_forget)(ggml_backend_dev_t dev);

        // (optional) wip/host-expert-tier: the persisted per-expert heat prior, exposed so the model loader
        // can fill the pinned host-master tier in DESCENDING HOTNESS (the budget is usually smaller than the
        // host expert set, so which tensors get pinned decides whether the tier is worth its bytes).  `open`
        // is called once, with the model path, before any placement decision; `score` returns the prior's
        // sum for one tensor, or -1 when the sidecar has no record of it.  APPENDED at the very end for the
        // positional-initializer reason above; zero-initialized for backends that do not set them, so a
        // backend that does not answer simply leaves the loader in its own tensor order.
        void    (*moe_cache_set_host_pool_budget)(ggml_backend_dev_t dev, size_t bytes, bool explicit_abs);
        void    (*moe_heat_open)(ggml_backend_dev_t dev, const char * model_path);
        int64_t (*moe_heat_score)(ggml_backend_dev_t dev, int layer, const char * name, int n_experts, size_t host_bytes);

        // (optional) r212: the HOST POOL's fill mode, as the loader resolved `--load-mode`.  `direct` = 1
        // means the model was loaded with O_DIRECT, so the pool must fill the same way; 0 means a mapped
        // (page-cache backed) load, so the pool fills through the page cache.  The pool's fill mode MIRRORS
        // the operator's load mode -- `--load-mode` IS the caching decision, and a pool that silently
        // bypassed the page cache contradicted it (measured on a 113 GB model at `-ncmoe 48 -lme 60`:
        // O_DIRECT chosen from a MemAvailable heuristic read 95.20 GiB off the drive at 2 785 MiB/s during
        // load/first-prefill, where the mmap the operator asked for would have read it at page-cache speed).
        // `MOE_HOST_POOL_DIO=0|1` still forces either arm.  APPENDED at the very end for the
        // positional-initializer reason above; zero-initialized for backends that do not set it (a backend
        // that never answers leaves the pool on its own default).
        void (*moe_cache_set_host_fill_mode)(ggml_backend_dev_t dev, int direct);

        // (optional) wip/apu-expert-gtt P2: the GTT EXPERT STORE -- a UMA-only resident expert tier (one
        // registered anonymous region, `mmap` + MADV_HUGEPAGE + `cudaHostRegister(Mapped|ReadOnly)`, sliced into
        // per-(tensor, expert) slots) that the resident MoE expert tables are placed in and that `MUL_MAT_ID`
        // reads in place.  `open` accepts (or refuses) a budget of `extent_bytes` -- the model loader resolves
        // `-lme` into that number, so the same flag sizes the discrete box's pinned tier and this one -- and
        // answers the DEVICE buffer type the loader should place the resident expert tables in, or NULL when
        // this device offers no GTT store (a discrete device, `MOE_EXPERT_GTT=0`, or a platform where the region
        // cannot have one address for host and device).  `report` prints the once-per-load census with the bytes
        // the loader read from the GGUF into the GTT store.  APPENDED at the very end for the positional-initializer
        // reason above; zero-initialized for backends that do not set them, so a backend without a GTT store simply
        // never answers and the loader keeps today's placement.
        ggml_backend_buffer_type_t (*gtt_store_open)(ggml_backend_dev_t dev, size_t extent_bytes, const char * source);
        void (*gtt_store_report)(ggml_backend_dev_t dev, size_t filled_bytes, int n_tables, int64_t n_slots);

        // (optional) how many bytes the GTT store may LOCK in this process (`RLIMIT_MEMLOCK`), or SIZE_MAX for
        // unlimited.  Locking is what makes the tier a reservation: probe 16 (`wip/apu-expert-gtt`) measured
        // that a merely-registered region is reclaimable under memory pressure.  The model loader clamps the
        // store's extent to this, and REFUSES a model that only fits because of the store when it cannot be
        // locked at all -- so a system configuration that cannot lock returns a small number and the loader
        // decides, never this backend.  SIZE_MAX also means "the store does not lock", which is what the
        // `MOE_EXPERT_GTT_MLOCK=0` kill switch must look like to the policy.  APPENDED at the very end for
        // the positional-initializer reason above; zero-initialized means "no answer" -> SIZE_MAX below.
        size_t (*gtt_store_lockable)(ggml_backend_dev_t dev);

        // (optional) wip/apu-expert-gtt P3: make the GTT store this run's expert ARENA -- the slot storage the
        // expert cache's tables allocate from, with `extent_bytes` as the cache's budget.  Called instead of
        // `gtt_store_open` when the store cannot hold the whole expert set, because then the set is served by
        // residency rather than by placement.  Returns false when the tier is declined (the store is too small
        // to be a useful arena), and the caller then falls back to whole-tensor placement.  APPENDED at the very
        // end for the positional-initializer reason above; zero-initialized = no arena tier.
        //
        // P3c: `pinned_layers` are the MTP/nextn HEAD's expert layers.  They are sized at their full slot count
        // and are NOT part of the `-lme` arithmetic (the head is read on every draft step, so the residency
        // policy must not trade it away, and its bytes must not eat the trunk's budget).
        bool (*gtt_store_arena)(ggml_backend_dev_t dev, size_t extent_bytes,
                                const int * pinned_layers, int n_pinned_layers);

        // (optional) wip/apu-expert-gtt P3c follow-up: SIZE_MAX when no GTT store is open on this device (the
        // caller sizes its own), otherwise the largest run the LIVE store can still hand out.  A second model in
        // one process (a separate MTP drafter's head, or a reload) must place within that and must never size,
        // grow or take the arena tier: the region's extent is the FIRST model's budget.  APPENDED at the very
        // end for the positional-initializer reason above; zero-initialized = "no store", which is what a
        // backend without one must answer.
        size_t (*gtt_store_free_bytes)(ggml_backend_dev_t dev);

        // (optional) TODO #319: the smallest store this device's ARENA can serve, in bytes (0 = no arena on
        // this device).  `gtt_store_arena` declines anything below it, so a store that small can never stream
        // an expert table -- and streaming is what makes a model that does not fit in RAM runnable.  The model
        // loader's `-lme` lock policy asks for this so its "the store can stream" test and the cache's own
        // floor are ONE number; without it a clamp in [one slot per table, floor) passed the loader's test,
        // declined in the cache, and was refused as if the device had no arena at all.  APPENDED at the very
        // end for the positional-initializer reason above; zero-initialized = no arena tier.
        size_t (*gtt_store_arena_min)(ggml_backend_dev_t dev);
        // (optional) issue #439: does a weight PLACED ON THIS DEVICE come out of the device's OWN memory pool
        // -- memory the CPU cannot allocate from, and that the platform's system-RAM figure (`MemAvailable`,
        // Windows' available physical memory) therefore does NOT describe?  True for a discrete device's VRAM
        // on every platform, and true for an integrated device under Windows/WDDM, where the BIOS/UMA frame
        // buffer is a DEDICATED segment: system RAM accounting excludes it, and past its commit limit WDDM
        // spills to the adapter's aperture segments, which IS system RAM.  False for a Linux/amdgpu APU, whose
        // device allocations are GTT pages, i.e. the same system RAM the CPU allocates from -- charging those
        // a second time against a pool of their own would drop the over-commit guard that stops a >RAM load.
        // The model loader's `-lme` fit arithmetic (`plan_gtt_expert_store`, block 15) is the only caller: it
        // charges the device-placed weights to this pool and the rest (plus this pool's overflow) to RAM.
        // APPENDED at the very end for the positional-initializer reason above; zero-initialized = "no answer",
        // which the accessor below reads as the SHARED pool, i.e. exactly the pre-#439 arithmetic.
        bool (*mem_pool_separate)(ggml_backend_dev_t dev);

        // block 0019 (two-lane-prefill): milliseconds between two event records (a first, b second),
        // only used by GGML_SCHED_PAIR_DEBUG diagnostics.  APPENDED at the very end for the positional-
        // initializer reason above; zero-initialized for backends that do not answer (the elapsed-time debug
        // output is then simply skipped).
        bool    (*event_elapsed_time)(ggml_backend_dev_t dev_a, ggml_backend_dev_t dev_b, ggml_backend_event_t a, ggml_backend_event_t b, double * ms);

        // wip/host-expert-coverage step 3: the RESOLVED host-expert pool verdict for the server's /props
        // field (state MIRROR / NEAR-MIRROR / COMPLEMENT / NONE, slots/n_experts/coverage and the effective
        // fill mode).  APPENDED at the very end for the positional-initializer reason above;
        // zero-initialized for backends that have no host pool to answer for.
        bool (*moe_cache_host_pool_verdict)(ggml_backend_dev_t dev, char * state, size_t state_len,
                                            int * slots, int * n_experts, double * coverage_pct,
                                            char * fill_mode, size_t fill_len);

        // --bimodal: enter the complete-layer prefill arena layout.
        bool (*moe_cache_bimodal_enter)(ggml_backend_dev_t dev);
        bool (*moe_cache_bimodal_active)(ggml_backend_dev_t dev);

        // (optional) wip/slab-draft-aux-reserve: the derived (authoritative) slab aux reserve variant of
        // `moe_cache_preflight`.  APPENDED at the very end for the positional-initializer reason above;
        // zero-initialized for backends that do not set it (they take `moe_cache_preflight`).
        bool (*moe_cache_preflight_derived)(ggml_backend_dev_t dev, size_t host_expert_bytes, size_t aux_reserve_bytes, size_t max_host_table_bytes);
    };


    struct ggml_backend_device {
        struct ggml_backend_device_i iface;
        ggml_backend_reg_t reg;
        void * context;
    };

    //
    // Backend (reg)
    //

    struct ggml_backend_reg_i {
        const char * (*get_name)(ggml_backend_reg_t reg);

        // enumerate available devices
        size_t             (*get_device_count)(ggml_backend_reg_t reg);
        ggml_backend_dev_t (*get_device)(ggml_backend_reg_t reg, size_t index);

        // (optional) get a pointer to a function in the backend
        // backends can add custom functions that are not part of the standard ggml-backend interface
        void * (*get_proc_address)(ggml_backend_reg_t reg, const char * name);
    };

    struct ggml_backend_reg {
        int api_version; // initialize to GGML_BACKEND_API_VERSION
        struct ggml_backend_reg_i iface;
        void * context;
    };

    // Add backend dynamic loading support to the backend

    // Initialize the backend
    typedef ggml_backend_reg_t (*ggml_backend_init_t)(void);
    // Optional: obtain a score for the backend based on the system configuration
    // Higher scores are preferred, 0 means the backend is not supported in the current system
    typedef int                (*ggml_backend_score_t)(void);

#ifdef GGML_BACKEND_DL
#    ifdef __cplusplus
#        define GGML_BACKEND_DL_IMPL(reg_fn)                             \
            extern "C" {                                                 \
            GGML_BACKEND_API ggml_backend_reg_t ggml_backend_init(void); \
            }                                                            \
            ggml_backend_reg_t ggml_backend_init(void) {                 \
                return reg_fn();                                         \
            }
#        define GGML_BACKEND_DL_SCORE_IMPL(score_fn)       \
            extern "C" {                                   \
            GGML_BACKEND_API int ggml_backend_score(void); \
            }                                              \
            int ggml_backend_score(void) {                 \
                return score_fn();                         \
            }
#    else
#        define GGML_BACKEND_DL_IMPL(reg_fn)                              \
            GGML_BACKEND_API ggml_backend_reg_t ggml_backend_init(void);  \
            ggml_backend_reg_t                  ggml_backend_init(void) { \
                return reg_fn();                                          \
            }
#        define GGML_BACKEND_DL_SCORE_IMPL(score_fn)        \
            GGML_BACKEND_API int ggml_backend_score(void);  \
            int                  ggml_backend_score(void) { \
                return score_fn();                          \
            }
#    endif
#else
#    define GGML_BACKEND_DL_IMPL(reg_fn)
#    define GGML_BACKEND_DL_SCORE_IMPL(score_fn)
#endif

#ifdef  __cplusplus
}
#endif

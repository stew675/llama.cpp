#pragma once

#include "ggml.h"
#include "ggml-alloc.h"

#ifdef GGML_BACKEND_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__) && !defined(GGML_IS_DEVICE_COMPILE)
#        ifdef GGML_BACKEND_BUILD
#            define GGML_BACKEND_API __declspec(dllexport) extern
#        else
#            define GGML_BACKEND_API __declspec(dllimport) extern
#        endif
#    else
#        define GGML_BACKEND_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define GGML_BACKEND_API extern
#endif

#ifdef  __cplusplus
extern "C" {
#endif

    typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;
    typedef struct ggml_backend_buffer * ggml_backend_buffer_t;
    typedef struct ggml_backend_event * ggml_backend_event_t;
    typedef struct ggml_backend * ggml_backend_t;
    typedef void * ggml_backend_graph_plan_t;
    typedef struct ggml_backend_reg * ggml_backend_reg_t;
    typedef struct ggml_backend_device * ggml_backend_dev_t;


    //
    // Backend buffer type
    //

    GGML_API const char *          ggml_backend_buft_name            (ggml_backend_buffer_type_t buft);
    GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer    (ggml_backend_buffer_type_t buft, size_t size);
    GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n  (ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    GGML_API size_t                ggml_backend_buft_get_alignment   (ggml_backend_buffer_type_t buft);
    GGML_API size_t                ggml_backend_buft_get_max_size    (ggml_backend_buffer_type_t buft);
    GGML_API size_t                ggml_backend_buft_get_alloc_size  (ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
    GGML_API size_t                ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    GGML_API bool                  ggml_backend_buft_is_host         (ggml_backend_buffer_type_t buft);
    GGML_API ggml_backend_dev_t    ggml_backend_buft_get_device      (ggml_backend_buffer_type_t buft);

    // Early MoE expert cache auto-sizing (wip/moe-cache-autosize): called by the model layer after the
    // target context is allocated, before an auxiliary context is created.  No-op for backends without a
    // cache.  Returns true when a cache remains active.  `max_host_table_bytes` is the largest single
    // host-resident weight tensor (wip/slab-ring-region: sizes the slab's staging region).
    GGML_API bool                  ggml_backend_dev_moe_cache_preflight(ggml_backend_dev_t dev, size_t host_expert_bytes, size_t aux_reserve_bytes, size_t max_host_table_bytes);

    // WIP r42 (TODO #42): reserve `bytes` of this device's free VRAM for the post-prefill compute
    // layout.  Called at the prefill -> decode transition, before the MoE expert cache arena is sized.
    GGML_API void                  ggml_backend_dev_moe_cache_set_reserve(ggml_backend_dev_t dev, size_t bytes);

    // WIP r42: aggregate the MoE expert cache arena's cumulative hit/miss counters (per-turn logging).
    // Returns false when the backend has no cache or it is disabled.
    GGML_API bool                  ggml_backend_dev_moe_cache_stats(ggml_backend_dev_t dev, int64_t * hits, int64_t * misses, int64_t * arena_bytes);

    // TODO #59: the MoE expert cache's decode/verify band, in tokens: the widest routed `MUL_MAT_ID` batch
    // the arena serves from VRAM on this device.  A batch wider than this leaves the arena entirely (the
    // routed experts are then streamed from the host master), so a speculative verify batch
    // (`n_draft + 1` rows) must stay within it.  Returns 0 when the backend has no cache or it is
    // disabled (no band to respect).  Only meaningful after the preflight has decided.
    GGML_API int                   ggml_backend_dev_moe_cache_band(ggml_backend_dev_t dev);

    // OPEN 2 (TODO #42): re-arm the MoE expert cache arena after a compute-buffer drop returned the VRAM.
    // Called at the prefill -> decode transition, after the wide compute layout is released and the narrow
    // one re-reserved, so the stood-down tables can be re-allocated while the survivors stay resident.
    // Returns true when anything was re-armed.
    GGML_API bool                  ggml_backend_dev_moe_cache_rearm(ggml_backend_dev_t dev);

    // --bimodal: enter the complete-layer prefill arena layout for a multi-batch prefill.
    // The normal heat-seeded layout is rebuilt by `ggml_backend_dev_moe_cache_rearm` at the prefill drop.
    GGML_API bool                  ggml_backend_dev_moe_cache_bimodal_enter(ggml_backend_dev_t dev);
    GGML_API bool                  ggml_backend_dev_moe_cache_bimodal_active(ggml_backend_dev_t dev);

    // wip/host-expert-dio-cache: enable the bounded pinned host pool (`--host-experts pool`) and register
    // the on-disk source of a host-resident expert tensor.  Routed through the device API so a backend-DL
    // build (and a Windows DLL) links without a direct ggml-cuda forward declaration (issue #130).
    // No-op for a backend without the host pool.
    GGML_API void                  ggml_backend_dev_moe_cache_set_host_pool(ggml_backend_dev_t dev, bool on);
    GGML_API void                  ggml_backend_dev_moe_cache_set_host_source(ggml_backend_dev_t dev, const void * tensor_data, const char * path, size_t offs, int n_experts, size_t host_bytes, size_t total_bytes);
    // r143: the model owning this device's host-expert masters is going away; drop the tables it registered.
    GGML_API void                  ggml_backend_dev_moe_cache_forget(ggml_backend_dev_t dev);

    // wip/host-expert-tier: the persisted per-expert heat prior, so the model loader can fill the pinned
    // host-master tier in descending hotness.  `open` once (with the GGUF path) before any placement
    // decision; `score` per candidate host expert tensor, or -1 when the prior has no record of it (the
    // caller then keeps its own tensor order).  No-op / -1 for a backend that does not answer.
    // r273: `explicit_abs` = the operator typed this number (`-lme N`, `MOE_HOST_POOL_MIB`).  An explicit
    // absolute budget is a RESERVATION and is honoured in full; a derived one (`-lme auto`'s resolution)
    // is still subject to the pool's own MOE_HOST_POOL_RAM_PCT ceiling.
    GGML_API void                  ggml_backend_dev_moe_cache_set_host_pool_budget(ggml_backend_dev_t dev, size_t bytes, bool explicit_abs);
    GGML_API void                  ggml_backend_dev_moe_heat_open(ggml_backend_dev_t dev, const char * model_path);
    GGML_API int64_t               ggml_backend_dev_moe_heat_score(ggml_backend_dev_t dev, int layer, const char * name, int n_experts, size_t host_bytes);
    // r212: tell the host pool how the model was loaded (1 = O_DIRECT) so its fills can mirror it.
    GGML_API void                  ggml_backend_dev_moe_cache_set_host_fill_mode(ggml_backend_dev_t dev, int direct);

    // wip/host-expert-coverage step 3: the RESOLVED host-expert pool verdict, for the server's /props
    // field.  `state` is MIRROR / NEAR-MIRROR / COMPLEMENT when the pool was laid out, or NONE when no
    // host pool was built; `fill_mode` is the effective fill transport (buffered page-cache arm or
    // O_DIRECT).  Returns false only when this backend has no host pool to answer for.
    GGML_API bool                  ggml_backend_dev_moe_cache_host_pool_verdict(ggml_backend_dev_t dev,
                                        char * state, size_t state_len, int * slots, int * n_experts,
                                        double * coverage_pct, char * fill_mode, size_t fill_len);

    // wip/apu-expert-gtt P2: the GTT EXPERT STORE -- a UMA-only resident expert tier.  `open` accepts (or
    // refuses) a budget of `extent_bytes` and answers the DEVICE buffer type to place the resident MoE expert
    // tables in, or NULL when this device offers no GTT store (a discrete device, `MOE_EXPERT_GTT=0`, or a platform
    // where the region cannot have one address for host and device -- with `iommu=off` the host VA IS the device
    // VA, which is what lets one pointer be both the fill destination and the kernel's source).  The budget is
    // the model loader's: it resolves `-lme` into bytes, so the same flag sizes the discrete box's pinned tier
    // and this one, and `source` says which arm produced the number for the census.  `report` prints the
    // once-per-load census with the bytes the loader read from the GGUF into the GTT store.  No-op for a backend
    // without a GTT store.
    GGML_API ggml_backend_buffer_type_t ggml_backend_dev_gtt_store_open(ggml_backend_dev_t dev, size_t extent_bytes, const char * source);
    GGML_API void                  ggml_backend_dev_gtt_store_report(ggml_backend_dev_t dev, size_t filled_bytes, int n_tables, int64_t n_slots);
    // How many bytes the GTT store may lock (`RLIMIT_MEMLOCK`), or SIZE_MAX for unlimited / no lock.  The
    // loader clamps the store's extent to it and refuses a model that only fits because of the store when it
    // cannot be locked.  SIZE_MAX for a backend without a store.
    GGML_API size_t                ggml_backend_dev_gtt_store_lockable(ggml_backend_dev_t dev);
    // wip/apu-expert-gtt P3: make the GTT store this run's expert ARENA (the cache's slot storage, with
    // `extent_bytes` as its budget) instead of a whole-tensor placement.  Used when the store cannot hold the
    // whole set -- the set is then served by residency.  False = declined, fall back to placement.
    // `pinned_layers` (P3c) are the MTP/nextn head's expert layers: full residency, outside the budget.
    GGML_API bool                  ggml_backend_dev_gtt_store_arena(ggml_backend_dev_t dev, size_t extent_bytes,
                                                                  const int * pinned_layers, int n_pinned_layers);

    // wip/apu-expert-gtt P3c: SIZE_MAX when no GTT store is open on `dev` (the caller sizes its own), otherwise
    // the largest run the LIVE store can still hand out.  A second model in one process must place within it and
    // must not size, grow or take the arena tier (the extent is the first model's budget).
    GGML_API size_t                ggml_backend_dev_gtt_store_free_bytes(ggml_backend_dev_t dev);

    // TODO #319: the smallest store `ggml_backend_dev_gtt_store_arena` accepts on `dev`, in bytes; 0 when this
    // device has no arena tier.  The loader's `-lme` lock policy tests the clamp against it as well as against
    // one slot per expert table, because a store below it can never stream a table -- and streaming is the only
    // thing that makes a model that does not fit in RAM runnable.
    GGML_API size_t                ggml_backend_dev_gtt_store_arena_min(ggml_backend_dev_t dev);

    // issue #439: does a weight PLACED ON `dev` come out of the device's OWN memory pool -- memory the CPU
    // cannot allocate from, and that the platform's system-RAM figure does not describe?  True for a discrete
    // device's VRAM and for an integrated device under Windows/WDDM (a dedicated frame-buffer segment, whose
    // overflow WDDM spills into system RAM); false for a Linux/amdgpu APU, whose device allocations ARE system
    // RAM (GTT pages, counted by `MemAvailable`).  A backend that does not answer reads as false, which is the
    // pre-#439 assumption: every resident weight is charged against the host-RAM ceiling.
    GGML_API bool                  ggml_backend_dev_mem_pool_separate(ggml_backend_dev_t dev);

    // wip/slab-ring-region: arm/disarm the allocator's reserved staging region.  Armed at a wide
    // (prefill) pass, disarmed at the prefill -> decode drop, so a decode-only stretch gets the VRAM back.
    // No-op for a backend without a slab or with no stage region.
    GGML_API void                  ggml_backend_dev_slab_stage_set(ggml_backend_dev_t dev, bool arm);

    // wip/slab-ring-region: pin the always-resident narrow (decode/verify) work size, so the allocator can
    // place the staging ring above it.  No-op for a backend without a slab.
    GGML_API void                  ggml_backend_dev_slab_narrow_floor(ggml_backend_dev_t dev, size_t bytes);

    // wip/first-prefill-latency: reserve the wide (prefill) work region above the narrow floor + ring,
    // so the MoE cache's load-time arena is placed above the region the first wide prefill will use.
    // No-op for a backend without a slab.
    GGML_API void                  ggml_backend_dev_slab_reserve_wide(ggml_backend_dev_t dev, size_t bytes);

    // wip/moe-verify-fusions (narrow-2): pin the MTP draft's COMPUTE region at the top of the slab's
    // reserved VA, so it cannot alias the target's narrow verify buffer at slab base 0.  Idempotent;
    // no-op for a backend without a slab.
    GGML_API void                  ggml_backend_dev_slab_narrow2_floor(ggml_backend_dev_t dev, size_t bytes);

    // wip/moe-verify-fusions (narrow-2): mark this context's COMPUTE allocations as the MTP draft's, so
    // they route to the pinned narrow-2 region (or, with GGML_CUDA_SLAB_NARROW2=0, bypass the slab).
    // No-op for a backend without a slab.
    GGML_API void                  ggml_backend_dev_slab_compute_narrow2(ggml_backend_dev_t dev, bool enable);

    // allocate this context's COMPUTE buffers outside the slab and without the chunk quantization (a buffer the
    // slab never serves, e.g. the MTP draft's second scheduler).  No-op for a backend without a slab.
    GGML_API void                  ggml_backend_dev_slab_compute_plain(ggml_backend_dev_t dev, bool enable);

    // OPEN 2 (TODO #42): the size of the device's movable-boundary slab WORK region, or 0 when it has no
    // slab.  `llama_context` uses it to right-size the compute reserve to the observed workload.
    GGML_API size_t                ggml_backend_dev_slab_work_size(ggml_backend_dev_t dev);

    // wip/slab-ring-region (issue #164): the size of the device's reserved transport region (the staging
    // pipeline's buffers), or 0 when the slab has none carved right now.  `llama_context` uses it to skip the
    // narrow -> wide compute-buffer drop when there is no region to arm.  No-op (0) for a backend without a slab.
    GGML_API size_t                ggml_backend_dev_slab_stage_region(ggml_backend_dev_t dev);

    // wip/slab-ring-region (issue #164): the transport region's CAP (bytes), computed by `llama_context` (1/4 of
    // the smallest staging device's VRAM).  The region itself is one buffer x the pipeline's depth.  Call before the
    // slab is created.  No-op for a backend without a slab.
    GGML_API void                  ggml_backend_dev_slab_set_stage_cap(ggml_backend_dev_t dev, size_t bytes);

    // wip/flash-next-prefill: ONE transport buffer's bytes -- the largest host-weight split set the staged
    // pipeline carries (or the one-table floor for a model that reports no per-layer mapping).  The transport
    // region is `unit x the transport's DEPTH`, and the depth is NOT this layer's decision: it comes from the
    // expert-cache residency rule (`ggml_backend_cuda_transport_bufs`, decided when the arena settles), so
    // `llama_context` publishes the unit and the backend derives the request.  No-op for a backend without a
    // slab / a transport region.
    GGML_API void                  ggml_backend_dev_slab_set_stage_unit(ggml_backend_dev_t dev, size_t bytes);
    // issue #164: whether this device's movable-boundary slab is enabled (armed for a host-expert model).
    // The region sizing only applies it when the slab will use it.
    GGML_API bool                  ggml_backend_dev_slab_enabled(ggml_backend_dev_t dev);
    // issue #164: the backend's transport DEPTH (how many pipeline buffers its transport region is sized for),
    // or 0 when the backend has no staging transport.  The context sizes the region so one staged host-weight
    // set fits per buffer.
    GGML_API size_t                ggml_backend_dev_slab_stage_slots(ggml_backend_dev_t dev);

    // wip/fit-slab-accounting (Phase 1): the VRAM this device's allocator must keep free OUTSIDE the
    // movable-boundary slab, or 0 when there is no such consumer.  hipBLASLt loads its Tensile code
    // objects and workspace behind the application's back and the slab cannot serve them, so `--fit`
    // reserves this much before sizing the context.
    GGML_API size_t                ggml_backend_dev_slab_headroom_bytes(ggml_backend_dev_t dev);

    //
    // Backend buffer
    //

    enum ggml_backend_buffer_usage {
        GGML_BACKEND_BUFFER_USAGE_ANY = 0,
        GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1,
        GGML_BACKEND_BUFFER_USAGE_COMPUTE = 2,
    };

    GGML_API const char *                   ggml_backend_buffer_name          (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_free          (ggml_backend_buffer_t buffer);
    GGML_API void *                         ggml_backend_buffer_get_base      (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_size      (ggml_backend_buffer_t buffer);
    GGML_API enum ggml_status               ggml_backend_buffer_init_tensor   (ggml_backend_buffer_t buffer, struct ggml_tensor * tensor);
    GGML_API size_t                         ggml_backend_buffer_get_alignment (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_max_size  (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor);
    GGML_API void                           ggml_backend_buffer_clear         (ggml_backend_buffer_t buffer, uint8_t value);
    GGML_API bool                           ggml_backend_buffer_is_host       (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_set_usage     (ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);
    GGML_API enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage     (ggml_backend_buffer_t buffer);
    GGML_API ggml_backend_buffer_type_t     ggml_backend_buffer_get_type      (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_reset         (ggml_backend_buffer_t buffer);

    // tensor copy between different backends
    GGML_API void ggml_backend_tensor_copy  (const struct ggml_tensor * src, struct ggml_tensor * dst);
    GGML_API void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors);

    //
    // Backend (stream)
    //

    GGML_API ggml_guid_t  ggml_backend_guid(ggml_backend_t backend);
    GGML_API const char * ggml_backend_name(ggml_backend_t backend);
    GGML_API void         ggml_backend_free(ggml_backend_t backend);

    GGML_API ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend);
    GGML_API ggml_backend_buffer_t      ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size);
    GGML_API size_t                     ggml_backend_get_alignment(ggml_backend_t backend);
    GGML_API size_t                     ggml_backend_get_max_size(ggml_backend_t backend);

    GGML_API void ggml_backend_tensor_set_async   (ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_get_async   (ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_set_2d_async(ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

    // "offset" refers to the offset in tensor->data for setting/getting data
    GGML_API void ggml_backend_tensor_set   (      struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_get   (const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_set_2d(      struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_set_n (      struct ggml_tensor * const * tensors, const void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    GGML_API void ggml_backend_tensor_get_n (const struct ggml_tensor * const * tensors,       void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    GGML_API void ggml_backend_tensor_memset(      struct ggml_tensor * tensor,     uint8_t value, size_t offset, size_t size);

    // The SPLIT PLAN of a window: the row-block copies a split (meta) buffer has to issue to read `size` bytes of
    // `tensor` from `offset` into the caller's destination, which is the geometry only the buffer knows.  ONE piece
    // is ONE row-block copy of `size` bytes per row for `n_rows` rows: it reads `src_off` in the READING device's own
    // slice of the tensor and writes `dst_off` in the caller's window, with the given row pitches.  `device` is the
    // index of the simple device that issues the copy.  Offsets are absolute in the tensor for the source and
    // window-relative for the destination (the convention every getter here uses).
    //
    // A buffer that does not split (or cannot describe its split) yields ONE piece covering the whole window, which
    // is exactly the read every caller did before this existed -- so the plan never fails a caller, it only tells it
    // how many copies there will be.  A caller that wants a tight copy list (a destination each device OWNS, rather
    // than one device's allocation read by all of them) rewrites each piece's `dst_off`/`dst_pitch` into its own
    // packed region and splices afterwards; the SOURCE side is untouched.
    struct ggml_backend_split_piece {
        int    device;
        size_t dst_off;
        size_t dst_pitch;
        size_t src_off;
        size_t src_pitch;
        size_t size;
        size_t n_rows;
        // The run is REPLICATED: every simple device holds this same slice (a MIRRORED tensor).  A READ needs one of
        // them (`device` names it); a WRITE must go to all of them, or the copies diverge and the next compute reads a
        // stale one -- measured as torn text on a hybrid model whose recurrent state is mirrored, where writing only
        // `device` left the other device's copy from the previous state.
        bool   mirrored;
    };

    // `pieces == NULL` asks only for the count (`*n_pieces` out); otherwise `*n_pieces` is the array's CAPACITY in
    // and the number written out.  Returns false only if the pieces do not fit, so size it with the counting call.
    GGML_API bool ggml_backend_buffer_get_tensor_split_plan(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,
            size_t offset, size_t size, struct ggml_backend_split_piece * pieces, size_t * n_pieces);

    // The READER of one device's slice of a split tensor: the simple backend and the simple tensor a piece's `device`
    // names, so a caller can issue that piece itself (with its own destination) instead of going through the split
    // buffer.  Returns false when the tensor is not in a meta buffer or the index is out of range -- the caller then
    // keeps its own read.  `meta_backend` must be the backend that serves the tensor (ggml_backend_is_meta()).
    GGML_API bool ggml_backend_meta_split_reader(ggml_backend_t meta_backend, const struct ggml_tensor * tensor, size_t index,
            ggml_backend_t * simple_backend, const struct ggml_tensor ** simple_tensor);

    GGML_API void ggml_backend_synchronize(ggml_backend_t backend);

    GGML_API ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph);
    GGML_API void                      ggml_backend_graph_plan_free  (ggml_backend_t backend, ggml_backend_graph_plan_t plan);

    GGML_API enum ggml_status ggml_backend_graph_plan_compute (ggml_backend_t backend, ggml_backend_graph_plan_t plan);
    GGML_API enum ggml_status ggml_backend_graph_compute      (ggml_backend_t backend, struct ggml_cgraph * cgraph);
    GGML_API enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph);

    // NOTE: will be removed, use device version instead
    GGML_API bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op);
    GGML_API bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft);
    GGML_API bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op);

    // asynchronous copy
    // the copy is performed after all the currently queued operations in backend_src
    // backend_dst will wait for the copy to complete before performing other operations
    // automatic fallback to sync copy if async is not supported
    GGML_API void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst);

    GGML_API ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend);

    //
    // Events
    //

    GGML_API ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device);
    GGML_API void                 ggml_backend_event_free(ggml_backend_event_t event);
    GGML_API void                 ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend);
    GGML_API void                 ggml_backend_event_synchronize(ggml_backend_event_t event);
    GGML_API void                 ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event);
// elapsed milliseconds between two event records (a first, b second); negative when b was recorded before a.
// Both events must have completed before the query.  Backend-provided; same backend family required.
GGML_API bool                 ggml_backend_event_elapsed_time(ggml_backend_event_t a, ggml_backend_event_t b, double * ms);

    //
    // Backend device
    //

    enum ggml_backend_dev_type {
        // CPU device using system memory
        GGML_BACKEND_DEVICE_TYPE_CPU,
        // GPU device using dedicated memory
        GGML_BACKEND_DEVICE_TYPE_GPU,
        // integrated GPU device using host memory
        GGML_BACKEND_DEVICE_TYPE_IGPU,
        // accelerator devices intended to be used together with the CPU backend (e.g. BLAS or AMX)
        GGML_BACKEND_DEVICE_TYPE_ACCEL,
        // "meta" device wrapping multiple other devices for tensor parallelism
        GGML_BACKEND_DEVICE_TYPE_META,
    };

    // functionality supported by the device
    struct ggml_backend_dev_caps {
        // asynchronous operations
        bool async;
        // pinned host buffer
        bool host_buffer;
        // creating buffers from host ptr
        bool buffer_from_host_ptr;
        // event synchronization
        bool events;
        // mmap is supported for loading
        bool mmap_support;
        // set_tensor_async from host memory can be ordered with the graph computation and can therefore be faster than a blocking write
        bool fast_async_host_input;
    };

    // all the device properties
    struct ggml_backend_dev_props {
        // device name
        const char * name;
        // device description
        const char * description;
        // device free memory in bytes
        size_t memory_free;
        // device total memory in bytes
        size_t memory_total;
        // device type
        enum ggml_backend_dev_type type;
        // device id
        //   for PCI devices, this should be the lower-case PCI bus id formatted as "domain:bus:device.function" (e.g. "0000:c1:00.0")
        //   if the id is unknown, this should be NULL
        const char * device_id;
        // device capabilities
        struct ggml_backend_dev_caps caps;
    };

    GGML_API const char *                  ggml_backend_dev_name(ggml_backend_dev_t device);
    GGML_API const char *                  ggml_backend_dev_description(ggml_backend_dev_t device);
    GGML_API void                          ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total);
    GGML_API enum ggml_backend_dev_type    ggml_backend_dev_type(ggml_backend_dev_t device);
    GGML_API void                          ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props);
    GGML_API ggml_backend_reg_t            ggml_backend_dev_backend_reg(ggml_backend_dev_t device);
    GGML_API ggml_backend_t                ggml_backend_dev_init(ggml_backend_dev_t device, const char * params);
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_buffer_type(ggml_backend_dev_t device);
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device);
    GGML_API ggml_backend_buffer_t         ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size);

    // wip/host-expert-master-drop (TODO #55): the host buffer type a POOL-BACKED host expert MASTER should
    // use, or NULL when the backend has no such mode (then host expert weights stay in the pinned host
    // buffer).  The returned type is a host buffer type that carries its device (so the scheduler still
    // places the expert op on that GPU) but whose allocation is NOT pinned: with `--host-experts pool` the
    // loader backs the tensor with the read-only model mapping (page cache) and every GPU read of it is
    // served through the bounded pinned host pool.
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_moe_host_master_buft(ggml_backend_dev_t device);

    // Wrap an existing host pointer (for example a range of the read-only model mapping) in a buffer of
    // `buft` without taking ownership of it, so tensors can be placed directly in it.  Returns NULL when
    // `buft` is not a host type, does not carry a device (that is what keeps such tensors on the GPU
    // backend's schedule), or cannot hold a `max_tensor_size` tensor.
    GGML_API ggml_backend_buffer_t         ggml_backend_host_buffer_from_ptr(ggml_backend_buffer_type_t buft, void * ptr, size_t size, size_t max_tensor_size);

    GGML_API bool                          ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op);
    GGML_API bool                          ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft);
    GGML_API bool                          ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op);

    //
    // Backend (reg)
    //

    GGML_API const char *       ggml_backend_reg_name(ggml_backend_reg_t reg);
    GGML_API size_t             ggml_backend_reg_dev_count(ggml_backend_reg_t reg);
    GGML_API ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index);
    GGML_API void *             ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name);

    // Common functions that may be obtained using ggml_backend_reg_get_proc_address

    // Context management and operations for faster communication between backends, used for tensor parallelism (meta backend)
    typedef void * (*ggml_backend_comm_init_t)(ggml_backend_t * backends, size_t n_backends);

    // A rank's CURRENT compute stream, for a collective served from ANOTHER per-arch variant library
    // (issue #453 -- the mixed-architecture comm domain).  A rank this library does not own is otherwise
    // ordered by an event pair: record on its stream, wait on ours, and the reverse on the way out.  Four
    // driver calls per rank per collective, and at decode a pass issues ~640 collectives, so the pair is the
    // whole per-call deficit against a library that owns every rank.
    //
    // The answer is a HANDLE the caller launches on, so the producing graph and the collective are ordered by
    // stream order and cost nothing.  It is read PER CALL, never cached: a backend rotates its current stream.
    //
    // `nullptr` means "I cannot name it right now -- order me with events instead", and it is NEVER an error:
    // a backend that is capturing a HIP graph must refuse, because a launch from another library would be
    // captured into that graph.  A caller must therefore keep its event path for this answer.
    typedef void * (*ggml_backend_comm_rank_stream_t)(ggml_backend_t backend);

    // Builds the communicator for the case where each rank is a separate process, so a process
    // owns one backend of the communicator rather than all of them.
    //
    // The caller provides bootstrap_callback, which moves bytes between the ranks before the
    // communicator exists. Each rank passes size bytes in send_buf, and recv_buf receives
    // world_size * size bytes in rank order. The backend decides what to exchange and how many
    // times to call it, and every rank must make the same calls in the same order.
    // comm_init_rank blocks until all world_size ranks have joined.
    typedef bool   (*ggml_backend_comm_bootstrap_callback)(void * user_data, const void * send_buf, void * recv_buf, size_t size);
    typedef void * (*ggml_backend_comm_init_rank_t)(ggml_backend_t backend, int rank, int world_size, ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data);

    typedef void   (*ggml_backend_comm_free_t)(void * comm_ctx);
    typedef bool   (*ggml_backend_comm_allreduce_tensor_t)(void * comm_ctx, struct ggml_tensor ** tensors);
    // Sequence parallelism (token split), one tensor per backend, element offsets per backend:
    //   reduce_scatter: src[i] = backend i's partial sum (whole tensor), dst[i] = its slice of the sum
    //                   (elements [offsets[i], offsets[i] + nelements(dst[i]))).
    //   all_gather    : src[i] = backend i's slice, dst[i] = the whole tensor, slice r lands at offsets[r].
    // false = not available on this communicator (the meta backend then uses its generic path).
    typedef bool   (*ggml_backend_comm_reduce_scatter_tensor_t)(void * comm_ctx, struct ggml_tensor ** src,
                                                                struct ggml_tensor ** dst, const int64_t * offsets);
    typedef bool   (*ggml_backend_comm_all_gather_tensor_t)(void * comm_ctx, struct ggml_tensor ** src,
                                                            struct ggml_tensor ** dst, const int64_t * offsets);

    // Submit every rank's queued work to its device without waiting, so no rank can still sit on a host command
    // buffer when the caller blocks on one of them.  Optional: a backend that needs no such step does not register it.
    typedef void   (*ggml_backend_comm_flush_t)(void * comm_ctx);

    // Split buffer type for tensor parallelism (old)
    typedef ggml_backend_buffer_type_t   (*ggml_backend_split_buffer_type_t)(int main_device, const float * tensor_split);
    // Set the number of threads for the backend
    typedef void                         (*ggml_backend_set_n_threads_t)(ggml_backend_t backend, int n_threads);
    // Get additional buffer types provided by the device (returns a NULL-terminated array)
    typedef ggml_backend_buffer_type_t * (*ggml_backend_dev_get_extra_bufts_t)(ggml_backend_dev_t device);
    // Preprocess a graph before scheduling, e.g. to prefetch supports_op results for all nodes so that later calls are cheap
    typedef void                         (*ggml_backend_dev_graph_preprocess_t)(ggml_backend_dev_t device, const struct ggml_cgraph * graph);
    // Set the abort callback for the backend
    typedef void                         (*ggml_backend_set_abort_callback_t)(ggml_backend_t backend, ggml_abort_callback abort_callback, void * abort_callback_data);
    // Get a list of feature flags supported by the backend (returns a NULL-terminated array)
    struct ggml_backend_feature {
        const char * name;
        const char * value;
    };
    typedef struct ggml_backend_feature * (*ggml_backend_get_features_t)(ggml_backend_reg_t reg);

    //
    // Backend registry
    //

    GGML_API void ggml_backend_register(ggml_backend_reg_t reg);

    GGML_API void ggml_backend_device_register(ggml_backend_dev_t device);

    // Backend (reg) enumeration
    GGML_API size_t             ggml_backend_reg_count(void);
    GGML_API ggml_backend_reg_t ggml_backend_reg_get(size_t index);
    GGML_API ggml_backend_reg_t ggml_backend_reg_by_name(const char * name);

    // Device enumeration
    GGML_API size_t             ggml_backend_dev_count(void);
    GGML_API ggml_backend_dev_t ggml_backend_dev_get(size_t index);
    GGML_API ggml_backend_dev_t ggml_backend_dev_by_name(const char * name);
    GGML_API ggml_backend_dev_t ggml_backend_dev_by_type(enum ggml_backend_dev_type type);

    // Direct backend (stream) initialization
    // = ggml_backend_dev_init(ggml_backend_dev_by_name(name), params)
    GGML_API ggml_backend_t ggml_backend_init_by_name(const char * name, const char * params);
    // = ggml_backend_dev_init(ggml_backend_dev_by_type(type), params)
    GGML_API ggml_backend_t ggml_backend_init_by_type(enum ggml_backend_dev_type type, const char * params);
    // = ggml_backend_dev_init(ggml_backend_dev_by_type(GPU) OR ggml_backend_dev_by_type(CPU), NULL)
    GGML_API ggml_backend_t ggml_backend_init_best(void);

    // Load a backend from a dynamic library and register it
    GGML_API ggml_backend_reg_t ggml_backend_load(const char * path);
    // Unload a backend if loaded dynamically and unregister it
    GGML_API void               ggml_backend_unload(ggml_backend_reg_t reg);
    // Load all known backends from dynamic libraries
    GGML_API void               ggml_backend_load_all(void);
    GGML_API void               ggml_backend_load_all_from_path(const char * dir_path);

    //
    // Backend scheduler
    //

    // The backend scheduler allows for multiple backend devices to be used together
    // Handles compute buffer allocation, assignment of tensors to backends, and copying of tensors between backends
    // The backends are selected based on:
    // - the backend that supports the operation
    // - the location of the pre-allocated tensors (e.g. the weights)
    /*
      Example usage:

        // operations that use tensors allocated in a buffer with USAGE_WEIGHTS will be assigned
        // preferably to run on the same backend as the buffer
        ggml_backend_buffer_set_usage(buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        sched = ggml_backend_sched_new({backend_gpu, backend_gpu2, backend_cpu}, NULL, num_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);

        // initialize buffers from a max size graph (optional)
        reserve_graph = build_graph(sched, max_batch_size);

        // manually assign nodes to a backend (optional, should not be needed in most cases)
        struct ggml_tensor * node = ggml_mul_mat(ctx, ...);
        ggml_backend_sched_set_tensor_backend(sched, node, backend_gpu);

        ggml_backend_sched_reserve(sched, reserve_graph);

        // compute
        graph = build_graph(sched); // the graph and its tensors are single-use in terms of allocation, multi-use in terms of computation
        for (int i = 0; i < 10; ++i) {
            ggml_backend_sched_graph_compute(sched, graph); // on the first iteration the graph is allocated automatically
        }

        // if there are graph inputs:
        graph = build_graph(sched); // get a new graph that is not allocated (the metadata for the old graph is freed once ggml_free is called)
        ggml_backend_sched_reset(sched); // clear the allocation of the previous graph
        ggml_backend_sched_alloc_graph(sched, graph); // explicitly allocate the new graph but do not execute it
        ggml_backend_tensor_set(input_tensor, ...); // copy data to the newly allocated graph tensors
        ggml_backend_sched_graph_compute(sched, graph); // execute the graph

        // as an alternative to the above it is also possible to assign the inputs to a dedicated context and
        // allocate them statically via ggml_backend_alloc_ctx_tensors
    }
    */

    typedef struct ggml_backend_sched * ggml_backend_sched_t;

    // Evaluation callback for each node in the graph (set with ggml_backend_sched_set_eval_callback)
    // when ask == true, the scheduler wants to know if the user wants to observe this node
    // this allows the scheduler to batch nodes together in order to evaluate them in a single call
    //
    // when ask == false, the scheduler is passing the node tensor to the user for observation
    // if the user returns false, the scheduler will cancel the graph compute
    //
    typedef bool (*ggml_backend_sched_eval_callback)(struct ggml_tensor * t, bool ask, void * user_data);

    // Callback while copying input weights of a split
    // if the user returns false the scheduler simply copies the entire weight
    // the callback is called only for input weights in host buffers
    // the callback is called after all non-weight inputs of the split have been copied
    // `src` is the tensor in the previous split
    // `dst` is the copy of `src` in the split
    // `graph` is the compute graph of the split
    typedef bool (*ggml_backend_sched_copy_callback)(ggml_backend_t backend, const struct ggml_tensor * src, struct ggml_tensor * dst, struct ggml_cgraph * graph, void * user_data);

    // Callback when the buffers reserved for a graph are not sufficient and have to be reserved again
    // it happens on the graph allocation path and costs a synchronization of the backends
    // `sched` is the scheduler
    // `graph` is the compute graph being allocated
    // `backend_ids_changed` is true if the backend assignment of the graph nodes changed since the last allocation
    // `graph_size_changed` is true if the graph size changed since the last allocation
    typedef void (*ggml_backend_sched_realloc_callback)(ggml_backend_sched_t sched, struct ggml_cgraph * graph, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // Initialize a backend scheduler, backends with low index are given priority over backends with high index
    // graph_size is the initial number of graph nodes, the scheduler grows to fit larger graphs
    GGML_API ggml_backend_sched_t ggml_backend_sched_new(ggml_backend_t * backends, ggml_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);
    GGML_API void                 ggml_backend_sched_free(ggml_backend_sched_t sched);

    // Initialize backend buffers from a measure graph
    GGML_API void                 ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes);
    GGML_API bool                 ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph); // returns success

    // WIP r42 (TODO #42): free the compute buffers so the next alloc_graph sizes them from that graph
    // instead of the (grow-only) previous peak.  Used to release a wide-prefill compute layout before
    // the MoE expert cache arena is sized, so a big -ub and a big arena can coexist.
    GGML_API void                 ggml_backend_sched_drop_buffers(ggml_backend_sched_t sched);

    // Create a scheduler that allocates its graphs in the compute buffers of parent, the backends must use the same devices and buffer types
    // The buffers grow to fit the graphs of the parent and of all its children, see ggml_gallocr_new_child
    // Schedulers that share buffers must not compute at the same time: the caller synchronizes one before the other uses the buffers
    GGML_API ggml_backend_sched_t ggml_backend_sched_new_child(ggml_backend_sched_t parent, ggml_backend_t * backends, ggml_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);

    // Returns false if not allocated yet, or if a scheduler that uses the same buffers reallocated them since: build and allocate the graph again
    GGML_API bool                 ggml_backend_sched_can_reuse(ggml_backend_sched_t sched);

    GGML_API int                  ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched);
    GGML_API ggml_backend_t       ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i);

    // Get the number of splits of the last graph
    GGML_API int                  ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched);
    GGML_API int                  ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched);

    GGML_API ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend);
    GGML_API size_t                     ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend);

    GGML_API void                 ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend);
    GGML_API ggml_backend_t       ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node);

    // Split graph without allocating it
    GGML_API void                 ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph);

    // Allocate and compute graph on the backend scheduler
    GGML_API bool                 ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph); // returns success
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
    // Compute two already-allocated graphs (see ggml_backend_sched_alloc_graph) on two schedulers that share the same
    // backends, submitting their splits alternately so that work of one graph on one device overlaps work of the
    // other graph on another device. Neither scheduler may have an eval callback set.
    // The two lanes may share persistent state (KV / recurrent caches): the submission is admitted only when the
    // lanes have the same split structure or leave no cache hazards (GGML_SCHED_PAIR_DEBUG=1 logs the decision);
    // otherwise the graphs run one after the other, still correct, just without overlap.
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async_pair(ggml_backend_sched_t sched_a, ggml_backend_sched_t sched_b);
    // Copy host-resident graph inputs to their split backend with stream-ordered async copies instead of a host wait
    // and a synchronous copy. The caller must not modify the input data until the graph has been computed
    // (ggml_backend_sched_synchronize).
    GGML_API void                 ggml_backend_sched_set_async_inputs(ggml_backend_sched_t sched, bool enable);
    // Issue each cross-backend copy right after the split that produces its source, on the producer's queue, and
    // make the consumer wait on an event instead of copying when it is submitted. Without this a copy is enqueued
    // on the producer's queue only when the consumer is submitted, i.e. behind whatever else was queued there
    // meanwhile (the other lane of ggml_backend_sched_graph_compute_async_pair), which serializes the devices.
    // Same caller contract as async inputs: synchronize before the next graph. Needs backends with events.
    GGML_API void                 ggml_backend_sched_set_eager_copies(ggml_backend_sched_t sched, bool enable);
    GGML_API void                 ggml_backend_sched_synchronize(ggml_backend_sched_t sched);

    // Reset all assignments and allocators - must be called before changing the node backends or allocating a new graph.
    // This in effect deallocates all tensors that were previously allocated and leaves them with dangling pointers.
    // The correct way to use this API is to discard the deallocated tensors and create new ones.
    GGML_API void                 ggml_backend_sched_reset(ggml_backend_sched_t sched);

    // Set a callback to be called for each resulting node during graph compute
    GGML_API void                 ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data);

    // Set a callback to be called when the inputs weights of a split are being copied
    GGML_API void                 ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data);

    // Set a callback to be called when the compute buffers of a graph are being reallocated
    GGML_API void                 ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data);

    // Set the batch width from which host weights are staged (uploaded ahead of the split that reads them).
    // 0 (default): calibrated from the link. The calibration allocates a 512 MiB probe, which Windows does not give back.
    // An explicit GGML_SCHED_STAGE_MIN_TOKENS wins over both.
    GGML_API void                 ggml_backend_sched_set_stage_min_tokens(ggml_backend_sched_t sched, int64_t n_tokens);

    // Run every supported op with host weights on the device, also below the backend's minimum batch size (default: false).
    // Needs op_offload. For graphs that must not mix devices, where a small batch would otherwise be computed on the CPU.
    GGML_API void                 ggml_backend_sched_set_offload_all(ggml_backend_sched_t sched, bool offload_all);

    //
    // Meta backend
    //

#define GGML_BACKEND_META_MAX_DEVICES 16

    enum ggml_backend_meta_split_axis {
        // tensor split by tensor dimensions:
        GGML_BACKEND_SPLIT_AXIS_0 = 0,
        GGML_BACKEND_SPLIT_AXIS_1 = 1,
        GGML_BACKEND_SPLIT_AXIS_2 = 2,
        GGML_BACKEND_SPLIT_AXIS_3 = 3,

        GGML_BACKEND_SPLIT_AXIS_MIRRORED = 10, // all values on all backends
        GGML_BACKEND_SPLIT_AXIS_PARTIAL  = 11, // each backend has a partial sum
        GGML_BACKEND_SPLIT_AXIS_NONE     = 98, // the entire data is on a single device, effectively running without parallelization

        // Same shape and element positions on every backend, but each backend holds its OWN values: a
        // per-device scalar.  Produced only by a reduction that no single backend can complete, currently
        // the MoE amax row max (`build_amax_src1_f16`) pooled over an axis-0 split, where each backend can
        // only see its own slice of the row.
        //
        // It is legal ONLY to consume it elementwise on the backend that produced it, with its inverse
        // applied to that backend's own partial BEFORE the cross-device reduction (which is what makes the
        // per-device value cancel exactly: `e` is a power of two, so the scaling commutes with the sum).
        // It must never be copied, gathered, reconciled or read back as one tensor, and only `-sm
        // relaxed-tensor` permits it -- the graph is otherwise rejected rather than silently relaxed.
        //
        // Its consumer is elementwise with a MIRRORED, PARTIAL or axis-split other operand -- never with a
        // single-device (`GGML_BACKEND_SPLIT_AXIS_NONE`) tensor: the meta backend's single-device compatibility
        // check admits MIRRORED only, so a NONE + PER_DEVICE mix is a loud assert rather than a silent layout
        // guess.  Measured on `flint` (2 devices, the mode's own model): 374 PER_DEVICE nodes, 0 such mixes.
        GGML_BACKEND_SPLIT_AXIS_PER_DEVICE = 12,

        // for internal bookkeeping only:
        GGML_BACKEND_SPLIT_AXIS_UNKNOWN = 99,
    };
    GGML_API const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis);

    struct ggml_backend_meta_split_state {
        enum ggml_backend_meta_split_axis axis;

        // for tensors with axis >= 0 && axis < GGML_MAX_DIMS:
        //   - each device has a slice of the tensor along the split axis
        //   - most tensors have n_segments == 1 and a contiguous slice of the tensor data
        //   - some tensors have an inhomogenenous data layout along the split axis,
        //     those tensors are divided into segments which are each individually split across devices
        //     (this usually happens when multiple tensors are fused into a single one)
        //   - ne has one entry per segment and device and that segment repeats nr times,
        //     in total when accounting for repetitions the segments add up to ggml_tensor::ne for that axis,
        //     the outer/inner loops are over segments/devices like [seg0_dev0_r0, seg0_dev1_r0, seg0_dev0_r1, seg0_dev1_r1, seg1_dev0_r0, seg1_dev1_r0],
        //   - for example, a transformer may have a fused QKV matrix rather than 3 matrices, those would be 3 separate segments
        //     that each need to be split individually across devices so that each device gets a slice of Q, K, and V,
        //     the Q matrix can be larger than the K and V matrices so this can either be expressed as 3 segments or as 2 segments
        //     where the segment for K/V repeats twice
        // for tensors with axis == MIRRORED || axis == PARTIAL || axis == NONE:
        //   - n_segments == 1
        //   - nr[0] == 1
        // for tensors with axis == NONE:
        //   - ne[i] is nonzero if and only if the ith device holds the data
        int64_t  ne[16*GGML_BACKEND_META_MAX_DEVICES];
        uint32_t nr[16];
        uint32_t n_segments;
    };

    // function to assign split states for statically allocated tensors, compute tensor split states will be assigned to be compatible:
    typedef struct ggml_backend_meta_split_state(*ggml_backend_meta_get_split_state_t)(const struct ggml_tensor * tensor, void * userdata);

    // create a new meta device from "simple" devices, meta buffer type/buffer/backend is then derived from this:
    // TODO: this looks a bit strange - a backend API creates a device. I think we should try
    //       express this as a backend registry functionality instead
    GGML_API ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud);

    // returns true if the device was created by ggml_backend_meta_device()
    GGML_API bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

    // Select the view slot (0 or 1) of the meta buffers' external views.  A context that keeps two graphs allocated at
    // once (two schedulers) gives each its own slot, set around the graph's allocation, inputs, compute and outputs.
    GGML_API void ggml_backend_meta_set_view_slot(int slot);

    // Scratch container for views created *between* graph evals (KV parking, issue #232).  Their simple tensors are not
    // tied to a graph, so the per-generation rotation never reclaims them, and a caller that creates one view pair per
    // chunk of a moved run can register hundreds of thousands: `llama_kv_cache::park_move` moves a long run in chunks no
    // larger than the gap to its destination, so a nearly-full cache makes the chunk count explode.  With the scratch
    // container enabled the views' simple tensors live there instead; the caller resets it once the copies that read
    // them have completed (a meta buffer has no `.cpy_tensor`, so `ggml_backend_tensor_copy` on one is synchronous).
    GGML_API void ggml_backend_meta_set_scratch_views(bool on);
    GGML_API void ggml_backend_meta_reset_scratch_views(ggml_backend_buffer_t buffer);

    // number of "simple" devices wrapped by a meta device
    GGML_API size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t dev);

    // the index-th "simple" device wrapped by a meta device
    GGML_API ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t dev, size_t index);

    // issue #164: the byte size of device `dev`'s slice of `tensor` under `split_state`.  This is the
    // single definition of the meta split size -- `ggml_backend_meta_stage_input` sizes the H2D ring slot
    // with it, and the host-expert stage region is sized from the same value, so the hole always holds the
    // largest upload the staging will ask for.  Returns the whole tensor for a mirrored split.
    GGML_API size_t ggml_backend_meta_split_dev_bytes(
        const struct ggml_tensor * tensor, const struct ggml_backend_meta_split_state * split_state,
        size_t n_devs, size_t dev);

    // TODO #124: the backend's KV-REGION proc addresses, resolved for a Meta (tensor-split) device.  A Meta
    // device carries no backend reg of its own, so a per-device VMM region reaches the KV cache and `--fit`
    // only through these.  Each is a "does every child answer?" query: a child that does not provide the
    // proc makes the whole call decline (nullptr/0/-1), because a window on some of the devices is exactly
    // the silent surprise the invariants forbid.  The region itself stays per device (every child commits its
    // own `cells` cells at its own cell stride).
    //   - `cells = 0`: the buffer type of a growable region with NO window (the `--fit` probe), the same
    //     distinction `ggml_backend_cuda_kv_region_buft` / `..._buft_split` makes per device.
    GGML_API struct ggml_backend_buffer_type * ggml_backend_meta_kv_region_buft(
        ggml_backend_dev_t meta_dev, size_t cells);

    // 1 = this Meta buffer type is a KV region (every child answers the backend's own predicate), 0 = no.
    GGML_API int ggml_backend_meta_kv_region_is_kv_buft(ggml_backend_buffer_type_t buft);

    // Grow every child region to `n_cells` cells, with the UNPADDED used extent `n_used`.
    //   1 = grown, 0 = no child carries a region, -1 = refused (logged; the caller must not run the batch)
    // A Meta buffer whose children cannot be reached is a hard error (-1), never a silent 0: an unmapped
    // extent that the next batch reads faults the GPU instead of returning an error.  `n_cells` is what the
    // graph's views read (the padded extent) and is what gets MAPPED; `n_used` is what exists, and it is what
    // the windowed KV's spill boundary follows -- a coarse prefill pad must not decide which cells spill.
    GGML_API int ggml_backend_meta_kv_region_grow(ggml_backend_buffer_t buffer, uint32_t n_cells, uint32_t n_used);

    //
    // Utils
    //

    struct ggml_backend_graph_copy {
        ggml_backend_buffer_t buffer;
        struct ggml_context * ctx_allocated;
        struct ggml_context * ctx_unallocated;
        struct ggml_cgraph * graph;
    };

    // Copy a graph to a different backend
    GGML_API struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph);
    GGML_API void                           ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy);

    typedef bool (*ggml_backend_eval_callback)(int node_index, struct ggml_tensor * t1, struct ggml_tensor * t2, void * user_data);

    // Compare the output of two backends
    GGML_API bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes);

    // Tensor initialization
    GGML_API enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr);
    GGML_API enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor);

    // CPU buffer types are always available
    GGML_API ggml_backend_buffer_t      ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size);
    GGML_API ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void);

#ifdef  __cplusplus
}
#endif

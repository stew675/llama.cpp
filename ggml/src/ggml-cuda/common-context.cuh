#pragma once

#include "common.cuh"
#include "ggml-host-alloc.h"

#include <climits>
#include <array>
#include <atomic>
#include <thread>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000 || defined(GGML_USE_HGGC)

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present
    int driver_version;         // can be older than CUDART_VERSION; 0 with HIP and MUSA
    int runtime_version;        // 0 with HIP and MUSA

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    // r410 (issue #415): the INVERSE of `devices[].physical_device` -- for each runtime (HIP/CUDA) device
    // ORDINAL, the position of that device in `devices[]`, or -1 when this backend library does not serve it.
    // The whole library indexes devices by TABLE POSITION (`ctx->device`, `devices[i]`, a buffer type's
    // `device`), while the runtime's own API (`cudaGetDevice`, `cudaSetDevice`, `cudaMemcpyPeerAsync`, ...)
    // speaks ordinals.  A per-arch variant library filters this table (r401), so the two diverge.  Built once
    // in `ggml_cuda_init()`; `ggml_cuda_get_device()` reads it.  With one library serving the whole visible
    // set -- a plain source build -- every ordinal maps to itself.
    int physical_to_device[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

// Incremented whenever memory that captured graphs may reference is returned to the driver: the pools'
// cached temporaries and the per-context scratch buffers that grow by free + malloc (FA prefill staging,
// the H2D staging transport).  Graphs captured under an older generation are recaptured before their next replay.
uint64_t ggml_cuda_graph_mem_gen(int device);
void     ggml_cuda_graph_mem_freed(int device);

// wip/adaptive-kv-stream-comparison (DESIGN-overlapped-kv.md §2.2/§2.5): the overlapped KV stage.
//
// The windowed KV's spilled leading cells are read IN PLACE over PCIe by the attention kernel, fully exposed
// (28.2 -> 15.3 t/s at 63 k on a 27B).  The stage prefetches a KV layer's spilled prefix into a small device
// ring with the copy engine, one layer ahead, from the pinned `thp` mirror; the attention then reads a
// PREFIX of each operand from the ring and the rest from the region.  The bytes are identical, so the claim
// is exactness (KLD 0.000000) rather than bit-identical-by-luck text.
//
// The three entries below are the whole interface `launch_fattn` needs (defined in ggml-cuda.cu):
//
//   begin()  -- resolve the launch to its layer + ring slot, wait for that slot's fill and hand the kernel
//               the stage bases.  Returns false, with the out-params empty, whenever the stage does not
//               apply -- which is EVERY launch of every default run (no registry entry, no ring, no spill),
//               and always a silent today's-path, never an abort.
//   end()    -- call AFTER the kernel is enqueued: mark the slot consumed and issue the fill for the next
//               KV layer (the §2.2 protocol).
//   capture_close() -- see the definition: ROCm refuses a capture whose forked copy stream was never
//               RE-JOINED, and the last fill's reader is the next step.
struct ggml_backend_cuda_context;
bool ggml_cuda_kv_stage_begin(ggml_backend_cuda_context & cuda_ctx, const void * k_data, const void * v_data,
        int64_t n_kv_rows, const char ** k_stage, const char ** v_stage, int * n_stage);
void ggml_cuda_kv_stage_end(ggml_backend_cuda_context & cuda_ctx);
bool ggml_cuda_kv_stage_graphs_declined();
bool ggml_cuda_kv_is_windowed(const void * data);
void ggml_cuda_kv_stage_capture_begin(ggml_backend_cuda_context * cuda_ctx);
void ggml_cuda_kv_stage_capture_close(ggml_backend_cuda_context * cuda_ctx);

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;

    // alloc() for a caller that has a fallback: nullptr when the device is out of memory instead of an abort
    virtual void * try_alloc(size_t size, size_t * actual_size) { return alloc(size, actual_size); }

    // free the cached (not live) blocks that capture number `capture` did not touch; the device must be synchronized
    virtual void release_idle(uint64_t /*capture*/) {}

    // Is [`ptr`, `ptr` + `size`) the pool's NEWEST live allocation, i.e. does it END at the pool's top?
    // `ggml_cuda_pool_vmm` is a bump stack whose `free` asserts LIFO, so a *cached* block (the per-graph caches
    // below) may only be released when nothing was allocated above it.  The caches cannot know that (`pool_stack`
    // tracks only its own entries, while every plain `ggml_cuda_pool_alloc` is invisible to it), so the pool
    // answers.  `true` is the honest default for the pools that tolerate an arbitrary free order (legacy, debug).
    virtual bool is_newest(const void * /*ptr*/, size_t /*size*/) const { return true; }

    // wip/slab-transient-absorption (step 2b): the "pinned / never wide" escape hatch.  While the slab's
    // wide (prefill) band is armed, a large pool allocation is served from it instead of the pool; the band
    // is RELEASED at the prefill -> decode transition (its bytes go back to the arena), so anything that
    // must outlive one graph -- the MMB activation cache/slots, the allreduce BF16 scratch -- must opt out
    // or it would be a use-after-free.  Returns the PREVIOUS state so a guard can restore it.
    virtual bool set_wide_routing(bool /*on*/) { return true; }
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    // nullptr when the device is out of memory
    T * try_alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->try_alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};

// wip/slab-transient-absorption (step 2b): pin a pool against the wide-phase redirect for the lifetime of
// the guard.  Hold one across an allocation whose block outlives the graph that made it (a retained cache,
// a scratch held across sub-launches); the pin only has to cover the alloc, so a per-call guard is enough.
struct ggml_cuda_pool_wide_pin {
    ggml_cuda_pool * pool = nullptr;
    bool             prev = true;

    explicit ggml_cuda_pool_wide_pin(ggml_cuda_pool & p) : pool(&p), prev(p.set_wide_routing(false)) {
    }
    ~ggml_cuda_pool_wide_pin() {
        if (pool != nullptr) {
            pool->set_wide_routing(prev);
        }
    }
    ggml_cuda_pool_wide_pin(const ggml_cuda_pool_wide_pin &) = delete;
    ggml_cuda_pool_wide_pin & operator=(const ggml_cuda_pool_wide_pin &) = delete;
};



// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// Cache key for the per-context CUDA/HIP graph cache: one graph per
// (first graph node, token count, weight identity, structural signature).  Decode (1 token) and the
// speculative verify widths (2..MMVQ_MAX_BATCH_SIZE) therefore each keep their own captured graph
// instead of invalidating one another's warmup when the batch width changes, and so do the per-layer
// subgraphs a split mode hands over (see `ggml_cuda_graph_get_key`): the key only *selects* an entry, a
// replay still requires `ggml_cuda_graph_update_required` to find every node unchanged, so a collision
// costs a recapture and never a mismatched replay.
struct ggml_cuda_graph_key {
    const void * first_node_ptr;
    int64_t      n_tokens;
    // The data of the first device-resident weight the subgraph reads (fallback: nodes[0]->src[0]), and a
    // cheap structural signature (node count, the first node's geometry/source, the last node's data, the
    // first/last node names).  Under a split mode every layer's subgraph can begin on the same activation
    // buffer, so without these a whole graph of layers shares one cache entry.  See ggml_cuda_graph_get_key.
    const void * first_weight_ptr = nullptr;
    uint64_t     shape_sig        = 0;

    bool operator==(const ggml_cuda_graph_key & other) const {
        return first_node_ptr  == other.first_node_ptr  &&
               n_tokens        == other.n_tokens        &&
               first_weight_ptr == other.first_weight_ptr &&
               shape_sig       == other.shape_sig;
    }
};

struct ggml_cuda_graph_key_hash {
    size_t operator()(const ggml_cuda_graph_key & k) const {
        size_t h = std::hash<const void *>()(k.first_node_ptr);
        h ^= std::hash<int64_t>()(k.n_tokens) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<const void *>()(k.first_weight_ptr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>()(k.shape_sig) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};
// fit-slab-accounting revival (G4, issue #117): is the movable-boundary slab live on this device?  The
// H2D staging transport consults it before growing -- see `h2d_stage_buffer` in this header.  Defined in
// ggml-cuda.cu (declared in ggml-cuda-vmm.h, which this header does not include).
bool ggml_cuda_slab_active(int device);

// wip/slab-ring-region: the slab's reserved, non-evictable stage region (defined in ggml-cuda.cu; declared in
// ggml-cuda-vmm.h, which this header does not include).  `h2d_stage_buffer` serves a slot from the hole when
// it exists, falling back to cudaMalloc otherwise.
void * ggml_cuda_slab_arena_alloc_transient(int device, size_t size);
// wip/flash-next-prefill: reset the transport region's bump cursor; call ONLY when no stage slot is live.  A slot
// block sits inside the work band, which `arena_free` cannot reclaim, so this is what makes the region reusable
// across the many prefills one server process issues.
void   ggml_cuda_slab_transport_reset(int device);
size_t ggml_cuda_slab_stage_slot_capacity(int device);
size_t ggml_cuda_slab_stage_region(int device);   // wip/flash-next-prefill: the CARVED region (0 = none)
void   ggml_cuda_slab_stage_set(int device, bool arm);
// wip/slab-transient-absorption: the wide-phase auxiliary region (the FA prefill staging arena's home),
// bump-allocated above the live work boundary and released at the prefill -> decode transition.
void * ggml_cuda_slab_wide_aux_alloc(int device, size_t size, size_t * gen_out);
void   ggml_cuda_slab_wide_aux_free(int device, void * ptr, size_t size);
bool   ggml_cuda_slab_wide_available(int device);
size_t ggml_cuda_slab_wide_aux_gen(int device);
void   ggml_cuda_slab_log_stats(int device, const char * tag);
// GGML_CUDA_SLAB_STATS (diagnostic): is the slab's steady-state accounting on?  Read once: several of the
// callers are per-op (issue #273's getenv audit).
static inline bool ggml_cuda_slab_stats_on() {
    static const bool on = getenv("GGML_CUDA_SLAB_STATS") != nullptr;
    return on;
}
// wip/slab-transient-absorption (F5, step 0): the transport region was REQUESTED for this model (staging can still
// be disabled with `GGML_SCHED_STAGE=0`).  When it was requested but could not be carved, a shortfall must not
// silently fall back outside the slab.
bool   ggml_cuda_slab_stage_requested();

// wip/slab-ring-region (issue #164): the transport region's cap (bytes), published by `llama_context` (1/4 of the
// smallest staging device's VRAM) before the slab is created.  The region itself is one buffer x the pipeline's
// depth.
size_t ggml_cuda_h2d_stage_cap_bytes();
void   ggml_cuda_h2d_stage_cap_set(size_t bytes);

// The per-operand cap GGML_CUDA_FA_STAGE_MAX_MB resolves to (0 = unbounded): a staging request
// larger than this is not staged at all.  Shared by launch_fattn and the --fit accounting of the
// staging arena (ggml_backend_cuda_fattn_stage_bound).
static inline size_t ggml_cuda_fattn_stage_max_bytes() {
    static const size_t stage_max_bytes = []() {
        const char * e = getenv("GGML_CUDA_FA_STAGE_MAX_MB");
        return (size_t) (e ? atoll(e) : 512) << 20;
    }();
    return stage_max_bytes;
}


static inline bool ggml_cuda_grid_stall_pad(const dim3 & grid, const dim3 & block,
                                            const char * site = nullptr, const int64_t pad_blocks = 1, const bool quiet = false) {
#if defined(GGML_USE_HIP)
    // -1 unset: RDNA4 only (the arch test is below, so only a launch that would really pad reads the device);
    //  0: off on every arch;  otherwise: forced on every arch (an A/B or a box whose stall is not RDNA4).
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_GRID_STALL_PAD");
        return e == nullptr ? -1 : atoi(e);
    }();
    if (mode == 0) {
        return false;
    }
    const int64_t nblk = (int64_t) grid.x * grid.y * grid.z;
    const int64_t nthr = (int64_t) block.x * block.y * block.z;
    if (nblk <= 0 || (nblk % 256 != 0 && (nblk * nthr) % 65536 != 0)) {
        return false;
    }
    if (mode < 0 && !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return false;
    }
    static const bool debug = [] {
        const char * e = getenv("GGML_CUDA_GRID_STALL_PAD_DEBUG");
        return e != nullptr && atoi(e) != 0;
    }();
    const int64_t nblk_pad = nblk + pad_blocks;
    if (nblk_pad % 256 == 0 || (nblk_pad * nthr) % 65536 == 0) {
        // A one-step pad adds a multiple of 256 blocks (a grid.x that is itself one): this launch cannot be padded
        // off the stall without adding a dimension, so do not spend an empty block row on it.
        if (debug && !quiet) {
            GGML_LOG_INFO("grid-stall-pad: %s grid=(%u,%u,%u) %lld blocks: NO pad possible (+%lld keeps the multiple)\n",
                          site ? site : "?", grid.x, grid.y, grid.z, (long long) nblk, (long long) pad_blocks);
        }
        return false;
    }
    if (debug && !quiet) {
        GGML_LOG_INFO("grid-stall-pad: %s grid=(%u,%u,%u) block=(%u,%u,%u): %lld -> %lld blocks\n",
                      site ? site : "?", grid.x, grid.y, grid.z,
                      block.x, block.y, block.z, (long long) nblk, (long long) nblk_pad);
    }
    return true;
#else
    GGML_UNUSED(grid);
    GGML_UNUSED(block);
    GGML_UNUSED(site);
    GGML_UNUSED(pad_blocks);
    GGML_UNUSED(quiet);
    return false;
#endif // defined(GGML_USE_HIP)
}

// Issue/TODO #42: the shared device-allocation helper (defined in ggml-cuda.cu).  It yields the
// lowest-priority MoE expert-cache arena when an allocation cannot otherwise be satisfied, so every
// device allocation inherits the same fail-soft policy.
cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device);

// GGML_CUDA_DISABLE_FUSION: the master fusion kill-switch (defined in ggml-cuda.cu).  Shared because
// the fusion dispatcher lives in its own TU (ggml-cuda-try-fuse.cu).
bool ggml_cuda_fusion_disabled(int device);

// The per-graph READER COUNTS (TODO #379, defined in ggml-cuda-try-fuse.cuh): one pass over a graph that fills
// every tensor's reader count, so a fusion matcher's whole-graph count is a lookup.
struct ggml_cuda_use_counts;
// The number of node sources that read `t` in `cgraph` -- directly, or through a view (`src->view_src`).  `uc` is
// the node loop's per-graph index; when it is null (a caller outside the loop) the count walks the graph.
// GGML_CUDA_USE_COUNT_INDEX=0 selects the walk, =2 runs both and aborts on a different answer (the oracle).
int ggml_cuda_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t, const ggml_cuda_use_counts * uc);

#define GGML_CUDA_HC_Q8_CNT 1024
#define GGML_CUDA_HC_DOWN_DONE 1024   // >= n_tokens * (hc_lr/32) of the Q8_0 hc_mix band
#define GGML_CUDA_MOE_GLU_Q8_CNT 4096
#define GGML_CUDA_MOE_RED_CNT 4096
#define GGML_CUDA_GDN_NG_CNT 1024     // >= n_seqs * H of the GDN norm fold (ggml_cuda_gdn_ng_*)

// The GDN output gated norm the next GATED_DELTA_NET launch may produce (ggml_cuda_gdn_ng_arm, try-fuse at the GDN node;
// taken by the decode kernel launch in gated_delta_net.cu)
struct ggml_cuda_gdn_ng_request {
    const ggml_tensor * gdn  = nullptr;   // the GATED_DELTA_NET node
    const ggml_tensor * rn   = nullptr;   // RMS_NORM(attn view): skipped with its MUL when taken
    const ggml_tensor * z    = nullptr;   // the gate operand
    const ggml_tensor * w    = nullptr;   // the norm weight
    const ggml_tensor * mm   = nullptr;   // the ssm_out matmul, whose Q8_1 input the launch writes
    float               eps  = 0.0f;
    int                 gate_at   = -1;   // the gate UNARY: skipped with its MUL (and the MUL's reshape) when taken
    int                 gate_skip = 0;
};

// r496 (issue #485): the two residency knobs a cuBLAS handle obeys.  Read from the environment when the
// handle is first created in a context, so per-process (both the mtmd clip context and the text context see
// the same value).  Definitions and the measurements behind the defaults are in ggml-cuda.cu:
//   ggml_cuda_cublas_ws_mib()      -- llama.cpp's own `cublasSetWorkspace` buffer, GGML_CUDA_CUBLAS_WS_MIB
//                                     (default 8; 0 = hand rocBLAS no workspace at all)
//   ggml_cuda_rocblas_devmem_mib() -- what ROCBLAS_DEVICE_MEMORY_SIZE was exported as,
//                                     GGML_CUDA_ROCBLAS_DEVMEM_MIB (default 8; 0 = rocBLAS left alone)
int  ggml_cuda_cublas_ws_mib();
long ggml_cuda_rocblas_devmem_mib();

// Row copies of up to four GET_ROWS that share one index tensor (the rs_replay GDN pending-input gathers pk / pv / pgb on
// s_copy): dst[m] row r = src[m] row ids[r], ncols[m] floats (ggml_cuda_get_rows_batch_try_fuse; also run as extra blocks of
// the window-form conv + Q8_0 gate / beta launch, gdn_conv_front_q8gb_kernel).
struct ggml_cuda_rows_copy_args {
    const char    * src[4]   = { nullptr, nullptr, nullptr, nullptr };
    char          * dst[4]   = { nullptr, nullptr, nullptr, nullptr };
    int64_t         ncols[4] = { 0, 0, 0, 0 };
    int64_t         nb01[4]  = { 0, 0, 0, 0 };   // source row pitch in bytes
    int64_t         nb1[4]   = { 0, 0, 0, 0 };   // destination row pitch in bytes
    size_t          srcn[4]  = { 0, 0, 0, 0 };   // source tensor bytes (overlap checks only)
    int             n        = 0;
    const int32_t * ids      = nullptr;
    int64_t         nrows    = 0;
};
void ggml_cuda_rows_copy_launch(const ggml_cuda_rows_copy_args & a, cudaStream_t stream);


// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;
    // Per-context staging order guard: the event must not outlive this context's streams.
    cudaEvent_t moe_stage_order_ev = nullptr;
    uint64_t    moe_stage_order_seq = 0;
    bool        moe_stage_order_valid = false;

    // Host-pinned ring for the strided splice H2D (see `ggml_backend_cuda_set_tensor_2d_async`,
    // `stride_tensor == size && n_copies > 1`).  Owned by the context so the events and pinned
    // buffers are torn down with its streams.  A function-local static ring outlived a *temporary*
    // backend's streams -- the loader's `-lm none` async uploader creates its own meta backend and
    // frees it after the load -- so a later decode reuse of a slot recorded by that backend failed
    // `hipEventSynchronize` with `hipErrorUnknown`.
    struct splice_pin_slot {
        ggml_host_alloc_t alloc = nullptr;
        void *      buf = nullptr;
        size_t      sz  = 0;
        cudaEvent_t ev  = nullptr;
    };
    std::vector<splice_pin_slot> splice_pin_ring;
    int                          splice_pin_idx = 0;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // GET_ROWS state gathers skipped in the current graph evaluation; the GDN reading them loads the cache rows itself
    std::vector<const ggml_tensor *> gdn_deferred_gathers;
    // an rs_replay conv tail store skipped at its CONCAT (ggml_cuda_gdn_conv_tail_try_fuse) that the window-form conv launch
    // has not written yet; must be nullptr again by the next skip and at the next graph evaluation
    const ggml_tensor * gdn_tail_pending = nullptr;
    // an rs_replay GDN conv whose window is read straight from the cache row (ggml_cuda_gdn_conv_row_decide), decided once
    // at the history gather g1: g1 and the window gather g2 launch nothing, the tail CONCAT must pend its store, and the
    // CONT must launch the window form in the row form, which clears it.  g1 == nullptr: none outstanding (also required
    // at the next graph evaluation).
    struct gdn_conv_row_rec {
        const ggml_tensor * g1       = nullptr; // GET_ROWS(conv_states_all, s_copy): the history row
        const ggml_tensor * g2       = nullptr; // GET_ROWS(hist, win_cols): the window
        const ggml_tensor * tail_cc  = nullptr; // the tail store's CONCAT and CPY
        const ggml_tensor * tail_cpy = nullptr;
        const ggml_tensor * cont     = nullptr; // the window form's CONT(TRANSPOSE(window))
        const ggml_tensor * cache    = nullptr; // g1->src[0]
        const ggml_tensor * ids      = nullptr; // g1->src[1] (s_copy)
        const ggml_tensor * cols     = nullptr; // g2->src[1] (win_cols)
        size_t  offs = 0;                       // the history within the row, bytes
        int64_t cs   = 0;                       // the history's column stride, floats
    } gdn_row_rec;
    // the pending-input gathers a GET_ROWS batch left to the window-form conv + Q8_0 / F32 gate / beta launch at `cont`
    // (ggml_cuda_get_rows_batch_try_fuse): that launch copies them, or the CONT launches them first when it does not take
    // them; any later node launches them if the CONT was passed (ggml_cuda_try_fuse).  cont == nullptr: none outstanding
    // (also required at the next graph evaluation).
    struct gdn_grb_rec_t {
        const ggml_tensor *      cont     = nullptr;
        int                      cont_idx = -1;
        int                      until    = -1;   // the last node the batch hazard scan covered (the chain's SIGMOID)
        ggml_cuda_rows_copy_args a;
    } gdn_grb_rec;
    // the window-form conv + F32 gate / beta one launch (gdn-conv.cu) in the current graph evaluation: launches that took the
    // chain, launches that did not, and the first decline's reason (GGML_CUDA_GDN_FRONT_GB_LOG=1 prints them per graph)
    int gdn_fgb_fold = 0, gdn_fgb_decl = 0, gdn_fgb_why = 0;
    // the current graph evaluation has a merged GDN gate / beta chain (qwen4exp's ssm_beta_alpha,
    // ggml_cuda_gate_beta_merged_pattern) somewhere: one pass per evaluation, so the verify-width GDN folds that only
    // exist for that form (the NG replay scan, the conv + Q8_0 gate / beta launch, its gather copies) cost nothing on
    // other models (Flash-Next's separate F32 alpha / beta projections)
    bool gdn_merged_gb = false;
    int gdn_grb_fold = 0;   // GET_ROWS batches the conv + Q8_0 gate / beta launch copied (GDN_FRONT_GB_LOG)
    // the graph loop's GDN gather deferral state, so that a fusion that takes several GET_ROWS nodes
    // (ggml_cuda_get_rows_batch_try_fuse) can ask the same questions for a later node it would take:
    // the per-graph index (ggml_cuda_gdn_gather_index *), its mode, -1 when the deferral is off
    void * gdn_gather_index_cur = nullptr;
    int    gdn_gather_mode_cur  = -1;
    // the graph loop's per-graph reader counts (ggml_cuda_use_counts *), so that a fusion matcher's reader
    // count is a lookup instead of a whole-graph walk; null outside the node loop
    const void * use_counts_cur = nullptr;


    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Map from (first_node_ptr, token count) to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe), and a separate
    // graph per decode/verify width.
    std::unordered_map<ggml_cuda_graph_key, std::unique_ptr<ggml_cuda_graph>, ggml_cuda_graph_key_hash> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // Keyed by (first node, token width, weight identity, structural signature); see ggml_cuda_graph_key.
    // Defined in ggml-cuda.cu, which includes graph.cuh: the body needs the complete ggml_cuda_graph.
    ggml_cuda_graph * cuda_graph(const ggml_cuda_graph_key & key, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    // Per-graph cache of quantized Q8_1 matmul inputs.
    // The decode mmvq launcher quantizes src1 to Q8_1 before every matmul.
    // Matmuls sharing the same src1 data (e.g. the qkv/z/alpha/beta projections
    // of one layer, or views of the same tensor) quantize it once and reuse the
    // result. Entries are keyed by the view root of src1 (the tensor that owns
    // the data) plus the data pointer and the quantize layout, so strided views
    // never collide and stack-allocated per-expert slices of the mul_mat_id
    // fallback (same tensor address, distinct data) never reuse each other's
    // quantized tokens. The cache is valid only within one graph execution: a
    // tensor is written once and its data is immutable until the next graph.
    // Cleared at graph start; entries are also keyed by the stream they were
    // quantized on, so forked streams never read unsynchronized data.
    struct q8_1_cache_entry {
        const ggml_tensor * src1 = nullptr;
        // Root and root data resolved at insertion time (while the caller's tensor is live), so
        // invalidation never walks a cached tensor pointer that may since have gone out of scope.
        const ggml_tensor * root = nullptr;
        const void * data = nullptr;
        const void * root_data = nullptr;
        int stream_no = 0;
        int64_t ne10 = 0;
        int64_t ne11 = 0;
        int64_t ne12 = 0;
        int64_t ne13 = 0;
        int64_t s11 = 0;
        int64_t s12 = 0;
        int64_t s13 = 0;
        size_t offset = 0;
        size_t size   = 0;
        int    layout = 0; // 0: block_q8_1, 1: block_q8_1x2_half (mmvq.cu)
    };
    char * q8_1_arena = nullptr;
    size_t q8_1_arena_size = 0;
    std::vector<char *> q8_1_arena_retired;

    // hc_mix_bf16_up_collapse2 Q8_1 epilogue: per-group row counters, one slice per stream (zeroed once, the
    // kernel resets every counter it completes)
    int * hc_q8_cnt = nullptr;
    // Q8_0 hc_mix_down_dots: per (token, v group) row counters, one slice per stream; zeroed ONCE at allocation,
    // for EVERY stream slice, by a synchronous memset (so no stream can ever observe an unzeroed slice, which an
    // async memset on the allocating stream alone could not promise), and the finisher block resets each counter it
    // completes.  Hence no per-call memset launch.
    unsigned int * hc_down_done = nullptr;
    int * moe_glu_q8_cnt = nullptr;
    int * moe_red_cnt = nullptr;
    // The packed FA KV-group bitmap (`flash_attn_mask_to_KV_blocks`) shared by the attention layers of ONE graph
    // evaluation (fattn.cu, GGML_CUDA_FA_KQ_BLOCKS_REUSE -- opt-in, off by default), owned by the context and freed
    // with it (ggml_cuda_fattn_kq_blocks_free).  There is ONE buffer per context, so the guard is "the same
    // evaluation on the same stream": a second evaluation of this context, or another stream inside one
    // evaluation, declines and builds its own copy into the pool as before.  A captured graph bakes the pointer
    // in, so the buffer is never allocated inside a capture (a site that would need that declines instead).
    struct fattn_kq_blocks_state {
        uint64_t            n_eval     = 0;       // graph evaluations started on this context
        uint64_t            calls      = 0;       // producer sites reached (both arms: the census must not be vacuous OFF)
        uint64_t            eval       = 0;       // the evaluation `buf` was last built in (0: none)
        const ggml_tensor * mask       = nullptr;
        const void *        data       = nullptr; // mask->data of the build (a view can move within one tensor)
        int64_t             key[8]     = {};      // the producer's arguments besides the mask, plus ncols1
        cudaStream_t        stream     = nullptr;
        uint32_t *          buf        = nullptr; // allocated on first use (64 KiB)
        uint64_t            built      = 0;       // census (GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1)
        uint64_t            reused     = 0;
        // why a site declined -- one counter each, so an arm can say WHICH branch it took
        uint64_t            fb_noeval  = 0;       // no graph evaluation started on this context yet
        uint64_t            fb_stream  = 0;       // another stream of the same evaluation
        uint64_t            fb_size    = 0;       // the bitmap is larger than the shared buffer
        uint64_t            fb_capture = 0;       // the buffer does not exist and this is a graph capture
        uint64_t            fb_nomem   = 0;       // the 64 KiB buffer could not be allocated
    } fattn_kq;
    // The same for the derived mask (ggml_cuda_fattn_kq_derived_reuse): one slot per mask of the graph (e.g. full and sliding window).
    struct fattn_kq_derived_state {
        static constexpr int    n_slots    = 4;
        static constexpr size_t slot_words = 1024;   // 32768 groups of 256 KV cells
        struct {
            uint64_t     eval      = 0;              // the evaluation (fattn_kq.n_eval) the slot was last built in
            const void * data[3]   = {};             // cell_pos, tok_lo, tok_hi
            int64_t      n_kv      = 0;
            int64_t      n_tps     = 0;
            int          n_streams = 0;              // Q stream count (bitmap grid y)
            int          n_d_streams = 0;            // derived descriptor stream count (cell_pos ne[1])
            cudaStream_t stream    = nullptr;
        } slots[n_slots];
        uint32_t * buf   = nullptr;                  // allocated on first use, never while a graph is captured
        bool       nomem = false;
        uint64_t   calls     = 0;                    // census (GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1)
        uint64_t   built     = 0;
        uint64_t   reused    = 0;
        uint64_t   fb_off    = 0;                    // kill switch off
        uint64_t   fb_noeval = 0;                    // no graph evaluation started on this context yet
        uint64_t   fb_size   = 0;                    // the bitmap is larger than one slot
        uint64_t   fb_capture = 0;                   // the buffer does not exist and this is a graph capture
        uint64_t   fb_nomem  = 0;                    // the 16 KiB buffer could not be allocated
        uint64_t   fb_full   = 0;                    // all slots hold other masks of this evaluation
    } fattn_kq_derived;
    // MoE down + weighted reduction fold (ggml_cuda_mwr_fold_mark): armed at the down MUL_MAT_ID for its mmvq launch, which
    // then also writes the reduction; the reduction fusion at (mwr_done_graph, mwr_done_idx) launches nothing.
    const ggml_tensor * mwr_fold_experts = nullptr;
    const ggml_tensor * mwr_fold_weights = nullptr;
    const ggml_tensor * mwr_fold_scale   = nullptr;
    ggml_tensor *       mwr_fold_dst     = nullptr;
    // the down matmul's own weight scale (ggml_get_src_scale(dst, 0)): the graph applies it as a post-pass over the
    // output the fold consumes in-register, so the fold applies it itself (issue #408).  per_expert indexes it through
    // mwr_fold_ids; the per-channel x per-expert form is refused at ARM time.
    const ggml_tensor * mwr_fold_wscale  = nullptr;
    bool                mwr_fold_wscale_per_expert = false;
    const ggml_tensor * mwr_fold_ids     = nullptr;
    int                 mwr_fold_idx     = -1;
    const ggml_cgraph * mwr_fold_graph   = nullptr;
    // The fold's two family decisions, taken by the layer that OWNS the reduction (ggml_cuda_mwr_exact()/_debug(), in
    // moe-weighted-reduction.cu) at ARM time and carried here so the mmvq launcher, in F2, never names a kernel-family
    // symbol (patch-restructure T4, LAYER-MAP.md §5.2).  Valid exactly when `mwr_fold_experts` is the launched node.
    bool                mwr_fold_contract = false;  // the reduction's arithmetic: contract the fold's MUL+ADD or not
    bool                mwr_fold_bf16_add_fused = true;  // BF16 chain: graph fused_add (true) vs per-add rounding
    bool                mwr_fold_log      = false;  // the MWR_DEBUG census lines for this fold
    const ggml_cgraph * mwr_done_graph   = nullptr;
    int                 mwr_done_idx     = -1;
    // Q norm+rope deferred to its layer's K norm+rope node (one rms_norm_mul_rope_f32_qk_pair launch): the Q chain at
    // qk_pend_i of qk_pend_graph, the K chain at qk_pend_j
    const ggml_cgraph * qk_pend_graph = nullptr;
    int                 qk_pend_i     = -1;
    int                 qk_pend_j     = -1;
    // gemma4's plain V norm between the two chains, folded into the pair's V row write (ggml_cuda_qk_pair_vnorm_ok)
    const ggml_tensor * qk_pend_vnorm = nullptr;
    // (expert slot, 32-row group) counters of the fused MoE gate/up -> Q8_1 publish (mul_mat_vec_q_moe); self-resetting
    int * moe_red_counters() {
        if (moe_red_cnt == nullptr) {
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &moe_red_cnt, GGML_CUDA_MAX_STREAMS*GGML_CUDA_MOE_RED_CNT*sizeof(int), device));
            CUDA_CHECK(cudaMemsetAsync(moe_red_cnt, 0, GGML_CUDA_MAX_STREAMS*GGML_CUDA_MOE_RED_CNT*sizeof(int), stream()));
        }
        return moe_red_cnt + curr_stream_no*GGML_CUDA_MOE_RED_CNT;
    }

    int * moe_glu_q8_counters() {
        if (moe_glu_q8_cnt == nullptr) {
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &moe_glu_q8_cnt, GGML_CUDA_MAX_STREAMS*GGML_CUDA_MOE_GLU_Q8_CNT*sizeof(int), device));
            CUDA_CHECK(cudaMemsetAsync(moe_glu_q8_cnt, 0, GGML_CUDA_MAX_STREAMS*GGML_CUDA_MOE_GLU_Q8_CNT*sizeof(int), stream()));
        }
        return moe_glu_q8_cnt + curr_stream_no*GGML_CUDA_MOE_GLU_Q8_CNT;
    }

    int * hc_q8_counters() {
        if (hc_q8_cnt == nullptr) {
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &hc_q8_cnt, GGML_CUDA_MAX_STREAMS*GGML_CUDA_HC_Q8_CNT*sizeof(int), device));
            CUDA_CHECK(cudaMemsetAsync(hc_q8_cnt, 0, GGML_CUDA_MAX_STREAMS*GGML_CUDA_HC_Q8_CNT*sizeof(int), stream()));
        }
        return hc_q8_cnt + curr_stream_no*GGML_CUDA_HC_Q8_CNT;
    }

    // ggml_cuda_gdn_ng_*: per (sequence, head) counters, one slice per stream, zeroed once for every slice by a synchronous
    // memset (as hc_down_done); the finisher resets each counter it completes
    int * gdn_ng_counters() {
        if (gdn_ng_cnt == nullptr) {
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &gdn_ng_cnt, GGML_CUDA_MAX_STREAMS*GGML_CUDA_GDN_NG_CNT*sizeof(int), device));
            CUDA_CHECK(cudaMemset(gdn_ng_cnt, 0, GGML_CUDA_MAX_STREAMS*GGML_CUDA_GDN_NG_CNT*sizeof(int)));
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        return gdn_ng_cnt + curr_stream_no*GGML_CUDA_GDN_NG_CNT;
    }

    unsigned int * hc_down_done_counters() {
        if (hc_down_done == nullptr) {
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &hc_down_done, GGML_CUDA_MAX_STREAMS*GGML_CUDA_HC_DOWN_DONE*sizeof(unsigned int), device));
            CUDA_CHECK(cudaMemset(hc_down_done, 0, GGML_CUDA_MAX_STREAMS*GGML_CUDA_HC_DOWN_DONE*sizeof(unsigned int)));
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        return hc_down_done + curr_stream_no*GGML_CUDA_HC_DOWN_DONE;
    }

    // GLU -> Q8_1 (verify band): ggml_cuda_try_fuse sets these for the GLU node it is about to leave to the regular
    // launcher when the next matmul over its output takes the mmvq path; the GLU launcher then also writes that
    // matmul's Q8_1 activation into the quantize cache.  Reset on every try_fuse call, so they never outlive the node.
    const ggml_tensor * glu_q8_1_node = nullptr;
    // WIP STEP 4 (RDNA4 MXFP4 bit 3): the up MUL_MAT_ID fused with its Clamped-ReLU^2 chain.  Recorded at the up
    // node, consumed by the matmul launcher, then the SCALE node skips the 5 chain nodes if the fused launch ran.
    const ggml_tensor * nmx_up_act_up      = nullptr;
    ggml_tensor *       nmx_up_act_out     = nullptr;
    const ggml_tensor * nmx_up_act_s1      = nullptr;
    float               nmx_up_act_scale   = 0.0f;
    float               nmx_up_act_softcap = 0.0f;
    bool                nmx_up_act_fused   = false;
    // WIP STEP 5 bit 2: NemoChonk q|k|v projections write directly into the concat destination (the two CONCAT
    // nodes are skipped).  Filled at the first projection node, read by the cublas / MMB exact launchers.
    const ggml_tensor * nmx_cat_node[3] = {};
    float *             nmx_cat_ptr[3]  = {};
    int64_t             nmx_cat_ldc[3]  = {};
    int                 nmx_cat_n       = 0;
    const ggml_tensor * nmx_cat_skip1   = nullptr;
    // GDN output norm (RMS_NORM + MUL) skipped at its node; the gate -> Q8_1 kernel computes it (ggml_cuda_gdn_norm_gate_*)
    const ggml_tensor * gdn_norm_pending = nullptr;
    int                 gdn_norm_gate_at = -1;   // the gate node that computes it
    // GDN output gated norm produced by the GDN launch (ggml_cuda_gdn_ng_*): the armed request, and once a launch took
    // it, the norm node and the gate node the try-fuse skips
    ggml_cuda_gdn_ng_request gdn_ng_req;
    const ggml_tensor *      gdn_ng_rn        = nullptr;
    int                      gdn_ng_gate_at   = -1;
    int                      gdn_ng_gate_skip = 0;
    int *                    gdn_ng_cnt       = nullptr;
    // census (GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS=1, logged when the context is freed): [0] SIGMOID and [1] SILU gates
    // the gate -> Q8_1 kernel took with the norm, and [2] SILU gates it would have taken but
    // GGML_CUDA_FUSE_GDN_NORM_GATE_SILU=0 declined.  All three are counted AT THE GATE NODE, i.e. where the host walks
    // the graph, so a replayed graph adds nothing.
    uint64_t            gdn_norm_gate_census[3] = {};
    // census (GGML_CUDA_TQ_CENSUS=1, logged when the context is freed): TQ1_0 / TQ2_0 weights, [0] MUL_MAT through the
    // small-batch kernel, [1] MUL_MAT through the MMA kernel, [2] GET_ROWS, [3] decode launches of the vec kernel, [4] the
    // nodes they took on top of the first matmul (fused matmuls and ADDs; GGML_CUDA_TQ_FUSE=0: none).  Host-side calls: a replayed graph
    // adds nothing.
    uint64_t            tq_census[5] = {};
    // census (GGML_CUDA_MOE_KQ_CENSUS=1, logged when the context is freed): the routed-expert k-quant GEMMs.  The int8 kernel
    // (mmq-moe-kq.cu), per routed-compact MMQ launch of a Q4_K / Q5_K / Q6_K expert matrix: [0] taken (with
    // GGML_CUDA_MOE_KQ_GEMM_CHECK=1: run as a check after MMQ), left to MMQ because [1] J != 32, [2] the activations are Q4,
    // [3] the expert source is in place, [4] another reason (Q6_K -- this kernel's Q6_K variant measured 2.3x slower than MMQ and
    // always declines -- not RDNA4, several samples, a CUDA pass, GGML_CUDA_DISABLE_MOE_KQ_GEMM=1).  The early WMMA path
    // (mmq-moe-kq-f16.cu: the exact INT8-WMMA k-quant path and exact INT8-WMMA IQ path are default ON,
    // `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` disables the k-quant path and `GGML_CUDA_MOE_KQ_I8_IQ=0` disables the IQ path;
    // the f16 k-quant / IQ paths are opt-in `GGML_CUDA_MOE_KQ_F16=1` / `GGML_CUDA_MOE_KQ_F16_IQ=1`), per MUL_MAT_ID or gate / up
    // pair: [5] taken, [6] declined (type, shape, expert count, a fusion, not RDNA4), [7] taken as the fused
    // {gate, up, SwiGLU} triple (GGML_CUDA_MOE_KQ_F16_GLU=0 turns that fusion off; the counter proves it ran, because
    // a bit-identical fusion is invisible to a text arm).  Host-side calls: a replayed graph adds nothing.
    uint64_t            moe_kq_census[8] = {};
    const ggml_tensor * glu_q8_1_mm   = nullptr;
    std::vector<q8_1_cache_entry> q8_1_cache;
    size_t q8_1_arena_pos = 0;

    void q8_1_cache_clear() {
        q8_1_cache.clear();
        q8_1_arena_pos = 0;
    }

    // A node that writes a tensor whose root is a cached Q8_1 source (or aliases its data) makes the
    // cached rows stale: drop those entries.  Only entries that predate this node (index < old_count)
    // are dropped: a fused producer registers and fills its output's entry at this node, and that one
    // is current.  The cache comment's "written once" holds for graph inputs, not for an in-place op
    // between two MUL_MATs over the same activation.
    void q8_1_cache_invalidate_written(const ggml_tensor * node, size_t old_count) {
        if (q8_1_cache.empty() || node == nullptr) {
            return;
        }
        if (old_count > q8_1_cache.size()) {
            old_count = q8_1_cache.size();
        }
        const ggml_tensor * root = node;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        const void * data = root->data;
        if (data == nullptr) {
            return;
        }
        size_t w = 0;
        for (size_t i = 0; i < q8_1_cache.size(); ++i) {
            const auto & e = q8_1_cache[i];
            if (i < old_count) {
                const bool aliases = (e.data == data) || (e.root_data == data);
                if (e.src1 == root || e.root == root || aliases) {
                    continue; // stale: written by this node
                }
            }
            q8_1_cache[w++] = e;
        }
        q8_1_cache.resize(w);
    }

    // Returns the cached buffer for (src1, stream_no, layout) if present,
    // otherwise allocates a new one from the arena and records it. The buffer
    // is valid until the next q8_1_cache_clear().
    // Canonical row layout of a (ne11, ne12, ne13) x (s11, s12, s13) activation: size-1 dims dropped, a dim merged
    // into the previous one when it continues it contiguously; out = (n, s) pairs, padded with (1, 0).
    static void q8_1_rows_canon(int64_t ne11, int64_t ne12, int64_t ne13, int64_t s11, int64_t s12, int64_t s13, int64_t out[6]) {
        const int64_t ne[3] = { ne11, ne12, ne13 };
        const int64_t st[3] = { s11, s12, s13 };
        int k = 0;
        for (int i = 0; i < 3; i++) {
            if (ne[i] == 1) {
                continue;
            }
            if (k > 0 && st[i] == out[2*(k - 1)]*out[2*(k - 1) + 1]) {
                out[2*(k - 1)] *= ne[i];
                continue;
            }
            out[2*k] = ne[i];
            out[2*k + 1] = st[i];
            k++;
        }
        for (; k < 3; k++) {
            out[2*k] = 1;
            out[2*k + 1] = 0;
        }
    }

    void * q8_1_cache_get(const ggml_tensor * src1, int stream_no, size_t size,
                          int64_t ne10, int64_t ne11, int64_t ne12, int64_t ne13,
                          int64_t s11, int64_t s12, int64_t s13, bool & found, const int layout = 0) {
        // Match on the row layout rather than the raw shape: the quantized buffer holds the rows in (i13, i12, i11)
        // order, so two descriptions with the same canonical rows (size-1 dims dropped, contiguous dims merged) are
        // byte-identical -- e.g. the MUL_MAT_ID view [K, 1, n] and the MUL_MAT view [K, n] of one activation.
        // GGML_CUDA_Q8_1_CACHE_EXACT=1 restores the exact-shape match (A/B).
        static const bool exact = getenv("GGML_CUDA_Q8_1_CACHE_EXACT") != nullptr;
        int64_t c[6];
        q8_1_rows_canon(ne11, ne12, ne13, s11, s12, s13, c);
        for (const auto & e : q8_1_cache) {
            if (e.src1 != src1 || e.data != src1->data || e.stream_no != stream_no || e.ne10 != ne10 || e.layout != layout) {
                continue;
            }
            bool same;
            if (exact) {
                same = e.ne11 == ne11 && e.ne12 == ne12 && e.ne13 == ne13 && e.s11 == s11 && e.s12 == s12 && e.s13 == s13;
            } else {
                int64_t ce[6];
                q8_1_rows_canon(e.ne11, e.ne12, e.ne13, e.s11, e.s12, e.s13, ce);
                same = memcmp(c, ce, sizeof(c)) == 0;
            }
            if (same) {
                found = true;
                return q8_1_arena + e.offset;
            }
        }
        found = false;
        if (q8_1_arena_pos + size > q8_1_arena_size) {
            // Diagnostic hook (GGML_CUDA_Q8_1_ARENA_MIB, default 32): a lower minimum makes the grow-and-copy
            // path reachable many times in a short run (gate 82).  Never needed to run the delivery.
            static const size_t min_arena_size = [] {
                const char * e = getenv("GGML_CUDA_Q8_1_ARENA_MIB");
                const long long mib = e != nullptr ? atoll(e) : 0;
                return mib > 0 ? (size_t) mib << 20 : (size_t(1) << 25);
            }();
            const size_t new_size = std::max(min_arena_size, 2*(q8_1_arena_pos + size));
            char * new_arena = nullptr;
            // Issue/TODO #42: go through the shared helper, not a bare cudaMalloc -- it yields the
            // lowest-priority MoE expert-cache arena on OOM instead of aborting the run (measured: this
            // exact allocation was the one that failed when the arena held the last free VRAM).
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &new_arena, new_size, device));
            if (q8_1_arena != nullptr) {
                // The copy runs on the null stream and is not ordered with launches on our non-blocking streams.
                // Wait for the writers into the old arena first, then for the copy itself before any later launch
                // can read the new arena (a device-to-device copy may return before it is complete on HIP).
                // Growth is rare (the arena starts at 32 MiB and at least doubles).
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(new_arena, q8_1_arena, q8_1_arena_pos, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaDeviceSynchronize());
                // Captured CUDA/HIP graphs keep pointers into the old arena, and the multi-token graph that
                // grows it is never captured, so the next decode replay would write to freed memory (page fault
                // in quantize_q8_1 under -sm tensor -ub 2048).  Keep it until the context is destroyed.
                // GGML_CUDA_Q8_1_ARENA_FREE_OLD=1 restores the immediate free (A/B / bisect only).
                static const bool free_old = getenv("GGML_CUDA_Q8_1_ARENA_FREE_OLD") != nullptr;
                if (free_old) {
                    CUDA_CHECK(cudaFree(q8_1_arena));
                } else {
                    q8_1_arena_retired.push_back(q8_1_arena);
                }
            }
            q8_1_arena = new_arena;
            q8_1_arena_size = new_size;
        }
        void * data = q8_1_arena + q8_1_arena_pos;
        const ggml_tensor * src1_root = src1;
        while (src1_root->view_src != nullptr) {
            src1_root = src1_root->view_src;
        }
        q8_1_cache.push_back({ src1, src1_root, src1->data, src1_root->data, stream_no, ne10, ne11, ne12, ne13,
                               s11, s12, s13, q8_1_arena_pos, size, layout });
        q8_1_arena_pos += size;
        return data;
    }

    // Stale-source-pointer guard for the on-the-fly Q8_1 quantize / fused-write launches: the
    // source read range (the tensor's own ne/nb extent) must lie within the root tensor's
    // buffer allocation.  A compute buffer that is reallocated while a cache entry still
    // matches keeps the stored identity true but leaves the source pointer stale; without
    // this the kernel faults (MEMORY_APERTURE_VIOLATION) or silently reads reused memory.
    // Log the layout and return false so the caller aborts.  A pointer fully outside the
    // buffer is not this fault class (some buffer types keep the data elsewhere): let it run.
    static bool q8_1_src_range_ok(const ggml_tensor * src, const void * src_d) {
        if (src == nullptr || src_d == nullptr) {
            return true;
        }
        const ggml_tensor * root = src;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        if (root->buffer == nullptr) {
            return true;
        }
        const char * base  = reinterpret_cast<const char *>(ggml_backend_buffer_get_base(root->buffer));
        const size_t  bsize = ggml_backend_buffer_get_size(root->buffer);
        if (base == nullptr || bsize == 0) {
            return true;
        }
        const char * p = reinterpret_cast<const char *>(src_d);
        if (p < base || p >= base + bsize) {
            return true;
        }
        if (src->ne[0] <= 0 || src->ne[1] <= 0 || src->ne[2] <= 0 || src->ne[3] <= 0) {
            return true;
        }
        const size_t bytes = (size_t) src->ne[0] * ggml_element_size(src) +
                             (size_t) ((src->ne[1] - 1) * src->nb[1] +
                                       (src->ne[2] - 1) * src->nb[2] +
                                       (src->ne[3] - 1) * src->nb[3]);
        if (p + bytes > base + bsize) {
            GGML_LOG_ERROR("%s: q8_1 source out of range (stale pointer?): tensor '%s' data=%p, root '%s' "
                         "data=%p, buffer=[%p, %p), bytes=%zu, ne=(%lld, %lld, %lld, %lld), "
                         "nb=(%llu, %llu, %llu, %llu)\n",
                         __func__, src->name, (const void *) src_d, root->name, (const void *) root->data,
                         (const void *) base, (const void *) (base + bsize), bytes,
                         (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2], (long long) src->ne[3],
                         (unsigned long long) src->nb[0], (unsigned long long) src->nb[1], (unsigned long long) src->nb[2],
                         (unsigned long long) src->nb[3]);
            return false;
        }
        return true;
    }

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    // Issue #30 TODO 21: F16 staging scratch for a native-capable (q8_0/q4_0/bf16) K/V operand at
    // prefill.  A prefill stages (the conversion is amortised over many query rows, and the F16
    // tiles then feed the cp_async pipeline) while decode/verify reads the raw cache, so this
    // buffer is only ever touched by a multi-token graph -- which is never CUDA-graph captured (see
    // the prefill skip in ggml_backend_cuda_graph_compute).  It is therefore safe to allocate it
    // here instead of reserving it in the compute graph, where the reserve sizes it for n_ctx (up
    // to ~800 MiB per GPU at a 200k context) even though the real scratch tracks the prefix length.
    // One arena per stream (concurrent streams can be staging at the same time), bounding the
    // retained memory to ~1.25x the largest request: the generic pool retains every distinct size,
    // and this request grows with the prefix, so a long prefill would leave ~150 buffers cached.
    // The growth policy is not a performance lever (exact-fit realloc measured the same).
    char * fattn_stage[GGML_CUDA_MAX_STREAMS]      = {};
    size_t fattn_stage_size[GGML_CUDA_MAX_STREAMS] = {};
    // wip/slab-transient-absorption: the arena is served from the slab's wide-phase auxiliary region when
    // the slab is live, so it must not be cudaFree'd and its pointer is only valid for `_gen`.
    bool   fattn_stage_slab[GGML_CUDA_MAX_STREAMS]     = {};
    size_t fattn_stage_slab_gen[GGML_CUDA_MAX_STREAMS] = {};
    bool   fattn_stage_oom_warned                  = false;

    // Total bytes currently held by the per-stream FA prefill staging arenas that live OUTSIDE the slab.
    // Those are a raw device allocation outside the compute-graph reserve, so llama_get_memory_breakdown
    // (and therefore --fit) cannot see them; this accessor is what the accounting hook reports.  A
    // slab-backed arena (wip/slab-transient-absorption) is part of the work region the scheduler already
    // reports, so counting it here would double-count it.
    // Set while this context's stream is inside a graph capture (r326).  A capture cannot grow the FA
    // staging arena below: `cudaMalloc`/`cudaFree` are illegal inside one (on CUDA they return
    // cudaErrorStreamCaptureUnsupported; HIP's relaxed capture mode lets them through, which is what
    // r326 measured, but relying on that would make the same code path behave differently per runtime).
    // Since `GGML_CUDA_GRAPH_MAX_TOKENS` (default 16) a 9..16-row FA op can be captured, and above the
    // <= 8-row band such an op STAGES, so it must not try to grow the arena from inside a capture: it
    // reads the K/V cache natively for that call instead -- the same arithmetic and the same tokens,
    // just without the once-per-ubatch F16 copy.
    bool capturing = false;
    std::atomic<std::thread::id> compute_thread { std::thread::id() }; // the thread of the last graph_compute
    // How many FA stage requests arrived while `capturing` (r326).  The first one logs a line, so a gate can
    // tell "9..16-row staged prefill ran inside a capture" from "it never did" instead of inferring it.
    size_t fattn_stage_capture_calls = 0;

    size_t fattn_stage_bytes() const {
        size_t total = 0;
        for (int i = 0; i < GGML_CUDA_MAX_STREAMS; ++i) {
            if (fattn_stage_slab[i]) {
                continue;
            }
            total += fattn_stage_size[i];
        }
        return total;
    }

    // Try to make the per-stream staging arena hold at least `size` bytes.  Returns the arena
    // (possibly larger than requested) on success, or nullptr when the device has no room for the
    // transient: the previous arena is kept so a later, smaller request can still be served.
    //
    // A nullptr must not abort the compute: the arena is a deep-prefill *speed* buffer, not a
    // correctness requirement (the caller falls back to reading the raw K/V cache, which is what
    // decode/verify does anyway).  The allocation is deliberately not part of the compute-graph
    // reserve -- the reserve sizes it for n_ctx -- so a llama-server --fit run can legitimately have
    // less free memory at the first deep prefill than the fit projected; failing here must degrade
    // to the native read, not kill the run.
    //
    // `size_hint`, when non-zero, is the eventual full size this arena will be asked for (the F16
    // size of the K/V view roots, capped per operand by GGML_CUDA_FA_STAGE_MAX_MB; computed by
    // launch_fattn).  It is a ceiling on the growth, not a target: a growth aims for at most 4x the
    // request that just arrived, so a shallow prompt does not commit the whole arena while a deep one
    // still reaches the hint in a few steps -- on Windows/WDDM a freed allocation stays committed
    // against the process, so the ladder must not climb 1.25x all the way (that strands roughly 5x
    // the final arena over a deep prefill) and it must not jump to the hint on the first tiny
    // request either (issue #237: 1 GiB per context on a 262144-token cache).  The hint is only
    // honoured when it stays within the optional-allocation free cap (the slab-active guard), and
    // the plain growth step still runs if it is refused or its cudaMalloc fails -- an oversized (or
    // unbounded) hint can never cost more than the pre-change path.  GGML_CUDA_FA_STAGE_PREALLOC=0
    // disables the hint (A/B and bisection).
    void * fattn_stage_try_get(int stream_no, size_t size, size_t size_hint = 0) {
        GGML_ASSERT(stream_no >= 0 && stream_no < GGML_CUDA_MAX_STREAMS);
        // wip/slab-transient-absorption: a slab-backed arena is only valid for the wide-phase generation
        // it was allocated in.  The region is released (and the generation bumped) at the prefill ->
        // decode transition, after which the arena may own those bytes.
        if (fattn_stage_slab[stream_no] &&
            fattn_stage_slab_gen[stream_no] != ggml_cuda_slab_wide_aux_gen(device)) {
            fattn_stage[stream_no]          = nullptr;
            fattn_stage_size[stream_no]     = 0;
            fattn_stage_slab[stream_no]     = false;
            fattn_stage_slab_gen[stream_no] = 0;
        }
        if (capturing && fattn_stage_capture_calls++ == 0) {
            GGML_LOG_WARN("%s: dev=%d: a staged FA op is running inside a graph capture (a 9..16-token graph "
                          "with a native-capable K/V cache); the staging arena is not grown from inside a "
                          "capture, so this call reads the K/V cache natively\n", __func__, device);
        }
        if (size > fattn_stage_size[stream_no]) {
            if (capturing) {
                // A capture cannot grow this arena (see `capturing` above).  Return nullptr so the caller
                // takes the native K/V read for this op; do NOT latch the OOM warning -- free VRAM was
                // never the reason, and the message would be a lie in every later report.
                return nullptr;
            }
            // 0 = the plain 1.25x ladder (pre-r53), 1 = the r156 ceiling (a growth aims for at most
            // 4x the request, the default), 2 = EAGER: allocate the hint in one go at the first request
            // (the r149 behaviour, and the opt-in answer for Windows/WDDM, where a freed allocation stays
            // committed and a late step lands in shared memory -- issue #138 / the issue #237 follow-up).
            // Opt-in on purpose: eager costs the full peak even when the memory is available, so the
            // default stays one policy everywhere instead of a platform-dependent matrix.
            static const int prealloc_mode = []() {
                const char * e = getenv("GGML_CUDA_FA_STAGE_PREALLOC");
                return e != nullptr ? atoi(e) : 1;
            }();
            const size_t cached    = fattn_stage_size[stream_no];
            const size_t new_size  = std::max<size_t>(size_t(1) << 24, size + size/4); // 16 MiB floor, 25% growth
            // Issue #237: the hint is the *eventual* full size, and it is a CEILING, not a target.  The
            // first FA call of a large-context prefill asks for almost nothing (2 MiB at -ub 512 on a
            // 262144-token cache), so honouring the hint unconditionally commits the whole arena on the
            // first prefill ubatch: 1 GiB per context at the 512 MiB per-operand cap.  Until r125 only the
            // target context reached this; since the draft KV follows -ctk the MTP draft context stages
            // too, so a q8_0-KV config held 1 GiB more than the f16 draft KV it saved (issue #237).  So a
            // growth aims for at most 4x the request that just arrived, never above the hint: a short
            // prompt stays at the 16 MiB floor and a deep one climbs to the hint in <= 3 steps, which
            // bounds the WDDM ladder stranding of issue #138 to ~1/3 of the final arena instead of 5x.
            const size_t hint_step = size_hint < size ? 0 :
                prealloc_mode >= 2 ? size_hint :
                prealloc_mode == 1 ? std::max<size_t>(size_t(1) << 24,
                      std::min(size_hint, size > SIZE_MAX/4 ? SIZE_MAX : 4*size)) : 0;
            const size_t want      = std::max(new_size, hint_step);
            // Outside bytes only: a slab-backed stream already reports through the work region.
            const size_t cur_total = fattn_stage_bytes() -
                (fattn_stage_slab[stream_no] ? 0 : fattn_stage_size[stream_no]);
            size_t alloc_size = want;
            char * new_arena = nullptr;
            const auto log_stage = [&](size_t alloc, bool slab) {
                if (!ggml_cuda_slab_stats_on()) {
                    return;
                }
                GGML_LOG_WARN("FA_STAGE dev=%d stream=%d request=%.1f MiB cached=%.1f MiB alloc=%.1f MiB slab=%d\n",
                    device, stream_no, (double) size/1048576.0, (double) cached/1048576.0,
                    (double) alloc/1048576.0, (int) slab);
            };
            // wip/slab-transient-absorption: the FA staging arena is a WIDE-PHASE transient, so give it a
            // home in the slab's wide auxiliary region first.  That keeps it out of the headroom budget
            // (~762 MiB on the field GSQ config, more on a wide-ubatch config) and returns its bytes to
            // the arena on the prefill -> decode transition, exactly like the ring and the wide view.
            if (ggml_cuda_slab_active(device)) {
                size_t gen = 0;
                void * p = ggml_cuda_slab_wide_aux_alloc(device, want, &gen);
                if (p != nullptr) {
                    if (fattn_stage[stream_no] != nullptr && !fattn_stage_slab[stream_no]) {
                        ggml_cuda_graph_mem_freed(device);   // captured graphs may read the old arena
                        CUDA_CHECK(cudaFree(fattn_stage[stream_no]));
                    }
                    fattn_stage[stream_no]          = (char *) p;
                    fattn_stage_size[stream_no]     = want;
                    fattn_stage_slab[stream_no]     = true;
                    fattn_stage_slab_gen[stream_no] = gen;
                    log_stage(want, true);
                    return p;
                }
                // Fall through: a wide verify below the ring's arming gate (9..16 rows) or a prefill that
                // ran before the narrow floor existed.  The raw allocation stays bounded by the G4 cap.
            }
            if (want > new_size) {
                if (optional_alloc_within_free_cap(cur_total + want, want)) {
                    if (cudaMalloc(&new_arena, want) == cudaSuccess) {
                        alloc_size = want;
                    } else {
                        (void) cudaGetLastError(); // clear the sticky error, fall back to the growth step
                    }
                }
            }
            if (new_arena == nullptr) {
                alloc_size = new_size;
                // fit-slab-accounting revival (G4): bound this optional transient by the free VRAM it would
                // still leave when the movable-boundary slab is active or under the Windows WDDM floor (see
                // `optional_alloc_within_free_cap`).  A refusal falls back to the native K/V read.
                if (!optional_alloc_within_free_cap(cur_total + new_size, new_size)) {
                    if (!fattn_stage_oom_warned) {
                        fattn_stage_oom_warned = true;
                        const char * reason = ggml_cuda_slab_active(device)
                            ? "the movable-boundary slab is active and free VRAM is tight"
                            : "WDDM free-VRAM floor";
                        GGML_LOG_WARN("%s: leaving the FA prefill staging arena at %zu MiB rather than %zu MiB "
                                      "(%s); reading the K/V cache natively instead (prefill may be slower)\n",
                                      __func__, fattn_stage_size[stream_no] >> 20, new_size >> 20, reason);
                    }
                    return nullptr;
                }
                if (cudaMalloc(&new_arena, new_size) != cudaSuccess) {
                    (void) cudaGetLastError(); // clear the sticky error
                    if (!fattn_stage_oom_warned) {
                        fattn_stage_oom_warned = true;
                        GGML_LOG_WARN("%s: not enough free device memory for a %zu MiB FA prefill staging "
                                      "buffer, reading the K/V cache natively instead (prefill may be slower)\n",
                                      __func__, new_size >> 20);
                    }
                    return nullptr;
                }
            }
            if (fattn_stage[stream_no] != nullptr) {
                if (!fattn_stage_slab[stream_no]) {
                    ggml_cuda_graph_mem_freed(device);   // captured graphs may read the old arena
                    CUDA_CHECK(cudaFree(fattn_stage[stream_no]));
                }
                fattn_stage_slab[stream_no]     = false;
                fattn_stage_slab_gen[stream_no] = 0;
            }
            fattn_stage[stream_no]      = new_arena;
            fattn_stage_size[stream_no] = alloc_size;
            log_stage(alloc_size, false);
        }
        return fattn_stage[stream_no];
    }

    // Op-offload H2D staging transport (issue #50 WIP).  Whole-tensor host->device uploads of offloaded
    // weights are issued on a dedicated copy stream (stream 1) into a small ring of device slots, so
    // the upload of one split overlaps the compute of the previous one.  stage_buffer grows a slot on
    // demand and returns null on allocation failure (the caller then falls back to the in-order path).
    static constexpr int H2D_STAGE_SLOTS = 16;
    void * h2d_stage[H2D_STAGE_SLOTS]      = {};
    size_t h2d_stage_size[H2D_STAGE_SLOTS] = {};
    // wip/slab-ring-region: this slot was carved from the slab's reserved stage region (do not cudaFree it;
    // the slab owns the VA, and it is handed to the arena when the ring is disarmed).
    bool   h2d_stage_slab[H2D_STAGE_SLOTS] = {};
    size_t h2d_stage_total                 = 0;
    size_t h2d_stage_max_req               = 0;

    // Bytes the ring currently holds (for llama_get_memory_breakdown / --fit diagnostics).
    size_t h2d_stage_bytes() const {
        return h2d_stage_total;
    }

    // Reserve headroom per staged slot for quantized MATRIX_ROW_PADDING tails (<= 584 B),
    // 256-byte pipeline entry packing alignment, and h2d_stage_buffer's internal slack.
    static constexpr size_t H2D_STAGE_TAIL_RESERVE = 2048;

    // Worst-case bytes the transport region can grow to for a model whose largest host-resident weight
    // tensor is `max_table` bytes, capped by the region's own CAP (`ggml_cuda_h2d_stage_cap_bytes`): the region
    // cannot exceed it, and `max_table` can be a 27 GiB MERGED host tensor, so the uncapped bound would be a
    // number nothing could ever allocate.  Used by the --fit / no-alloc bound -- the region lives outside the
    // compute-graph reserve -- so this keeps the --fit term, the region request and the buffers in agreement.
    static size_t h2d_stage_bound(size_t max_table) {
        if (max_table == 0) {
            return 0;
        }
        const size_t bound = (size_t) h2d_stage_slots() * (max_table + H2D_STAGE_TAIL_RESERVE);
        const size_t cap   = ggml_cuda_h2d_stage_cap_bytes();
        return cap > 0 && bound > cap ? cap : bound;
    }

    // wip/slab-ring-region: bytes the slab should reserve for the transport region.  The auto budget is the same
    // `h2d_stage_bound`; GGML_SCHED_STAGE_MAX_MB bounds it explicitly; 0 when staging is disabled.  The slab
    // carves it as a fixed, non-evictable region and hands it back to the arena when it is disarmed.
    static size_t h2d_stage_region_bytes(size_t max_table) {
        if (max_table == 0) {
            return 0;
        }
        // read once (this runs per slab/reserve query); getenv() is expensive on Windows
        static const int stage_env = [] {
            const char * e = getenv("GGML_SCHED_STAGE");
            return e != nullptr ? atoi(e) : -1;
        }();
        if (stage_env == 0) {
            return 0;
        }
        size_t bound = h2d_stage_bound(max_table);
        // `max_table` comes from `llama_model::max_host_weight_tensor_bytes()`, which can be a MERGED host
        // tensor (every layer/expert in one) far larger than one staged table -- measured 27 GiB on
        // Qwen3.8-Flash-Next where the largest staged slice is 270 MiB.  Cap the auto hole so it stays
        // proportional to a real table (the context's VRAM/4 cap); a staged request larger than a slot falls back
        // to cudaMalloc, the pre-change path.  An explicit `GGML_SCHED_STAGE_MAX_MB` still wins; 6144 MiB is the
        // fallback for a consumer that never auto-sizes.
        const size_t cap = ggml_cuda_h2d_stage_cap_bytes();
        if (bound > cap) {
            bound = cap;
        }
        const size_t explicit_budget = h2d_stage_budget_explicit();
        if (explicit_budget > 0 && explicit_budget < bound) {
            bound = explicit_budget;
        }
        return bound;
    }

    // The STAGE depth: how many buffer-sized slots this backend keeps.  It is the transport PIPELINE's buffer
    // count (`ggml_backend_cuda_transport_bufs`), read at USE time: the decision lands after the scheduler and the
    // slab exist, so a cached copy would be the old one.
    static int h2d_stage_slots() {
        // wip/flash-next-prefill: the ONE process-wide count (`ggml_backend_cuda_transport_bufs`) -- the
        // scheduler's pipeline depth, this backend's stage array and the slab's transport region follow the SAME
        // number, and it is decided LATE from the expert cache's settled arena (the residency rule in
        // `ggml_cuda_moe_transport_decide`) instead of from free VRAM at startup.  `GGML_SCHED_PIPELINE_BUFS`
        // still wins.
        const int n = ggml_backend_cuda_transport_bufs();
        return n < 1 ? 1 : (n > H2D_STAGE_SLOTS ? H2D_STAGE_SLOTS : n);
    }

    // Explicit budget from GGML_SCHED_STAGE_MAX_MB (MiB), or 0 when unset (auto-sized).
    static size_t h2d_stage_budget_explicit() {
        static const size_t budget = []() {
            const char * e = getenv("GGML_SCHED_STAGE_MAX_MB");
            const long mb = e ? atol(e) : 0;
            return mb > 0 ? (size_t) mb * 1024 * 1024 : (size_t) 0;
        }();
        return budget;
    }

    // fit-slab-accounting revival (G4, issue #117): optional raw device allocations -- the op-offload
    // H2D staging transport and the FA prefill staging arena -- live OUTSIDE both the compute-graph reserve
    // and the movable-boundary slab.  When the slab is active, the VRAM outside it (the slab's
    // GGML_CUDA_SLAB_HEADROOM_MIB) is the only source for the consumers it cannot route: hipBLASLt's
    // Tensile code objects + workspace, and the MTP draft buffer.  An unbounded optional transient can
    // consume that reserve, after which the next `ggml_cuda_device_malloc` cannot be satisfied -- the
    // arena's physical is mapped INTO the slab and ROCm will not unmap a sub-range, so the arena cannot
    // yield it back -- and the run aborts (`exit 134`) or, on a thin headroom, corrupts silently.
    // Bound every optional transient to `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT`% of the currently-free
    // VRAM (default 50, 0 disables).  A refusal is fail-soft: the caller falls back (serial staging /
    // native K/V read).  Inert when the slab is inactive (no headroom policy to protect).
    static int optional_alloc_max_free_pct() {
        static const int n = []() {
            const char * e = getenv("GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT");
            int v = e ? atoi(e) : 50;
            if (v < 0)   v = 0;
            if (v > 100) v = 100;
            return v;
        }();
        return n;
    }

#if defined(GGML_USE_HIP)
    // Free-VRAM floor (bytes) preserved before optional raw cudaMalloc allocations when the
    // movable-boundary slab is inactive: Windows WDDM (whose slab defaults off), and on Linux a
    // dense model, a declined slab or GGML_CUDA_SLAB=0.  Default is 768 MiB (512 MiB matching
    // GGML_CUDA_LOW_FREE_MIB / ggml_cuda_pool_floor_refuses + 256 MiB workspace cushion), raised to
    // max(768 MiB, GGML_CUDA_LOW_FREE_MIB + 256 MiB, GGML_CUDA_MIN_FREE_MIB) when either is set
    // higher.  GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB=<MiB> overrides explicitly (0 disables).
    static size_t optional_alloc_min_free_bytes() {
        static constexpr long long k_max_mib = (long long) (SIZE_MAX >> 20);
        static const size_t min_free = []() -> size_t {
            auto parse_nonneg_mib = [](const char * name, long long & out) -> bool {
                const char * e = getenv(name);
                if (e == nullptr || e[0] == '\0') {
                    return false;
                }
                char * end = nullptr;
                long long v = strtoll(e, &end, 10);
                if (end == e || *end != '\0' || v < 0) {
                    return false;
                }
                if (v > k_max_mib) {
                    v = k_max_mib;
                }
                out = v;
                return true;
            };

            long long explicit_mib = 0;
            if (parse_nonneg_mib("GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB", explicit_mib)) {
                return (size_t) explicit_mib << 20;
            }

            long long floor_mib = 768;
            long long low_free_mib = 0;
            if (parse_nonneg_mib("GGML_CUDA_LOW_FREE_MIB", low_free_mib)) {
                const long long padded = low_free_mib > k_max_mib - 256 ? k_max_mib : low_free_mib + 256;
                if (padded > floor_mib) {
                    floor_mib = padded;
                }
            }
            long long min_free_mib = 0;
            if (parse_nonneg_mib("GGML_CUDA_MIN_FREE_MIB", min_free_mib)) {
                if (min_free_mib > floor_mib) {
                    floor_mib = min_free_mib;
                }
            }
            return (size_t) floor_mib << 20;
        }();
        return min_free;
    }
#endif

    // Returns true when growing an optional allocation to a total of `new_total` bytes (incremental
    // request `alloc_bytes`, or `new_total` when 0) stays within the cap above.  A 0 cap disables both
    // the slab-active cap and the HIP slab-inactive free-VRAM floor; on non-HIP platforms
    // slab-inactive devices always allow.  A failed measurement also allows (fail-soft, never invert a
    // working run into a refuse on a driver hiccup).
    bool optional_alloc_within_free_cap(size_t new_total, size_t alloc_bytes = 0) const {
        const int pct = optional_alloc_max_free_pct();
        if (pct <= 0) {
            return true;
        }
        if (!ggml_cuda_slab_active(device)) {
#if defined(GGML_USE_HIP)
            const size_t min_free = optional_alloc_min_free_bytes();
            if (min_free == 0) {
                return true;
            }
            const size_t req = alloc_bytes > 0 ? alloc_bytes : new_total;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                return true;
            }
            if (free_b >= min_free && free_b - min_free >= req) {
                return true;
            }
            static bool warned_floor[GGML_CUDA_MAX_DEVICES] = {};
            if (device >= 0 && device < GGML_CUDA_MAX_DEVICES && !warned_floor[device]) {
                warned_floor[device] = true;
                GGML_LOG_WARN("optional device allocation refused on device %d: %.0f MiB requested against "
                              "%.0f MiB free (slab-inactive free-VRAM floor is %.0f MiB).  The caller falls "
                              "back.  Lower GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB to allow.\n",
                              device, (double) req / (1024 * 1024), (double) free_b / (1024 * 1024),
                              (double) min_free / (1024 * 1024));
            }
            return false;
#else
            GGML_UNUSED(alloc_bytes);
            return true;
#endif
        }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            return true;
        }
        if (new_total <= free_b / 100 * (size_t) pct) {
            return true;
        }
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("optional device allocation refused: %.0f MiB total against %.0f MiB free "
                          "(the movable-boundary slab is active; the cap is %d%%).  The caller falls "
                          "back.  Raise GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT to allow.\n",
                          (double) new_total / (1024 * 1024), (double) free_b / (1024 * 1024), pct);
        }
        return false;
    }

    // Total device budget for the staging ring.  GGML_SCHED_STAGE_MAX_MB (MiB) bounds it explicitly
    // (A/B and VRAM control).  When it is unset the budget is **auto-sized so the full ring can hold
    // the largest upload seen**: the old fixed 2048 MiB default held only four 450 MiB expert tables,
    // so the fifth growth tripped the budget and the scheduler disabled staging for the rest of the run
    // (issue #93: qwen4exp `-ncmoe`, whose tables are 450 MiB, silently lost the ring).  A growth past
    // the budget returns null and the scheduler falls back; a failed cudaMalloc is still handled, so
    // this cannot turn a load into an OOM the explicit path would have avoided.
    size_t h2d_stage_budget(size_t new_size) {
        const size_t explicit_budget = h2d_stage_budget_explicit();
        if (explicit_budget > 0) {
            return explicit_budget;
        }
        size_t max_slot = new_size;
        for (int s = 0; s < H2D_STAGE_SLOTS; ++s) {
            if (h2d_stage_size[s] > max_slot) {
                max_slot = h2d_stage_size[s];
            }
        }
        return (size_t) h2d_stage_slots() * (max_slot + 512);
    }

    // wip/slab-transient-absorption (F5, step 0): once the movable-boundary slab is live for a host-expert
    // model, a staging shortfall is a REFUSAL, not a raw cudaMalloc.  The outside pool is the slab headroom
    // (measured ~0.3-0.6 GiB free at steady state), an order of magnitude smaller than the region that just
    // failed; a growth there either fails (and the caller takes the serial path anyway) or eats the reserve
    // FA staging / hipBLASLt / the pool need -- the abort-or-silently-corrupt mode the slab exists to
    // prevent.  It also left a block OUTSIDE the slab that the transport could never give back (a slot only
    // migrates on a later growth).  `GGML_CUDA_SLAB_TRANSPORT_FALLBACK=1` restores the cudaMalloc fallback for
    // A/B and bisection; `GGML_SCHED_STAGE=0` disables staging entirely (pre-slab).
    static bool h2d_stage_slab_fallback() {
        static const bool on = [] {
            const char * e = getenv("GGML_CUDA_SLAB_TRANSPORT_FALLBACK");
            if (e == nullptr) {
                e = getenv("GGML_CUDA_SLAB_STAGE_FALLBACK");   // alias (the earlier spelling)
            }
            return e != nullptr && atoi(e) != 0;
        }();
        return on;
    }

    // wip/flash-next-prefill: drop a slot's memory back to wherever it came from.  Called by the scheduler when a
    // graph carries no host-weight staging at all (decode-only), i.e. at the prefill -> decode transition, so the
    // pipeline's buffers stop holding the slab's work band and the arena can take it.
    //
    // A slab-served slot lives INSIDE the transport region, i.e. in the work band, which `arena_free` cannot
    // reclaim (it only serves the arena's own range) -- the region's bump cursor is what makes the space reusable,
    // so the LAST release hands it back (`ggml_cuda_slab_transport_reset`).  Without that a server's second
    // prefill would find the region exhausted and silently stream from the host.
    void h2d_stage_release(int slot) {
        GGML_ASSERT(slot >= 0 && slot < H2D_STAGE_SLOTS);
        if (h2d_stage[slot] == nullptr) {
            return;
        }
        if (!h2d_stage_slab[slot]) {
            ggml_cuda_graph_mem_freed(device);
            CUDA_CHECK(cudaFree(h2d_stage[slot]));
        }
        h2d_stage_total -= h2d_stage_size[slot];
        h2d_stage[slot]          = nullptr;
        h2d_stage_size[slot]     = 0;
        h2d_stage_slab[slot]     = false;
        if (h2d_stage_total == 0) {
            ggml_cuda_slab_transport_reset(device);
        }
    }

    void * h2d_stage_buffer(int slot, size_t size) {
        GGML_ASSERT(slot >= 0 && slot < H2D_STAGE_SLOTS);
        if (size > h2d_stage_size[slot]) {
            const size_t old_size = h2d_stage_size[slot];
            const size_t new_size = size + 512;
            if (new_size > h2d_stage_max_req) {
                h2d_stage_max_req = new_size;
            }
            if (h2d_stage_total - old_size + new_size > h2d_stage_budget(new_size)) {
                return nullptr;
            }
            // wip/slab-ring-region: serve the slot from the slab's reserved, non-evictable stage region first.
            // The slot is allocated ONCE at the full per-slot capacity, so its VA is stable for the life of
            // the slab (a growing layout does not free/realloc it, so no captured graph is invalidated) and
            // it does not draw on the free VRAM the G4 cap protects.
            if (!h2d_stage_slab[slot]) {
                const size_t cap = ggml_cuda_slab_stage_slot_capacity(device);
                // issue #164: when the ring is armed, serve the slot at its real size (bump-allocated, so
                // its VA is still stable) rather than only when it fits the even per-slot capacity.  A
                // model whose largest staged slice exceeds `stage_region / slots` would otherwise fall
                // back to cudaMalloc even though the region has room.  The region bound is enforced in
                // `ggml_cuda_slab_arena_alloc_transient`.
                if (cap > 0) {
                    const size_t want = cap >= new_size ? cap : new_size;
                    void * p = ggml_cuda_slab_arena_alloc_transient(device, want);
                    if (p != nullptr) {
                        // F5 defect 2: a slot that MIGRATES into the slab must release the raw block it
                        // held.  The slab branch used to return before the cudaFree below, so the old block
                        // was neither freed nor counted (h2d_stage_total still subtracted `old_size`).
                        if (h2d_stage[slot] != nullptr) {
                            ggml_cuda_graph_mem_freed(device);
                            CUDA_CHECK(cudaFree(h2d_stage[slot]));
                        }
                        h2d_stage[slot]      = p;
                        h2d_stage_size[slot] = want;
                        h2d_stage_total     += want - old_size;
                        h2d_stage_slab[slot] = true;
                        return p;
                    }
                }
            }
            // wip/slab-transient-absorption (F5, step 0): slab-only.  A shortfall is a refusal here, so the
            // scheduler takes its non-staged path (see `h2d_stage_slab_fallback`).  TWO causes, and the message
            // has to tell them apart because only one is worth acting on:
            //   * the transport region is not carved NOW (it is carved by the wide compute view's placement and
            //     released at every prefill -> decode transition) -- the selector is supposed to gather in that
            //     state, so reaching this line means a path that did not ask (an A/B arm, a Meta split);
            //   * a buffer is genuinely wider than the region's per-slot capacity (`region / depth`), i.e. the
            //     carved region and the pipeline's depth disagree -- `GGML_SCHED_PIPELINE_BUFS` is the depth.
            if (ggml_cuda_slab_active(device) && ggml_cuda_slab_stage_requested() && !h2d_stage_slab_fallback()) {
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    const size_t cap  = ggml_cuda_slab_stage_slot_capacity(device);
                    const size_t reg  = ggml_cuda_slab_stage_region(device);
                    if (reg == 0) {
                        GGML_LOG_WARN("%s: device %d: no transport region is carved for this pass, so a %zu MiB "
                                      "pipeline buffer cannot be staged and the split takes the serial whole-table "
                                      "upload.  The region is carved when the wide compute view is placed (and is "
                                      "released at every prefill -> decode transition), so this pass is the one "
                                      "before that placement.\n",
                                      __func__, device, new_size >> 20);
                    } else {
                        GGML_LOG_WARN("%s: device %d: a %zu MiB pipeline buffer exceeds the transport region's "
                                      "per-slot capacity (%zu MiB = %.1f MiB region / %d buffer(s)), so staging is "
                                      "refused for this pass and the split takes the serial whole-table upload.  "
                                      "The region is one buffer x the pipeline's DEPTH: "
                                      "GGML_SCHED_PIPELINE_BUFS sets the depth (1..3), and a region below "
                                      "depth x the largest split set is what produces this line.  "
                                      "GGML_CUDA_SLAB_TRANSPORT_FALLBACK=1 restores the plain cudaMalloc slot "
                                      "for an A/B.\n",
                                      __func__, device, new_size >> 20, cap >> 20,
                                      (double) reg / 1048576.0,
                                      (int) ggml_backend_cuda_context::h2d_stage_slots());
                    }
                }
                return nullptr;
            }
            // cudaMalloc fallback (slab-inactive devices / the ring deliberately left outside the slab).
            // fit-slab-accounting revival (G4, issue #117): bound the ring by the free VRAM it would still
            // leave.  See `optional_alloc_within_free_cap` above.
            if (!optional_alloc_within_free_cap(h2d_stage_total - old_size + new_size, new_size)) {
                return nullptr;
            }
            if (h2d_stage_slab[slot]) {
                // A slab slot cannot hold `new_size` (the hole is sized for `max_table`): drop the slab
                // view and fall through to cudaMalloc.  The hole block is not reclaimable, so it is left
                // unused; this is the GGML_SCHED_STAGE_MAX_MB-smaller-than-the-table case.
                h2d_stage[slot]      = nullptr;
                h2d_stage_size[slot] = 0;
                h2d_stage_slab[slot] = false;
                h2d_stage_total     -= old_size;
            } else if (h2d_stage[slot] != nullptr) {
                ggml_cuda_graph_mem_freed(device);   // captured graphs may read the old slot
                CUDA_CHECK(cudaFree(h2d_stage[slot]));
                h2d_stage[slot]      = nullptr;
                h2d_stage_size[slot] = 0;
            }
            void * p = nullptr;
            if (cudaMalloc(&p, new_size) != cudaSuccess) {
                (void) cudaGetLastError(); // clear the sticky error
                return nullptr;
            }
            h2d_stage[slot]      = p;
            h2d_stage_size[slot] = new_size;
            h2d_stage_total     += new_size - old_size;
        }
        if (h2d_stage_slab[slot]) {
            // wip/slab-ring-region: the stage region is reserved only while the WIDE view is (the boundary is
            // above the narrow floor).  If it is not, this slot's VA belongs to the arena and must not be
            // read; refuse so the scheduler takes the serial fallback.
            if (ggml_cuda_slab_stage_slot_capacity(device) == 0) {
                return nullptr;
            }
        }
        return h2d_stage[slot];
    }

    void h2d_stage_free() {
        for (int s = 0; s < H2D_STAGE_SLOTS; ++s) {
            if (h2d_stage[s] != nullptr) {
                if (!h2d_stage_slab[s]) {
                    CUDA_CHECK(cudaFree(h2d_stage[s]));
                }
                h2d_stage[s]      = nullptr;
                h2d_stage_size[s] = 0;
                h2d_stage_slab[s] = false;
            }
            if (h2d_pin_alloc[s] != nullptr) {
                ggml_host_alloc_free(h2d_pin_alloc[s]);
                h2d_pin_alloc[s] = nullptr;
                h2d_pin[s]       = nullptr;
                h2d_pin_size[s]  = 0;
            }
            if (h2d_pin_ev[s] != nullptr) {
                CUDA_CHECK(cudaEventDestroy(h2d_pin_ev[s]));
                h2d_pin_ev[s] = nullptr;
            }
        }
        if (h2d_scratch_ptr != nullptr) {
            CUDA_CHECK(cudaFree(h2d_scratch_ptr));
            h2d_scratch_ptr  = nullptr;
            h2d_scratch_size = 0;
        }
        h2d_stage_total = 0;
        ggml_cuda_slab_transport_reset(device);
    }

    // Pinned host staging for a *gathered* upload (wip/tensor-split-expert-split): a split device's
    // slice is strided in the source weight, so it is gathered on the host into a pinned slot and then
    // 1-D H2D'd on the copy stream.  A pageable buffer would make that copy block the host (so it could
    // not be queued); the per-slot event guards reuse until the copy that read it has completed.
    // Pinned host staging for a *gathered* upload (wip/tensor-split-expert-split): a split device's
    // slice is strided in the source weight, so it is gathered on the host into a pinned slot and then
    // 1-D H2D'd on the copy stream.  A pageable buffer would make that copy block the host (so it could
    // not be queued); the per-slot event guards reuse until the copy that read it has completed.
    void * h2d_pin[H2D_STAGE_SLOTS]         = {};
    ggml_host_alloc_t h2d_pin_alloc[H2D_STAGE_SLOTS] = {};
    size_t h2d_pin_size[H2D_STAGE_SLOTS]    = {};
    cudaEvent_t h2d_pin_ev[H2D_STAGE_SLOTS] = {};

    void * h2d_pin_buffer(int slot, size_t size) {
        GGML_ASSERT(slot >= 0 && slot < H2D_STAGE_SLOTS);
        if (size > h2d_pin_size[slot]) {
            if (h2d_pin_alloc[slot] != nullptr) {
                ggml_host_alloc_free(h2d_pin_alloc[slot]);
                h2d_pin_alloc[slot] = nullptr;
                h2d_pin[slot]       = nullptr;
                h2d_pin_size[slot]  = 0;
            }
            ggml_host_alloc_desc desc{};
            desc.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
            desc.size      = size;
            desc.alignment = 4096;
            desc.portable  = true;
            desc.mapped    = true;
            desc.tag       = "h2d-pin";
            h2d_pin_alloc[slot] = ggml_host_alloc_new(&desc);
            if (h2d_pin_alloc[slot] == nullptr) {
                return nullptr;
            }
            h2d_pin[slot]      = ggml_host_alloc_host_ptr(h2d_pin_alloc[slot]);
            h2d_pin_size[slot] = size;
        }
        if (h2d_pin_ev[slot] == nullptr) {
            if (cudaEventCreateWithFlags(&h2d_pin_ev[slot], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
        }
        return h2d_pin[slot];
    }

    // wip/tensor-split-expert-split: one per-device scratch for the *whole range* H2D that a
    // fine-grained split gather stages through.  `ffn_down_exps` splits on the innermost dim, so its
    // device slice is 500k+ blocks of a few hundred bytes (a per-block host gather is hundreds of
    // thousands of `memcpy` calls); instead H2D the contiguous range once and let a device D2D copy do
    // the compaction.  Bounded (256 MiB) so it can never turn a load into an OOM; a range that does not
    // fit falls back to the plain spliced path.
    void * h2d_scratch_ptr  = nullptr;
    size_t h2d_scratch_size = 0;
    void * h2d_scratch(size_t size) {
        if (h2d_scratch_ptr != nullptr && size <= h2d_scratch_size) {
            return h2d_scratch_ptr;
        }
        if (size > 256ull*1024*1024) {
            return nullptr;
        }
        if (!optional_alloc_within_free_cap(size, size)) {
            return nullptr;
        }
        if (h2d_scratch_ptr != nullptr) {
            CUDA_CHECK(cudaFree(h2d_scratch_ptr));
            h2d_scratch_ptr  = nullptr;
            h2d_scratch_size = 0;
        }
        void * p = nullptr;
        if (cudaMalloc(&p, size) != cudaSuccess) {
            (void) cudaGetLastError(); // clear the sticky error
            return nullptr;
        }
        h2d_scratch_ptr  = p;
        h2d_scratch_size = size;
        return h2d_scratch_ptr;
    }

    cudaStream_t copy_stream() { return stream(device, GGML_CUDA_STREAM_COPY_BASE); }

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = (size_t) ggml_cuda_cublas_ws_mib() << 20;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            if (cublas_workspace_sizes[device] != 0) {
                CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
                CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            }
#if defined(GGML_USE_HIP)
            // r496 (issue #485): the per-context residency, printed where it is decided (visible at `-lv 4`).
            GGML_LOG_INFO("ggml_cuda (device %d): cuBLAS residency: workspace %.1f MiB (GGML_CUDA_CUBLAS_WS_MIB), "
                          "rocBLAS device memory %ld MiB (ROCBLAS_DEVICE_MEMORY_SIZE); "
                          "hipBLASLt adds its own ~33 MiB at the first GEMM\n",
                          device, cublas_workspace_sizes[device] / 1048576.0,
                          ggml_cuda_rocblas_devmem_mib());
#endif
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];
    int qsa3_nk_oom  = INT_MAX; // K/V length at which the qsa3 scratch did not fit
    int qsa3_retry   = 0;       // launches left before it is tried again
    uint64_t n_captures = 0; // graph captures started so far

    // The device pool is a STACK: `ggml_cuda_pool_vmm::free` asserts LIFO (and the non-VMM pool silently
    // corrupts its accounting on an out-of-order free).  The per-graph caches below keep their buffers
    // across statements and evict/grow/replace them in an order the pool cannot accept (a cache eviction
    // frees the OLDEST block while newer ones are live).  Every such buffer is therefore registered here
    // at allocation and released through this stack: a kill only MARKS it dead, and it is really freed
    // when it reaches the top.  `release_all` drains whatever is left at the end of a graph, top first.
    //
    // A block that only has to live for the current statement (the hc_combine_norm base copy) must be
    // pushed as the LAST pool allocation of that statement, so its kill really frees it; pushed before a
    // long-lived block it waits under it until the end of the graph, which is how one 84 MiB copy per layer
    // accumulated across a `-sm layer` prefill graph (GitHub issue #290).  `size`/`kind` exist so
    // `pool_stack_census()` can report what a graph retained.
    enum pool_stack_kind { POOL_STACK_MMB = 0, POOL_STACK_BF16, POOL_STACK_HC, POOL_STACK_KIND_COUNT };
    // `obj` is the host-side wrapper the `del` callback destroys; `dev` is the DEVICE buffer inside it, which is
    // what the pool's LIFO is about (the two are different address spaces -- handing the wrapper to the pool would
    // compare a heap pointer against a device VA and defer every release).
    struct pool_stack_entry { void * obj; void * dev; void (*del)(void *); size_t size; unsigned char kind; bool dead; };
    std::vector<pool_stack_entry> pool_stack;
    // Census counter (see pool_stack_census): hc_combine_norm base copies MADE since the previous census, so
    // `hc_live=0` can be told apart from an arm that never makes a copy at all.
    size_t pool_stack_hc_made = 0;

    // `actual_size` is the allocation's ACTUAL size (`ggml_cuda_pool_alloc::actual_size`), never the
    // requested byte count: the pool rounds each allocation up to its own extent (VMM to 128 B, legacy
    // to its look-ahead, the wide band returns the request), `is_newest()` compares ptr + size against
    // the pool top and `free()` subtracts actual_size.  A requested size that is not the pool's extent
    // makes is_newest() fail, so a killed cache block never pops and dead allocations pile up until
    // graph end (GitHub issue #668: odd prefill batches with the MMB k-quant activation cache).
    void pool_stack_push(void * obj, void * dev, void (*del)(void *), size_t actual_size, pool_stack_kind kind) {
        pool_stack.push_back({ obj, dev, del, actual_size, (unsigned char) kind, false });
    }
    void pool_stack_pop_dead() {
        ggml_cuda_pool & p = pool();
        while (!pool_stack.empty() && pool_stack.back().dead) {
            // A kill only frees the block when it is REALLY the pool's newest allocation.  `pool_stack` holds
            // the cached blocks and cannot see the plain `ggml_cuda_pool_alloc` temporaries of every caller, so
            // "top of the stack" is not "top of the pool": the BF16 src1 cache block can be the graph's FIRST
            // allocation (a fused producer fills it at the first statement) while a later `mul_mat_id` holds
            // three plain blocks above it, and the clear at ITS exit would then free offset 0 below them -- the
            // r414 class again, measured on gfx1201 as TODO #444's `pool free OUT OF ORDER` abort.  A block that
            // is not the newest stays dead and is drained (top first) by `pool_stack_release_all` at graph end.
            if (!p.is_newest(pool_stack.back().dev, pool_stack.back().size)) {
                break;
            }
            pool_stack.back().del(pool_stack.back().obj);
            pool_stack.pop_back();
        }
    }
    void pool_stack_kill(void * obj) {
        if (obj == nullptr) {
            return;
        }
        for (size_t i = pool_stack.size(); i-- > 0;) {
            if (pool_stack[i].obj == obj) {
                pool_stack[i].dead = true;
                break;
            }
        }
        pool_stack_pop_dead();
    }
    void pool_stack_release_all() {
        for (size_t i = pool_stack.size(); i-- > 0;) {
            pool_stack[i].del(pool_stack[i].obj);
        }
        pool_stack.clear();
    }
    bool pool_stack_empty() const { return pool_stack.empty(); }

    // Diagnostic (GGML_CUDA_POOL_STACK_CENSUS=1): what this graph still holds on the pool stack when it
    // reaches its end, i.e. before the per-graph caches are yielded.  The per-kind counts are LIVE entries
    // (still keyed and in use); `dead` is the pile of KILLED entries that could not reach the top -- the
    // LIFO-blocked class behind issue #290 -- and `bytes` is what the graph really still holds (live + dead).
    void pool_stack_census() {
        static const bool on = [] {
            const char * e = getenv("GGML_CUDA_POOL_STACK_CENSUS");
            return e != nullptr && atoi(e) != 0;
        }();
        if (!on) {
            return;
        }
        size_t n[POOL_STACK_KIND_COUNT] = {};
        size_t b[POOL_STACK_KIND_COUNT] = {};
        size_t live = 0, dead = 0, bytes = 0, dead_bytes = 0;
        for (const auto & e : pool_stack) {
            bytes += e.size;
            if (e.dead) {
                dead++;
                dead_bytes += e.size;
                continue;
            }
            live++;
            n[e.kind]++;
            b[e.kind] += e.size;
        }
        GGML_LOG_WARN("POOL_STACK_CENSUS dev=%d live=%zu dead=%zu/%.1f bytes=%.1f MiB | "
                      "hc=%zu/%.1f made=%zu mmb=%zu/%.1f bf16=%zu/%.1f\n",
            device, live, dead, (double) dead_bytes / 1048576.0, (double) bytes / 1048576.0,
            n[POOL_STACK_HC], (double) b[POOL_STACK_HC] / 1048576.0, pool_stack_hc_made,
            n[POOL_STACK_MMB], (double) b[POOL_STACK_MMB] / 1048576.0,
            n[POOL_STACK_BF16], (double) b[POOL_STACK_BF16] / 1048576.0);
        pool_stack_hc_made = 0;
    }

    // Per-graph cache of the BF16 copy that the cuBLAS BF16 matmul makes of an F32 src1 (multi-token graphs).
    // The hc mixer feeds one normalized [hc_dim, T] tensor to two BF16 GEMMs (hc_down and the 4-wide hc_inject),
    // which converted all of it twice; the second GEMM now reuses the first copy.  Keyed like the Q8_1 cache
    // (tensor, data, stream, size), only the most recent conversion is kept, and it is dropped at graph start.
    // Declared after `pools` so that its pool buffer is released before the pools are destroyed.
    struct bf16_src1_cache_entry {
        const ggml_tensor * src1 = nullptr;
        const void * data = nullptr;
        int stream_no = 0;
        int64_t n = 0;      // the key's element count (the tensor this entry was made for)
        int64_t cap = 0;    // the block's element capacity -- the reuse test, independent of the key's n
        std::unique_ptr<ggml_cuda_pool_alloc<nv_bfloat16>> buf;
    } bf16_src1_cache;

    static void bf16_src1_buf_del(void * p) {
        delete (ggml_cuda_pool_alloc<nv_bfloat16> *) p;
    }
    void bf16_src1_cache_clear() {
        pool_stack_kill(bf16_src1_cache.buf.release());
        bf16_src1_cache.src1 = nullptr;
        bf16_src1_cache.data = nullptr;
        bf16_src1_cache.cap  = 0;
    }

    // Make `root` (a view root, contiguous, n elements) the cached entry and return its BF16 buffer for the
    // caller to fill: the cuBLAS BF16 path converts into it, a fused producer (hc_combine_norm) writes it.
    nv_bfloat16 * bf16_src1_cache_put(const ggml_tensor * root, int64_t n) {
        auto & c = bf16_src1_cache;
        // wip/slab-transient-absorption (step 2b-2): not pinned any more -- `graph_compute` clears this cache
        // on scope exit, so the block never outlives the graph and the slab's wide band may serve it.
        // The replaced block is killed through the pool stack, never freed in place (see pool_stack above).
        //
        // REUSE the block while it is big enough (on the same stream): the converted tensors of a graph are a
        // handful of sizes repeated per layer (`hc_mixed-N`, the fused xn, ...), and the cache holds ONE of them,
        // so replacing it on every layer left a dead-but-blocked block per layer live until the end of the graph
        // (a killed LIFO pool block cannot be freed under a newer one) -- the same class as GitHub issue #290's
        // base copy, and what the reporter measured as the remaining ~1.5 GiB.  Reusing the block is what its
        // free + allocate would have produced anyway, minus the churn.
        if (c.buf != nullptr && c.stream_no == curr_stream_no && c.cap >= n) {
            c.src1 = root;
            c.data = root->data;
            c.n    = n;
            return c.buf->get();
        }
        bf16_src1_cache_clear();
        auto * buf = new ggml_cuda_pool_alloc<nv_bfloat16>(pool(), n);
        pool_stack_push(buf, (void *) buf->get(), bf16_src1_buf_del, buf->actual_size, POOL_STACK_BF16);
        c.buf       = std::unique_ptr<ggml_cuda_pool_alloc<nv_bfloat16>>(buf);
        c.src1      = root;
        c.data      = root->data;
        c.stream_no = curr_stream_no;
        c.n         = n;
        c.cap       = n;
        return c.buf->get();
    }

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};
// Main per-op CUDA dispatch (defined in ggml-cuda.cu); exposed so extracted fusion
// helpers (e.g. norm-gated.cu) can dispatch a preceding op before their fused kernel.
int  ggml_cuda_get_physical_device(int device);

bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst);






// Fusion-window alias check (defined in ggml-cuda.cu): true when none of the output nodes alias
// an input that is not produced inside the window.  Shared by the extracted fusion helpers.
// check_inputs: also check inputs (sources without an op): an out node can reuse the memory of an input that only the fused nodes read
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias    = nullptr,
                                          const bool          check_inputs = false);

// Whether a dense MUL_MAT over a quantized src0 will run as MMQ (defined in ggml-cuda.cu).
bool ggml_cuda_mul_mat_takes_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);



// Upstream gate+up+GLU / shared-expert matcher predicate (defined in ggml-cuda.cu).
// thread_scale: the caller's fused arm threads the pair's weight scales into its kernel, so a scaled pair may be
// fused.  The caller that cannot (the shared-expert fusion, one launch over four lanes) leaves it false.
bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                   const ggml_tensor * ffn_gate,
                                   const ggml_tensor * glu,
                                   const ggml_tensor * ffn_up_bias = nullptr,
                                   const ggml_tensor * ffn_gate_bias = nullptr,
                                   const bool          thread_scale = false);


// wip/slab-transient-absorption: a WIDE-PHASE scratch allocation.  Prefill-only kernels (chunked GDN, QSA3,
// ...) allocate their workspace through the pool, which retains the high-water mark outside the slab for the
// whole run.  When the wide band is armed, serve the block from it instead (LIFO; released at the
// prefill -> decode transition), so the bytes come out of the headroom budget and go back to the arena.
// Falls back to the pool while the band is not armed (decode/verify, so a width-pure graph is unchanged).
template<typename T>
struct ggml_cuda_wide_scratch {
    ggml_cuda_pool_alloc<T> pool;
    T *    ptr    = nullptr;
    size_t n      = 0;
    int    device = -1;
    bool   slab   = false;

    ggml_cuda_wide_scratch() = default;
    ggml_cuda_wide_scratch(ggml_backend_cuda_context & c, size_t n_) : pool(c.pool()), n(n_), device(c.device) {
        alloc(n_);
    }

    T * alloc(size_t n_) {
        n = n_;
        if (n > 0 && ggml_cuda_slab_wide_available(device)) {
            size_t gen = 0;
            void * p = ggml_cuda_slab_wide_aux_alloc(device, n * sizeof(T), &gen);
            if (p != nullptr) {
                ptr  = (T *) p;
                slab = true;
                return ptr;
            }
        }
        if (n > 0) {
            pool.alloc(n);
            ptr = pool.get();
        }
        return ptr;
    }
    ~ggml_cuda_wide_scratch() {
        if (slab) {
            ggml_cuda_slab_wide_aux_free(device, ptr, n * sizeof(T));
        }
    }
    ggml_cuda_wide_scratch(const ggml_cuda_wide_scratch &) = delete;
    ggml_cuda_wide_scratch & operator=(const ggml_cuda_wide_scratch &) = delete;

    T * get() const { return ptr; }
};

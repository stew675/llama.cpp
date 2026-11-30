// The CROSS-ARCHITECTURE COLLECTIVE MODULE -- `libggml-multi-ar.so` (issue #453, `TODO` #456; the campaign is
// wip/mixed-ce-allreduce, its design is sec 14 and its S1 spike is sec 14.1).
//
// WHY IT EXISTS.  A `-sm tensor` split whose devices come from DIFFERENT per-arch backend libraries cannot use
// any all-reduce arm of one of those libraries: every arm launches kernels that exist for one architecture only,
// and one per-arch library holds one instruction set (the 2 GiB TLS ceiling is why the libraries are split at
// all, `INVARIANTS.md` r401).  The answer is this module: it holds ONLY the collective's kernels, for EVERY
// architecture in the image's `ROCM_DOCKER_ARCH`, and it is not a backend -- the comm layer opens it privately,
// and only when it is about to serve a split that spans libraries.
//
// WHAT IS IN IT.  `allreduce-hip.cu` itself (the very source the delivery's fused pipeline is built from, so the
// arithmetic cannot drift) plus this unit.  This unit is the module's own support: the host helpers that source
// expects from a backend library, the module's device-explicit staging allocator, and the small versioned C ABI
// below.
//
// WHAT IT IS NOT.  No `ggml_backend_init`, no `ggml_backend_score`, no registry entry, no ggml interface of any
// kind.  Its file name is deliberately outside the loader's `libggml-<backend>-*` pattern: a candidate that
// matches that pattern without carrying a `gfx` token is selected as a variant and opened on every start
// (`ggml_backend_variant_serves()` returns `!has_gfx`), which is the open-and-close class r401's loader rule
// exists to prevent -- measured, README sec 14.1 finding (a).

#include "allreduce.cuh"
#include "allreduce-q8.cuh"
#include "convert.cuh"

#if !defined(GGML_USE_HIP)
#error "libggml-multi-ar is a HIP-only module"
#endif

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

// ---- EXPORTED / PRIVATE, STATED PER PLATFORM ---------------------------------------------------------------
// The five ABI entry points below must be findable through a dynamic lookup on every platform, and the four host
// helpers further down must NOT be: they carry the same names as the ones the per-arch backend library exports and
// that library is loaded first (see the note at the helper definitions).  On ELF the visibility attribute states
// both halves; a Windows DLL exports ONLY what it names, so the helper side needs no attribute there and the ABI
// side needs an explicit export.  One macro each, used at every definition.
#if defined(_WIN32)
#define GGML_MULTI_AR_EXPORT extern "C" __declspec(dllexport)
#define GGML_MULTI_AR_LOCAL
#else
#define GGML_MULTI_AR_EXPORT extern "C"
#define GGML_MULTI_AR_LOCAL  __attribute__((visibility("hidden")))
#endif

// =============================================================================================================
// The ABI.  One version word, one opaque handle, four calls.  A caller MUST refuse a module whose version word
// is not the one it was compiled against: the struct layouts of the objects the two sides exchange (a HIP stream,
// a device pointer, an element count) are the platform's, but the SHAPE of the calls is this file's.
// =============================================================================================================
// ABI 2 (TODO #464): the two sequence-parallel SLICE forms joined the all-reduce, because a mixed domain could
// otherwise not serve them and the meta backend fell back to "all-reduce + local slice" and to per-pair copies --
// 16 % of a fully-resident MoE's prefill (llama.cpp issue #453).  ABI 3 (TODO #495) adds the wire selector
// (`ggml_multi_ar_set_wire`), so `GGML_CUDA_ALLREDUCE=q8ce` can select the 8-bit copy-engine wire in the module.
// The `ggml_multi_ar_arches` answer above is deliberately NOT part of the word: it describes the module's BUILD,
// not the shape of a call.
#define GGML_MULTI_AR_ABI_VERSION 3u
#define GGML_MULTI_AR_WIRE_BF16 0
#define GGML_MULTI_AR_WIRE_Q8   1

extern "C" {

GGML_MULTI_AR_EXPORT uint32_t ggml_multi_ar_abi_version(void) {
    return GGML_MULTI_AR_ABI_VERSION;
}

// The architecture list this module was COMPILED for (TODO #463, retired -- WORKLOG.md 261209.007).  It is the
// build's own arch list -- the same `GGML_CUDA_DEVICE_ARCHES` a per-arch backend library carries, set by
// ggml/src/ggml-hip/CMakeLists.txt from `AMDGPU_TARGETS` -- so the caller can compare it with each rank's `gcnArchName` BEFORE serving a collective.  A
// module that lacks a rank's architecture has no code object for it and its launch is `invalid kernel file` +
// `ggml_abort()`; with this answer the transport declines at init instead and the domain keeps the per-rank
// exchange, which is a slow split rather than a dead process.  Optional symbol: a caller that does not ask, and an
// older module that does not export it, behave exactly as before.
GGML_MULTI_AR_EXPORT const char * ggml_multi_ar_arches(void) {
#if defined(GGML_CUDA_DEVICE_ARCHES)
    return GGML_CUDA_DEVICE_ARCHES;
#else
    return "";
#endif
}

// Serve `n_ranks` ranks, at the given runtime ORDINALS, on the given launch streams (null entries, or a null
// array, let the module use its own streams).  Returns null on failure; the caller then keeps its fallback path.
void * ggml_multi_ar_init(const int32_t * ordinals, void * const * streams, int32_t n_ranks);

// An in-place sum over one F32 device pointer per rank.  `compute_flags[i]` is 0 when rank i's shard is inactive
// (it then contributes zeros, the RCCL and meta-backend convention).  `streams` may be null to keep the streams
// from init, or carry a stream per rank to re-point this call at.  Returns false when the call declined, and
// then the caller must serve the collective another way.
bool ggml_multi_ar_allreduce(void * ar, void ** ptrs, int64_t ne, int32_t type,
                             const uint8_t * compute_flags, void * const * streams);

// Select the large-tensor copy-engine wire for this handle: 0 = bf16 (the default), 1 = q8_0/Hadamard
// (GGML_CUDA_ALLREDUCE=q8ce; lossy, opt-in).  ABI 3; returns false for an unknown value.
bool ggml_multi_ar_set_wire(void * ar, int32_t wire);

// The token-axis REDUCE-SCATTER (sequence parallelism, `LLAMA_SEQPAR`): rank i's whole partial is `srcs[i]` (F32,
// `ne` elements) and it receives its own token slice of the sum as `dsts[i]`, elements [offs[i], offs[i] + its own
// length).  Served by the SAME copy-engine single-exchange form the all-reduce takes, so a slice is bit-identical to
// an all-reduce through this module followed by a local slice.
bool ggml_multi_ar_reduce_scatter(void * ar, void ** srcs, void ** dsts, const int64_t * offs,
                                  const int64_t * dst_ne, int64_t ne, int32_t type, const uint8_t * compute_flags,
                                  void * const * streams);

// The token-axis ALL-GATHER: rank i holds its own slice (`srcs[i]`, `src_ne[i]` elements) and ends up holding the
// whole tensor, with rank r's slice at element `offs[r]`.  `wire` == 1 is the bf16 wire (chunked through this
// handle's gather region); `wire` == 0 copies verbatim.
bool ggml_multi_ar_all_gather(void * ar, void ** srcs, const int64_t * src_ne, void ** dsts, const int64_t * offs,
                              int64_t ne, int32_t type, int32_t wire, void * const * streams);

// How many collectives this handle has served (the caller's non-vacuity check: an arm that "ran" must count).
uint64_t ggml_multi_ar_calls(const void * ar);

void ggml_multi_ar_free(void * ar);

} // extern "C"

// =============================================================================================================
// The module's own support: everything the collective's source expects from a backend library, and nothing else.
// =============================================================================================================

// HIDDEN VISIBILITY IS MANDATORY ON THESE FOUR, AND IT IS NOT THE SAME THING ON BOTH PLATFORMS.  They carry the same
// names as the ones the per-arch backend library defines, and that library is loaded (globally) before this module.
// A module built with default visibility therefore resolves its OWN calls to the LIBRARY's copies through the PLT:
// measured on the mixed pair, `ggml_cuda_set_device(1)` ran the hosting library's table lookup instead of
// `hipSetDevice(1)`, so the module launched a device-1 stream with device 0 current and every launch failed with
// `invalid resource handle`.  Hidden visibility binds these definitions inside the module, which is what "the module
// owns its own support" means in the linker as well as in the source.  `GGML_MULTI_AR_LOCAL` is empty on Windows for
// the reason given above its definition.


// The module has no backend device table to index.  Its `devices[]` ARE runtime ordinals, so the identity is the
// correct map; the setter stays because a caller may reach a device through a restricted ordinal space.
#define GGML_MULTI_AR_MAX_ORDINALS GGML_CUDA_MAX_DEVICES

static int multi_ar_ordinal[GGML_MULTI_AR_MAX_ORDINALS] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
};

GGML_MULTI_AR_LOCAL void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line,
                                        const char * msg) {
    int id = -1;
    (void) hipGetDevice(&id);

    GGML_LOG_ERROR("libggml-multi-ar error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    GGML_ABORT("libggml-multi-ar error");
}

GGML_MULTI_AR_LOCAL int ggml_cuda_get_physical_device(int device) {
    GGML_ASSERT(device >= 0 && device < GGML_MULTI_AR_MAX_ORDINALS);
    return multi_ar_ordinal[device];
}

GGML_MULTI_AR_LOCAL void ggml_cuda_set_device(int device) {
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(hipGetDevice(&current_device));
    if (physical_device == current_device) {
        return;
    }
    CUDA_CHECK(hipSetDevice(physical_device));
}

namespace {

// THE MODULE'S STAGING ALLOCATOR.  It stores its rank's ordinal and sets the device around each call: the
// collective allocates its BF16 wire scratch BEFORE it selects that rank's device (`allreduce-hip.cu`, the
// `use_copy_engine && use_bf16` block), so an allocator that just calls hipMalloc puts rank 1's buffer on
// rank 0's card and the wire kernel faults with a page-not-present error -- measured, README sec 14.1 (c).
struct multi_ar_pool final : ggml_cuda_pool {
    explicit multi_ar_pool(int device) : device_(device) {}

    // A FREE IS A HAND-BACK, NOT A RELEASE -- the same semantics the backend's VMM pool has (its `free` rewinds a
    // bump pointer and returns nothing to the driver).  That is not laziness: a raw `hipFree` is a DEVICE-WIDE
    // SYNCHRONISE, and the collective allocates this scratch once per call, so on a 512-token prefill a raw
    // allocator serialised the whole pipeline -- measured, 3846 t/s against 6246 for the same code on the
    // backend's pool.  Reuse is safe for the reason it is safe there: the pipeline's own events order a call's
    // readers before the next call's writer.
    ~multi_ar_pool() override {
        int prev = -1;
        (void) hipGetDevice(&prev);
        if (prev != device_) { (void) hipSetDevice(device_); }
        for (const block & b : free_) {
            (void) hipFree(b.ptr);
        }
        if (prev >= 0 && prev != device_) { (void) hipSetDevice(prev); }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        const size_t nbytes = size == 0 ? 1 : size;
        for (size_t i = 0; i < free_.size(); ++i) {
            if (free_[i].size == nbytes) {
                void * ptr = free_[i].ptr;
                free_[i] = free_.back();
                free_.pop_back();
                *actual_size = nbytes;
                return ptr;
            }
        }
        int prev = -1;
        CUDA_CHECK(hipGetDevice(&prev));
        if (prev != device_) {
            CUDA_CHECK(hipSetDevice(device_));
        }
        void * ptr = nullptr;
        if (hipMalloc(&ptr, nbytes) != hipSuccess) {
            (void) hipGetLastError();
            if (prev >= 0 && prev != device_) { (void) hipSetDevice(prev); }
            GGML_ABORT("libggml-multi-ar: hipMalloc(%zu) on device %d failed", nbytes, device_);
        }
        *actual_size = nbytes;
        if (prev >= 0 && prev != device_) {
            CUDA_CHECK(hipSetDevice(prev));
        }
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        if (ptr != nullptr) {
            free_.push_back({ ptr, size == 0 ? 1 : size });
        }
    }

private:
    struct block {
        void * ptr;
        size_t size;
    };

    int                device_;
    std::vector<block> free_;
};

// F32 -> BF16, the copy-engine wire's conversion.  Elementwise, so the bytes are the same as the backend's
// vectorized kernel element for element; only the launch shape differs.
__global__ void multi_ar_to_bf16_f32_kernel(const float * __restrict__ x, nv_bfloat16 * __restrict__ y,
                                            const int64_t k) {
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i < k) {
        y[i] = ggml_cuda_cast<nv_bfloat16>(x[i]);
    }
}

void multi_ar_to_bf16_f32(const void * vx, nv_bfloat16 * y, const int64_t k, cudaStream_t stream) {
    constexpr int block = 256;
    const int64_t n_blocks = (k + block - 1) / block;
    if (n_blocks == 0) {
        return;
    }
    multi_ar_to_bf16_f32_kernel<<<(unsigned) n_blocks, block, 0, stream>>>(
        static_cast<const float *>(vx), y, k);
}

// One handle: the ranks, the pipeline (which IS the collective's algorithm, the delivery's own fused pipeline),
// the allocators that pipeline draws its staging from, and the caller's launch streams.
//
// `ce` is the 2-rank copy-engine SINGLE-EXCHANGE form's scratch, owned here because it is the module's memory
// policy, not the algorithm's (TODO #461): the delivery keeps its copy-engine scratch and its budget, and the two
// callers hand their own scratch to one shared implementation.  It is grown on demand, retired around the growth
// (a peer DMA into an old region may still be in flight) and freed at teardown -- and it is what makes the module
// able to serve the arm at all: the algorithm lives in `allreduce-hip.cu`, which this module compiles.
struct multi_ar_handle {
    int32_t                          n_ranks;
    int32_t                          ordinals[GGML_MULTI_AR_MAX_ORDINALS];
    cudaStream_t                     streams[GGML_MULTI_AR_MAX_ORDINALS];
    std::unique_ptr<multi_ar_pool>   pools[GGML_MULTI_AR_MAX_ORDINALS];
    ggml_cuda_ar_pipeline *          pipeline;
    uint64_t                         calls;
    ggml_cuda_ar_ce_scratch          ce;
    size_t                           ce_bytes;      // per-buffer bytes it holds (stage / recv)
    size_t                           gather_bytes;  // per-rank bytes of the gather receive area (0 = none)
    bool                             ce_off;        // a grow or an event create failed: never retried
    uint64_t                         slice_calls;   // the sequence-parallel forms, for the teardown census
    uint64_t                         multi_calls;   // the N-rank (>= 3) copy-engine all-reduce calls, ditto
    uint64_t                         q8_calls;      // large-tensor q8ce wire calls, ditto
    bool                             wire_q8;       // selected by ggml_multi_ar_set_wire (default bf16)
    bool                             q8_shrunk_warned; // a q8 shape fell back to bf16; warn once
    size_t                           multi_bytes;   // per-rank bytes of tmp1[i] / tmp2[i] (0 = not allocated)
    std::vector<std::pair<int, void *>> ce_old;     // superseded buffers, freed at teardown
};

// Grow the single-exchange scratch to `bytes` per buffer per rank.  false = it cannot (alloc failure), and the
// call is then served by the pipeline the caller selects below.  Allocated on each rank's own device because the
// peer writes into `recv[i]` with a peer DMA, exactly like the delivery's copy-engine scratch.
static bool multi_ar_ce_grow(multi_ar_handle * h, size_t bytes) {
    if (h->ce_bytes >= bytes && h->ce.stage[0] != nullptr) {
        return true;
    }
    if (h->ce_off) {
        return false;
    }
    void * stage[GGML_MULTI_AR_MAX_ORDINALS] = {};
    void * recv [GGML_MULTI_AR_MAX_ORDINALS] = {};
    bool ok = true;
    for (int32_t i = 0; i < h->n_ranks && ok; ++i) {
        ggml_cuda_set_device(h->ordinals[i]);
        ok = hipMalloc(&stage[i], bytes) == hipSuccess && hipMalloc(&recv[i], bytes) == hipSuccess;
        if (!ok) {
            for (int32_t j = 0; j <= i; ++j) {
                if (stage[j] != nullptr) { (void) hipFree(stage[j]); }
                if (recv [j] != nullptr) { (void) hipFree(recv [j]); }
            }
            h->ce_off = true;
            GGML_LOG_WARN("%s: the 2-rank single-exchange scratch (%.2f MiB/rank) could not be allocated; the"
                          " collector serves large tensors with the peer-pulled copy-engine path instead\n",
                          __func__, bytes / 1024.0 / 1024.0);
            return false;
        }
        // A superseded region may still be the target of a peer's DMA, so it is retired and freed at teardown
        // rather than here (the delivery's copy-engine scratch does the same).
        if (h->ce.stage[i] != nullptr) { h->ce_old.push_back({ h->ordinals[i], h->ce.stage[i] }); }
        if (h->ce.recv [i] != nullptr) { h->ce_old.push_back({ h->ordinals[i], h->ce.recv [i] }); }
        h->ce.stage[i] = stage[i];
        h->ce.recv [i] = recv [i];
    }
    h->ce_bytes = bytes;
    return true;
}


// Grow the sequence-parallel ALL-GATHER's receive area (`bytes` per rank, which holds (n-1) chunks of one round) and
// make sure the own-staging buffer can hold one chunk of it.  The delivery's policy, repeated because the memory is
// this module's: grow an EMPTY area (up to 24 MiB) and stream through what is there afterwards -- a gather never
// grows a scratch that already exists, so a large ubatch costs rounds rather than another retired region.
static bool multi_ar_ce_grow_gather(multi_ar_handle * h, size_t bytes, size_t stage_bytes) {
    if (h->ce_off) {
        return false;
    }
    if (h->gather_bytes < bytes) {
        void * area[GGML_MULTI_AR_MAX_ORDINALS] = {};
        bool ok = true;
        for (int32_t i = 0; i < h->n_ranks && ok; ++i) {
            ggml_cuda_set_device(h->ordinals[i]);
            ok = hipMalloc(&area[i], bytes) == hipSuccess;
            if (!ok) {
                for (int32_t j = 0; j <= i; ++j) {
                    if (area[j] != nullptr) { (void) hipFree(area[j]); }
                }
                (void) hipGetLastError();
                GGML_LOG_WARN("%s: the all-gather receive area (%.2f MiB/rank) could not be allocated; the module"
                              " serves sequence-parallel prefill with its generic copies instead\n",
                              __func__, bytes / 1024.0 / 1024.0);
                return false;
            }
            // a superseded region may still be the target of a peer's DMA: retire it to teardown
            if (h->ce.gather[i] != nullptr) { h->ce_old.push_back({ h->ordinals[i], h->ce.gather[i] }); }
            h->ce.gather[i] = area[i];
        }
        h->gather_bytes = bytes;
    }
    // own staging must hold one chunk: gather_bytes / (n-1)
    return multi_ar_ce_grow(h, stage_bytes);
}

// Grow the N-RANK copy-engine all-reduce's two receive regions (`bytes` per rank each: n * chunk_max bf16) and make
// sure both of that form's event pairs per rank exist.  Same policy as the single-exchange scratch: this is the
// module's memory, grown on demand, superseded regions retired to teardown (a peer's DMA may still be in flight into
// one), and a failure turns the form off rather than the module.
static bool multi_ar_ce_grow_multi(multi_ar_handle * h, size_t bytes) {
    if (bytes == 0 || h->n_ranks < 2) {
        return false;
    }
    if (h->ce_off) {
        return false;
    }
    if (h->multi_bytes >= bytes && h->ce.tmp1[0] != nullptr && h->ce.xsend[0] != nullptr) {
        return true;
    }
    void * tmp1[GGML_MULTI_AR_MAX_ORDINALS] = {};
    void * tmp2[GGML_MULTI_AR_MAX_ORDINALS] = {};
    bool ok = true;
    for (int32_t i = 0; i < h->n_ranks && ok; ++i) {
        ggml_cuda_set_device(h->ordinals[i]);
        ok = hipMalloc(&tmp1[i], bytes) == hipSuccess && hipMalloc(&tmp2[i], bytes) == hipSuccess;
        if (!ok) {
            for (int32_t j = 0; j <= i; ++j) {
                if (tmp1[j] != nullptr) { (void) hipFree(tmp1[j]); }
                if (tmp2[j] != nullptr) { (void) hipFree(tmp2[j]); }
            }
            (void) hipGetLastError();
            GGML_LOG_WARN("%s: the N-rank copy-engine scratch (%.2f MiB/rank) could not be allocated; this rank set"
                          " serves large tensors with the fused pipeline -- which, at 3 or more ranks, moves (n-1)x"
                          " the data the copy-engine form does\n", __func__, bytes / 1024.0 / 1024.0);
            return false;
        }
    }
    for (int32_t i = 0; i < h->n_ranks; ++i) {
        ggml_cuda_set_device(h->ordinals[i]);
        if (h->ce.xsend[i] == nullptr) {
            if (hipEventCreateWithFlags(&h->ce.xsend[i], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&h->ce.xdone[i], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&h->ce.xrecv[i], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&h->ce.xout [i], hipEventDisableTiming) != hipSuccess) {
                (void) hipGetLastError();
                for (int32_t j = 0; j < h->n_ranks; ++j) {
                    if (tmp1[j] != nullptr) { (void) hipFree(tmp1[j]); }
                    if (tmp2[j] != nullptr) { (void) hipFree(tmp2[j]); }
                }
                GGML_LOG_WARN("%s: could not create the N-rank copy-engine events; this rank set serves large"
                              " tensors with the fused pipeline\n", __func__);
                return false;
            }
        }
        // a superseded region may still be the target of a peer's DMA: retire it to teardown
        if (h->ce.tmp1[i] != nullptr) { h->ce_old.push_back({ h->ordinals[i], h->ce.tmp1[i] }); }
        if (h->ce.tmp2[i] != nullptr) { h->ce_old.push_back({ h->ordinals[i], h->ce.tmp2[i] }); }
        h->ce.tmp1[i] = tmp1[i];
        h->ce.tmp2[i] = tmp2[i];
    }
    h->multi_bytes = bytes;
    return true;
}

} // namespace

GGML_MULTI_AR_LOCAL to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type) {
    GGML_ASSERT(type == GGML_TYPE_F32 && "libggml-multi-ar: only the F32 wire is served");
    return multi_ar_to_bf16_f32;
}

GGML_MULTI_AR_EXPORT void * ggml_multi_ar_init(const int32_t * ordinals, void * const * streams, int32_t n_ranks) {
    if (ordinals == nullptr || n_ranks < 2 || n_ranks > GGML_MULTI_AR_MAX_ORDINALS) {
        return nullptr;
    }

    auto * h = new multi_ar_handle{};
    h->n_ranks = n_ranks;

    ggml_cuda_pool * pools[GGML_CUDA_MAX_DEVICES] = {};
    for (int32_t i = 0; i < n_ranks; ++i) {
        if (ordinals[i] < 0 || ordinals[i] >= GGML_MULTI_AR_MAX_ORDINALS) {
            delete h;
            return nullptr;
        }
        h->ordinals[i] = ordinals[i];
        // NOT `multi_ar_ordinal[i] = ordinals[i]`: that array maps a DEVICE to its runtime ordinal, and the rank
        // list is a different thing.  Writing the rank list into it made `ggml_cuda_set_device(p->devices[0])`
        // resolve device 1 to ordinal 0 -- the module then launched a device-1 stream with device 0 current and
        // every launch failed with `invalid resource handle` (measured, mixed pair).  The identity is correct
        // here: the module's `devices[]` are already ordinals.
        h->streams[i] = streams != nullptr ? (cudaStream_t) streams[i] : nullptr;
        h->pools[i] = std::unique_ptr<multi_ar_pool>(new multi_ar_pool(ordinals[i]));
        pools[i] = h->pools[i].get();
    }

    // The module's own transport default is the peer-pulled copy-engine path: on a split that spans libraries there
    // is no second algorithm to hand the large sizes to (the backend's `ce` arm belongs to one library), and
    // host-bouncing them costs 21 % of prefill (README sec 14.2).  `GGML_CUDA_AR_P2P_LARGE=0` turns it off.
    for (int32_t i = 0; i < n_ranks; ++i) {
    }
    h->pipeline = ggml_cuda_ar_pipeline_init_raw(h->ordinals, (size_t) n_ranks, h->streams, pools,
                                                 GGML_CUDA_AR_INIT_P2P_LARGE);
    if (h->pipeline == nullptr) {
        delete h;
        return nullptr;
    }

    // The copy-engine forms' events, one pair per rank each (the arrival and the cross-call reuse guard): the
    // 2-rank single-exchange all-reduce/reduce-scatter pair, and the ALL-GATHER's own pair -- separate pairs, because
    // the two forms interleave in one graph in any order.  The gather's pair exists for every rank (a gather is not
    // 2-rank only); the single-exchange pair only where that form can run.  A failure here is NOT a module failure:
    // the affected form stays off and the pipeline's copy-engine path serves those calls, which is what the module
    // did before TODO #461/#464.
    {
        bool ok = true;
        for (int32_t i = 0; i < n_ranks && ok; ++i) {
            ggml_cuda_set_device(h->ordinals[i]);
            ok = hipEventCreateWithFlags(&h->ce.gsend[i], hipEventDisableTiming) == hipSuccess &&
                 hipEventCreateWithFlags(&h->ce.gdone[i], hipEventDisableTiming) == hipSuccess;
            if (ok && i < 2) {
                ok = hipEventCreateWithFlags(&h->ce.send[i], hipEventDisableTiming) == hipSuccess &&
                     hipEventCreateWithFlags(&h->ce.done[i], hipEventDisableTiming) == hipSuccess;
            }
        }
        if (!ok) {
            (void) hipGetLastError();
            h->ce_off = true;
            for (int32_t i = 0; i < n_ranks; ++i) {
                if (h->ce.send [i] != nullptr) { (void) hipEventDestroy(h->ce.send [i]); }
                if (h->ce.done [i] != nullptr) { (void) hipEventDestroy(h->ce.done [i]); }
                if (h->ce.gsend[i] != nullptr) { (void) hipEventDestroy(h->ce.gsend[i]); }
                if (h->ce.gdone[i] != nullptr) { (void) hipEventDestroy(h->ce.gdone[i]); }
                h->ce.send [i] = nullptr;
                h->ce.done [i] = nullptr;
                h->ce.gsend[i] = nullptr;
                h->ce.gdone[i] = nullptr;
            }
            GGML_LOG_WARN("%s: could not create the copy-engine events; the pipeline's copy-engine path serves"
                          " this rank set\n", __func__);
        }
    }
    return h;
}

GGML_MULTI_AR_EXPORT bool ggml_multi_ar_set_wire(void * ar, int32_t wire) {
    auto * h = static_cast<multi_ar_handle *>(ar);
    if (h == nullptr) {
        return false;
    }
    if (wire == GGML_MULTI_AR_WIRE_BF16) {
        h->wire_q8 = false;
        return true;
    }
    if (wire == GGML_MULTI_AR_WIRE_Q8) {
        h->wire_q8 = true;
        return true;
    }
    return false;
}

GGML_MULTI_AR_EXPORT bool ggml_multi_ar_allreduce(void * ar, void ** ptrs, int64_t ne, int32_t type,
                                        const uint8_t * compute_flags, void * const * streams) {
    auto * h = static_cast<multi_ar_handle *>(ar);
    if (h == nullptr || ptrs == nullptr || compute_flags == nullptr || ne <= 0) {
        return false;
    }
    if (streams != nullptr) {
        cudaStream_t next[GGML_CUDA_MAX_DEVICES] = {};
        for (int32_t i = 0; i < h->n_ranks; ++i) {
            next[i] = (cudaStream_t) streams[i];
            h->streams[i] = next[i];
        }
        ggml_cuda_ar_set_compute_streams(h->pipeline, next);
    }

    bool flags[GGML_CUDA_MAX_DEVICES] = {};
    for (int32_t i = 0; i < h->n_ranks; ++i) {
        flags[i] = compute_flags[i] != 0;
    }

    // The 8-bit copy-engine wire (ABI 3, TODO #495): when the caller selected it (`GGML_CUDA_ALLREDUCE=q8ce`),
    // the large tensors take the SAME shared q8 raw forms the delivery's own q8ce chain uses, so the module and
    // the homogeneous path cannot drift.  A shape q8 cannot represent (`ne` not a multiple of QK8_0, or a rank
    // count over the launch's peer slots) downgrades to the bf16 wire below -- never a failure.  Small tensors
    // stay on the bf16 pipeline, as `GGML_CUDA_ALLREDUCE=q8ce` leaves decode-sized tensors alone.
    if (h->wire_q8) {
        const bool q8_shape = ne % QK8_0 == 0 && (int64_t) h->n_ranks - 1 <= GGML_CUDA_CE_Q8_RANKS;
        if (!q8_shape) {
            if (!h->q8_shrunk_warned) {
                h->q8_shrunk_warned = true;
                GGML_LOG_WARN("%s: the module cannot use the 8-bit wire for this shape (%lld elements is not a "
                              "multiple of %d, or %d ranks exceed the %d this launch carries); using the bf16 wire "
                              "(a downgrade, not a failure)\n", __func__, (long long) ne, QK8_0, h->n_ranks,
                              GGML_CUDA_CE_Q8_RANKS + 1);
            }
        } else if (!h->ce_off) {
            const size_t threshold = ggml_cuda_ar_ce_q8_min_bytes(h->n_ranks);
            if (ggml_cuda_ar_ce_q8_single_applies(h->n_ranks, ne, (ggml_type) type, threshold)) {
                if (multi_ar_ce_grow(h, (size_t) ne * sizeof(nv_bfloat16))) {
                    cudaStream_t eff[GGML_CUDA_MAX_DEVICES] = {};
                    for (int32_t i = 0; i < 2; ++i) {
                        eff[i] = h->streams[i] != nullptr ? h->streams[i]
                                                          : ggml_cuda_ar_stream(h->pipeline, (int) i);
                    }
                    if (ggml_cuda_ar_ce_q8_single_raw(h->ordinals, eff, ptrs, ne, (ggml_type) type, flags,
                                                      &h->ce)) {
                        h->calls++;
                        h->q8_calls++;
                        return true;
                    }
                }
            }
            if (ggml_cuda_ar_ce_q8_multi_applies(h->n_ranks, ne, (ggml_type) type, threshold)) {
                const int64_t nblk_q8   = ne / QK8_0;
                const int64_t blk_max   = (nblk_q8 + h->n_ranks - 1) / h->n_ranks;
                const int64_t chunk_max = (ne + h->n_ranks - 1) / h->n_ranks;
                const size_t  need_tmp  = std::max((size_t) h->n_ranks * (size_t) chunk_max * sizeof(nv_bfloat16),
                                                   (size_t) h->n_ranks * (size_t) blk_max * sizeof(block_q8_0));
                cudaStream_t eff[GGML_CUDA_MAX_DEVICES] = {};
                for (int32_t i = 0; i < h->n_ranks; ++i) {
                    eff[i] = h->streams[i] != nullptr ? h->streams[i]
                                                      : ggml_cuda_ar_stream(h->pipeline, (int) i);
                }
                if (multi_ar_ce_grow(h, (size_t) ne * sizeof(nv_bfloat16)) &&
                    multi_ar_ce_grow_multi(h, need_tmp) &&
                    ggml_cuda_ar_ce_q8_multi_raw(h->ordinals, eff, ptrs, ne, (ggml_type) type, flags,
                                                 h->n_ranks, &h->ce, h->multi_bytes)) {
                    h->calls++;
                    h->q8_calls++;
                    return true;
                }
            }
        }
    }

    // The 2-rank SINGLE-EXCHANGE form first (TODO #461): on a split whose prefill is comm-dominated it is the
    // whole remaining gap -- `ce` reads 7038.51 t/s at pp2048 on a fully-resident Qwen4-35B-A3B Q8_0 where this
    // module's pipeline reads 4996.10 across the same pair.  Same selection rule as the delivery's own `ce` arm
    // (2 ranks, F32, large), the same implementation (`allreduce-hip.cu`), and the same kill switch
    // (`GGML_CUDA_AR_CE_SINGLE=0`), which leaves the pipeline's peer-pulled copy-engine path in place.
    if (!h->ce_off &&
        ggml_cuda_ar_ce_single_applies(h->n_ranks, ne, (ggml_type) type, ggml_cuda_ar_copy_threshold(h->pipeline))) {
        const bool reserved = multi_ar_ce_grow(h, (size_t) ne * sizeof(nv_bfloat16));
        cudaStream_t eff[GGML_CUDA_MAX_DEVICES] = {};
        for (int32_t i = 0; i < 2 && reserved; ++i) {
            eff[i] = h->streams[i] != nullptr ? h->streams[i] : ggml_cuda_ar_stream(h->pipeline, (int) i);
        }
        if (reserved && ggml_cuda_ar_ce_single_raw(h->ordinals, eff, ptrs, ne, (ggml_type) type, flags, &h->ce)) {
            h->calls++;
            return true;
        }
    }

    // The N-RANK copy-engine form (>= 3 ranks, the same large-tensor rule as the 2-rank form above and as the
    // delivery's own `ce` arm): the fused pipeline is a 2-device algorithm that happens to run at n ranks -- every
    // rank pulls every peer's whole tensor, (n-1)*ne per rank against this form's 2(n-1)/n -- which measured -18 %
    // prefill on a dense 27B at 3 ranks and -10 % on a 35B-A3B MoE.  The pipeline stays the SMALL-tensor arm and the
    // fallback for a rank set this form cannot serve (no scratch, a disabled switch), never the multi-rank answer by
    // default.
    if (h->n_ranks > 2 && !h->ce_off &&
        ggml_cuda_ar_ce_multi_applies(h->n_ranks, ne, (ggml_type) type, ggml_cuda_ar_copy_threshold(h->pipeline))) {
        const int64_t chunk_max = (ne + h->n_ranks - 1) / h->n_ranks;
        const size_t  need = (size_t) h->n_ranks * (size_t) chunk_max * sizeof(nv_bfloat16);
        if (multi_ar_ce_grow(h, (size_t) ne * sizeof(nv_bfloat16)) && multi_ar_ce_grow_multi(h, need) &&
            ggml_cuda_ar_ce_multi_raw(h->ordinals, h->streams, ptrs, ne, (ggml_type) type, flags,
                                      h->n_ranks, &h->ce, need)) {
            h->calls++;
            h->multi_calls++;
            return true;
        }
    }

    const bool ok = ggml_cuda_ar_allreduce_raw(h->pipeline, ptrs, ne, (ggml_type) type, flags);
    h->calls++;
    return ok;
}

// The sequence-parallel slice forms (ABI 2, TODO #464).  They are the SAME algorithms the delivery's comm layer
// calls -- `ggml_cuda_ar_ce_reduce_scatter_raw` / `ggml_cuda_ar_ce_all_gather_raw` in `allreduce-hip.cu`, which this
// module compiles -- with this handle's ranks, streams and scratch.  That is the point: on a split that spans
// libraries the meta backend can now be served by the comm backend instead of falling back to "all-reduce + local
// slice" and to per-pair copies, which measured 16 % of a fully-resident MoE's prefill.
GGML_MULTI_AR_EXPORT bool ggml_multi_ar_reduce_scatter(void * ar, void ** srcs, void ** dsts, const int64_t * offs,
                                                      const int64_t * dst_ne, int64_t ne, int32_t type,
                                                      const uint8_t * compute_flags, void * const * streams) {
    auto * h = static_cast<multi_ar_handle *>(ar);
    if (h == nullptr || srcs == nullptr || dsts == nullptr || offs == nullptr || dst_ne == nullptr ||
            compute_flags == nullptr || ne <= 0) {
        return false;
    }
    // 2 ranks and the bf16 single-exchange form: the same rule the delivery's reduce-scatter applies to itself, and
    // the same one the all-reduce below uses, so a slice is bit-identical to this module's all-reduce + a slice.
    if (h->n_ranks != 2 || h->ce_off ||
            !ggml_cuda_ar_ce_single_applies(2, ne, (ggml_type) type, ggml_cuda_ar_copy_threshold(h->pipeline))) {
        return false;
    }
    // stage holds the whole partial, recv the peer's token slice (at most `ne`): the all-reduce's own sizing
    if (!multi_ar_ce_grow(h, (size_t) ne * sizeof(nv_bfloat16))) {
        return false;
    }
    cudaStream_t eff[GGML_CUDA_MAX_DEVICES] = {};
    bool         flags[GGML_CUDA_MAX_DEVICES] = {};
    int64_t      dnes [GGML_CUDA_MAX_DEVICES] = {};
    for (int32_t i = 0; i < 2; ++i) {
        eff[i]   = streams != nullptr && streams[i] != nullptr ? (cudaStream_t) streams[i]
                                                              : ggml_cuda_ar_stream(h->pipeline, (int) i);
        flags[i] = compute_flags[i] != 0;
        dnes [i] = dst_ne[i];
    }
    h->slice_calls++;
    return ggml_cuda_ar_ce_reduce_scatter_raw(h->ordinals, eff, srcs, dsts, offs, dnes, ne, flags, &h->ce);
}

GGML_MULTI_AR_EXPORT bool ggml_multi_ar_all_gather(void * ar, void ** srcs, const int64_t * src_ne, void ** dsts,
                                                  const int64_t * offs, int64_t ne, int32_t type, int32_t wire,
                                                  void * const * streams) {
    auto * h = static_cast<multi_ar_handle *>(ar);
    if (h == nullptr || srcs == nullptr || src_ne == nullptr || dsts == nullptr || offs == nullptr || ne <= 0) {
        return false;
    }
    const size_t esz = (size_t) (wire == 1 ? sizeof(nv_bfloat16) : ggml_type_size((ggml_type) type));
    int64_t n_max = 0;
    for (int32_t i = 0; i < h->n_ranks; ++i) {
        n_max = std::max<int64_t>(n_max, src_ne[i]);
    }
    if (n_max <= 0) {
        return true;
    }
    // the receive area: (n-1) chunks of one round, the delivery's sizing ((n-1) * whole slice, capped at 24 MiB;
    // anything larger is streamed through it in rounds).  The own staging holds one chunk of it.
    const size_t want = (size_t) (h->n_ranks - 1) * (size_t) n_max * esz;
    const size_t area = h->gather_bytes > 0 ? h->gather_bytes : std::min(want, (size_t) 24 << 20);
    if (!multi_ar_ce_grow_gather(h, area, area / (size_t) (h->n_ranks - 1))) {
        return false;
    }
    cudaStream_t eff[GGML_CUDA_MAX_DEVICES] = {};
    for (int32_t i = 0; i < h->n_ranks; ++i) {
        eff[i] = streams != nullptr && streams[i] != nullptr ? (cudaStream_t) streams[i]
                                                            : ggml_cuda_ar_stream(h->pipeline, (int) i);
    }
    h->slice_calls++;
    return ggml_cuda_ar_ce_all_gather_raw(h->ordinals, eff, h->n_ranks, srcs, src_ne, dsts, offs, ne,
                                          (ggml_type) type, wire, h->gather_bytes, &h->ce);
}

GGML_MULTI_AR_EXPORT uint64_t ggml_multi_ar_calls(const void * ar) {
    const auto * h = static_cast<const multi_ar_handle *>(ar);
    return h != nullptr ? h->calls : 0;
}

GGML_MULTI_AR_EXPORT void ggml_multi_ar_free(void * ar) {
    auto * h = static_cast<multi_ar_handle *>(ar);
    if (h == nullptr) {
        return;
    }
    if (h->slice_calls > 0) {
        GGML_LOG_INFO("%s: the sequence-parallel slice forms ran: %llu call(s) served by the module (reduce-scatter"
                      " + all-gather, one copy-engine hop per rank per call)\n", __func__,
                      (unsigned long long) h->slice_calls);
    }
    if (h->multi_calls > 0) {
        GGML_LOG_INFO("%s: the N-rank copy-engine all-reduce ran: %llu call(s) served by the module (reduce-scatter"
                      " then all-gather; the fused pipeline served the smaller tensors)\n", __func__,
                      (unsigned long long) h->multi_calls);
    }
    if (h->q8_calls > 0) {
        GGML_LOG_INFO("%s: the 8-bit wire ran: %llu call(s) served by the module (q8ce, opt-in lossy; the bf16"
                      " wire served the smaller tensors and any shape q8 cannot represent)\n", __func__,
                      (unsigned long long) h->q8_calls);
    }
    ggml_cuda_ar_pipeline_free(h->pipeline);
    for (auto & [device, ptr] : h->ce_old) {
        ggml_cuda_set_device(device);
        (void) hipFree(ptr);
    }
    h->ce_old.clear();
    for (int32_t i = 0; i < h->n_ranks; ++i) {
        ggml_cuda_set_device(h->ordinals[i]);
        if (h->ce.gather[i] != nullptr) { (void) hipFree(h->ce.gather[i]); }
        if (h->ce.gsend[i] != nullptr) { (void) hipEventDestroy(h->ce.gsend[i]); }
        if (h->ce.gdone[i] != nullptr) { (void) hipEventDestroy(h->ce.gdone[i]); }
        if (h->ce.stage[i] != nullptr) { (void) hipFree(h->ce.stage[i]); }
        if (h->ce.recv [i] != nullptr) { (void) hipFree(h->ce.recv [i]); }
        if (h->ce.tmp1 [i] != nullptr) { (void) hipFree(h->ce.tmp1 [i]); }
        if (h->ce.tmp2 [i] != nullptr) { (void) hipFree(h->ce.tmp2 [i]); }
        if (h->ce.xsend[i] != nullptr) { (void) hipEventDestroy(h->ce.xsend[i]); }
        if (h->ce.xdone[i] != nullptr) { (void) hipEventDestroy(h->ce.xdone[i]); }
        if (h->ce.xrecv[i] != nullptr) { (void) hipEventDestroy(h->ce.xrecv[i]); }
        if (h->ce.xout [i] != nullptr) { (void) hipEventDestroy(h->ce.xout [i]); }
        if (i < 2) {
            if (h->ce.send [i] != nullptr) { (void) hipEventDestroy(h->ce.send[i]); }
            if (h->ce.done [i] != nullptr) { (void) hipEventDestroy(h->ce.done[i]); }
        }
    }
    (void) hipGetLastError();
    delete h;
}

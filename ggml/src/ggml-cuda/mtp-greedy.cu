#include "mtp-greedy.cuh"
#include "ggml-host-alloc.h"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

// Layout must match src/llama-mtp-helpers.h (mtp_greedy_host_slot).
struct mtp_greedy_host_slot_cuda {
    volatile int32_t  id;
    volatile float    max_val;
    volatile uint32_t seq;
    volatile uint32_t any_bad;
};
static_assert(sizeof(mtp_greedy_host_slot_cuda) == 16, "mtp_greedy_host_slot_cuda must be 16 bytes");
static_assert(offsetof(mtp_greedy_host_slot_cuda, id)      == 0,  "id offset mismatch");
static_assert(offsetof(mtp_greedy_host_slot_cuda, max_val) == 4,  "max_val offset mismatch");
static_assert(offsetof(mtp_greedy_host_slot_cuda, seq)     == 8,  "seq offset mismatch");
static_assert(offsetof(mtp_greedy_host_slot_cuda, any_bad) == 12, "any_bad offset mismatch");

struct mtp_greedy_partial {
    float   max_val;
    int32_t best_id;
    int32_t any_bad;
    int32_t pad;
};
static_assert(sizeof(mtp_greedy_partial) == 16, "mtp_greedy_partial must be 16 bytes");

struct mtp_greedy_handle {
    int                           device       = -1; // logical ggml device-table position
    int                           phys_device  = -1; // physical CUDA/HIP runtime ordinal
    ggml_host_alloc_t             host_alloc   = nullptr;
    mtp_greedy_host_slot_cuda   * host_slot    = nullptr;
    mtp_greedy_host_slot_cuda   * host_dev     = nullptr;
    mtp_greedy_partial          * partials_dev = nullptr;
    unsigned int                * done_dev     = nullptr;
};

static constexpr int MTP_GREEDY_BLOCK_SIZE = 256;
static constexpr int MTP_GREEDY_MAX_BLOCKS = 64;
// Largest vocabulary the int32 block / column arithmetic can cover without overflow; the host launch
// gate in llama-context.cpp uses the same bound (MTP_GREEDY_MAX_BLOCKS * MTP_GREEDY_BLOCK_SIZE).
static constexpr int32_t MTP_GREEDY_MAX_COLS = INT32_MAX - MTP_GREEDY_MAX_BLOCKS * MTP_GREEDY_BLOCK_SIZE;

#if !defined(GGML_USE_MUSA)

// Force Windows WDDM/PAL to submit queued stream work to the GPU hardware queue immediately.
// Benign NotReady does not set an error; any other unexpected query status is cleared.
static inline void mtp_greedy_stream_flush(cudaStream_t s) {
#if defined(GGML_USE_HIP)
    const hipError_t qerr = hipStreamQuery(s);
    if (qerr != hipSuccess && qerr != hipErrorNotReady) {
        (void) hipGetLastError();
    }
#else
    const cudaError_t qerr = cudaStreamQuery(s);
    if (qerr != cudaSuccess && qerr != cudaErrorNotReady) {
        (void) cudaGetLastError();
    }
#endif
}

static __device__ __forceinline__ void mtp_greedy_merge_scalar(
        float   & a_max, int32_t & a_id, int32_t & a_bad,
        float     b_max, int32_t   b_id, int32_t   b_bad) {
    a_bad |= b_bad;
    if (b_id < 0) {
        return;
    }
    // Strict lowest token_id tie-break matching llama_sampler_greedy_apply.
    if (a_id < 0 || b_max > a_max || (b_max == a_max && b_id < a_id)) {
        a_max = b_max;
        a_id  = b_id;
    }
}

static __device__ __forceinline__ void mtp_greedy_warp_reduce(
        float & max_val, int32_t & best_id, int32_t & any_bad) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float   o_max = ggml_cuda_shfl_xor(max_val, offset, WARP_SIZE);
        const int32_t o_id  = ggml_cuda_shfl_xor(best_id, offset, WARP_SIZE);
        const int32_t o_bad = ggml_cuda_shfl_xor(any_bad, offset, WARP_SIZE);
        mtp_greedy_merge_scalar(max_val, best_id, any_bad, o_max, o_id, o_bad);
    }
}

static __device__ __forceinline__ void mtp_greedy_block_reduce(
        float & max_val, int32_t & best_id, int32_t & any_bad,
        float * s_max, int32_t * s_id, int32_t * s_bad) {
    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;

    mtp_greedy_warp_reduce(max_val, best_id, any_bad);
    if (lane_id == 0) {
        s_max[warp_id] = max_val;
        s_id[warp_id]  = best_id;
        s_bad[warp_id] = any_bad;
    }
    __syncthreads();

    if (warp_id == 0) {
        float   r_max = -INFINITY;
        int32_t r_id  = -1;
        int32_t r_bad = 0;
        if (lane_id < n_warps) {
            r_max = s_max[lane_id];
            r_id  = s_id[lane_id];
            r_bad = s_bad[lane_id];
        }
        mtp_greedy_warp_reduce(r_max, r_id, r_bad);
        if (lane_id == 0) {
            s_max[0] = r_max;
            s_id[0]  = r_id;
            s_bad[0] = r_bad;
        }
    }
    __syncthreads();
    max_val = s_max[0];
    best_id = s_id[0];
    any_bad = s_bad[0];
}

// Single-launch last-block reduction: scans one slice (ncols columns starting at global column
// col_base) once across <= 64 blocks with zero expf() calls, writes the lane's exact raw result
// (global best id with strict lowest-id tie-break, raw max value, NaN/+Inf flag) to mapped pinned
// host memory, fences system-wide, then publishes seq.  The host finalizes/merges lanes (one lane
// for a single device, one per simple device for a -sm tensor vocabulary split).
static __global__ void mtp_greedy_argmax_f32(
        const float * __restrict__ logits,
        const int32_t              ncols,
        const int32_t              col_base,
        mtp_greedy_partial * __restrict__ partials,
        unsigned int * __restrict__       done_counter,
        mtp_greedy_host_slot_cuda * __restrict__ out,
        const uint32_t             seq) {
    constexpr int MAX_WARPS = MTP_GREEDY_BLOCK_SIZE / 32;
    __shared__ float   s_max[MAX_WARPS];
    __shared__ int32_t s_id[MAX_WARPS];
    __shared__ int32_t s_bad[MAX_WARPS];
    __shared__ int     is_last;

    float   acc_max = -INFINITY;
    int32_t acc_id  = -1;
    int32_t acc_bad = 0;
    const int32_t stride = (int32_t) gridDim.x * (int32_t) blockDim.x;
    for (int32_t col = (int32_t) blockIdx.x * (int32_t) blockDim.x + (int32_t) threadIdx.x;
         col < ncols;
         col += stride) {
        const float val = logits[col];
        if (val != val || val == INFINITY) {
            acc_bad = 1;
            continue;
        }
        const int32_t gcol = col_base + col;
        if (acc_id < 0 || val > acc_max || (val == acc_max && gcol < acc_id)) {
            acc_max = val;
            acc_id  = gcol;
        }
    }

    mtp_greedy_block_reduce(acc_max, acc_id, acc_bad, s_max, s_id, s_bad);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = { acc_max, acc_id, acc_bad, 0 };
        __threadfence();
        const unsigned int prev = atomicAdd(done_counter, 1u);
        is_last = (prev == gridDim.x - 1u) ? 1 : 0;
    }
    __syncthreads();

    if (!is_last) {
        return;
    }
    // Acquire fence: pair with every block's `__threadfence()` before its atomicAdd so the writes to
    // `partials[]` are visible to this block's plain reads below (same protocol as mmvq-moe.cu).
    __threadfence();

    float   p_max = -INFINITY;
    int32_t p_id  = -1;
    int32_t p_bad = 0;
    for (int32_t i = (int32_t) threadIdx.x; i < (int32_t) gridDim.x; i += (int32_t) blockDim.x) {
        const mtp_greedy_partial pt = partials[i];
        mtp_greedy_merge_scalar(p_max, p_id, p_bad, pt.max_val, pt.best_id, pt.any_bad);
    }

    mtp_greedy_block_reduce(p_max, p_id, p_bad, s_max, s_id, s_bad);
    if (threadIdx.x == 0) {
        *done_counter = 0u;
        out->id      = p_id;
        out->max_val = p_max;
        out->any_bad = (uint32_t) (p_bad != 0);
        __threadfence_system();
        out->seq     = seq;
    }
}

#endif // !defined(GGML_USE_MUSA)

void * ggml_backend_cuda_mtp_greedy_alloc(ggml_backend_t backend, void ** host_slot_out) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(backend);
    GGML_UNUSED(host_slot_out);
    return nullptr;
#else
    if (backend == nullptr || host_slot_out == nullptr || !ggml_backend_is_cuda(backend)) {
        return nullptr;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (cuda_ctx == nullptr) {
        return nullptr;
    }

    // Translate ggml logical device-table position to physical CUDA/HIP ordinal (P1-1).
    const int phys_dev = ggml_cuda_get_physical_device(cuda_ctx->device);
    int prev_phys = -1;
    (void) cudaGetDevice(&prev_phys);
    if (cudaSetDevice(phys_dev) != cudaSuccess) {
        return nullptr;
    }

    auto * h = new mtp_greedy_handle();
    h->device      = cuda_ctx->device;
    h->phys_device = phys_dev;

    bool ok = true;
    {
        ggml_host_alloc_desc d{};
        d.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
        d.size      = sizeof(mtp_greedy_host_slot_cuda);
        d.alignment = 4096;
        d.portable  = true;
        d.mapped    = true;
        d.tag       = "mtp-greedy-host";
        h->host_alloc = ggml_host_alloc_new(&d);
        if (h->host_alloc == nullptr) {
            ok = false;
        } else {
            h->host_slot = (mtp_greedy_host_slot_cuda *) ggml_host_alloc_host_ptr(h->host_alloc);
            h->host_dev  = (mtp_greedy_host_slot_cuda *) ggml_host_alloc_dev_ptr(h->host_alloc);
        }
    }
    if (ok && cudaMalloc(reinterpret_cast<void **>(&h->partials_dev),
                         MTP_GREEDY_MAX_BLOCKS * sizeof(mtp_greedy_partial)) != cudaSuccess) {
        ok = false;
    }
    if (ok && cudaMalloc(reinterpret_cast<void **>(&h->done_dev), sizeof(unsigned int)) != cudaSuccess) {
        ok = false;
    }
    if (ok) {
        h->host_slot->id      = -1;
        h->host_slot->max_val = -INFINITY;
        h->host_slot->seq     = 0u;
        h->host_slot->any_bad = 0u;
        if (cudaMemsetAsync(h->done_dev, 0, sizeof(unsigned int), cuda_ctx->stream()) != cudaSuccess) {
            ok = false;
        }
    }

    if (!ok) {
        if (h->done_dev != nullptr)     { (void) cudaFree(h->done_dev); }
        if (h->partials_dev != nullptr) { (void) cudaFree(h->partials_dev); }
        if (h->host_alloc != nullptr)   { ggml_host_alloc_free(h->host_alloc); h->host_alloc = nullptr; }
        delete h;
        if (prev_phys >= 0 && prev_phys != phys_dev) { (void) cudaSetDevice(prev_phys); }
        return nullptr;
    }

    if (prev_phys >= 0 && prev_phys != phys_dev) {
        (void) cudaSetDevice(prev_phys);
    }
    *host_slot_out = h->host_slot;
    return h;
#endif
}

void ggml_backend_cuda_mtp_greedy_free(void * handle) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(handle);
#else
    if (handle == nullptr) {
        return;
    }
    auto * h = static_cast<mtp_greedy_handle *>(handle);
    int prev_phys = -1;
    (void) cudaGetDevice(&prev_phys);
    if (h->device >= 0) {
        ggml_cuda_set_device(h->device);
    }
    if (h->done_dev != nullptr)     { (void) cudaFree(h->done_dev); }
    if (h->partials_dev != nullptr) { (void) cudaFree(h->partials_dev); }
    if (h->host_alloc != nullptr)   { ggml_host_alloc_free(h->host_alloc); h->host_alloc = nullptr; }
    const int owned_phys = h->phys_device;
    delete h;
    if (prev_phys >= 0 && prev_phys != owned_phys) {
        (void) cudaSetDevice(prev_phys);
    }
#endif
}

bool ggml_backend_cuda_mtp_greedy_launch(
        ggml_backend_t   backend,
        void           * handle,
        const float    * logits_dev,
        int32_t          col_base,
        int32_t          ncols,
        uint32_t         seq) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(backend);
    GGML_UNUSED(handle);
    GGML_UNUSED(logits_dev);
    GGML_UNUSED(col_base);
    GGML_UNUSED(ncols);
    GGML_UNUSED(seq);
    return false;
#else
    if (backend == nullptr || handle == nullptr || logits_dev == nullptr || ncols <= 0 ||
            ncols > MTP_GREEDY_MAX_COLS || col_base < 0 ||
            (int64_t) col_base + (int64_t) ncols > (int64_t) INT32_MAX - 16384 || seq == 0u) {
        return false;
    }
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    auto * h = static_cast<mtp_greedy_handle *>(handle);
    if (cuda_ctx == nullptr || h->device != cuda_ctx->device) {
        return false;
    }

    // Ensure the active runtime device matches the backend's physical GPU before launch & cudaGetLastError().
    ggml_cuda_set_device(cuda_ctx->device);

    const int32_t n_blocks = std::min<int32_t>(
            MTP_GREEDY_MAX_BLOCKS,
            std::max<int32_t>(1, (ncols + MTP_GREEDY_BLOCK_SIZE - 1) / MTP_GREEDY_BLOCK_SIZE));

    mtp_greedy_argmax_f32<<<n_blocks, MTP_GREEDY_BLOCK_SIZE, 0, cuda_ctx->stream()>>>(
            logits_dev, ncols, col_base, h->partials_dev, h->done_dev, h->host_dev, seq);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }
    // Flush the Windows WDDM user-mode command buffer immediately so polling does not stall
    // when no D2H copy follows (e.g. M4-D + MTP-CHAIN both active).
    mtp_greedy_stream_flush(cuda_ctx->stream());
    return true;
#endif
}

void ggml_backend_cuda_mtp_greedy_flush(ggml_backend_t backend, void * handle) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(backend);
    GGML_UNUSED(handle);
#else
    if (backend == nullptr || handle == nullptr || !ggml_backend_is_cuda(backend)) {
        return;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    auto * h = static_cast<mtp_greedy_handle *>(handle);
    if (cuda_ctx == nullptr || h->device != cuda_ctx->device) {
        return;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    mtp_greedy_stream_flush(cuda_ctx->stream());
#endif
}

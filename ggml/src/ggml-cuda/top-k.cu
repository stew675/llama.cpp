#include "common-context.cuh"
#include <cstdint>
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

#if defined(GGML_USE_HIP)
// Filtered selection for long rows, the same set as the radix passes below (the ties at the threshold take the lowest
// columns) with one full read of the row instead of five:
//   1. top_k_filter_sample: a sample of the row gives a key T that a few thousand columns exceed.
//   2. top_k_filter_gather: one read of the row collects the columns with a key above T and counts those equal to T.
//   3. top_k_filter_select: the exact selection among the candidates.  A row where T was too high (fewer than k columns at
//      or above T) or too low (more candidates than fit) is selected from the whole row instead, so the sample only
//      decides the speed.
static constexpr int TOP_K_FILTER_SAMPLES = 4096;
static constexpr int TOP_K_FILTER_CAP     = 8192;
static constexpr int TOP_K_FILTER_BLOCKS  = 8;      // WIP W2 tuned: 64 -> 8 (fewer, longer blocks)
static constexpr int TOP_K_FILTER_BLOCKS_OLD = 64; // GGML_CUDA_TOP_K_FILTER_BLOCKS=64 restores the old grid

struct alignas(128) top_k_filter_state {
    uint32_t threshold;
    int      n_greater;
    int      n_equal;
};

// The rank-th largest key (from 1) over for_each_key, `rank` becomes its rank among the keys equal to it, `nequal` their number.
// All threads of the block call it; for_each_key(f) calls f(key) for the keys of this thread.
template<int BLOCK_SIZE, typename F>
static __device__ __forceinline__ uint32_t top_k_filter_nth(
        int * histogram, int * warp_sums, int * shared_state, int & rank, int & nequal, F for_each_key) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(BLOCK_SIZE == 256, "one thread per histogram bin");
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    uint32_t prefix = 0;
    uint32_t mask   = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram[tid] = 0;
        __syncthreads();
        for_each_key([&](const uint32_t key) {
            if ((key & mask) == prefix) {
                atomicAdd(&histogram[(key >> shift) & 255], 1);
            }
        });
        __syncthreads();
        // each thread has a bin: `above` = the keys in the higher bins, the bin that the rank falls into publishes itself
        const int n = histogram[tid];
        int sum = n;
        for (int d = 1; d < warp_size; d *= 2) {
            const int next = ggml_cuda_shfl(sum, (lane + d) % warp_size, warp_size);
            sum += lane + d < warp_size ? next : 0;
        }
        if (lane == 0) {
            warp_sums[warp] = sum;
        }
        __syncthreads();
        int above = sum - n;
        for (int w = warp + 1; w < BLOCK_SIZE / warp_size; ++w) {
            above += warp_sums[w];
        }
        if (above < rank && rank <= above + n) {
            shared_state[0] = tid;
            shared_state[1] = rank - above;
            shared_state[2] = n;
        }
        __syncthreads();
        prefix |= (uint32_t) shared_state[0] << shift;
        mask   |= 255u << shift;
        rank    = shared_state[1];
        nequal  = shared_state[2];
        __syncthreads();
    }
    return prefix;
}

template<int BLOCK_SIZE>
static __global__ void top_k_filter_sample(
        const float * __restrict__ src, top_k_filter_state * __restrict__ states, int ncols, int nrows, int sample_rank,
        const bool coalesced) {
    constexpr int PER_THREAD = TOP_K_FILTER_SAMPLES / BLOCK_SIZE;
    const int warp_size = ggml_cuda_get_physical_warp_size();
    __shared__ int histogram[256];
    __shared__ int warp_sums[BLOCK_SIZE / ggml_cuda_get_physical_warp_size()];
    __shared__ int shared_state[3];

    if ((int) blockIdx.x >= nrows) {
        return; // the padding block of ggml_cuda_grid_stall_pad
    }
    const float * row_src = src + (size_t) blockIdx.x * ncols;
    uint32_t keys[PER_THREAD];
    if (coalesced) {
        // Whole warp_size-wide contiguous sample blocks spread over the row: one fully coalesced
        // read per block instead of 2-float pairs 256 B apart (16x the cache-line traffic).  Only
        // the threshold estimate moves; top_k_filter_select still returns the exact set.
        const int nwarps  = BLOCK_SIZE / warp_size;
        const int nblocks = TOP_K_FILTER_SAMPLES / warp_size;
        const int lane    = threadIdx.x % warp_size;
        const int warp    = threadIdx.x / warp_size;
        const int64_t span = (int64_t) (ncols > warp_size ? ncols - warp_size : 0);
        for (int i = 0; i < PER_THREAD; ++i) {
            const int b = i * nwarps + warp;
            int64_t col0 = (int64_t) b * span / (nblocks - 1);
            col0 -= col0 % warp_size;
            if (col0 + warp_size > ncols) {
                col0 = ncols - warp_size;
            }
            const int64_t col = col0 + lane;
            keys[i] = (col >= 0 && col < ncols) ? top_k_float_to_ordered(row_src[col]) : 0u;
        }
    } else {
        // pairs of neighbours, evenly spaced over the row
        for (int i = 0; i < PER_THREAD; ++i) {
            const int s = i * BLOCK_SIZE + threadIdx.x;
            const int64_t col = (int64_t) (s / 2) * ncols / (TOP_K_FILTER_SAMPLES / 2) + (s & 1);
            keys[i] = top_k_float_to_ordered(row_src[col]);
        }
    }
    int rank = sample_rank;
    int nequal;
    const uint32_t threshold = top_k_filter_nth<BLOCK_SIZE>(histogram, warp_sums, shared_state, rank, nequal, [&](auto f) {
        for (int i = 0; i < PER_THREAD; ++i) {
            f(keys[i]);
        }
    });
    if (threadIdx.x == 0) {
        states[blockIdx.x] = { threshold, 0, 0 };
    }
}

template<int BLOCK_SIZE, int BLOCKS>
static __global__ void top_k_filter_gather(
        const float * __restrict__ src, top_k_filter_state * __restrict__ states, uint2 * __restrict__ candidates,
        int ncols, int nrows, int block_cols, const bool vec4) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row  = blockIdx.x / BLOCKS;
    const int lane = threadIdx.x % warp_size;
    if (row >= nrows) {
        return; // the padding block of ggml_cuda_grid_stall_pad
    }
    const float * row_src = src + (size_t) row * ncols;
    top_k_filter_state * state = &states[row];
    uint2 * row_candidates = candidates + (size_t) row * TOP_K_FILTER_CAP;
    const uint32_t threshold = state->threshold;

    const int64_t col_begin = (int64_t) (blockIdx.x % BLOCKS) * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    int nequal = 0;
    // WIP W2: float4 path: one 16-byte coalesced load and one atomicAdd per 128 keys instead of 32.
    // The collected candidate set is identical; only its order within the buffer changes.
    if (vec4) {
        const ggml_cuda_thread_mask_t lmask = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;
        for (int64_t tile = col_begin; tile < col_end; tile += (int64_t) 4 * BLOCK_SIZE) {
            const int64_t col_base = tile + (int64_t) 4 * threadIdx.x;
            const bool in = col_base < col_end;
            const float4 fv = in ? *reinterpret_cast<const float4 *>(row_src + col_base) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t key[4];
            bool take[4];
            key[0] = top_k_float_to_ordered(fv.x);
            key[1] = top_k_float_to_ordered(fv.y);
            key[2] = top_k_float_to_ordered(fv.z);
            key[3] = top_k_float_to_ordered(fv.w);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                nequal += in && key[j] == threshold;
                take[j] = in && key[j] > threshold;
            }
            ggml_cuda_thread_mask_t taken[4];
            int ntaken[4];
            int total = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                taken[j] = ggml_cuda_ballot(take[j]);
                ntaken[j] = ggml_cuda_popc(taken[j]);
                total += ntaken[j];
            }
            if (total == 0) {
                continue;
            }
            int base = 0;
            if (lane == 0) {
                base = atomicAdd(&state->n_greater, total);
            }
            base = warp_reduce_sum<warp_size>(base);
            int off = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (take[j]) {
                    const int pos = base + off + ggml_cuda_popc(taken[j] & lmask);
                    if (pos < TOP_K_FILTER_CAP) {
                        row_candidates[pos] = make_uint2(key[j], (uint32_t) (col_base + j));
                    }
                }
                off += ntaken[j];
            }
        }
    } else {
    // the lanes of a warp leave the loop together
    for (int64_t tile = col_begin; tile < col_end; tile += BLOCK_SIZE) {
        const int64_t  col = tile + threadIdx.x;
        const bool     in  = col < col_end;
        const uint32_t key = in ? top_k_float_to_ordered(row_src[col]) : 0;
        nequal += in && key == threshold;

        const bool take = in && key > threshold;
        const ggml_cuda_thread_mask_t taken = ggml_cuda_ballot(take);
        const int ntaken = ggml_cuda_popc(taken);
        if (ntaken == 0) {
            continue;
        }
        int pos = 0;
        if (lane == 0) {
            pos = atomicAdd(&state->n_greater, ntaken);
        }
        pos = warp_reduce_sum<warp_size>(pos);
        if (take) {
            pos += ggml_cuda_popc(taken & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            if (pos < TOP_K_FILTER_CAP) {
                row_candidates[pos] = make_uint2(key, (uint32_t) col);
            }
        }
    }
    }
    nequal = warp_reduce_sum<warp_size>(nequal);
    if (lane == 0 && nequal > 0) {
        atomicAdd(&state->n_equal, nequal);
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_filter_select(
        const float * __restrict__ src, int * __restrict__ dst, const top_k_filter_state * __restrict__ states,
        const uint2 * __restrict__ candidates, int ncols, int nrows, int k) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int      histogram[256];
    __shared__ int      shared_state[3];
    __shared__ int      count;
    __shared__ int      warp_ties[nwarps];
    __shared__ int      warp_sums[nwarps];
    __shared__ uint32_t keys[TOP_K_FILTER_CAP];

    const int row  = blockIdx.x;
    if (row >= nrows) {
        return; // the padding block of ggml_cuda_grid_stall_pad
    }
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    const uint2 * row_candidates = candidates + (size_t) row * TOP_K_FILTER_CAP;
    int * row_dst = dst + (size_t) row * k;

    const top_k_filter_state state = states[row];
    const int n = state.n_greater;
    if (tid == 0) {
        count = 0;
    }
    __syncthreads();

    uint32_t threshold = state.threshold;
    int      rank      = k - n; // columns to take among those equal to the threshold

    if (n >= k && n <= TOP_K_FILTER_CAP) {
        for (int i = tid; i < n; i += BLOCK_SIZE) {
            keys[i] = row_candidates[i].x;
        }
        __syncthreads();
        rank = k;
        int nequal;
        threshold = top_k_filter_nth<BLOCK_SIZE>(histogram, warp_sums, shared_state, rank, nequal, [&](auto f) {
            for (int i = tid; i < n; i += BLOCK_SIZE) {
                f(keys[i]);
            }
        });
        const bool all_ties = rank == nequal;
        for (int i = tid; i < n; i += BLOCK_SIZE) {
            if (keys[i] > threshold || (all_ties && keys[i] == threshold)) {
                row_dst[atomicAdd(&count, 1)] = (int) row_candidates[i].y;
            }
        }
        if (all_ties) {
            return;
        }
    } else if (n < k && n + state.n_equal >= k) {
        for (int i = tid; i < n; i += BLOCK_SIZE) {
            row_dst[i] = (int) row_candidates[i].y;
        }
    } else {
        rank = k;
        int nequal;
        threshold = top_k_filter_nth<BLOCK_SIZE>(histogram, warp_sums, shared_state, rank, nequal, [&](auto f) {
            for (int col = tid; col < ncols; col += BLOCK_SIZE) {
                f(top_k_float_to_ordered(row_src[col]));
            }
        });
        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            if (top_k_float_to_ordered(row_src[col]) > threshold) {
                row_dst[atomicAdd(&count, 1)] = col;
            }
        }
    }

    // the first `rank` columns equal to the threshold fill the last slots
    int pos = 0;
    for (int64_t tile = 0; tile < ncols && pos < rank; tile += BLOCK_SIZE) {
        const int64_t col    = tile + tid;
        const bool    is_tie = col < ncols && top_k_float_to_ordered(row_src[col]) == threshold;
        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        if (lane == 0) {
            warp_ties[warp] = ggml_cuda_popc(ties);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < nwarps; ++w) {
            before += w < warp ? warp_ties[w] : 0;
            total  += warp_ties[w];
        }
        __syncthreads();
        const int tie_pos = pos + before + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < rank) {
            row_dst[k - rank + tie_pos] = (int) col;
        }
        pos += total;
    }
}

// rank in the sample for the filter threshold, 0 = the row is too short or k too large for the filter
static int top_k_filter_sample_rank(int ncols, int k) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_TOP_K_FILTER");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || ncols < 2 * TOP_K_FILTER_CAP) {
        return 0;
    }
    // k columns are `mean` samples on average; the margin keeps the threshold below the k-th key (the pairs are correlated,
    // so the variance is up to twice that of single samples)
    static const bool coalesced = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_FILTER_COALESCED");
        return e == nullptr || atoi(e) != 0;
    }();
    const double mean = (double) k * TOP_K_FILTER_SAMPLES / ncols;
    // Coalesced warp blocks hold 32 neighbouring columns, so they are fewer independent regions
    // (higher variance) than the strided pairs: widen the margin (4x vs 2x the pair variance) to
    // keep the candidate fallback rate ~0.06 % at 131K.
    const double corr = coalesced ? 4.0 : 2.0;
    const double rank = mean + 4.5 * sqrt(corr * mean) + 2.0;
    return rank * ncols / TOP_K_FILTER_SAMPLES <= 0.7 * TOP_K_FILTER_CAP ? (int) rank : 0;
}

static void top_k_filter_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, int sample_rank, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    static const bool old_blocks = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_FILTER_BLOCKS");
        return e != nullptr && atoi(e) == TOP_K_FILTER_BLOCKS_OLD;
    }();
    const int blocks = old_blocks ? TOP_K_FILTER_BLOCKS_OLD : TOP_K_FILTER_BLOCKS;
    const int block_cols = (int) (((int64_t) ncols + (int64_t) blocks * BLOCK_SIZE - 1) / ((int64_t) blocks * BLOCK_SIZE) * BLOCK_SIZE);
    // WIP W2: coalesced whole-warp sample blocks in top_k_filter_sample.  The sample only picks the
    // threshold, so the result is unchanged (the select pass is exact); =0 restores the strided pairs.
    static const bool coalesced = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_FILTER_COALESCED");
        return e == nullptr || atoi(e) != 0;
    }();
    static const bool census = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_FILTER_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    static const bool gather_vec_on = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_FILTER_GATHER_VEC");
        return e == nullptr || atoi(e) != 0;
    }();
    if (census) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("top_k_filter sample: coalesced=%d samples=%d cap=%d blocks=%d gather_vec=%d\n",
                    coalesced ? 1 : 0, TOP_K_FILTER_SAMPLES, TOP_K_FILTER_CAP, blocks, gather_vec_on ? 1 : 0);
        }
    }

    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) TOP_K_FILTER_CAP * sizeof(uint2), nrows);

    ggml_cuda_pool_alloc<top_k_filter_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<uint2> candidates_alloc(pool, (size_t) chunk_nrows * TOP_K_FILTER_CAP);
    top_k_filter_state * states = states_alloc.get();
    uint2 * candidates = candidates_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        const dim3 block(BLOCK_SIZE);
        dim3 row_grid(iter_nrows);
        dim3 gather_grid(iter_nrows * blocks);
        row_grid.x    += ggml_cuda_grid_stall_pad(row_grid, block, "top_k_filter") ? 1 : 0;
        gather_grid.x += ggml_cuda_grid_stall_pad(gather_grid, block, "top_k_filter_gather") ? 1 : 0;

        const bool vec4 = gather_vec_on && ((ncols & 3) == 0) && (((uintptr_t) src & 15) == 0);
        top_k_filter_sample<BLOCK_SIZE><<<row_grid, block, 0, stream>>>(src, states, ncols, iter_nrows, sample_rank, coalesced);
        if (old_blocks) {
            top_k_filter_gather<BLOCK_SIZE, TOP_K_FILTER_BLOCKS_OLD><<<gather_grid, block, 0, stream>>>(
                src, states, candidates, ncols, iter_nrows, block_cols, vec4);
        } else {
            top_k_filter_gather<BLOCK_SIZE, TOP_K_FILTER_BLOCKS><<<gather_grid, block, 0, stream>>>(
                src, states, candidates, ncols, iter_nrows, block_cols, vec4);
        }
        top_k_filter_select<BLOCK_SIZE><<<row_grid, block, 0, stream>>>(
            src, dst, states, candidates, ncols, iter_nrows, k);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}
#endif // GGML_USE_HIP

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    if (const int sample_rank = top_k_filter_sample_rank(ncols, k)) {
        top_k_filter_cuda(pool, src, dst, ncols, nrows, k, sample_rank, stream);
        return;
    }
#endif // GGML_USE_HIP
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// The sorted indices live in a `ncols`-pitch temporary and only the first k columns of each row are wanted,
// so getting them out is a strided row copy.  `cudaMemcpy2DAsync` is NOT usable for it: a padded 2-D copy
// into a VMM-backed destination is refused with "invalid argument" by the driver on this stack.  Two
// independent attributions of the same refusal are on the record:
//   * the VMM pool (R00.6): a build of the PRISTINE UPSTREAM BASE carrying nothing but the delivery's
//     VMM-pool prerequisite aborts identically, i.e. no delivery source change is involved, and the
//     equal-pitch call (ncols == k) just before it succeeds;
//   * the movable-boundary slab (block 10): a copy into a graph tensor view succeeds on device 0, is
//     refused on another device of the split (`-ot exps=CPU -sm layer`, 3 devices, the dsv4 indexer's top-k
//     plus a DeepSeek-V4-Flash shape and the synthetic `deepseek32` fixture), and `GGML_CUDA_SLAB=0` or
//     `MOE_EXPERT_CACHE_MIB=0` make it go away.
// The same refusal is what `ggml_cuda_cpy_as_memcpy_2d` guards against and what the windowed KV's 2-D state
// copy hit (issue #313).  One int per thread, the row taken from the grid with a stride loop, so there is no
// per-element division and no grid-height limit.
static __global__ void top_k_gather_rows(const int * GGML_CUDA_RESTRICT src, int * GGML_CUDA_RESTRICT dst,
        const int64_t ncols, const int64_t k, const int64_t nrows) {
    const int64_t col = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;

    if (col >= k) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        dst[row*k     + col] = src[row*ncols + col];
    }
}

static void top_k_gather_cuda(const int * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;

    // gridDim.y is bounded (65535); the kernel strides over the rows above that
    const dim3 grid((k + BLOCK_SIZE - 1) / BLOCK_SIZE, (unsigned) std::min<int64_t>(nrows, 65535));

    top_k_gather_rows<<<grid, BLOCK_SIZE, 0, stream>>>(src, dst, ncols, k, nrows);
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        top_k_gather_cuda(tmp, dst, ncols, iter_nrows, k, stream);
        CUDA_CHECK(cudaGetLastError());

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// WIP NemoChonk prefill campaign (STEP 2): expose the radix selection for the fused indexer-top-k
// candidate path.  Same tie rule as ggml_cuda_op_top_k (ties at the threshold take the lowest
// columns).
void ggml_cuda_op_top_k_f32_radix(ggml_cuda_pool & pool,
                                  const float   * src,
                                  int           * dst,
                                  int             ncols,
                                  int64_t         nrows,
                                  int             k,
                                  cudaStream_t    stream) {
    top_k_radix_cuda(pool, src, dst, ncols, nrows, k, stream);
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}

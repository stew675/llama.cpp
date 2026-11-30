#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include "fattn-prefill-rdna4.cuh"
#include "fattn-prefill-rdna3.cuh"
#include "ggml-cuda-moe-cache-hooks.cuh"
#include "ggml-ext.h"

#include <cstring>
#include <vector>

// ---------------------------------------------------------------------------------------------
// install this family's row of the F1 seam table (patch-restructure T4; LAYER-MAP.md §5.1, FOUNDATIONS.md R3)
// ---------------------------------------------------------------------------------------------
//
// `ggml_backend_cuda_fattn_stage_bound()` (F1, the --fit staging-arena accounting) asks whether a K/V pair is
// read natively, and the answer is this family's own launcher predicate -- so F1 must not be the one calling it.
// The predicate is a `static inline` in fattn-rdna.cuh, which means its address can only be taken from a TU that
// is compiled with the family: this one.  A build without FA defines GGML_CUDA_NO_FA and leaves the row absent,
// and the bound then answers 0 (no staging arena exists to reserve -- issue #367's flat reserve is exactly what
// a wrong answer here costs).  The engine's six rows are installed by `moe-expert-cache.cu`; a table is filled
// per entry by the layer that owns each one, never installed as a whole.
#if !defined(GGML_CUDA_NO_FA)
namespace {
struct ggml_cuda_fattn_kv_pair_native_host_install {
    ggml_cuda_fattn_kv_pair_native_host_install() {
        ggml_cuda_moe_cache_ops_set_fattn_kv_pair_native_host(ggml_cuda_fattn_kv_pair_native_host);
    }
};
const ggml_cuda_fattn_kv_pair_native_host_install g_ggml_cuda_fattn_kv_pair_native_host_install;
} // namespace
#endif

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

// had_dst != nullptr: also the following Hadamard MUL_MAT (64-wide FWHT of the output rows, as fwht_cuda<64, float, true>):
// had_dst gets the rotated rows and q8 the output projection's Q8_1 input made from them (instead of from dst)
template<int D, bool has_had = false> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks,
        block_q8_1 * q8,
        float * had_dst) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
#if defined(GCN) || defined(CDNA)
    // compute the scales once in shared memory, the unrolled loop then needs few registers and keeps the occupancy
    __syncthreads();
    for (int l = tid; l < parallel_blocks; l += D) {
        meta[l].x = expf(meta[l].x - kqmax);
    }
    __syncthreads();
#pragma unroll 4
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_denominator += meta[l].x * meta[l].y;
    }
#pragma unroll 8
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_numerator += meta[l].x * VKQ_parts[(int64_t) l*D + tid];
    }
#else
#ifdef GGML_USE_HIP
#pragma unroll 8
#endif // GGML_USE_HIP
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }
#endif // defined(GCN) || defined(CDNA)

    const float v = fattn_normalize(VKQ_numerator, VKQ_denominator);
    dst[tid] = v;

    if constexpr (has_had && !(D % 64 == 0 && ggml_cuda_get_physical_warp_size() == 32)) {
        NO_DEVICE_CODE; // the launcher only picks <D, true> for D % 64 == 0 on 32-wide warps
    } else if constexpr (has_had) {
        {
            // fwht_cuda<64, float, true> on the rows [64*w, 64*w + 64) of this output row: same in-warp FWHT (from shared
            // memory instead of global), same stores, same Q8_1 reduction and rounding
            constexpr int warp_size = 32;
            __shared__ float s_v[D];
            s_v[tid] = v;
            __syncthreads();
            const int w    = tid / warp_size;
            const int lane = tid % warp_size;
            if (w < D/64) {
                const int64_t r = ((int64_t) j_dst_unrolled*D + 64*w) / 64;
                float reg[64/warp_size];
                ggml_cuda_fwht_warp<64, warp_size>(s_v + 64*w, 1 / sqrtf(64), reg, lane);
#pragma unroll
                for (int e = 0; e < 64/warp_size; ++e) {
                    had_dst[r*64 + e*warp_size + lane] = reg[e];
                }
#pragma unroll
                for (int e = 0; e < 64/warp_size; ++e) {
                    const int64_t i_cont = r*64 + e*warp_size + lane;
                    const int64_t ib     = i_cont / QK8_1;
                    const int     iqs    = i_cont % QK8_1;

                    const float xi = reg[e];
                    float amax = fabsf(xi);

                    amax = warp_reduce_max<QK8_1>(amax);

                    const float  d = amax / 127.0f;
                    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

                    q8[ib].qs[iqs] = q;
                    if (iqs == 0) {
                        q8[ib].ds = make_half2(d, d * sum);
                    }
                }
            }
            return;
        }
    }

    if (q8 != nullptr) {
        // The following MUL_MAT's Q8_1 input, made exactly as quantize_q8_1 makes it from dst: a row of the [D*heads, tokens]
        // view is unpadded (checked at the launch), so element (head, tid) is i_cont = j_dst_unrolled*D + tid and each 32-lane
        // group of this block holds one whole Q8_1 block.
        const int64_t i_cont = (int64_t) j_dst_unrolled*D + tid;
        block_q8_1 * y = q8 + i_cont / QK8_1;
        const int iqs = i_cont % QK8_1;
        float amax = fabsf(v);
        amax = warp_reduce_max<QK8_1>(amax);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
        const int sum = warp_reduce_sum<QK8_1, true>((int) q);
        y->qs[iqs] = q;
        if (iqs == 0) {
            y->ds = make_half2(d, d * sum);
        }
    }
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks, block_q8_1 * q8, float * had_dst) {
    if (had_dst != nullptr) {
        ggml_cuda_kernel_launch(flash_attn_combine_results<DV, true>, params, parts, meta, dst, parallel_blocks, q8, had_dst);
    } else {
        ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst, parallel_blocks, q8, (float *) nullptr);
    }
}

#define DECL_FATTN_COMBINE(DV) \
    template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int, block_q8_1 *, float *)

DECL_FATTN_COMBINE(40);
DECL_FATTN_COMBINE(64);
DECL_FATTN_COMBINE(72);
DECL_FATTN_COMBINE(80);
DECL_FATTN_COMBINE(96);
DECL_FATTN_COMBINE(112);
DECL_FATTN_COMBINE(128);
DECL_FATTN_COMBINE(256);
DECL_FATTN_COMBINE(512);

#undef DECL_FATTN_COMBINE

#if !defined(GGML_USE_MUSA)

// columns per thread and pass of flash_attn_mask_to_sparse_indices, fewer for 8 queries to limit the registers for the loads
static constexpr __host__ __device__ int flash_attn_mask_to_sparse_indices_cpt(const int ncols1) {
    return ncols1 == 1 ? 64 : 16;
}

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
// coalesced loads of 8 columns, a thread then compacts cpt contiguous columns
// aligned: ne30, s31, s33 are multiples of 8 and the mask is 16 byte aligned, else the 8 columns are loaded one by one
template <int ncols1, bool oob, bool aligned, int nthreads>
__launch_bounds__(nthreads, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = nthreads/warp_size;
    constexpr int cpt       = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    constexpr int nload     = cpt/8;
    using sel_t = std::conditional_t<nload == 8, uint64_t, std::conditional_t<nload == 4, uint32_t, uint16_t>>;
    static_assert(nload == 8 || nload == 4 || nload == 2, "bad nload");

    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_counts[nwarps];
    // one byte per 8 columns: bit e is set if column 8*c + e is selected
    __shared__ __align__(8) uint8_t sel_lds[nthreads*nload];

    int row_count = 0;
    for (int i0 = 0; i0 < ne30; i0 += nthreads*cpt) {
        // -inf has all exponent bits set, as does any other non-finite value
        int4 tmp[ncols1][nload];
#pragma unroll
        for (int q = 0; q < ncols1; ++q) {
#pragma unroll
            for (int l = 0; l < nload; ++l) {
                const int i = i0 + 8*(l*nthreads + tid);
                tmp[q][l] = make_int4(0x7c007c00, 0x7c007c00, 0x7c007c00, 0x7c007c00);
                if (oob && q >= q1 - q0) {
                    continue;
                }
                if constexpr (aligned) {
                    if (i < ne30) {
                        ggml_cuda_memcpy_1<16>(&tmp[q][l], mask + q*s31 + i);
                    }
                } else {
                    __align__(16) half h[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        h[e] = i + e < ne30 ? mask[q*s31 + i + e] : __ushort_as_half(0x7c00);
                    }
                    ggml_cuda_memcpy_1<16>(&tmp[q][l], h);
                }
            }
        }
#pragma unroll
        for (int l = 0; l < nload; ++l) {
            uint32_t sel_l = 0;
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                const int w[4] = {tmp[q][l].x, tmp[q][l].y, tmp[q][l].z, tmp[q][l].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sel_l |= uint32_t((w[k] & 0x00007c00) != 0x00007c00) << (2*k + 0);
                    sel_l |= uint32_t((w[k] & 0x7c000000) != 0x7c000000) << (2*k + 1);
                }
            }
            sel_lds[l*nthreads + tid] = sel_l;
        }
        __syncthreads();

        const int i_t = i0 + tid*cpt;
        sel_t sel_bits;
        memcpy(&sel_bits, sel_lds + tid*nload, sizeof(sel_bits));
        uint64_t sel = sel_bits;

        const int cnt  = __popcll(sel);
        const int incl = warp_prefix_inclusive_sum<int, warp_size>(cnt);
        if (lane == warp_size - 1) {
            warp_counts[warp] = incl;
        }
        __syncthreads();

        int dst   = row_count + incl - cnt;
        int total = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int c = warp_counts[w];
            dst   += w < warp ? c : 0;
            total += c;
        }
        while (sel != 0 && dst < n_kv_max) {
            indices[dst++] = i_t + __ffsll((unsigned long long) sel) - 1;
            sel &= sel - 1;
        }
        row_count += total;
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += nthreads) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}

template <bool aligned, int nthreads>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, dim3(nthreads, 1, 1), 0, stream);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false, aligned, nthreads> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true,  aligned, nthreads> :
                                             flash_attn_mask_to_sparse_indices<8, false, aligned, nthreads>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
}

template <bool aligned>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    // the smallest block that scans the row in one pass
    const int64_t cpt = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    if (mask->ne[0] <= 256*cpt) {
        launch_mask_to_sparse_indices<aligned, 256>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else if (mask->ne[0] <= 512*cpt) {
        launch_mask_to_sparse_indices<aligned, 512>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<aligned, 1024>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
}
#endif // !defined(GGML_USE_MUSA)

// WIP NemoChonk prefill campaign (STEP 1A) non-vacuity census for the sparse-compaction FA arm.
// Prints one line per distinct (n_kv, n_tokens, n_kv_max, ncols) shape.  The union-row statistics need
// the compaction counts back on the host, which syncs the stream, so that part is gated on
// LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1 (census arms only; timing arms keep the launch asynchronous).
void ggml_cuda_flash_attn_ext_sparse_census(
        const ggml_tensor * KQV, const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * mask,
        int32_t n_kv_max, int32_t n_lists, int32_t ncols1, int32_t ncols2,
        const int32_t * counts, cudaStream_t stream) {
    const int32_t top_k = ggml_get_op_params_i32(KQV, 4);
    const int64_t n_kv = K->ne[1];
    const int64_t n_tokens = Q->ne[1];
    const bool census = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();

    struct key_t {
        int64_t n_kv, n_tokens;
        int32_t n_kv_max, ncols1, ncols2, n_lists;
    };
    static key_t seen[32];
    static int n_seen = 0;
    const key_t key = { n_kv, n_tokens, n_kv_max, ncols1, ncols2, n_lists };
    for (int i = 0; i < n_seen; ++i) {
        if (seen[i].n_kv == key.n_kv && seen[i].n_tokens == key.n_tokens && seen[i].n_kv_max == key.n_kv_max &&
                seen[i].ncols1 == key.ncols1 && seen[i].ncols2 == key.ncols2 && seen[i].n_lists == key.n_lists) {
            return;
        }
    }
    if (n_seen < 32) {
        seen[n_seen++] = key;
    }

    const double mask_mib = mask ? (double) ggml_nbytes(mask) / 1048576.0 : 0.0;
    const int derived = KQV->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS] != nullptr ? 1 : 0;
    if (!census) {
        GGML_LOG_INFO("sparse FA census: n_kv=%lld n_tokens=%lld top_k=%d n_kv_max=%d ncols1=%d ncols2=%d lists=%d mask=%.1f MiB derived=%d (union rows: LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1)\n",
                (long long) n_kv, (long long) n_tokens, top_k, n_kv_max, ncols1, ncols2, n_lists, mask_mib, derived);
        return;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int32_t> host(static_cast<size_t>(n_lists));
    CUDA_CHECK(cudaMemcpy(host.data(), counts, size_t(n_lists)*sizeof(int32_t), cudaMemcpyDeviceToHost));

    int64_t union_total = 0;
    int32_t union_max   = 0;
    int32_t union_min   = n_kv_max;
    int64_t over_cap    = 0;
    for (int32_t i = 0; i < n_lists; ++i) {
        const int32_t c = host[i];
        union_total += c;
        if (c > union_max) union_max = c;
        if (c < union_min) union_min = c;
        if (c > n_kv_max) over_cap++;
    }
    const int64_t dense_rows = n_kv * int64_t(n_lists);
    const double union_mean = n_lists > 0 ? double(union_total) / double(n_lists) : 0.0;
    const double row_frac = dense_rows > 0 ? double(union_total) / double(dense_rows) : 0.0;
    const double kv_scan_mib = double(union_total) * double(Q->ne[0] + K->ne[0]) * 2.0 / 1048576.0;
    GGML_LOG_INFO("sparse FA census: n_kv=%lld n_tokens=%lld top_k=%d n_kv_max=%d ncols1=%d ncols2=%d lists=%d "
            "union_total=%lld union_mean=%.1f union_max=%d union_min=%d over_cap=%lld dense_rows=%lld row_frac=%.4f "
            "mask=%.1f MiB derived=%d sparse_kv_scan=%.1f MiB\n",
            (long long) n_kv, (long long) n_tokens, top_k, n_kv_max, ncols1, ncols2, n_lists,
            (long long) union_total, union_mean, union_max, union_min, (long long) over_cap,
            (long long) dense_rows, row_frac, mask_mib, derived, kv_scan_mib);
}

// WIP NemoChonk prefill campaign (STEP 1B direct): build the sparse union list + per-query
// membership bytes from top_k and the base kq mask, without materialising a dense [n_kv, T] mask.
//
// One block per query-tile list (ncols1 consecutive query tokens).  Cells are emitted in ascending
// order (the dense/1A accumulation order).  Up to 262144 cells (393216 on HIP) a bitmap in shared
// memory gives the list and each cell's place in it; deeper contexts use a per-list byte plane in the pool scratch
// (queries applied one at a time, each followed by a barrier, so no atomics are
// needed and the cell scan stays ascending).
static __global__ void flash_attn_topk_to_sparse_indices_kernel(
        const int32_t * __restrict__ topk, const int64_t topk_stride,
        const uint16_t * __restrict__ mask, const int64_t mask_stride,
        const int32_t * __restrict__ cell_pos, const int32_t * __restrict__ tok_lo, const int32_t * __restrict__ tok_hi,
        int32_t * __restrict__ indices, int32_t * __restrict__ counts, uint8_t * __restrict__ membership,
        uint8_t * __restrict__ cell_membership, const int32_t cell_stride,
        const int32_t n_tokens, const int32_t n_kv, const int32_t n_top,
        const int32_t ncols1, const int32_t n_kv_max, const bool use_bitset) {
    constexpr int nthreads = 256;
    extern __shared__ uint32_t sh[];
    __shared__ int s_off[nthreads + 1];
    __shared__ int s_count;

    const int tid  = threadIdx.x;
    const int list = blockIdx.x;
    int32_t * out_idx = indices    + int64_t(list)*n_kv_max;
    uint8_t * out_mem = membership + int64_t(list)*n_kv_max;
    const int q0 = list * ncols1;

    auto is_visible = [&](const int t, const int32_t cell) -> bool {
        if (cell < 0 || cell >= n_kv) return false;
        if (cell_pos != nullptr) {
            const int32_t p = cell_pos[cell];
            return p != INT32_MIN && p >= tok_lo[t] && p <= tok_hi[t];
        }
        const uint16_t bits = mask[int64_t(t)*mask_stride + cell];
        return (bits & 0x7C00u) != 0x7C00u; // finite (not -inf/NaN)
    };

    int count = 0;
    if (use_bitset) {
        // one bit per cell, then for each 64 cells the number of listed cells before them
        const int n_words = (n_kv + 63) >> 6;
        uint16_t * rank   = reinterpret_cast<uint16_t *>(sh + 2*n_words);
        for (int w = tid; w < 2*n_words; w += nthreads) {
            sh[w] = 0;
        }
        for (int i = tid; i < n_kv_max; i += nthreads) {
            out_mem[i] = 0;
        }
        __syncthreads();

        for (int q = 0; q < ncols1; ++q) {
            const int t = q0 + q;
            if (t < n_tokens) {
                const int32_t * picks = topk + int64_t(t)*topk_stride;
                for (int j = tid; j < n_top; j += nthreads) {
                    const int32_t cell = picks[j];
                    if (!is_visible(t, cell)) continue;
                    atomicOr(&sh[cell >> 5], 1u << (cell & 31));
                }
            }
        }
        __syncthreads();

        auto word = [&](const int w) { return uint64_t(sh[2*w]) | uint64_t(sh[2*w + 1]) << 32; };
        const int chunk = (n_words + nthreads - 1) / nthreads;
        const int w0 = min(n_words, tid*chunk);
        const int w1 = min(n_words, w0 + chunk);
        int cnt = 0;
        for (int w = w0; w < w1; ++w) {
            cnt += __popcll(word(w));
        }
        s_off[tid] = cnt;
        __syncthreads();
        // the threads before this one: the earlier warps, then the lanes of its own warp
        constexpr int warp_size = ggml_cuda_get_physical_warp_size();
        const int lane = tid % warp_size;
        int sum = cnt;
        for (int d = 1; d < warp_size; d *= 2) {
            const int prev = ggml_cuda_shfl(sum, (lane + warp_size - d) % warp_size, warp_size);
            sum += lane >= d ? prev : 0;
        }
        if (lane == warp_size - 1) {
            s_off[tid / warp_size] = sum;
        }
        __syncthreads();
        int pos = sum - cnt;
        int total = 0;
        for (int w = 0; w < nthreads/warp_size; ++w) {
            pos   += w < tid/warp_size ? s_off[w] : 0;
            total += s_off[w];
        }
        for (int w = w0; w < w1; ++w) {
            rank[w] = uint16_t(pos);
            for (uint64_t bits = word(w); bits != 0; bits &= bits - 1) {
                out_idx[pos++] = w*64 + __ffsll((unsigned long long) bits) - 1;
            }
        }
        __syncthreads();

        for (int q = 0; q < ncols1; ++q) {
            const int t = q0 + q;
            if (t < n_tokens) {
                const int32_t * picks = topk + int64_t(t)*topk_stride;
                for (int j = tid; j < n_top; j += nthreads) {
                    const int32_t cell = picks[j];
                    if (!is_visible(t, cell)) continue;
                    const int at = rank[cell >> 6] + __popcll(word(cell >> 6) & ((uint64_t(1) << (cell & 63)) - 1));
                    atomicOr(reinterpret_cast<uint32_t *>(out_mem) + (at >> 2), (1u << q) << (8*(at & 3)));
                }
            }
        }
        count = total;
    } else {
        uint8_t * cell_mem = cell_membership + int64_t(list)*cell_stride;
        const int n_words = cell_stride >> 2;
        uint32_t * cell_words = reinterpret_cast<uint32_t *>(cell_mem);
        for (int w = tid; w < n_words; w += nthreads) {
            cell_words[w] = 0;
        }
        __syncthreads();

        for (int q = 0; q < ncols1; ++q) {
            const int t = q0 + q;
            if (t < n_tokens) {
                const int32_t * picks = topk + int64_t(t)*topk_stride;
                const uint8_t bit = uint8_t(1u << q);
                for (int j = tid; j < n_top; j += nthreads) {
                    const int32_t cell = picks[j];
                    if (!is_visible(t, cell)) continue;
                    cell_mem[cell] |= bit;
                }
            }
            __syncthreads();
        }

        const int chunk = (n_kv + nthreads - 1) / nthreads;
        const int c0 = tid*chunk;
        const int c1 = min(n_kv, c0 + chunk);
        int cnt = 0;
        for (int c = c0; c < c1; ++c) {
            if (cell_mem[c]) cnt++;
        }
        s_off[tid] = cnt;
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int i = 0; i < nthreads; ++i) {
                const int c = s_off[i];
                s_off[i] = acc;
                acc += c;
            }
            s_off[nthreads] = acc;
        }
        __syncthreads();
        int pos = s_off[tid];
        for (int c = c0; c < c1; ++c) {
            const uint8_t m = cell_mem[c];
            if (m) {
                out_idx[pos] = c;
                out_mem[pos] = m;
                pos++;
            }
        }
        count = s_off[nthreads];
    }

    if (tid == 0) {
        s_count = count;
        counts[list] = count;
    }
    __syncthreads();
    count = s_count;
    for (int i = count + tid; i < n_kv_max; i += nthreads) {
        out_idx[i] = -1;
        if (!use_bitset) {
            out_mem[i] = 0;
        }
    }
}

void ggml_cuda_flash_attn_ext_sparse_from_topk(
        const ggml_tensor * top_k, const ggml_tensor * mask,
        const ggml_tensor * cell_pos, const ggml_tensor * tok_lo, const ggml_tensor * tok_hi,
        int32_t * indices, int32_t * counts, uint8_t * membership, uint8_t * cell_membership,
        int32_t n_tokens, int32_t n_kv, int32_t n_top, int32_t ncols1,
        int32_t n_kv_max, int32_t n_lists, cudaStream_t stream) {
    GGML_ASSERT(top_k->type == GGML_TYPE_I32);
    const bool derived = cell_pos != nullptr;
    GGML_ASSERT(derived ? (tok_lo != nullptr && tok_hi != nullptr) : (mask != nullptr && mask->type == GGML_TYPE_F16));
    GGML_ASSERT(ncols1 == 8 || ncols1 == 1);
    const bool use_bitset = cell_membership == nullptr;
    const int32_t cell_stride = use_bitset ? 0 : ((n_kv + 3) & ~3);
    const size_t shared_bytes = use_bitset ? (size_t(n_kv + 63)/64)*(sizeof(uint64_t) + sizeof(uint16_t)) : 0;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
            dim3(n_lists, 1, 1), dim3(256, 1, 1), shared_bytes, stream);
    ggml_cuda_kernel_launch(flash_attn_topk_to_sparse_indices_kernel, launch_params,
            (const int32_t *) top_k->data, int64_t(top_k->nb[1] / sizeof(int32_t)),
            derived ? nullptr : (const uint16_t *) mask->data,
            derived ? 0 : int64_t(mask->nb[1] / sizeof(uint16_t)),
            derived ? (const int32_t *) cell_pos->data : nullptr,
            derived ? (const int32_t *) tok_lo->data : nullptr,
            derived ? (const int32_t *) tok_hi->data : nullptr,
            indices, counts, membership, cell_membership, cell_stride,
            n_tokens, n_kv, n_top, ncols1, n_kv_max, use_bitset);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);

    if (mask->ne[0] % 8 == 0 && s31 % 8 == 0 && s33 % 8 == 0 && (uintptr_t) mask->data % 16 == 0) {
        launch_mask_to_sparse_indices<true>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<false>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
// Upstream `9eb67f8fe` (#32741): the sparse tile arm is available on every AMD family (GCN, CDNA and
// RDNA1-4); the compile-time gate is HIP-only and the runtime `cc` predicates below decide the family.
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // the sparse tile variants are compiled without logit softcap, see ggml_cuda_flash_attn_ext_tile_may_use_sparse
    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // CDNA and RDNA: the cost of the sparse kernel grows with the number of gathered rows nq*n_kv_max,
    // the break even depends on the fraction of selected positions n_kv_max/n_kv. Tuned on gfx908, gfx1100 and gfx1201.
    // GREEDY-PURITY invariant 1: inside the decode/verify band (n_q <= 8) the arm must not depend on the
    // exact width, so the band evaluates the heuristic at the decode width (n_q = 1) -- a W=1 decode
    // and a W=k verify of the same state take the same sparse-vs-dense arm.  Prefill keeps its own width.
    const int64_t n_q_band = Q->ne[1] <= 8 ? 1 : Q->ne[1];
    const int64_t n_gather = n_q_band*int64_t(n_kv_max);
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (4*int64_t(n_kv_max) > n_kv) {
            return 2*n_gather <= n_kv;
        }
        return n_gather <= (8*int64_t(n_kv_max) > n_kv ? 4 : 8)*n_kv;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        return 4*int64_t(n_kv_max) > n_kv ? n_gather <= 4*n_kv : true;
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        if (4*int64_t(n_kv_max) > n_kv) {
            return n_gather <= n_kv;
        }
        return 8*int64_t(n_kv_max) > n_kv ? n_gather <= 2*n_kv : true;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (n_q_band == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (n_q_band == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // WIP NemoChonk derived kq mask: the packed mask may be absent while the compact per-cell state
    // supplies the same visibility predicate (and the sparse from-topk membership is built from it).
    const ggml_tensor * cell_pos = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS];
    const ggml_tensor * tok_lo   = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO];
    const ggml_tensor * tok_hi   = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI];
    const bool has_derived = cell_pos != nullptr && tok_lo != nullptr && tok_hi != nullptr;
    const bool mask_shape_ok = mask != nullptr
        ? (mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1)
        : (has_derived && cell_pos->ne[0] == K->ne[1] && cell_pos->ne[1] >= 1 && tok_lo->ne[0] == Q->ne[1] && tok_hi->ne[0] == Q->ne[1]);

    // WIP NemoChonk prefill campaign (STEP 1A): permit the existing sparse-compaction MMA instance
    // (DKQ=256, DV=256, ncols1=8, ncols2=8) on AMD WMMA (RDNA4 and RDNA3) for prefill width only.
    // The decode/verify band (Q->ne[1] <= 8) keeps its dense width-pure path.
    const bool rdna_wmma_prefill_sparse = amd_wmma_available(cc) && (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
        Q->ne[0] == 256 && V->ne[0] == 256 && ncols1 == 8 && ncols2 == 8 && Q->ne[1] > 8;

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return (((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) ||
            rdna_wmma_prefill_sparse) && dst->src[5] == nullptr &&
        (mask != nullptr || has_derived) && mask_shape_ok && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (!volta_mma_available(cc) && Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

// ggml_cuda_flash_attn_ext_has_mask() lives in fattn-common.cuh since r268: the tile and band
// launchers ask the same predicate as the kernel chooser and this dispatch (see its comment there).

// Upstream 786da8594 (#32626), re-expressed on the delivery's dispatch: ONE function decides the mma
// FA ncols2, so nothing that reads the decision can drift from the kernel the dispatch launches.
// Its body is the union -- upstream's rule (the GQA optimisation's group split, capped by head size)
// plus the delivery's own measured refinements, which are the arms inside it: the split-aware RDNA
// rule and its RDNA4 GQA-stock refinement (both carry their measurements at the rule).
// The RDNA band-WMMA cases are NOT a ncols2 value -- they choose a per-(head, geometry) instantiation
// -- so they stay in the dispatch below, ahead of this call.
static int ggml_cuda_fa_rdna4_gqa16_wmma_policy() {
    static const int policy = [] {
        const char * e = std::getenv("GGML_HIP_FA_GQA16_WMMA");
        if (e == nullptr) {
            return -1; // auto
        }
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    return policy;
}

static bool ggml_cuda_fa_rdna4_gqa16_wmma_enabled() {
    return ggml_cuda_fa_rdna4_gqa16_wmma_policy() != 0;
}

static constexpr bool ggml_cuda_fa_rdna4_gqa16_wmma_kv_ok(const ggml_type type_K, const ggml_type type_V) {
    return (type_K == GGML_TYPE_F16  && type_V == GGML_TYPE_F16)  ||
           (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0) ||
           (type_K == GGML_TYPE_Q4_0 && type_V == GGML_TYPE_Q4_0) ||
           (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q4_0);
}

// Auto (unset) takes the pair that measured a prefill win on gfx1201: q8_0-q8_0.  The f16-f16 and
// q4_0-q4_0 prefill rows measured ~0.5-1 % slower at pp512/pp2048 on Muse Glimmer, so they remain
// available behind GGML_HIP_FA_GQA16_WMMA=1 but are not the default; =0 disables the arm entirely.
static bool ggml_cuda_fa_rdna4_gqa16_wmma_pair_selected(const ggml_type type_K, const ggml_type type_V) {
    if (!ggml_cuda_fa_rdna4_gqa16_wmma_kv_ok(type_K, type_V)) {
        return false;
    }
    const int p = ggml_cuda_fa_rdna4_gqa16_wmma_policy();
    if (p == 0) {
        return false;
    }
    if (p > 0) {
        return true;
    }
    return type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0;
}

static constexpr int ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(const int dkq) {
    switch (dkq) {
        case  40: return  1;
        case  72: return  1;
        case  96: return  2;
        case 112: return  1;
        case 192: return 16;
        case 320: return 32;
        case 576: return 16;
        default:  return  8;
    }
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head, an indexed bias is read per Q head (grouping it is slower on RDNA3)
    // (upstream #32217 / #33180)
    bool use_gqa_opt = ggml_cuda_flash_attn_ext_has_mask(dst) && (mask == nullptr || mask->ne[2] == 1) &&
        max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0 &&
        !(ggml_flash_attn_ext_bias_is_indexed(dst) && GGML_CUDA_CC_IS_RDNA3(cc));
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }
    // on Ampere and newer the bias bins of grouped Q heads are staged in shared memory with 16 byte copies
    if (ggml_flash_attn_ext_bias_is_indexed(dst) && cp_async_available(cc) && ((uintptr_t) dst->src[7]->data) % 16 != 0) {
        use_gqa_opt = false;
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // Head-128 GQA-16 prefill (Q > 8) on RDNA4: ncols2 = 16 folds the whole 16-head group in one
    // KV pass.  Deliberately PREFILL-ONLY: the delivery's decode/verify band (n_q <= 8) has a
    // width-purity contract (one kernel config and one KV split for every width, GREEDY-PURITY.md
    // §36), and a per-width ncols1 (1/2/4) or a query-width-dependent stream-k tile count breaks it.
    // The measured decode/verify arm was also slower than the existing tile/band path on gfx1201.
    const bool gqa16_h128_prefill = ggml_cuda_fa_rdna4_gqa16_wmma_enabled() &&
        GGML_CUDA_CC_IS_RDNA4(cc) && amd_wmma_available(cc) &&
        Q->ne[0] == 128 && V->ne[0] == 128 && gqa_ratio % 16 == 0 && Q->ne[1] > 8 &&
        ggml_cuda_fa_rdna4_gqa16_wmma_pair_selected(K->type, V->type);
    const int ncols2_max = gqa16_h128_prefill ? 16 : ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(int(Q->ne[0]));

    // 2026-09-14: split-aware RDNA ncols2.  Whole-card attention is compute-bound and prefers stock's
    // AMD rule (minimize wasted compute: ncols2 divides the GQA ratio); tensor-split attention is
    // per-GPU bandwidth-bound and prefers the wider generic ncols2 (fewer K/V re-reads).  The frontend
    // sets the hint (llama_context: split_mode == LLAMA_SPLIT_MODE_TENSOR with > 1 GPU).
    // Measured on 27B head-256: single 703.7 vs 664.8, tensor 1152.3 vs 1219.9 t/s.
    // 2026-09-18 (issue #30): that split-aware rule is RDNA4-tuned.  On RDNA3_0 (gfx1100) the wider
    // generic ncols2 loses deep prefill under tensor split (2x RX 7900 XTX, 27B Q8_0 f16 pp100K:
    // 667.5 vs stock 805.0 t/s = ~17%, crossing stock between 8K and 32K), while decode is
    // unaffected.  RDNA3_0 therefore keeps the stock AMD rule (minimize wasted compute) regardless
    // of the tensor-split hint; RDNA4/RDNA3_5 keep the split-aware behaviour.
    // 2026-11-27 (issue #381): RDNA4 keeps it too WHEN THE GROUP DIVIDES.  The split-aware rule is
    // blind to the GQA ratio: with gqa_ratio 6 it picks ncols2 = 8 and pads the group of 6 to 8, so a
    // quarter of the prefill KQ/VKQ work is padding (at ub 1024, 256 blocks of 64 columns per launch
    // instead of 192).  The stock AMD rule divides the group (ncols2 = 2) and pads nothing.  On a mixed
    // RX 9070 + RX 7900 GRE tensor split that is +4.7 % prefill at depth 32768 and +7.2 % at 81920 at
    // no quality cost (the reporter's KLD point is the model's own ubatch-sensitivity, and the fork's
    // 2 x gfx1201 q8_0 measurement already preferred ncols2 = 2 over 8, see
    // archive/work/issue-30-mtp-decode-regression/MEASUREMENTS.md).  RDNA3_5's row is untouched.
    // The switch moves the Q-row blocking of one GQA group (ncols1 = 64/ncols2, ncols unchanged) and
    // through it the WORK-BALANCE KV split: ntiles_x = ceil(n_q/ncols1) feeds blocks_per_wave, so
    // pick_parallel_blocks can land on a different number of partial KV blocks and the online-softmax
    // combine adds a different number of partials.  So it is NOT bit-identical at prefill -- the
    // reduction order of the partial sums moves, like any ncols1 change.  Measured (gfx1201,
    // 3 x R9700 `-sm tensor`, q8_0 KV, this 27B head-256 GQA-6 model): same-seed greedy text identical
    // on q8_0 and f16, and the prefill-logit point reads mean KLD 0.000542 / same-top-p 98.81 %
    // (limits 0.005 / 98 %).
    // GGML_CUDA_FA_RDNA4_GQA_STOCK=0 restores the split-aware rule.
    static const bool rdna4_gqa_stock = [] {
        const char * e = getenv("GGML_CUDA_FA_RDNA4_GQA_STOCK");
        return e == nullptr || atoi(e) != 0;
    }();
    const bool tensor_parallel = ggml_get_fa_tensor_parallel() && !GGML_CUDA_CC_IS_RDNA3_0(cc) &&
        !(rdna4_gqa_stock && GGML_CUDA_CC_IS_RDNA4(cc));

    // The group split.  On Volta and on RDNA (except the split-aware cases above, where
    // `tensor_parallel` is true) it is preferable to minimize wasted compute vs. duplicate I/O for the
    // mask, so ncols2 is the largest power of two that DIVIDES the group; everywhere else it is the
    // smallest power of two above the ratio, which is what the delivery's former chain of >4/>2/>1
    // tests computed.  Both are capped by head size (upstream 786da8594).
    const bool divide_group = cc == GGML_CUDA_CC_VOLTA ||
        (amd_wmma_available(cc) && !tensor_parallel && gqa_ratio % 2 == 0);

    int ncols2 = 1;

    if (divide_group) {
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
    } else {
        while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
    }
    if (Q->ne[0] == 80 && ncols2 == 2) { // Gap in the compiled ncols2 values.
        return 1;
    }
    return ncols2;
}

// Band-WMMA (see ggml_cuda_fattn_band_wmma_applies in fattn-common.cuh): the whole decode/verify
// band (n_q = 1 included) on the WMMA kernel with the GQA group folded into ncols2 = 8.  Kernel
// selection and the ncols2 decision (ggml_cuda_flash_attn_ext_mma_f16_get_ncols2) ask the shared
// predicate and the same fold width, so they cannot disagree.
// The K/V types are upstream 94a1e4b72's typed-instance threading (D104 option 1): every case below is
// instantiated per (type_K, type_V) pair, so the dispatch carries them through.
template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    if constexpr (DKQ == 128 && DV == 128) {
        // 128-dim heads (GGML_HIP_FA_BAND_WMMA_H128=0 turns them off): the 32-column block for every query width, two output tiles
        // for widths 5..8 (no 64-column band row for this head size yet).
        if (ggml_cuda_fattn_band_wmma_applies(cc, dst)) {
            if (ggml_cuda_fattn_band_wmma_ncols1(dst) == 4) {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 4, 8, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 2, 8, type_K, type_V>(ctx, dst);
            }
            return;
        }
    }
    if constexpr (DKQ == 256 && DV == 256) {
        const ggml_tensor * Q = dst->src[0];
        const ggml_tensor * K = dst->src[1];
        if (ggml_cuda_fattn_band_wmma_applies(cc, dst)) {
            // Query widths 5..8 in one 64-column block, but in the band's OWN geometry (case<..., true>,
            // see ggml_cuda_fattn_mma_get_config_rdna): its 16 warps split each Q column's KV rows the
            // same way the 32-column block's 8 warps do, which is what keeps width 5..8 bit-identical to
            // width 1..4 (issue #224 -- with the 8-warp prefill geometry it was not, and greedy decode
            // with a draft then differed from decode without one).  It is one pass over the KV cache
            // instead of two (q8_0, gfx1201: -10..-15 % from 4k KV rows, but +2..8 % below 2k, where the
            // 16-warp block is mostly idle), so the KV-length gate cannot change any output either.
            // GGML_HIP_FA_BAND_WIDE=0 restores the two-tile launch.
            static const bool band_wide_on = [] { const char * e = getenv("GGML_HIP_FA_BAND_WIDE"); return e == nullptr || atoi(e) != 0; }();
            if (band_wide_on && ggml_cuda_fattn_band_wmma_ncols1(dst) == 4 && Q->ne[1] > 4 && K->ne[1] >= 4096) {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8, 8, type_K, type_V, true>(ctx, dst);
            } else if (ggml_cuda_fattn_band_wmma_ncols1(dst) == 4) {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 4, 8, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 2, 8, type_K, type_V>(ctx, dst);
            }
            return;
        }
    }

    switch (ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst)) {
        case 16:
            if constexpr (DKQ == 128 && DV == 128 && ggml_cuda_fa_rdna4_gqa16_wmma_kv_ok(type_K, type_V)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 16, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 8:
            if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 4:
            if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 2:
            if constexpr (DKQ == 64 || DKQ == 96 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = ggml_cuda_flash_attn_ext_has_mask(dst) && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = ggml_cuda_flash_attn_ext_has_mask(dst) && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = ggml_cuda_flash_attn_ext_has_mask(dst) && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

// The runtime K/V type select, in upstream 94a1e4b72's typed-instance form (D104).  An mma instance
// carries the native read arm of ITS pair (M2), so the pair to select is the operands' own pair: a
// q8_0 or bf16 K/V cache reaches the instance whose arm reads it, and anything without a compiled
// instance takes f16-f16 with the launcher's classic F16 conversion (the vec family's rule).
// F32 is not a native type -- the launcher stages it -- so it selects f16.
#define FATTN_MMA_CASE(TK, TV)                                                                          \
    if constexpr (GGML_CUDA_FA_##TK##_##TV) {                                                           \
        if (is_K_type_##TK && is_V_type_##TV) {                                                         \
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_##TK, GGML_TYPE_##TV>(ctx, dst); \
            return;                                                                                     \
        }                                                                                               \
    }

#define FATTN_MMA_PAIRS_ROW(TK) \
    FATTN_MMA_CASE(TK, F16)     \
    FATTN_MMA_CASE(TK, Q4_0)    \
    FATTN_MMA_CASE(TK, Q5_1)    \
    FATTN_MMA_CASE(TK, Q8_0)    \
    FATTN_MMA_CASE(TK, BF16)    \
    FATTN_MMA_CASE(TK, IQ4_NL)  \
    FATTN_MMA_CASE(TK, F8_E4M3) \

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    // F32 is staged to F16 by the launcher, so it names the f16 instance.
    const ggml_type type_K = K->type == GGML_TYPE_F32 ? GGML_TYPE_F16 : K->type;
    const ggml_type type_V = V->type == GGML_TYPE_F32 ? GGML_TYPE_F16 : V->type;

#define is_K_type_F16     (type_K == GGML_TYPE_F16)
#define is_K_type_Q4_0    (type_K == GGML_TYPE_Q4_0)
#define is_K_type_Q5_1    (type_K == GGML_TYPE_Q5_1)
#define is_K_type_Q8_0    (type_K == GGML_TYPE_Q8_0)
#define is_K_type_BF16    (type_K == GGML_TYPE_BF16)
#define is_K_type_IQ4_NL  (type_K == GGML_TYPE_IQ4_NL)
#define is_K_type_F8_E4M3 (type_K == GGML_TYPE_F8_E4M3)
#define is_V_type_F16     (type_V == GGML_TYPE_F16)
#define is_V_type_Q4_0    (type_V == GGML_TYPE_Q4_0)
#define is_V_type_Q5_1    (type_V == GGML_TYPE_Q5_1)
#define is_V_type_Q8_0    (type_V == GGML_TYPE_Q8_0)
#define is_V_type_BF16    (type_V == GGML_TYPE_BF16)
#define is_V_type_IQ4_NL  (type_V == GGML_TYPE_IQ4_NL)
#define is_V_type_F8_E4M3 (type_V == GGML_TYPE_F8_E4M3)

    // The diagonal pairs first: they are the ones a launcher-selected cache reaches.
    FATTN_MMA_CASE(F16,   F16)
    FATTN_MMA_CASE(Q4_0,  Q4_0)
    FATTN_MMA_CASE(Q5_1,  Q5_1)
    FATTN_MMA_CASE(Q8_0,  Q8_0)
    FATTN_MMA_CASE(BF16,  BF16)
    FATTN_MMA_CASE(IQ4_NL, IQ4_NL)
    FATTN_MMA_CASE(F8_E4M3, F8_E4M3)

    // A mixed pair, when the configuration compiled it (GGML_CUDA_FA_QUANTS=all): each operand then
    // takes the arm its own type compiled.
    FATTN_MMA_PAIRS_ROW(F16)
    FATTN_MMA_PAIRS_ROW(Q4_0)
    FATTN_MMA_PAIRS_ROW(Q5_1)
    FATTN_MMA_PAIRS_ROW(Q8_0)
    FATTN_MMA_PAIRS_ROW(BF16)
    FATTN_MMA_PAIRS_ROW(IQ4_NL)
    FATTN_MMA_PAIRS_ROW(F8_E4M3)

#undef is_K_type_F16
#undef is_K_type_Q4_0
#undef is_K_type_Q5_1
#undef is_K_type_Q8_0
#undef is_K_type_BF16
#undef is_K_type_IQ4_NL
#undef is_K_type_F8_E4M3
#undef is_V_type_F16
#undef is_V_type_Q4_0
#undef is_V_type_Q5_1
#undef is_V_type_Q8_0
#undef is_V_type_BF16
#undef is_V_type_IQ4_NL
#undef is_V_type_F8_E4M3

    if (type_K != GGML_TYPE_F16 || type_V != GGML_TYPE_F16) {
        static bool warned = false;
        if (!warned) {
            if (type_K == GGML_TYPE_Q4_1 || type_V == GGML_TYPE_Q4_1 ||
                type_K == GGML_TYPE_Q5_0 || type_V == GGML_TYPE_Q5_0) {
                GGML_LOG_WARN("%s: no FlashAttention MMA kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                    "K/V types q4_1 and q5_0 are retired; use iq4_nl instead of q4_1 and q5_1 instead of q5_0.\n",
                    __func__, ggml_type_name(type_K), ggml_type_name(type_V));
            } else {
                GGML_LOG_WARN("%s: no FlashAttention MMA kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                    "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                    __func__, ggml_type_name(type_K), ggml_type_name(type_V), ggml_type_name(type_K), ggml_type_name(type_V));
            }
            warned = true;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#undef FATTN_MMA_CASE
#undef FATTN_MMA_PAIRS_ROW

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)



    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    // iq4_nl pairs (not part of upstream's checked-in cross product; shipped with this enablement)
    FATTN_VEC_CASES_ALL_D(IQ4_NL, F16)
    FATTN_VEC_CASES_ALL_D(IQ4_NL, Q4_0)
    FATTN_VEC_CASES_ALL_D(IQ4_NL, Q5_1)
    FATTN_VEC_CASES_ALL_D(IQ4_NL, Q8_0)
    FATTN_VEC_CASES_ALL_D(IQ4_NL, BF16)
    FATTN_VEC_CASES_ALL_D(IQ4_NL, IQ4_NL)

    FATTN_VEC_CASES_ALL_D(F16,  IQ4_NL)
    FATTN_VEC_CASES_ALL_D(Q4_0, IQ4_NL)
    FATTN_VEC_CASES_ALL_D(Q5_1, IQ4_NL)
    FATTN_VEC_CASES_ALL_D(Q8_0, IQ4_NL)
    FATTN_VEC_CASES_ALL_D(BF16, IQ4_NL)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            if (K->type == GGML_TYPE_Q4_1 || V->type == GGML_TYPE_Q4_1 ||
                K->type == GGML_TYPE_Q5_0 || V->type == GGML_TYPE_Q5_0) {
                GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                    "K/V types q4_1 and q5_0 are retired; use iq4_nl instead of q4_1 and q5_1 instead of q5_0.\n",
                    __func__, ggml_type_name(K->type), ggml_type_name(V->type));
            } else {
                GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                    "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                    __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            }
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// KV cache types that at least one of the flash-attention families reachable
//   below can consume: the tile/mma-f16 kernels stage K/V through
//   ggml_get_to_fp16_cuda (q4_0/q4_1/q5_0/q5_1/q8_0/iq4_nl included), and the
//   vec kernel reads K/V natively per (K,V) instance selected by
//   GGML_CUDA_FA_QUANTS (the iq4_nl pairs are shipped alongside this enablement).
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // A bias is legal here only in the INDEXED form: upstream's `set_bias` also expresses a dense K*Q
    // bias, which no kernel of this backend implements (its own set_bias_validate refuses the dense
    // form outright), so the dense case is refused at the chooser rather than reaching a kernel.
    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask
    // has a head dimension, or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && ggml_cuda_flash_attn_ext_has_mask(dst) && (mask == nullptr || mask->ne[2] == 1) &&
        max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // the tile and vec kernels implement the indexed bias; the mma kernel does so only for the
    // Turing+/Volta ungrouped variant added by #33180 (selected below)
    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    if (bias_indexed) {
        // The delivery's tile kernel reads K/V natively for a q8_0/bf16 cache (and the vec kernel reads
        // the cache type it was instantiated for); neither follows a rows list, which is the delivery's
        // long-standing split -- without a bias, kv_rows goes to the MMA kernel or nowhere.  A biased op
        // carrying rows (dst->src[5]) is therefore refused here rather than served by an unmeasured
        // arm: the op takes the CPU backend (ggml_cuda_flash_attn_ext_supported -> false), exactly as a
        // rows op with no MMA arm does.  The combination is an opt-in one (LLAMA_KV_ROWS_DISABLE=0) no
        // delivery model reaches.
        if (dst->src[5] != nullptr) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        // tensor cores are only faster for sufficiently large matrices, from 64 columns, grouped Q heads count as columns
        // (upstream #33180: the indexed-bias MMA kernel exists for DKQ 64/128, grouped on Turing+/Volta; the delivery keeps its TILE fallback on AMD)
        if (volta_mma_available(cc) || turing_mma_available(cc)) {
            return Q->ne[1]*ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst) >= 64 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_TILE;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // the MMA kernel for DKQ=576 (MLA) reads V from the K data, a separate V needs the tile kernel,
    // which has only the ncols2 = 4 and 16 variants for DKQ=576 and does not read K/V through kv_rows
    if (K->ne[0] == 576 && !V_is_K_view) {
        return kv_rows || gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
    }

    // the MMA kernel for DKQ=576 (MLA) reads V from the K data, a separate V needs the tile kernel,
    // which has only the ncols2 = 4 and 16 variants for DKQ=576 and does not read K/V through kv_rows
    if (K->ne[0] == 576 && !V_is_K_view) {
        return kv_rows || gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        // The rows form is a compacted per-mask-column cell list, which only the MMA kernel's tile
        // loader follows (flash_attn_ext_f16_load_tile_rows).  On AMD that kernel exists for MFMA
        // (CDNA) and WMMA (RDNA3/3.5/4), but every one of its AMD instances is compiled out unless
        // the GQA-optimised layout is chosen (ncols2 >= 2, ncols >= 16 -- see the
        // AMD_WMMA_AVAILABLE/AMD_MFMA_AVAILABLE guards in flash_attn_ext_f16 and the ncols dispatch in
        // fattn.cu), and that layout is exactly what gqa_opt_applies selects.  Require it rather than
        // launch an instance that would silently do nothing.
        const bool mma_rows = GGML_CUDA_CC_IS_NVIDIA(cc) ? turing_mma_available(cc) :
            (amd_mfma_available(cc) || amd_wmma_available(cc)) && gqa_opt_applies;
        if (mma_rows && mask) {
            // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
            // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
            // WIP NemoChonk prefill campaign (STEP 1B): the vec rows kernel launches grid.z =
            // Q->ne[2]*Q->ne[3]; a per-token rows list (n_stream = n_tokens) exceeds the 65535 grid.z
            // limit at prefill width, so leave that form to the MMA kernel instead of crashing.
            const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
                (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
                Q->ne[1] == 1 && logit_softcap == 0.0f &&
                Q->ne[2]*Q->ne[3] <= 65535 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
            if (vec_rows) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return mma_rows && mask && Q->ne[0] != 40 && Q->ne[0] != 72 ?
            BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    // the vec kernel cases with an indexed bias are selected above
    const bool can_use_vector_kernel = !bias_indexed && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);
    // This is the threshold quantity, and it is deliberately NOT
    // ggml_cuda_flash_attn_ext_mma_f16_get_ncols2() (upstream 786da8594 substituted it here too, for
    // "consistent selection").  They differ for GQA 5/6/7/12/20 -- ncols2 is the box (8 for GQA 5)
    // where gqa_ratio_eff is the largest power of two dividing the ratio (1) -- and substituting
    // upstream's ncols2 in the four mma-vs-tile thresholds below measured NEUTRAL (median 1.000,
    // 122/134 FA shapes within +-2 %).  Nothing measured argues for the deviation, so the delivery's
    // form stays (TRAPS.md T-31); the shared function decides ncols2 itself, not this threshold.
    int gqa_ratio_eff = 1;
    while (max_bias == 0.0f && (!mask || mask->ne[2] == 1) && gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
        gqa_ratio_eff *= 2;
    }

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * gqa_ratio_eff <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

#ifdef GGML_USE_HIP
    // WIP NemoChonk prefill campaign (STEP 1A): prefer the AMD WMMA sparse MMA arm over the sparse tile
    // arm below -- the tile sparse kernel requires an F16 pair, while this shape (head 256, q8_0/q8_0) would
    // otherwise be selected as TILE and fall back to its dense tile kernel.
    if (amd_wmma_available(cc) && (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
            ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 8, 8) &&
            ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 8, 8)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }
#endif // GGML_USE_HIP

#ifdef GGML_USE_HIP
    // upstream `9eb67f8fe` (#32741): sparse tile FA is dispatched on CDNA and RDNA2/3/4 as well as GCN.
    // the sparse tile kernel needs ncols2 > 1, it also handles quantized K/V by converting them to f16
    // the conversion of all of K/V is slower than the vector kernel at small batch sizes unless the GQA ratio is large,
    // K/V are contiguous (fast conversion) and, on RDNA, the context is long
    const bool quantized_kv = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
    const bool fast_convert = ggml_is_contiguously_allocated(K) && ggml_is_contiguously_allocated(V) &&
        (!GGML_CUDA_CC_IS_RDNA(cc) || n_kv >= 8192);
    // GREEDY-PURITY invariant 1: the quantized-cache width test uses the decode width across the
    // whole decode/verify band, so the sparse-vs-dense arm is uniform there (prefill keeps its width).
    const int64_t n_q_band = Q->ne[1] <= 8 ? 1 : Q->ne[1];
    // RDNA4, 2048 of 8K-245K cells, Q8_0 K/V, 8 heads: sparse never slower at 1 and 4 queries, 0.27 -> 0.05 ms at 245K.
    // GGML_CUDA_FA_TILE_Q8_SPARSE=0 disables the whole Q8_0 decode/verify sparse-tile arm, including this threshold.
    static const bool q8_tile_sparse = [] {
        const char * e = getenv("GGML_CUDA_FA_TILE_Q8_SPARSE");
        return e == nullptr || atoi(e) != 0;
    }();
    const int gqa_min = q8_tile_sparse && GGML_CUDA_CC_IS_RDNA4(cc) &&
            K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 && K->ne[3] == 1 ? 8 : 12;
    if (tile_kernel != BEST_FATTN_KERNEL_NONE &&
            gqa_opt_applies && gqa_ratio % 2 == 0 && (!quantized_kv || n_q_band > 2 || (gqa_ratio >= gqa_min && fast_convert)) &&
            ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, Q->ne[0], V->ne[0])) {
        return BEST_FATTN_KERNEL_TILE;
    }
#endif // GGML_USE_HIP

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * gqa_ratio_eff > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * gqa_ratio_eff > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * gqa_ratio_eff > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * gqa_ratio_eff > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    // Extended 2026-08-28/29 to heads beyond 128 behind per-arch caps (RDNA4 576, RDNA3_0 256, RDNA3_5 320);
    // upstream's 2026-09-11 gfx1201 FA tuning (16378d93f) supplies the head>128 batch threshold (16)
    // and the head-256 config cases; the per-arch cap and softcap guard are kept on top.
    // RDNA4 WMMA has higher throughput than RDNA3; heads up to 576 (incl. the DKQ != DV shapes)
    // are enabled by default there. RDNA3_0 (gfx1100-1103) verified 2026-08-28: FLASH_ATTN_EXT
    // 4568/4568 vs CPU ref, gemma-4-12b head 240 pp2048 2263 vs 2226 (+1.7%), harness +14.2%
    // at hsk=256/nh=8/nb=256, all other >128 shapes within +/-1% (neutral). 2026-09-18 (issue #30):
    // the 2026-09-14 RDNA prefill tuning overwrote the RDNA3_0-side config rows with RDNA4 #28102
    // values, which turned head 512 from the 2026-08-28 'neutral' into a 3.5-10% loss vs the tile
    // kernel (gemma-4-26B-A4B, head 512, pp2048 @ d98304: f16 791 vs 819 tile, bf16 776 vs 851 tile,
    // q8_0 784 vs 773 tile) -- and the tile kernel is exactly stock's choice there.  The RDNA3_0 cap
    // is therefore back at 256 (the head-256 WMMA row is itself a +44-52% deep-prefill win over tile
    // on gfx1100, so it stays); RDNA4 (576) and RDNA3_5 (320) are untouched. RDNA3_5 (gfx115x)
    // verified 2026-08-29 on gfx1151 (Strix Halo iGPU): FLASH_ATTN_EXT 4568/4568 vs CPU ref with
    // the cap lifted; harness wins at hsk=256 (+34%) and hsk=320 (+36%) prefill, but hsk=512
    // (-5.6%) and hsk=576 (-7.4%) regress, so the default cap is 320 (covers Gemma4 240-head,
    // Mistral4 MLA 320; DeepSeek-MLA 576 keeps the tile kernel). End-to-end gemma-4-12b head 240
    // pp2048 +3.6%, pp4096 +6.7%, decode neutral. Set GGML_CUDA_FA_WMMA_256=0 to force
    // the WMMA path off for heads > 128 (e.g. to compare against the tile kernel), or
    // GGML_CUDA_FA_WMMA_MAX_HEAD to override the cap.
    // read once as values: a cached getenv() pointer is unsafe on Windows (the CRT buffer is reused)
    static const bool wmma_256 = [] {
        const char * e = getenv("GGML_CUDA_FA_WMMA_256");
        return e == nullptr || std::atoi(e) != 0;
    }();
    // GGML_CUDA_FA_WMMA_MAX_HEAD overrides the per-arch cap (experiment/escape hatch).
    static const int wmma_max_env = [] {
        const char * e = getenv("GGML_CUDA_FA_WMMA_MAX_HEAD");
        return e != nullptr ? std::atoi(e) : -1;
    }();
    const int wmma_max_head = wmma_max_env >= 0 ? wmma_max_env : (wmma_256 && GGML_CUDA_CC_IS_RDNA4(cc) ? 576 : wmma_256 && GGML_CUDA_CC_IS_RDNA3_0(cc) ? 256 : wmma_256 && GGML_CUDA_CC_IS_RDNA3_5(cc) ? 320 : 128);
    // RDNA3_0 head 512 (DKQ == DV == 512, e.g. Gemma 4's global layers) has its own gfx1100 rows in
    // ggml_cuda_fattn_mma_get_config_rdna and takes WMMA prefill on top of the 256 cap: gemma-4-26B-A4B pp2048 @ d32768
    // q8_0 2793 vs 1891 (tile), f16 2841 vs 2000.  Other heads above 256 keep the tile kernel there.
    // GGML_CUDA_FA_WMMA_256=0 / GGML_CUDA_FA_WMMA_MAX_HEAD keep their meaning (this does not apply when either is set).
    static const bool rdna3_512_off = [] {
        const char * e = getenv("GGML_CUDA_FA_RDNA3_WMMA_512");
        return e != nullptr && std::atoi(e) == 0;
    }();
    const bool rdna3_512 = wmma_256 && wmma_max_env < 0 && !rdna3_512_off && GGML_CUDA_CC_IS_RDNA3_0(cc) &&
        Q->ne[0] == 512 && V->ne[0] == 512;
    // Whole decode/verify band (n_q = 1 included) on WMMA with the folded GQA group, default on.
    // GGML_CUDA_FA_WMMA_256=0 / GGML_CUDA_FA_WMMA_MAX_HEAD stay the escape hatches, so they must
    // disable this exactly like the generic head>128 WMMA band below.
    if (wmma_256 && Q->ne[0] <= wmma_max_head && ggml_cuda_fattn_band_wmma_applies(cc, dst)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // RDNA4 dedicated head-128 GQA-16 prefill WMMA path: folds all 16 Q heads per KV head in a
    // single KV pass (ncols2 = 16) for prefill-width batches (Q > 8).  Decode/verify (Q <= 8) keep
    // the existing width-pure tile/band dispatch: that arm measured slower on gfx1201, and a
    // width-dependent ncols1 / stream-k split would break the greedy-purity band invariant.
    // Enabled by default on gfx120x for q8_0-q8_0 prefill; set GGML_HIP_FA_GQA16_WMMA=0 to disable,
    // =1 to force it for f16-f16 / q4_0-q4_0 / q8_0-q4_0 as well (see the policy helper above).
    if (ggml_cuda_fa_rdna4_gqa16_wmma_enabled() && GGML_CUDA_CC_IS_RDNA4(cc) && amd_wmma_available(cc) && gqa_opt_applies &&
        Q->ne[0] == 128 && V->ne[0] == 128 && gqa_ratio % 16 == 0 && logit_softcap == 0.0f &&
        Q->ne[1] > 8 &&
        ggml_cuda_fa_rdna4_gqa16_wmma_pair_selected(K->type, V->type)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Speculative verify batches (n_q = n_draft+1 <= 8) must stay on the tile
    // kernel: decode (n_q = 1) never uses WMMA, so a WMMA verify batch would
    // produce different logits than decode (GREEDY-PURITY band invariant).
    // Upstream's head>128 gqa-eff threshold (16) is kept on top.
    if ((amd_wmma_available(cc) && gqa_opt_applies && (Q->ne[0] <= wmma_max_head || rdna3_512)) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * gqa_ratio_eff > (Q->ne[0] <= 128 ? 8 : 16) && Q->ne[1] > 8) {
        // The kernel instantiates logit_softcap only for heads 128/256/512.
        if (logit_softcap == 0.0f || Q->ne[0] == 128 || Q->ne[0] == 256 || Q->ne[0] == 512) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case (upstream #32930): the
    // wide (ncols1 = 64, ncols2 = 1) launch, which `get_ncols2` already picks here because a mask-less
    // op has no GQA optimisation (use_gqa_opt = false -> ncols2 = 1).
    // `wmma_256` keeps the delivery's documented escape hatch (`GGML_CUDA_FA_WMMA_256=0` disables every
    // WMMA dispatch); `n_q >= 128` keeps this out of the decode/verify band the rule above protects, so
    // the greedy-purity invariant is untouched.
    if (wmma_256 && amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, the generic tile kernel is used.
    //
    // The former VEC fallback here (upstream: VEC for n_q == 1 with no GQA opt, and for
    // n_q <= 2 with a quantized K/V) split the decode/verify band across two kernel families:
    // measured on gfx1201 with q8_0/q4_0 K/V, n_q = 1,2 took VEC and n_q >= 3 took TILE, and
    // since the two families order the online-softmax/PV reduction differently, n_q = 1
    // disagreed bit-wise with every verify width -- so plain greedy decode and spec-draft-mtp
    // verify produced different tokens with a quantized KV cache (greedy-purity invariant,
    // GREEDY-PURITY.md).  Both conditions are always inside the n_q <= 8 band, so removing
    // them only changes n_q <= 2 (prefill always fell through to TILE) and makes the whole
    // band use TILE, matching the WMMA guard above and the ntiles_dst_eff fix in launch_fattn.
    // Cost, measured 3x gfx1201, q8_0 KV: tg128 -0.5..-0.9%, pp512 -0.2% (within noise on the
    // 4B, -0.2% on the 27B); MTP acceptance is bit-identical (the verify widths did not move).
    // the DKQ = 576 tile dispatch takes ncols2 = 16 (ratio % 16) or ncols2 = 4 (ratio % 4) and has no
    // other variant -- a ratio of 2, 3, 6, ... reaches GGML_ABORT("fatal error") at the end of
    // launch_fattn_tile_switch_ncols2 (upstream e38ea719b's bug, measured on the ROCm CI), so the
    // selection must report it unsupported instead of picking the tile kernel.
    return tile_kernel;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE: {
            // TODO 71: the same ggml_cuda_fattn_tile_type the dispatch (ggml_cuda_flash_attn_ext_tile,
            // fattn-tile.cu) chooses its typed instance by, so the scratch exists exactly when
            // the launcher stages into it.  The bf16 arm reaches beyond RDNA2:
            // bf16_mma_hardware_available is also false on RDNA1 and on pre-Ampere NVIDIA / older
            // MUSA, where the tile is the F16 instantiation and the launcher converts -- the scratch
            // must be reserved there too (otherwise the conversion writes past the node's allocation
            // into the neighbouring buffer).
            //
            // D104: a pair the configuration did not compile is the dispatcher's f16-f16 fallback,
            // which stages BOTH operands through the classic conversion -- so the scratch is
            // reserved for both then.  ggml_cuda_fattn_type_pair_compiled is the same set the
            // dispatch's GGML_CUDA_FA_<T>_<T> guards test.
            const bool      indexed_bias = ggml_flash_attn_ext_bias_is_indexed(dst);
            const ggml_type tile_type    = ggml_cuda_fattn_tile_type_op(K, V, ggml_cuda_info().devices[device].cc, indexed_bias);
            if (!indexed_bias && ggml_cuda_fattn_tile_kv_mixed_ok(K, V)) {
                need_f16_K = false;
                need_f16_V = false;
            } else {
                const bool tile_ok = ggml_cuda_fattn_type_pair_compiled(tile_type);
                need_f16_K = !tile_ok || K->type != tile_type;
                need_f16_V = !tile_ok || V->type != tile_type;
            }
        } break;
        case BEST_FATTN_KERNEL_MMA_F16: {
            // V4 / block 15: a q8_0 (dequantized) or bf16 (converted) K/V cache is read natively by
            // the kernel's typed arm, so the F16 staging copy (and the whole-cache conversion pass) is
            // skipped for that operand.  D104: the instance the dispatcher selects is the operands'
            // own pair when that pair is compiled, and a compiled instance's arms are per operand --
            // so an operand is read natively only when the pair is compiled (either diagonal or a
            // compiled mixed pair like q8_0-q4_0 / q8_0-q5_1), and the operand passes
            // ggml_cuda_fattn_kv_native_type's predicates.  Every other combination is the f16-f16
            // fallback with the classic F16 conversion, which writes into THIS scratch, so the scratch
            // must exist for both operands then.  Getting that wrong is a write past the node's
            // allocation: the sentinel clobber the 7581-case FLASH_ATTN_EXT matrix found on a mixed
            // f16-q8_0 pair at nb=35.
            const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
            const bool native_pair = (K->type == V->type && ggml_cuda_fattn_type_pair_compiled(K->type)) ||
                                     ggml_cuda_fattn_tile_kv_mixed_ok(K, V);
            need_f16_K = !(native_pair && ggml_cuda_fattn_kv_native_type(K) != FATTN_KV_NATIVE_NONE);
            need_f16_V = !(native_pair && (V_is_K_view ? ggml_cuda_fattn_kv_native_type(K)
                                                       : ggml_cuda_fattn_kv_native_type(V)) != FATTN_KV_NATIVE_NONE);
        } break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    // The RDNA2 tile kernel's unchecked last-tile load can read up to nbatch_fa - 1 rows past an
    // operand, so on RDNA2 the converted F16 scratch reserves a guard tail after each one (see
    // ggml_cuda_flash_attn_ext_get_f16_extra_data).  Every other backend keeps its allocation.
    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V,
            GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[device].cc));

    return f16_extra.end - (uintptr_t) dst->data;
}

thread_local ggml_cuda_fa_had_req ggml_cuda_fa_had;

// wip/adaptive-kv-stream-comparison S3 (a DIAGNOSTIC, default off): why did the overlapped KV stage NOT engage
// on this op?  `GGML_CUDA_FA_STAGE_PROBE=1` prints one line per FLASH_ATTN_EXT launch (capped) naming the chosen
// kernel family and every operand that decides whether the launcher can read the cache natively -- which is the
// precondition for the stage.  It measures and reports; it changes no decision.
static const char * ggml_cuda_fa_probe_kernel_name(best_fattn_kernel k) {
    switch (k) {
        case BEST_FATTN_KERNEL_NONE:   return "NONE";
        case BEST_FATTN_KERNEL_TILE:   return "TILE";
        case BEST_FATTN_KERNEL_VEC:    return "VEC";
        case BEST_FATTN_KERNEL_MMA_F16:return "MMA_F16";
    }
    return "?";
}

static void ggml_cuda_fa_stage_probe(const ggml_tensor * dst, best_fattn_kernel kernel) {
    static const bool on = getenv("GGML_CUDA_FA_STAGE_PROBE") != nullptr;
    if (!on) {
        return;
    }
    static int64_t n = 0;
    if (n++ >= 160) {
        return;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    GGML_LOG_INFO("%s: fa-probe dispatch #%lld kernel=%s Qne=[%lld,%lld,%lld,%lld] Kne=[%lld,%lld,%lld,%lld] "
                  "dstne=[%lld,%lld] dkq=%lld dv=%lld n_head=%lld n_head_kv=%lld "
                  "gqa=%lld tK=%s tV=%s mask=%d derived=%d kv_rows=%d natK=%d natV=%d\n", __func__, (long long) n,
                  ggml_cuda_fa_probe_kernel_name(kernel),
                  (long long) Q->ne[0], (long long) Q->ne[1], (long long) Q->ne[2], (long long) Q->ne[3],
                  (long long) K->ne[0], (long long) K->ne[1], (long long) K->ne[2], (long long) K->ne[3],
                  (long long) dst->ne[0], (long long) dst->ne[1],
                  (long long) Q->ne[0], (long long) V->ne[0], (long long) Q->ne[2], (long long) K->ne[2],
                  K->ne[2] != 0 ? (long long) (Q->ne[2] / K->ne[2]) : 0,
                  ggml_type_name(K->type), ggml_type_name(V->type),
                  (int) (dst->src[3] != nullptr), (int) (dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS] != nullptr),
                  (int) (dst->src[5] != nullptr),
                  ggml_cuda_fattn_kv_native_type(K), ggml_cuda_fattn_kv_native_type(V));
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    if (ggml_cuda_flash_attn_ext_prefill_rdna4_applies(ggml_cuda_get_device(), dst)) {
        ggml_cuda_flash_attn_ext_prefill_rdna4(ctx, dst);
        return;
    }
    if (ggml_cuda_flash_attn_ext_prefill_rdna3_applies(ggml_cuda_get_device(), dst)) {
        ggml_cuda_flash_attn_ext_prefill_rdna3(ctx, dst);
        return;
    }
    const best_fattn_kernel probe_kernel = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
    ggml_cuda_fa_stage_probe(dst, probe_kernel);
    switch (probe_kernel) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

// A mixed K/V pair (type_K != type_V) is served ONLY by the pair instances this build compiled: with the default
// `GGML_CUDA_FA_QUANTS` (the nine diagonal pairs) the tile pair instances are defined 0, and the f16-staging
// fallback that used to catch such a pair read past its staged arena and aborted with
// HSA_STATUS_ERROR_MEMORY_FAULT at head 256 on gfx1201 (the process could then spin -- `TODO` #421).  So an
// uncompiled mixed pair is UNSUPPORTED here: the scheduler places the op on the CPU backend, which serves it
// correctly.  `GGML_CUDA_FA_KV_MIXED=0` therefore declines the pair to the CPU rather than staging it.
static bool ggml_cuda_fattn_mixed_pair_unservable(const ggml_tensor * K, const ggml_tensor * V) {
    return K->type != V->type && !ggml_cuda_fattn_tile_kv_mixed_ok(K, V);
}

bool ggml_cuda_flash_attn_ext_stage_eligible(const ggml_tensor * dst) {
    if (dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[0] == nullptr ||
            dst->src[1] == nullptr || dst->src[2] == nullptr) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    if (ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_MMA_F16) {
        return false;
    }
    if (ggml_cuda_flash_attn_ext_prefill_rdna4_applies(device, dst)) {
        return false;   // the RDNA4 prefill path never carries the stage
    }
    if (ggml_cuda_flash_attn_ext_prefill_rdna3_applies(device, dst)) {
        return false;   // the RDNA3_0 GQA-16 path reads K/V directly and never carries the stage
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const int cc = ggml_cuda_info().devices[device].cc;
    // The launcher's native-read band (same predicate as launch_fattn): only a decode/verify launch (or
    // any width on RDNA3_5, which reads the raw cache at prefill too) can reach the stage.
    const bool prefill_stages = ggml_cuda_fa_prefill_stages(cc, Q->ne[0]);
    const bool native_width = Q->ne[1] <= 8 || !prefill_stages;
    if (!native_width) {
        return false;
    }
    // A native-read operand AND a K/V pair this build compiled for the MMA instance.  An uncompiled pair
    // falls back to the f16-f16 instance, whose native capability is NONE, so the launcher never calls begin.
    const bool V_is_K_view = V->view_src != nullptr &&
        (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    const int nat_k = ggml_cuda_fattn_kv_native_type(K);
    const int nat_v = V_is_K_view ? nat_k : ggml_cuda_fattn_kv_native_type(V);
    if (nat_k == FATTN_KV_NATIVE_NONE && nat_v == FATTN_KV_NATIVE_NONE) {
        return false;
    }
    if (K->type == V->type) {
        return ggml_cuda_fattn_type_pair_compiled(K->type);
    }
    return ggml_cuda_fattn_kv_pair_native_host(cc, K->type, V->type);
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);
    if (kernel == BEST_FATTN_KERNEL_NONE) {
        return false;
    }
    // a mixed K/V pair this build has no instance for takes the CPU backend (see the note above)
    if (ggml_cuda_fattn_mixed_pair_unservable(dst->src[1], dst->src[2])) {
        return false;
    }
    // The derived kq mask is implemented by the MMA and the tile kernels.  The vec kernel has no
    // derived arm, but it is decode/verify-only (n_tps <= 2) while the derived form only exists for
    // prefill-shaped batches (kq_mask_derivable() rejects n_tokens <= 8), so it is unreachable there;
    // the check stays as a guard for the day that stops being true.
    if (dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS] != nullptr && kernel != BEST_FATTN_KERNEL_MMA_F16 && kernel != BEST_FATTN_KERNEL_TILE) {
        return false;
    }
    return true;
}

// The packed FA KV-group bitmap shared by the attention layers of one graph evaluation (fattn-common.cuh).
//
// WHY: with a unified KV cache every attention layer of a step builds the same packed bitmap of "which 256-cell KV
// group is fully masked for this (stream, query tile)" -- one memset + one prepass launch per layer, sixteen of them
// on a dense 27B.  The bitmap is a pure function of the mask's CONTENTS and the producer's arguments, and one graph
// evaluation reads one mask, so the first layer's build is the other layers' build.  No kernel changes: a reused
// bitmap is the same words, so the attention arithmetic (and therefore the text) is bit-identical.
//
// The state is ggml_backend_cuda_context::fattn_kq -- one per context, freed with it -- so a context created later
// (at the same address, or on another device) starts with no bitmap, and a stale buffer can no longer be handed to
// another device's kernel.
//
// OPT-IN, OFF BY DEFAULT (GGML_CUDA_FA_KQ_BLOCKS_REUSE=1): the saving is 15 launches per step in the measured shape,
// worth nothing on this repo's Linux box (31.85 -> 31.89 t/s, gfx1201, 27B UD-Q4_K_XL, 2-slot --kv-unified server
// with a 25.7k-token parked slot) and expected to matter only where a launch is expensive (Windows/WDDM).  It is in
// the default set because it is exact and cheap (64 KiB, outside the pool, so --fit does not see it), not because it
// buys anything here; `patches/README.md` block 10 and WORKLOG 261120.004 carry that record.
static bool fattn_kq_blocks_reuse_on() {
    static const bool on = []() {
        const char * e = getenv("GGML_CUDA_FA_KQ_BLOCKS_REUSE");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// 64 KiB: a 2048-token batch at a 256K context needs ~8K words; a larger bitmap is built per layer as before
static constexpr size_t FATTN_KQ_BLOCKS_REUSE_WORDS = 16384;

void ggml_cuda_fattn_new_graph_eval(ggml_backend_cuda_context & ctx) {
    ++ctx.fattn_kq.n_eval;
}

static bool fattn_kq_derived_reuse_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FA_KQ_DERIVED_REUSE"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

uint32_t * ggml_cuda_fattn_kq_derived_reuse(ggml_backend_cuda_context & ctx, const ggml_tensor * cell_pos, const ggml_tensor * tok_lo,
                                            const ggml_tensor * tok_hi, const size_t n_words, const int n_streams, const int n_d_streams,
                                            cudaStream_t stream, bool & built) {
    built = true;
    auto & s = ctx.fattn_kq_derived;
    ++s.calls;   // counted in both arms, like the packed bitmap's census
    if (!fattn_kq_derived_reuse_on()) {
        ++s.fb_off;
        return nullptr;
    }
    const uint64_t eval = ctx.fattn_kq.n_eval;
    if (eval == 0) {
        ++s.fb_noeval;
        return nullptr;
    }
    if (n_words > s.slot_words) {
        ++s.fb_size;
        return nullptr;
    }
    if (s.buf == nullptr) {
        // one fixed buffer: a captured graph keeps its address
        if (s.nomem || ctx.capturing) {
            if (ctx.capturing) {
                ++s.fb_capture;
            }
            return nullptr;
        }
        if (ggml_cuda_device_malloc((void **) &s.buf, s.n_slots*s.slot_words*sizeof(uint32_t), ctx.device) != cudaSuccess) {
            // a cache must never abort a run that would otherwise work: decline and build into the pool
            (void) cudaGetLastError();
            s.buf   = nullptr;
            s.nomem = true;
            if (s.fb_nomem++ == 0) {
                GGML_LOG_WARN("%s: device %d: no 16 KiB for the shared derived FA KV-group bitmap; building it per layer\n",
                              __func__, ctx.device);
            }
            return nullptr;
        }
    }
    for (int i = 0; i < s.n_slots; ++i) {
        auto & slot = s.slots[i];
        if (slot.eval != eval) {
            // the slots of this evaluation are filled in order, so there is no match behind the first free one
            slot.eval    = eval;
            slot.data[0] = cell_pos->data;
            slot.data[1] = tok_lo->data;
            slot.data[2] = tok_hi->data;
            slot.n_kv    = cell_pos->ne[0];
            slot.n_tps   = tok_lo->ne[0];
            slot.n_streams   = n_streams;
            slot.n_d_streams = n_d_streams;
            slot.stream  = stream;
            ++s.built;
            return s.buf + i*s.slot_words;
        }
        if (slot.data[0] == cell_pos->data && slot.data[1] == tok_lo->data && slot.data[2] == tok_hi->data &&
                slot.n_kv == cell_pos->ne[0] && slot.n_tps == tok_lo->ne[0] &&
                slot.n_streams == n_streams && slot.n_d_streams == n_d_streams && slot.stream == stream) {
            built = false;
            ++s.reused;
            return s.buf + i*s.slot_words;
        }
    }
    ++s.fb_full;
    return nullptr;
}

uint32_t * ggml_cuda_fattn_kq_blocks_reuse(ggml_backend_cuda_context & ctx, const ggml_tensor * mask, const int64_t key[8],
                                           const size_t n_words, cudaStream_t stream, bool & built) {
    built = true;
    auto & s = ctx.fattn_kq;
    // The call is counted in BOTH arms: with the switch off the census would otherwise read all zeros, i.e. an arm
    // could not be told from one that never reached this code (`calls` > 0 with `reuse=off` says it did).
    ++s.calls;
    if (!fattn_kq_blocks_reuse_on()) {
        return nullptr;
    }
    if (s.n_eval == 0) {
        s.fb_noeval++;   // not inside a graph evaluation of this context
        return nullptr;
    }
    if (s.eval == s.n_eval && s.mask == mask && s.data == mask->data && s.stream == stream &&
        memcmp(s.key, key, sizeof(s.key)) == 0) {
        built = false;
        s.reused++;
        return s.buf;
    }
    if (s.eval == s.n_eval && s.stream != stream) {
        s.fb_stream++;   // another stream of this evaluation may still read the buffer: no reuse there
        return nullptr;
    }
    if (n_words > FATTN_KQ_BLOCKS_REUSE_WORDS) {
        s.fb_size++;     // too large for the shared buffer
        return nullptr;
    }
    if (s.buf == nullptr) {
        // One fixed buffer (a captured graph keeps its address), never allocated while a graph is captured.
        if (ctx.capturing) {
            s.fb_capture++;
            return nullptr;
        }
        if (ggml_cuda_device_malloc((void **) &s.buf, FATTN_KQ_BLOCKS_REUSE_WORDS*sizeof(uint32_t), ctx.device) != cudaSuccess) {
            // a cache must never abort a run that would otherwise work: decline and build into the pool
            (void) cudaGetLastError();
            s.buf = nullptr;
            if (s.fb_nomem++ == 0) {
                GGML_LOG_WARN("%s: device %d: no 64 KiB for the shared FA KV-group bitmap; building it per layer\n",
                              __func__, ctx.device);
            }
            return nullptr;
        }
    }
    s.eval   = s.n_eval;
    s.mask   = mask;
    s.data   = mask->data;
    s.stream = stream;
    memcpy(s.key, key, sizeof(s.key));
    s.built++;
    return s.buf;
}

void ggml_cuda_fattn_kq_blocks_free(ggml_backend_cuda_context & ctx) {
    auto & s = ctx.fattn_kq;
    static const bool census = []() {
        const char * e = getenv("GGML_CUDA_FA_KQ_BLOCKS_CENSUS");
        return e != nullptr && atoi(e) != 0;
    }();
    if (census) {
        GGML_LOG_WARN("FA_KQ_BLOCKS_CENSUS dev=%d reuse=%s calls=%llu built=%llu reused=%llu "
                      "declined noeval=%llu stream=%llu size=%llu capture=%llu nomem=%llu\n",
                      ctx.device, fattn_kq_blocks_reuse_on() ? "on" : "off",
                      (unsigned long long) s.calls, (unsigned long long) s.built, (unsigned long long) s.reused,
                      (unsigned long long) s.fb_noeval, (unsigned long long) s.fb_stream,
                      (unsigned long long) s.fb_size, (unsigned long long) s.fb_capture,
                      (unsigned long long) s.fb_nomem);
        const auto & d = ctx.fattn_kq_derived;
        GGML_LOG_WARN("FA_KQ_DERIVED_CENSUS dev=%d reuse=%s calls=%llu built=%llu reused=%llu "
                      "declined off=%llu noeval=%llu size=%llu capture=%llu nomem=%llu full=%llu\n",
                      ctx.device, fattn_kq_derived_reuse_on() ? "on" : "off",
                      (unsigned long long) d.calls, (unsigned long long) d.built, (unsigned long long) d.reused,
                      (unsigned long long) d.fb_off, (unsigned long long) d.fb_noeval,
                      (unsigned long long) d.fb_size, (unsigned long long) d.fb_capture,
                      (unsigned long long) d.fb_nomem, (unsigned long long) d.fb_full);
    }
    if (s.buf != nullptr) {
        CUDA_CHECK(cudaFree(s.buf));
        s.buf = nullptr;
    }
    if (ctx.fattn_kq_derived.buf != nullptr) {
        CUDA_CHECK(cudaFree(ctx.fattn_kq_derived.buf));
        ctx.fattn_kq_derived.buf = nullptr;
    }
}

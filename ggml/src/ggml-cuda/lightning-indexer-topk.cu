#include "common-launch.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "ggml-ext.h"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "fattn-vec-quant.cuh"
#include "lightning-indexer-topk.cuh"
#include "top-k.cuh"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// WIP NemoChonk prefill campaign (STEP 2).
//
// The dense path scores every key for every query token into a [n_kv, n_tokens] F32 matrix and
// then runs a radix top-k over the whole row.  This op keeps the exact same score arithmetic as
// lightning_indexer_kernel_tile<8,64,128,4>, but streams the keys in 64-key tiles:
//
//   1. sample every S-th key and select the exact r-th largest sample score per row (r =
//      ceil(top_k/S) + margin, the sampled lower bound);
//   2. score every key once and append every key with ordered(score) >= ordered(bound) to a
//      compact per-row candidate list, in ascending key order, into a capped buffer;
//   3. run the existing radix top-k over only the candidate list (padded with -inf), then map
//      candidate positions back to key indices;
//   4. rows whose candidate list underflows (< top_k), overflows the cap, or is a threshold=-inf
//      tie case take an exact streaming fallback (recomputing scores per radix pass, no full
//      score matrix) or the deterministic -inf filler path.
//
// The filter condition is verified after the fact: if count >= top_k and count <= cap, then the
// k-th selected score is >= bound, so every excluded key is strictly below it (ordered-key
// comparison) and the selected set and tie order are identical to the dense top-k.  There is no
// statistical assumption in the correctness argument; the sample rank only controls how often the
// exact fallback is needed.

#define LI_TOPK_EMBD        128
#define LI_TOPK_HEAD        4
#define LI_TOPK_EMBD_H2     (LI_TOPK_EMBD / 2)
#define LI_TOPK_TOKENS      8
#define LI_TOPK_WARPS       8
#define LI_TOPK_THREADS     (32 * LI_TOPK_WARPS)
#define LI_TOPK_KV_TILE     64
#define LI_TOPK_KEY_LANES   32
#define LI_TOPK_SAMPLE_BATCH 64
#define LI_TOPK_CHUNK_ROWS  2048
#define LI_TOPK_DECODE_MAX_TOKENS 7

#define LI_TOPK_FLAG_VALID      0
#define LI_TOPK_FLAG_UNDERFLOW  1
#define LI_TOPK_FLAG_OVERFLOW   2
#define LI_TOPK_FLAG_SPECIAL    3

// top_k.cu's ordering: monotonically ascending uint32 for the top-k selection.
static __device__ __forceinline__ uint32_t li_topk_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// Stratified sample key: one key from every S-key block, with a per-block hashed offset so the
// sample does not align with any positional period.  This keeps the sample an unbiased spatial
// subset of the key range (the old fixed p*S stride could over-sample high-scoring positions on
// real model data and trigger the exact fallback on ~1 % of rows).
static __device__ __forceinline__ int li_topk_sample_key(int p, int S, int n_kv) {
    const int base = p * S;
    if (base >= n_kv) {
        return -1;
    }
    const int len = (S < n_kv - base) ? S : (n_kv - base);
    const uint32_t off = ((uint32_t) p * 2654435761u) % (uint32_t) S;
    return base + (int) (off % (uint32_t) len);
}

template <ggml_type TYPE_K>
static __device__ __forceinline__ void li_load_k_half2(
        const char * k_row, int c4, half2 & lo, half2 & hi) {
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        const half2 * p = (const half2 *) k_row;
        lo = p[2*c4 + 0];
        hi = p[2*c4 + 1];
    } else if constexpr (TYPE_K == GGML_TYPE_F32) {
        const float4 v = ((const float4 *) k_row)[c4];
        lo = make_half2(v.x, v.y);
        hi = make_half2(v.z, v.w);
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
        float4 v;
        dequantize_k(k_row, &v, c4 * 4);
        lo = make_half2(v.x, v.y);
        hi = make_half2(v.z, v.w);
    }
}

// WIP STEP 6 bit 5 (LLAMA_NEMOCHONK_STEP6 & 32): dequantise the indexer K cache once per op call
// into a dense half2 scratch (row stride LI_TOPK_EMBD_H2) so the sample/filter kernels load K as a
// plain half2 copy instead of re-running the quantised dequant per 8-token query block.
template <ggml_type TYPE_K>
static __global__ void li_topk_predequant_kernel(
        const char * __restrict__ K,
        half2 * __restrict__ K_half,
        int n_kv, size_t nbk2, size_t nbk3, int stream) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i_kv = blockIdx.x * LI_TOPK_WARPS + warp;
    if (i_kv >= n_kv) {
        return;
    }
    half2 lo, hi;
    li_load_k_half2<TYPE_K>((const char *) K + (size_t) i_kv * nbk2 + (size_t) stream * nbk3, lane, lo, hi);
    half2 * dst = K_half + (size_t) i_kv * LI_TOPK_EMBD_H2;
    dst[2*lane + 0] = lo;
    dst[2*lane + 1] = hi;
}

// WIP NemoChonk derived kq mask: visibility of key i_kv for a query token whose derived window is
// [lo, hi] (cell_pos == INT32_MIN marks an empty/foreign cell).  Matches the packed F16 mask value
// (0.0f finite / -INFINITY masked) without materialising the [n_kv, n_tokens] mask.
static __device__ __forceinline__ bool li_vis(const int * cp, int lo, int hi, int i_kv) {
    const int p = cp[i_kv];
    return p != INT32_MIN && p >= lo && p <= hi;
}

// Exact copy of the tile kernel's per-key score arithmetic for one staged key (half2 row).
static __device__ __forceinline__ float li_score_shared_single(
        const half2 * k_row, const float2 * q_row, const float * w_row,
        const half * m_row, const int * cp, int lo, int hi, int i_kv) {
    float qk[LI_TOPK_HEAD] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int c = 0; c < LI_TOPK_EMBD_H2; ++c) {
        const float2 k_val = __half22float2(k_row[c]);
#pragma unroll
        for (int h = 0; h < LI_TOPK_HEAD; ++h) {
            const float2 q_val = q_row[h*LI_TOPK_EMBD_H2 + c];
            qk[h] = fmaf(k_val.x, q_val.x, qk[h]);
            qk[h] = fmaf(k_val.y, q_val.y, qk[h]);
        }
    }
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < LI_TOPK_HEAD; ++h) {
        score += fmaxf(qk[h], 0.0f) * w_row[h];
    }
    const float mval = cp ? (li_vis(cp, lo, hi, i_kv) ? 0.0f : -INFINITY) : __half2float(m_row[i_kv]);
    return score + mval;
}

// Same arithmetic for a key read directly from the cache (fallback path).
template <ggml_type TYPE_K>
static __device__ __forceinline__ float li_score_global_single(
        const char * k_row, const float2 * q_row, const float * w_row,
        const half * m_row, const int * cp, int lo, int hi, int i_kv) {
    float qk[LI_TOPK_HEAD] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int c4 = 0; c4 < LI_TOPK_EMBD / 4; ++c4) {
        half2 lo, hi;
        li_load_k_half2<TYPE_K>(k_row, c4, lo, hi);
        const float2 flo = __half22float2(lo);
        const float2 fhi = __half22float2(hi);
        const int c = 2*c4;
#pragma unroll
        for (int h = 0; h < LI_TOPK_HEAD; ++h) {
            const float2 qlo = q_row[h*LI_TOPK_EMBD_H2 + c];
            const float2 qhi = q_row[h*LI_TOPK_EMBD_H2 + c + 1];
            qk[h] = fmaf(flo.x, qlo.x, qk[h]);
            qk[h] = fmaf(flo.y, qlo.y, qk[h]);
            qk[h] = fmaf(fhi.x, qhi.x, qk[h]);
            qk[h] = fmaf(fhi.y, qhi.y, qk[h]);
        }
    }
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < LI_TOPK_HEAD; ++h) {
        score += fmaxf(qk[h], 0.0f) * w_row[h];
    }
    const float mval = cp ? (li_vis(cp, lo, hi, i_kv) ? 0.0f : -INFINITY) : __half2float(m_row[i_kv]);
    return score + mval;
}

// phase 1 - sample every sample_stride-th key for a tile of 8 tokens and write the sampled scores.
template <ggml_type TYPE_K>
static __global__ void li_topk_sample_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const half2 * __restrict__ K_half,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        const int   * __restrict__ CP,
        const int   * __restrict__ LO,
        const int   * __restrict__ HI,
        float * __restrict__ sample_scores,
        int n_batch, int n_kv, int n_samp, int sample_stride,
        int t0, int nt, int stream, int nem3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3) {
    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int row_base = blockIdx.x * LI_TOPK_TOKENS;

    __shared__ float2 q_shared[LI_TOPK_TOKENS][LI_TOPK_HEAD][LI_TOPK_EMBD_H2];
    __shared__ float  w_shared[LI_TOPK_TOKENS][LI_TOPK_HEAD];
    __shared__ half2  k_shared[LI_TOPK_SAMPLE_BATCH][LI_TOPK_EMBD_H2 + 1];

    for (int i = tid; i < LI_TOPK_TOKENS * LI_TOPK_HEAD * (LI_TOPK_EMBD/4); i += LI_TOPK_THREADS) {
        const int r  = i / (LI_TOPK_HEAD * (LI_TOPK_EMBD/4));
        const int h  = (i / (LI_TOPK_EMBD/4)) % LI_TOPK_HEAD;
        const int c4 = i % (LI_TOPK_EMBD/4);
        const int gt = t0 + row_base + r;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gt < n_batch) {
            v = *(const float4 *) ((const char *) Q + h*nbq1 + (size_t)gt*nbq2 + (size_t)stream*nbq3 + c4*sizeof(float4));
        }
        q_shared[r][h][2*c4 + 0] = make_float2(v.x, v.y);
        q_shared[r][h][2*c4 + 1] = make_float2(v.z, v.w);
    }
    if (tid < LI_TOPK_TOKENS * LI_TOPK_HEAD) {
        const int r = tid / LI_TOPK_HEAD;
        const int h = tid % LI_TOPK_HEAD;
        const int gt = t0 + row_base + r;
        w_shared[r][h] = gt < n_batch ?
            ((const float *) ((const char *) W + (size_t)gt*nbw1 + (size_t)stream*nbw3))[h] : 0.0f;
    }
    __syncthreads();

    const int row = row_base + warp;
    const int gt  = t0 + row;
    const bool valid = row < nt && gt < n_batch;
    const half * m_row = (valid && CP == nullptr) ? (const half *) ((const char *) M + (size_t)gt*nbm1 + (size_t)(stream % nem3)*nbm3) : nullptr;
    const int * cp_row = valid ? CP : nullptr;
    const int lo_vis = (valid && LO) ? LO[gt] : 0;
    const int hi_vis = (valid && HI) ? HI[gt] : 0;

    for (int p0 = 0; p0 < n_samp; p0 += LI_TOPK_SAMPLE_BATCH) {
        for (int i = tid; i < LI_TOPK_SAMPLE_BATCH * (LI_TOPK_EMBD/4); i += LI_TOPK_THREADS) {
            const int qp = i / (LI_TOPK_EMBD/4);
            const int c4 = i % (LI_TOPK_EMBD/4);
            const int p  = p0 + qp;
            half2 lo = make_half2(0.0f, 0.0f);
            half2 hi = lo;
            if (p < n_samp) {
                const int i_kv = li_topk_sample_key(p, sample_stride, n_kv);
                if (i_kv >= 0) {
                    if (K_half != nullptr) {
                        const half2 * kh = K_half + (size_t)i_kv * LI_TOPK_EMBD_H2;
                        lo = kh[2*c4 + 0];
                        hi = kh[2*c4 + 1];
                    } else {
                        li_load_k_half2<TYPE_K>((const char *) K + (size_t)i_kv*nbk2 + (size_t)stream*nbk3, c4, lo, hi);
                    }
                }
            }
            k_shared[qp][2*c4 + 0] = lo;
            k_shared[qp][2*c4 + 1] = hi;
        }
        __syncthreads();
        if (valid) {
            const float2 * q_row = &q_shared[warp][0][0];
            const float *  w_row = &w_shared[warp][0];
            const int p0_lane = p0 + lane;
            const int p1_lane = p0_lane + 32;
            const int i_kv0 = p0_lane < n_samp ? li_topk_sample_key(p0_lane, sample_stride, n_kv) : -1;
            const int i_kv1 = p1_lane < n_samp ? li_topk_sample_key(p1_lane, sample_stride, n_kv) : -1;
            float qk0[LI_TOPK_HEAD] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float qk1[LI_TOPK_HEAD] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 8
            for (int c = 0; c < LI_TOPK_EMBD_H2; ++c) {
                const float2 k0 = __half22float2(k_shared[lane][c]);
                const float2 k1 = __half22float2(k_shared[lane + 32][c]);
#pragma unroll
                for (int h = 0; h < LI_TOPK_HEAD; ++h) {
                    const float2 qv = q_row[h*LI_TOPK_EMBD_H2 + c];
                    qk0[h] = fmaf(k0.x, qv.x, qk0[h]);
                    qk0[h] = fmaf(k0.y, qv.y, qk0[h]);
                    qk1[h] = fmaf(k1.x, qv.x, qk1[h]);
                    qk1[h] = fmaf(k1.y, qv.y, qk1[h]);
                }
            }
            if (i_kv0 >= 0) {
                float sc = 0.0f;
                for (int h = 0; h < LI_TOPK_HEAD; ++h) sc += fmaxf(qk0[h], 0.0f) * w_row[h];
                const float m0 = cp_row ? (li_vis(cp_row, lo_vis, hi_vis, i_kv0) ? 0.0f : -INFINITY) : __half2float(m_row[i_kv0]);
                sample_scores[(size_t)row * n_samp + p0_lane] = sc + m0;
            }
            if (i_kv1 >= 0) {
                float sc = 0.0f;
                for (int h = 0; h < LI_TOPK_HEAD; ++h) sc += fmaxf(qk1[h], 0.0f) * w_row[h];
                const float m1 = cp_row ? (li_vis(cp_row, lo_vis, hi_vis, i_kv1) ? 0.0f : -INFINITY) : __half2float(m_row[i_kv1]);
                sample_scores[(size_t)row * n_samp + p1_lane] = sc + m1;
            }
        }
        __syncthreads();
    }
    (void)warp;
    (void)lane;
}

// phase 2 - the exact r-th largest sample score, as an ordered key (or -inf's key when r >= n_samp).
static __global__ void li_topk_threshold_kernel(
        const float * __restrict__ sample_scores,
        const int   * __restrict__ sample_idx,
        uint32_t    * __restrict__ thr_key,
        int r, int n_samp, int use_idx) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (!use_idx) {
        if (tid == 0) {
            thr_key[row] = li_topk_ordered(-INFINITY);
        }
        return;
    }
    uint32_t v = 0xFFFFFFFFu;
    for (int j = tid; j < r; j += blockDim.x) {
        const int idx = sample_idx[(size_t)row * r + j];
        const float sc = sample_scores[(size_t)row * n_samp + idx];
        const uint32_t k = li_topk_ordered(sc);
        if (k < v) {
            v = k;
        }
    }
    for (int off = 16; off > 0; off <<= 1) {
        const uint32_t o = __shfl_down(v, off);
        if (o < v) {
            v = o;
        }
    }
    __shared__ uint32_t wmin[LI_TOPK_THREADS / 32];
    if ((tid & 31) == 0) {
        wmin[tid >> 5] = v;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t m = 0xFFFFFFFFu;
        for (int w = 0; w < (int)(blockDim.x / 32); ++w) {
            if (wmin[w] < m) {
                m = wmin[w];
            }
        }
        thr_key[row] = m;
    }
}

// phase 3 - score every key once, append candidates >= bound in ascending key order.
template <ggml_type TYPE_K>
static __global__ void li_topk_filter_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const half2 * __restrict__ K_half,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        const int   * __restrict__ CP,
        const int   * __restrict__ LO,
        const int   * __restrict__ HI,
        const uint32_t * __restrict__ thr_key,
        float * __restrict__ cand_scores,
        int   * __restrict__ cand_idx,
        int   * __restrict__ row_count,
        int   * __restrict__ row_flag,
        int mask_skip, int ktile_bound,
        unsigned long long * __restrict__ mask_skip_counter,
        unsigned long long * __restrict__ block_skip_counter,
        int n_batch, int n_kv, int top_k, int cap, int cap_cols,
        int t0, int nt, int stream, int nem3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3) {
    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int row_base = blockIdx.x * LI_TOPK_TOKENS;

    __shared__ float2 q_shared[LI_TOPK_TOKENS][LI_TOPK_HEAD][LI_TOPK_EMBD_H2];
    __shared__ float  w_shared[LI_TOPK_TOKENS][LI_TOPK_HEAD];
    __shared__ half2  k_shared[LI_TOPK_KV_TILE][LI_TOPK_EMBD_H2 + 1];
    __shared__ int    s_tile_need[2];
    __shared__ int    s_lo_min;
    __shared__ int    s_hi_max;

    for (int i = tid; i < LI_TOPK_TOKENS * LI_TOPK_HEAD * (LI_TOPK_EMBD/4); i += LI_TOPK_THREADS) {
        const int r  = i / (LI_TOPK_HEAD * (LI_TOPK_EMBD/4));
        const int h  = (i / (LI_TOPK_EMBD/4)) % LI_TOPK_HEAD;
        const int c4 = i % (LI_TOPK_EMBD/4);
        const int gt = t0 + row_base + r;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gt < n_batch) {
            v = *(const float4 *) ((const char *) Q + h*nbq1 + (size_t)gt*nbq2 + (size_t)stream*nbq3 + c4*sizeof(float4));
        }
        q_shared[r][h][2*c4 + 0] = make_float2(v.x, v.y);
        q_shared[r][h][2*c4 + 1] = make_float2(v.z, v.w);
    }
    if (tid < LI_TOPK_TOKENS * LI_TOPK_HEAD) {
        const int r = tid / LI_TOPK_HEAD;
        const int h = tid % LI_TOPK_HEAD;
        const int gt = t0 + row_base + r;
        w_shared[r][h] = gt < n_batch ?
            ((const float *) ((const char *) W + (size_t)gt*nbw1 + (size_t)stream*nbw3))[h] : 0.0f;
    }
    if (tid == 0) {
        int lmin = INT_MAX;
        int hmax = INT_MIN;
        if (ktile_bound) {
            for (int r = 0; r < LI_TOPK_TOKENS; ++r) {
                const int rr = row_base + r;
                const int g = t0 + rr;
                if (rr < nt && g < n_batch) {
                    const int lo = LO[g];
                    const int hi = HI[g];
                    if (lo < lmin) lmin = lo;
                    if (hi > hmax) hmax = hi;
                }
            }
        }
        s_lo_min = lmin;
        s_hi_max = hmax;
    }
    __syncthreads();

    const int row = row_base + warp;
    const int gt  = t0 + row;
    const bool valid = row < nt && gt < n_batch;
    const half * m_row = (valid && CP == nullptr) ? (const half *) ((const char *) M + (size_t)gt*nbm1 + (size_t)(stream % nem3)*nbm3) : nullptr;
    const int * cp_row = valid ? CP : nullptr;
    const int lo_vis = (valid && LO) ? LO[gt] : 0;
    const int hi_vis = (valid && HI) ? HI[gt] : 0;
    const int lo_min = s_lo_min;
    const int hi_max = s_hi_max;
    const uint32_t thr = valid ? thr_key[row] : li_topk_ordered(-INFINITY);
    const bool thr_is_neginf = valid && (thr == li_topk_ordered(-INFINITY));
    const float2 * q_row = &q_shared[warp][0][0];
    const float *  w_row = &w_shared[warp][0];
    int cnt = 0;
    unsigned long long skipped_local = 0;

    for (int start_kv = 0, tile_iter = 0; start_kv < n_kv; start_kv += LI_TOPK_KV_TILE, ++tile_iter) {
        if (ktile_bound) {
            const int slot = tile_iter & 1;
            if (tid < 32) {
                int need = 0;
                const int i_kv0 = start_kv + lane;
                const int i_kv1 = i_kv0 + 32;
                if (i_kv0 < n_kv) {
                    const int p = CP[i_kv0];
                    if (p != INT32_MIN && p >= lo_min && p <= hi_max) need = 1;
                }
                if (i_kv1 < n_kv) {
                    const int p = CP[i_kv1];
                    if (p != INT32_MIN && p >= lo_min && p <= hi_max) need = 1;
                }
                const int any = ggml_cuda_any(need);
                if (tid == 0) {
                    s_tile_need[slot] = any;
                }
            }
            __syncthreads();
            if (!s_tile_need[slot]) {
                if (valid && lane == 0) {
                    const int tile_keys = (n_kv - start_kv < LI_TOPK_KV_TILE) ? (n_kv - start_kv) : LI_TOPK_KV_TILE;
                    skipped_local += (unsigned long long) tile_keys;
                }
                if (tid == 0 && block_skip_counter != nullptr) {
                    atomicAdd(block_skip_counter, 1ULL);
                }
                continue;
            }
        }
        for (int i = tid; i < LI_TOPK_KV_TILE * (LI_TOPK_EMBD/4); i += LI_TOPK_THREADS) {
            const int rk = i / (LI_TOPK_EMBD/4);
            const int c4 = i % (LI_TOPK_EMBD/4);
            const int i_kv = start_kv + rk;
            half2 lo = make_half2(0.0f, 0.0f);
            half2 hi = lo;
            if (i_kv < n_kv) {
                if (K_half != nullptr) {
                    const half2 * kh = K_half + (size_t)i_kv * LI_TOPK_EMBD_H2;
                    lo = kh[2*c4 + 0];
                    hi = kh[2*c4 + 1];
                } else {
                    li_load_k_half2<TYPE_K>((const char *) K + (size_t)i_kv*nbk2 + (size_t)stream*nbk3, c4, lo, hi);
                }
            }
            k_shared[rk][2*c4 + 0] = lo;
            k_shared[rk][2*c4 + 1] = hi;
        }
        __syncthreads();
        if (valid) {
            const int kl = lane;
            const int i0 = start_kv + kl;
            const int i1 = start_kv + kl + LI_TOPK_KEY_LANES;
            const bool v0 = i0 < n_kv;
            const bool v1 = i1 < n_kv;
            const float mf0 = v0 ? (cp_row ? (li_vis(cp_row, lo_vis, hi_vis, i0) ? 0.0f : -INFINITY)
                                             : __half2float(m_row[i0])) : 0.0f;
            const float mf1 = v1 ? (cp_row ? (li_vis(cp_row, lo_vis, hi_vis, i1) ? 0.0f : -INFINITY)
                                             : __half2float(m_row[i1])) : 0.0f;
            const bool act0 = v0 && (!mask_skip || mf0 != -INFINITY);
            const bool act1 = v1 && (!mask_skip || mf1 != -INFINITY);
            const int warp_act = !mask_skip || ggml_cuda_any(act0 || act1);
            if (!warp_act) {
                if (lane == 0) {
                    const int tile_keys = (n_kv - start_kv < LI_TOPK_KV_TILE) ? (n_kv - start_kv) : LI_TOPK_KV_TILE;
                    skipped_local += (unsigned long long) tile_keys;
                }
            } else {
                float qk0[LI_TOPK_HEAD] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float qk1[LI_TOPK_HEAD] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 8
                for (int c = 0; c < LI_TOPK_EMBD_H2; ++c) {
                    const float2 k0 = __half22float2(k_shared[kl][c]);
                    const float2 k1 = __half22float2(k_shared[kl + LI_TOPK_KEY_LANES][c]);
#pragma unroll
                    for (int h = 0; h < LI_TOPK_HEAD; ++h) {
                        const float2 qv = q_row[h*LI_TOPK_EMBD_H2 + c];
                        qk0[h] = fmaf(k0.x, qv.x, qk0[h]);
                        qk0[h] = fmaf(k0.y, qv.y, qk0[h]);
                        qk1[h] = fmaf(k1.x, qv.x, qk1[h]);
                        qk1[h] = fmaf(k1.y, qv.y, qk1[h]);
                    }
                }
                float sc0 = 0.0f, sc1 = 0.0f;
#pragma unroll
                for (int h = 0; h < LI_TOPK_HEAD; ++h) {
                    sc0 += fmaxf(qk0[h], 0.0f) * w_row[h];
                    sc1 += fmaxf(qk1[h], 0.0f) * w_row[h];
                }
                if (v0) sc0 += mf0;
                if (v1) sc1 += mf1;

                bool keep0 = false, keep1 = false;
                if (act0) {
                    const uint32_t k0 = li_topk_ordered(sc0);
                    keep0 = thr_is_neginf ? (k0 > thr) : (k0 >= thr);
                }
                if (act1) {
                    const uint32_t k1 = li_topk_ordered(sc1);
                    keep1 = thr_is_neginf ? (k1 > thr) : (k1 >= thr);
                }

                // ascending key order: keys 0..31 first, then 32..63
                {
                    const ggml_cuda_thread_mask_t bm = ggml_cuda_ballot(keep0);
                    const int prefix = ggml_cuda_popc(bm & ((((ggml_cuda_thread_mask_t) 1) << lane) - 1));
                    const int total  = ggml_cuda_popc(bm);
                    if (keep0) {
                        const int pos = cnt + prefix;
                        if (pos < cap) {
                            cand_scores[(size_t)row * cap_cols + pos] = sc0;
                            cand_idx[(size_t)row * cap_cols + pos] = i0;
                        }
                    }
                    cnt += total;
                }
                {
                    const ggml_cuda_thread_mask_t bm = ggml_cuda_ballot(keep1);
                    const int prefix = ggml_cuda_popc(bm & ((((ggml_cuda_thread_mask_t) 1) << lane) - 1));
                    const int total  = ggml_cuda_popc(bm);
                    if (keep1) {
                        const int pos = cnt + prefix;
                        if (pos < cap) {
                            cand_scores[(size_t)row * cap_cols + pos] = sc1;
                            cand_idx[(size_t)row * cap_cols + pos] = i1;
                        }
                    }
                    cnt += total;
                }
            }
        }
        if (!ktile_bound) {
            __syncthreads();
        }
    }

    if (valid && lane == 0 && mask_skip_counter != nullptr && skipped_local > 0) {
        atomicAdd(mask_skip_counter, skipped_local);
    }

    if (valid) {
        const int flag = (cnt > cap) ? LI_TOPK_FLAG_OVERFLOW :
                         (thr_is_neginf ? (cnt < top_k ? LI_TOPK_FLAG_SPECIAL : LI_TOPK_FLAG_VALID)
                                        : (cnt < top_k ? LI_TOPK_FLAG_UNDERFLOW : LI_TOPK_FLAG_VALID));
        if (lane == 0) {
            row_count[row] = cnt;
            row_flag[row]  = flag;
        }
        const int filled = cnt < cap ? cnt : cap;
        for (int p = filled + lane; p < cap_cols; p += 32) {
            cand_scores[(size_t)row * cap_cols + p] = -INFINITY;
        }
    }
}

// Decode-width (<= 7 rows) fused kernels.  They compute the score with the exact same warp-cooperative
// arithmetic as lightning_indexer_kernel_vec (the dense reference at this width): each warp covers 8 keys,
// each lane holds a float4 of the 128-dim K row, four heads are reduced with warp_reduce_sum and lane 0
// applies relu * weight.  One block computes one 64-key tile for one token row; the filter then collects
// that tile's candidates into a per-tile list, and a parallel-prefix merge concatenates the tiles in
// ascending key order.  The selected set and tie order are therefore the dense reference's.
template <ggml_type TYPE_K>
static __global__ void li_topk_decode_sample_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        const int   * __restrict__ CP,
        const int   * __restrict__ LO,
        const int   * __restrict__ HI,
        float * __restrict__ sample_scores,
        int n_batch, int n_kv, int n_samp, int sample_stride,
        int t0, int nt, int stream, int nem3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3) {
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int K_VECS_PER_WARP = 8;
    constexpr int K_VECS_PER_BLOCK = WARPS_PER_BLOCK * K_VECS_PER_WARP;
    const int i_warp = threadIdx.y;
    const int i_lane = threadIdx.x;
    const int tid = i_warp * 32 + i_lane;
    const int row = blockIdx.y;
    const int gt  = t0 + row;
    if (row >= nt || gt >= n_batch) {
        return;
    }
    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK + i_warp * K_VECS_PER_WARP;
    const char  * q_base = (const char  *) Q + (size_t) gt * nbq2 + (size_t) stream * nbq3;
    const float * w_base = (const float *) ((const char *) W + (size_t) gt * nbw1 + (size_t) stream * nbw3);

    float4 k_reg_f[K_VECS_PER_WARP];
#pragma unroll
    for (int k = 0; k < K_VECS_PER_WARP; ++k) {
        const int p = start_kv + k;
        const int i_kv = p < n_samp ? li_topk_sample_key(p, sample_stride, n_kv) : -1;
        if (i_kv >= 0) {
            const char * k_base = (const char *) K + (size_t) i_kv * nbk2 + (size_t) stream * nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F32) {
                k_reg_f[k] = ((const float4 *) k_base)[i_lane];
            } else {
                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                dequantize_k(k_base, (float *) &k_reg_f[k], i_lane * 4);
            }
        } else {
            k_reg_f[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };
    constexpr int N_HEAD_INNER = LI_TOPK_HEAD / 4;
    for (int i_head_0 = 0; i_head_0 < LI_TOPK_HEAD; i_head_0 += N_HEAD_INNER) {
        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][LI_TOPK_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }
        constexpr int n_q = N_HEAD_INNER * (LI_TOPK_EMBD / 4);
        for (int i_q = tid; i_q < n_q; i_q += 32 * WARPS_PER_BLOCK) {
            const int i_head_inner = i_q / (LI_TOPK_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (LI_TOPK_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + (size_t) i_head * nbq1 + (size_t) i_embd * sizeof(float4));
        }
        __syncthreads();

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];
#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }
#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }
        __syncthreads();
    }

    if (i_lane == 0) {
        const half * m_row = CP == nullptr ? (const half *) ((const char *) M + (size_t) gt * nbm1 + (size_t) (stream % nem3) * nbm3) : nullptr;
        const int lo_vis = LO ? LO[gt] : 0;
        const int hi_vis = HI ? HI[gt] : 0;
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            const int p = start_kv + k;
            if (p < n_samp) {
                const int i_kv = li_topk_sample_key(p, sample_stride, n_kv);
                if (i_kv >= 0) {
                    const float mval = CP ? (li_vis(CP, lo_vis, hi_vis, i_kv) ? 0.0f : -INFINITY) : __half2float(m_row[i_kv]);
                    sample_scores[(size_t) row * n_samp + p] = score_k[k] + mval;
                }
            }
        }
    }
}

template <ggml_type TYPE_K>
static __global__ void li_topk_decode_filter_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        const int   * __restrict__ CP,
        const int   * __restrict__ LO,
        const int   * __restrict__ HI,
        const uint32_t * __restrict__ thr_key,
        float * __restrict__ part_scores,
        int   * __restrict__ part_idx,
        int   * __restrict__ part_count,
        int mask_skip,
        unsigned long long * __restrict__ mask_skip_counter,
        int n_batch, int n_kv,
        int t0, int nt, int stream, int nem3,
        int n_tiles, int tile_cap,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3) {
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int K_VECS_PER_WARP = 8;
    constexpr int K_VECS_PER_BLOCK = WARPS_PER_BLOCK * K_VECS_PER_WARP;
    const int i_warp = threadIdx.y;
    const int i_lane = threadIdx.x;
    const int tid = i_warp * 32 + i_lane;
    const int row = blockIdx.y;
    const int gt  = t0 + row;
    if (row >= nt || gt >= n_batch) {
        return;
    }
    const int tile = blockIdx.x;
    const int start_kv = tile * K_VECS_PER_BLOCK;
    const int warp_start = start_kv + i_warp * K_VECS_PER_WARP;
    const char  * q_base = (const char  *) Q + (size_t) gt * nbq2 + (size_t) stream * nbq3;
    const float * w_base = (const float *) ((const char *) W + (size_t) gt * nbw1 + (size_t) stream * nbw3);

    float4 k_reg_f[K_VECS_PER_WARP];
#pragma unroll
    for (int k = 0; k < K_VECS_PER_WARP; ++k) {
        const int i_kv = warp_start + k;
        if (i_kv < n_kv) {
            const char * k_base = (const char *) K + (size_t) i_kv * nbk2 + (size_t) stream * nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F32) {
                k_reg_f[k] = ((const float4 *) k_base)[i_lane];
            } else {
                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                dequantize_k(k_base, (float *) &k_reg_f[k], i_lane * 4);
            }
        } else {
            k_reg_f[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };
    constexpr int N_HEAD_INNER = LI_TOPK_HEAD / 4;
    for (int i_head_0 = 0; i_head_0 < LI_TOPK_HEAD; i_head_0 += N_HEAD_INNER) {
        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][LI_TOPK_EMBD / 4];
        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }
        constexpr int n_q = N_HEAD_INNER * (LI_TOPK_EMBD / 4);
        for (int i_q = tid; i_q < n_q; i_q += 32 * WARPS_PER_BLOCK) {
            const int i_head_inner = i_q / (LI_TOPK_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (LI_TOPK_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + (size_t) i_head * nbq1 + (size_t) i_embd * sizeof(float4));
        }
        __syncthreads();
        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];
#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }
#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }
        __syncthreads();
    }

    __shared__ float s_scores[K_VECS_PER_BLOCK];
    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            s_scores[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }
    __syncthreads();

    if (i_warp == 0) {
        const int lane = i_lane;
        const uint32_t thr = thr_key[row];
        const bool thr_is_neginf = (thr == li_topk_ordered(-INFINITY));
        const half * m_row = (CP == nullptr) ? (const half *) ((const char *) M + (size_t) gt * nbm1 + (size_t) (stream % nem3) * nbm3) : nullptr;
        const int * cp_row = CP;
        const int lo_vis = LO ? LO[gt] : 0;
        const int hi_vis = HI ? HI[gt] : 0;
        const int i0 = start_kv + lane;
        const int i1 = start_kv + lane + 32;
        const bool v0 = i0 < n_kv;
        const bool v1 = i1 < n_kv;
        const float mf0 = v0 ? (cp_row ? (li_vis(cp_row, lo_vis, hi_vis, i0) ? 0.0f : -INFINITY) : __half2float(m_row[i0])) : 0.0f;
        const float mf1 = v1 ? (cp_row ? (li_vis(cp_row, lo_vis, hi_vis, i1) ? 0.0f : -INFINITY) : __half2float(m_row[i1])) : 0.0f;
        const float sc0 = s_scores[lane] + mf0;
        const float sc1 = s_scores[lane + 32] + mf1;
        const bool act0 = v0 && (!mask_skip || mf0 != -INFINITY);
        const bool act1 = v1 && (!mask_skip || mf1 != -INFINITY);
        bool keep0 = false, keep1 = false;
        if (act0) {
            const uint32_t k0 = li_topk_ordered(sc0);
            keep0 = thr_is_neginf ? (k0 > thr) : (k0 >= thr);
        }
        if (act1) {
            const uint32_t k1 = li_topk_ordered(sc1);
            keep1 = thr_is_neginf ? (k1 > thr) : (k1 >= thr);
        }
        int cnt = 0;
        const size_t base = ((size_t) row * n_tiles + tile) * tile_cap;
        {
            const ggml_cuda_thread_mask_t bm = ggml_cuda_ballot(keep0);
            const int prefix = ggml_cuda_popc(bm & ((((ggml_cuda_thread_mask_t) 1) << lane) - 1));
            const int total  = ggml_cuda_popc(bm);
            if (keep0) {
                const int pos = prefix;
                if (pos < tile_cap) { part_scores[base + pos] = sc0; part_idx[base + pos] = i0; }
            }
            cnt += total;
        }
        {
            const ggml_cuda_thread_mask_t bm = ggml_cuda_ballot(keep1);
            const int prefix = ggml_cuda_popc(bm & ((((ggml_cuda_thread_mask_t) 1) << lane) - 1));
            const int total  = ggml_cuda_popc(bm);
            if (keep1) {
                const int pos = cnt + prefix;
                if (pos < tile_cap) { part_scores[base + pos] = sc1; part_idx[base + pos] = i1; }
            }
            cnt += total;
        }
        if (lane == 0) {
            part_count[(size_t) row * n_tiles + tile] = cnt;
        }
        if (mask_skip_counter != nullptr && mask_skip) {
            const int skipped = (int) (v0 && !act0) + (int) (v1 && !act1);
            if (skipped > 0 && lane == 0) {
                atomicAdd(mask_skip_counter, (unsigned long long) skipped);
            }
        }
    }
}

// Parallel-prefix merge of the per-tile candidate lists.  The per-task prefix is built with a two-level
// scan (one contiguous range per thread, then a 256-entry exclusive scan in shared memory) instead of the
// serial thread-0 loop over every tile.
static __global__ void li_topk_decode_merge_kernel(
        const float * __restrict__ part_scores,
        const int   * __restrict__ part_idx,
        const int   * __restrict__ part_count,
        const uint32_t * __restrict__ thr_key,
        float * __restrict__ cand_scores,
        int   * __restrict__ cand_idx,
        int   * __restrict__ row_count,
        int   * __restrict__ row_flag,
        int n_tasks, int tile_cap, int top_k, int cap, int cap_cols, int nt) {
    const int row = blockIdx.x;
    if (row >= nt) {
        return;
    }
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;
    __shared__ int wsum[32];
    __shared__ int s_total;

    const int per = (n_tasks + nthreads - 1) / nthreads;
    const int c0 = tid * per;
    const int c1 = (c0 + per < n_tasks) ? (c0 + per) : n_tasks;
    int local = 0;
    for (int c = c0; c < c1; ++c) {
        local += part_count[(size_t) row * n_tasks + c];
    }

    // exclusive block scan of the per-thread sums (warp shfl + warp-sum scan)
    int inc = local;
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up(inc, off);
        if (lane >= off) {
            inc += n;
        }
    }
    if (lane == 31) {
        wsum[warp] = inc;
    }
    __syncthreads();
    if (warp == 0) {
        int wv = lane < nwarps ? wsum[lane] : 0;
        int wi = wv;
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up(wi, off);
            if (lane >= off) {
                wi += n;
            }
        }
        if (lane < nwarps) {
            wsum[lane] = wi;
        }
        if (lane == nwarps - 1) {
            s_total = wi;
        }
    }
    __syncthreads();

    const int total  = s_total;
    const int filled = total < cap ? total : cap;
    int dst0 = (warp == 0 ? 0 : wsum[warp - 1]) + inc - local;
    for (int c = c0; c < c1; ++c) {
        if (dst0 >= filled) {
            break;
        }
        const int n = part_count[(size_t) row * n_tasks + c];
        const int take = (dst0 + n <= filled) ? n : (filled - dst0);
        if (take > 0) {
            const float * ps = part_scores + ((size_t) row * n_tasks + c) * tile_cap;
            const int   * pi = part_idx    + ((size_t) row * n_tasks + c) * tile_cap;
            float * cd = cand_scores + (size_t) row * cap_cols + dst0;
            int   * ci = cand_idx    + (size_t) row * cap_cols + dst0;
            for (int j = 0; j < take; ++j) {
                cd[j] = ps[j];
                ci[j] = pi[j];
            }
        }
        dst0 += n;
    }
    for (int p = filled + tid; p < cap_cols; p += nthreads) {
        cand_scores[(size_t) row * cap_cols + p] = -INFINITY;
    }
    if (tid == 0) {
        const uint32_t thr = thr_key[row];
        const bool thr_is_neginf = (thr == li_topk_ordered(-INFINITY));
        const int flag = (total > cap) ? LI_TOPK_FLAG_OVERFLOW :
                         (thr_is_neginf ? (total < top_k ? LI_TOPK_FLAG_SPECIAL : LI_TOPK_FLAG_VALID)
                                        : (total < top_k ? LI_TOPK_FLAG_UNDERFLOW : LI_TOPK_FLAG_VALID));
        row_count[row] = total;
        row_flag[row]  = flag;
    }
}


static __global__ void li_topk_decode_select_kernel(
        const float * __restrict__ cand_scores,
        const int   * __restrict__ cand_idx,
        int * __restrict__ dst,
        int top_k, int cap_cols, int t0, int nt, int stream,
        size_t dst_nb1, size_t dst_nb3) {
    const int row = blockIdx.x;
    if (row >= nt) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const float * src = cand_scores + (size_t) row * cap_cols;
    const int   * idx = cand_idx    + (size_t) row * cap_cols;

    __shared__ int hist[32][16];
    __shared__ int s_hist[16];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rank;
    __shared__ int wg[32];
    __shared__ int we[32];
    if (tid == 0) {
        s_prefix = 0;
        s_mask   = 0;
        s_rank   = top_k;
    }
    __syncthreads();
    for (int shift = 28; shift >= 0; shift -= 4) {
        int my_sum = 0;
        const uint32_t prefix = s_prefix;
        const uint32_t pmask  = s_mask;
        for (int base = warp * 32; base < cap_cols; base += nwarps * 32) {
            const int col = base + lane;
            bool active = false;
            int mybin = 0;
            if (col < cap_cols) {
                const uint32_t key = li_topk_ordered(src[col]);
                active = (key & pmask) == prefix;
                mybin  = (int) ((key >> shift) & 15);
            }
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const ggml_cuda_thread_mask_t bm = ggml_cuda_ballot(active && mybin == b);
                if (lane == b) {
                    my_sum += ggml_cuda_popc(bm);
                }
            }
        }
        if (lane < 16) {
            hist[warp][lane] = my_sum;
        }
        __syncthreads();
        if (tid < 16) {
            int sum = 0;
            for (int w = 0; w < nwarps; ++w) {
                sum += hist[w][tid];
            }
            s_hist[tid] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            int bin  = 15;
            int rank = s_rank;
            while (bin > 0 && s_hist[bin] < rank) {
                rank -= s_hist[bin--];
            }
            s_prefix = prefix | ((uint32_t) bin << shift);
            s_mask   = pmask | ((uint32_t) 15 << shift);
            s_rank   = rank;
        }
        __syncthreads();
    }
    const uint32_t threshold = s_prefix;
    const int rank = s_rank;
    int * dst_row = (int *) ((char *) dst + (size_t) stream * dst_nb3 + (size_t) (t0 + row) * dst_nb1);
    int g_base = 0;
    int e_base = 0;
    for (int c0 = 0; c0 < cap_cols; c0 += blockDim.x) {
        const int col = c0 + tid;
        int g = 0, e = 0;
        if (col < cap_cols) {
            const uint32_t key = li_topk_ordered(src[col]);
            g = key > threshold ? 1 : 0;
            e = key == threshold ? 1 : 0;
        }
        int wgi = g, wei = e;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vg = __shfl_up(wgi, off);
            const int ve = __shfl_up(wei, off);
            if (lane >= off) {
                wgi += vg;
                wei += ve;
            }
        }
        if (lane == 31) {
            wg[warp] = wgi;
            we[warp] = wei;
        }
        __syncthreads();
        int addg = 0, adde = 0, totg = 0, tote = 0;
        for (int w = 0; w < nwarps; ++w) {
            if (w < warp) {
                addg += wg[w];
                adde += we[w];
            }
            totg += wg[w];
            tote += we[w];
        }
        const int gpos = g_base + addg + wgi - g;
        const int epos = e_base + adde + wei - e;
        const bool sel = g || (e && epos < rank);
        if (sel) {
            dst_row[gpos + (epos < rank ? epos : rank)] = idx[col];
        }
        g_base += totg;
        e_base += tote;
        __syncthreads();
        if (g_base >= (top_k - rank) && e_base >= rank) {
            break;
        }
    }
}

// Decode-width finalizer: VALID rows are already emitted in ascending key order by
// li_topk_decode_select_kernel; a SPECIAL/UNDERFLOW/OVERFLOW row takes special_fill or fallback, whose
// output order groups by score, so sort it ascending here before the graph skips the rows argsort.
// Only the rare non-VALID rows do any work.
static __global__ void li_topk_decode_sort_invalid_kernel(
        int * __restrict__ dst,
        const int * __restrict__ row_flag,
        int top_k, int t0, int nt, int stream,
        size_t dst_nb1, size_t dst_nb3) {
    const int row = blockIdx.x;
    if (row >= nt || row_flag[row] == LI_TOPK_FLAG_VALID) {
        return;
    }
    if (top_k > 4096 || (top_k & (top_k - 1)) != 0) {
        return;   // the graph only skips argsort when top_k is a power of two <= 4096
    }
    int * dst_row = (int *) ((char *) dst + (size_t) stream * dst_nb3 + (size_t) (t0 + row) * dst_nb1);
    __shared__ int s[4096];
    const int tid = threadIdx.x;
    for (int i = tid; i < top_k; i += blockDim.x) {
        s[i] = dst_row[i];
    }
    __syncthreads();
    for (int k = 2; k <= top_k; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < top_k; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool up = (i & k) == 0;
                    if ((s[i] > s[ixj]) == up) {
                        const int t = s[i];
                        s[i] = s[ixj];
                        s[ixj] = t;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < top_k; i += blockDim.x) {
        dst_row[i] = s[i];
    }
}

// phase 4 - map the top-k candidate positions back to key indices.
static __global__ void li_topk_map_kernel(
        const int * __restrict__ cand_pos,
        const int * __restrict__ cand_idx,
        int * __restrict__ dst,
        int top_k, int cap_cols, int nt, int t0, int stream,
        size_t dst_nb1, size_t dst_nb3) {
    const int row = blockIdx.x;
    if (row >= nt) {
        return;
    }
    const int * pos_row = cand_pos + (size_t)row * top_k;
    const int * idx_row = cand_idx + (size_t)row * cap_cols;
    int * dst_row = (int *) ((char *) dst + (size_t)stream*dst_nb3 + (size_t)(t0 + row)*dst_nb1);
    for (int j = threadIdx.x; j < top_k; j += blockDim.x) {
        const int p = pos_row[j];
        dst_row[j] = (p >= 0 && p < cap_cols) ? idx_row[p] : -1;
    }
}

// exact tie fill for rows whose sampled bound was -inf and whose finite-key count is below top_k:
// all finite keys are selected, then the lowest-column -inf keys fill the remaining slots.
static __global__ void li_topk_special_fill_kernel(
        const int * __restrict__ cand_idx,
        const int * __restrict__ row_count,
        const int * __restrict__ row_flag,
        const half * __restrict__ M,
        const int * __restrict__ CP,
        const int * __restrict__ LO,
        const int * __restrict__ HI,
        int * __restrict__ dst,
        int top_k, int cap_cols, int n_kv, int t0, int nt, int stream, int nem3,
        size_t nbm1, size_t nbm3, size_t dst_nb1, size_t dst_nb3) {
    const int row = blockIdx.x;
    if (row >= nt || row_flag[row] != LI_TOPK_FLAG_SPECIAL) {
        return;
    }
    const int tid = threadIdx.x;
    const int count = row_count[row];
    const int need  = top_k - count;
    const int * idx_row = cand_idx + (size_t)row * cap_cols;
    int * dst_row = (int *) ((char *) dst + (size_t)stream*dst_nb3 + (size_t)(t0 + row)*dst_nb1);
    const int gt = t0 + row;
    const half * m_row = CP ? nullptr : (const half *) ((const char *) M + (size_t)gt*nbm1 + (size_t)(stream % nem3)*nbm3);
    const int * cp_row = CP;
    const int lo_vis = CP ? LO[gt] : 0;
    const int hi_vis = CP ? HI[gt] : 0;

    for (int j = tid; j < count; j += blockDim.x) {
        dst_row[j] = idx_row[j];
    }
    if (need <= 0) {
        return;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ int wc[LI_TOPK_THREADS / 32];
    int written = 0;
    for (int col0 = 0; col0 < n_kv; col0 += LI_TOPK_THREADS) {
        const int col = col0 + tid;
        bool neg_inf = false;
        if (col < n_kv) {
            neg_inf = cp_row ? !li_vis(cp_row, lo_vis, hi_vis, col) : (__half2float(m_row[col]) == -INFINITY);
        }
        const ggml_cuda_thread_mask_t bm = ggml_cuda_ballot(neg_inf);
        const int pre = ggml_cuda_popc(bm & ((((ggml_cuda_thread_mask_t) 1) << lane) - 1));
        if (lane == 0) {
            wc[warp] = ggml_cuda_popc(bm);
        }
        __syncthreads();
        int base = 0, total = 0;
        for (int w = 0; w < (int)(blockDim.x / 32); ++w) {
            if (w < warp) base += wc[w];
            total += wc[w];
        }
        if (neg_inf) {
            const int pos = written + base + pre;
            if (pos < need) {
                dst_row[count + pos] = col;
            }
        }
        written += total;
        __syncthreads();
        if (written >= need) {
            break;
        }
    }
}

// phase 5 - exact streaming fallback for failed rows (and the forced-fallback test arm).  Computes
// the same scores on the fly in four radix-select passes plus one ascending-column gather pass.
template <ggml_type TYPE_K>
static __global__ void li_topk_fallback_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        const int   * __restrict__ CP,
        const int   * __restrict__ LO,
        const int   * __restrict__ HI,
        int * __restrict__ dst,
        const int * __restrict__ row_flag,
        int force_all,
        int n_batch, int n_kv, int top_k,
        int t0, int nt, int stream, int nem3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        size_t dst_nb1, size_t dst_nb3) {
    const int row = blockIdx.x;
    if (row >= nt) {
        return;
    }
    if (!force_all) {
        const int flag = row_flag[row];
        if (flag != LI_TOPK_FLAG_UNDERFLOW && flag != LI_TOPK_FLAG_OVERFLOW) {
            return;
        }
    }
    const int tid = threadIdx.x;
    const int gt = t0 + row;
    if (gt >= n_batch) {
        return;
    }

    __shared__ float2 q_s[LI_TOPK_HEAD][LI_TOPK_EMBD_H2];
    __shared__ float  w_s[LI_TOPK_HEAD];
    __shared__ int    hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_rank;
    __shared__ int      wg[LI_TOPK_THREADS / 32];
    __shared__ int      we[LI_TOPK_THREADS / 32];

    for (int i = tid; i < LI_TOPK_HEAD * (LI_TOPK_EMBD/4); i += blockDim.x) {
        const int h  = i / (LI_TOPK_EMBD/4);
        const int c4 = i % (LI_TOPK_EMBD/4);
        const float4 v = *(const float4 *) ((const char *) Q + h*nbq1 + (size_t)gt*nbq2 + (size_t)stream*nbq3 + c4*sizeof(float4));
        q_s[h][2*c4 + 0] = make_float2(v.x, v.y);
        q_s[h][2*c4 + 1] = make_float2(v.z, v.w);
    }
    if (tid < LI_TOPK_HEAD) {
        w_s[tid] = ((const float *) ((const char *) W + (size_t)gt*nbw1 + (size_t)stream*nbw3))[tid];
    }
    if (tid == 0) {
        s_prefix = 0;
        s_mask   = 0;
        s_rank   = top_k;
    }
    __syncthreads();

    const half * m_row = CP ? nullptr : (const half *) ((const char *) M + (size_t)gt*nbm1 + (size_t)(stream % nem3)*nbm3);
    const int * cp_row = CP;
    const int lo_vis = CP ? LO[gt] : 0;
    const int hi_vis = CP ? HI[gt] : 0;

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += blockDim.x) {
            hist[i] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t pmask  = s_mask;
        for (int i_kv = tid; i_kv < n_kv; i_kv += blockDim.x) {
            const float sc = li_score_global_single<TYPE_K>(
                    (const char *) K + (size_t)i_kv*nbk2 + (size_t)stream*nbk3,
                    &q_s[0][0], w_s, m_row, cp_row, lo_vis, hi_vis, i_kv);
            const uint32_t key = li_topk_ordered(sc);
            if ((key & pmask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int bin  = 255;
            int rank = s_rank;
            while (bin > 0 && hist[bin] < rank) {
                rank -= hist[bin--];
            }
            s_prefix = prefix | ((uint32_t) bin << shift);
            s_mask   = pmask | ((uint32_t) 255 << shift);
            s_rank   = rank;
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int rank = s_rank;
    const int greater_need = top_k - rank;
    int * dst_row = (int *) ((char *) dst + (size_t)stream*dst_nb3 + (size_t)gt*dst_nb1);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int g_base = 0;
    int e_base = 0;

    for (int col0 = 0; col0 < n_kv; col0 += blockDim.x) {
        const int col = col0 + tid;
        int g = 0, e = 0;
        if (col < n_kv) {
            const float sc = li_score_global_single<TYPE_K>(
                    (const char *) K + (size_t)col*nbk2 + (size_t)stream*nbk3,
                    &q_s[0][0], w_s, m_row, cp_row, lo_vis, hi_vis, col);
            const uint32_t key = li_topk_ordered(sc);
            g = key > threshold ? 1 : 0;
            e = key == threshold ? 1 : 0;
        }
        int wgi = g, wei = e;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vg = __shfl_up(wgi, off);
            const int ve = __shfl_up(wei, off);
            if (lane >= off) {
                wgi += vg;
                wei += ve;
            }
        }
        if (lane == 31) {
            wg[warp] = wgi;
            we[warp] = wei;
        }
        __syncthreads();
        int addg = 0, adde = 0, totg = 0, tote = 0;
        for (int w = 0; w < (int)(blockDim.x / 32); ++w) {
            if (w < warp) {
                addg += wg[w];
                adde += we[w];
            }
            totg += wg[w];
            tote += we[w];
        }
        const int gpos = g_base + addg + wgi - g;
        const int epos = e_base + adde + wei - e;
        if (g) {
            dst_row[gpos] = col;
        } else if (e && epos < rank) {
            dst_row[greater_need + epos] = col;
        }
        g_base += totg;
        e_base += tote;
        __syncthreads();
        if (g_base >= greater_need && e_base >= rank) {
            break;
        }
    }
}

static const char * li_topk_env_census() {
    const char * e = getenv("LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS");
    return (e != nullptr && e[0] != '\0' && atoi(e) != 0) ? e : nullptr;
}

static bool li_topk_force_fallback() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_INDEXER_TOPK_FALLBACK");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    return v;
}

// WIP STEP 6 bit 1: skip scoring keys whose mask is -INFINITY (causally masked).
static bool li_topk_mask_skip_enabled() {
    const char * e = getenv("LLAMA_NEMOCHONK_INDEXER_MASK_SKIP");
    return e == nullptr || e[0] == '\0' || atoi(e) != 0;
}

// WIP STEP 6 bit 4 (16): block-level K-tile bound from the derived visibility window (no K load or
// dot for a tile no token of the block can see).  Requires the derived mask sources.
static bool li_topk_ktile_bound_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_INDEXER_FILTER_OPT");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return v;
}

// WIP STEP 6 bit 5 (32): dequantise K once per call into a half2 scratch for sample/filter.
static bool li_topk_predequant_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_INDEXER_FILTER_OPT");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return v;
}

struct li_topk_stats {
    int64_t rows = 0;
    int64_t cand_sum = 0;
    int     cand_min = INT_MAX;
    int     cand_max = 0;
    int64_t valid = 0;
    int64_t underflow = 0;
    int64_t overflow = 0;
    int64_t special = 0;
    int64_t forced = 0;
    unsigned long long mask_skipped = 0;
    unsigned long long ktile_skipped = 0;
    unsigned long long ktile_total = 0;
    int ktile_bound = 0;
    int k_half_predequant = 0;
};

static void li_topk_census_report(
        const ggml_tensor * dst, int n_kv, int n_batch, int n_stream, int top_k,
        int n_samp, int sample_stride, int r, int cap, int cap_cols,
        size_t max_rows, bool force_fallback, const li_topk_stats * st) {
    const char * census_env = li_topk_env_census();
    if (census_env == nullptr && !force_fallback) {
        // light non-vacuity line, once per distinct shape
        struct key_t { int n_kv, n_batch, n_stream, top_k, sample_stride, n_samp, r, cap; };
        static key_t seen[16];
        static int n_seen = 0;
        const key_t key = { n_kv, n_batch, n_stream, top_k, sample_stride, n_samp, r, cap };
        for (int i = 0; i < n_seen; ++i) {
            if (memcmp(&seen[i], &key, sizeof(key)) == 0) {
                return;
            }
        }
        if (n_seen < 16) {
            seen[n_seen++] = key;
        }
        const double full_mib = double(n_kv) * double(n_batch) * double(n_stream) * 4.0 / 1048576.0;
        const double red_mib = (double(max_rows) * (double(n_samp) + double(r) + 2.0*double(cap_cols) + double(top_k)) * 4.0) / 1048576.0;
        GGML_LOG_INFO("indexer-topk: n_kv=%d n_tokens=%d streams=%d top_k=%d stride=%d n_samp=%d sample_rank=%d cap=%d "
                "full_score=%.1f MiB candidate_scratch=%.1f MiB avoided=%.1f MiB "
                "(device counts: LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1)\n",
                n_kv, n_batch, n_stream, top_k, sample_stride, n_samp, r, cap,
                full_mib, red_mib, full_mib - red_mib);
        return;
    }

    struct key_t { int n_kv, n_batch, n_stream, top_k, sample_stride, n_samp, r, cap, forced; };
    static key_t seen[16];
    static int n_seen = 0;
    const key_t key = { n_kv, n_batch, n_stream, top_k, sample_stride, n_samp, r, cap, force_fallback ? 1 : 0 };
    for (int i = 0; i < n_seen; ++i) {
        if (memcmp(&seen[i], &key, sizeof(key)) == 0) {
            return;
        }
    }
    if (n_seen < 16) {
        seen[n_seen++] = key;
    }
    const double full_mib = double(n_kv) * double(n_batch) * double(n_stream) * 4.0 / 1048576.0;
    const double red_mib = (double(max_rows) * (double(n_samp) + double(r) + 2.0*double(cap_cols) + double(top_k)) * 4.0) / 1048576.0;
    const double cm_mean = st->rows > 0 ? double(st->cand_sum) / double(st->rows) : 0.0;
    GGML_LOG_INFO("indexer-topk census: n_kv=%d n_tokens=%d streams=%d top_k=%d stride=%d n_samp=%d sample_rank=%d "
            "cap=%d cap_cols=%d stats_available=%d\n",
            n_kv, n_batch, n_stream, top_k, sample_stride, n_samp, r, cap, cap_cols, (st != nullptr && st->rows > 0) ? 1 : 0);
    const unsigned long long total_pairs = (unsigned long long) n_kv * (unsigned long long) n_batch * (unsigned long long) n_stream;
    const unsigned long long skipped_pairs = st ? st->mask_skipped : 0ULL;
    const double skip_pct = total_pairs > 0 ? 100.0 * double(skipped_pairs) / double(total_pairs) : 0.0;
    GGML_LOG_INFO("indexer-topk census: rows=%lld cand_mean=%.1f cand_min=%d cand_max=%d valid=%lld underflow=%lld "
            "overflow=%lld special=%lld forced=%lld full_score=%.1f MiB candidate_scratch=%.1f MiB avoided=%.1f MiB "
            "mask_skipped=%llu (%.1f%% of key scores)\n",
            (long long)(st ? st->rows : 0), cm_mean,
            (st && st->cand_min != INT_MAX) ? st->cand_min : 0, st ? st->cand_max : 0,
            (long long)(st ? st->valid : 0), (long long)(st ? st->underflow : 0),
            (long long)(st ? st->overflow : 0), (long long)(st ? st->special : 0),
            (long long)(st ? st->forced : 0),
            full_mib, red_mib, full_mib - red_mib,
            skipped_pairs, skip_pct);
    if (st != nullptr && (st->ktile_bound || st->k_half_predequant)) {
        const double tile_pct = st->ktile_total > 0 ? 100.0 * double(st->ktile_skipped) / double(st->ktile_total) : 0.0;
        GGML_LOG_INFO("indexer-topk census: filter_opt ktile_bound=%d k_tile_skipped=%llu/%llu (%.1f%% of block k-tiles) k_half_predequant=%d\n",
                st->ktile_bound, st->ktile_skipped, st->ktile_total, tile_pct, st->k_half_predequant);
    }
    (void) dst;
}

template <ggml_type TYPE_K>
static void li_topk_launch_typed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    const ggml_tensor * cp_t = dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_CELL_POS];
    const ggml_tensor * lo_t = dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_LO];
    const ggml_tensor * hi_t = dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_HI];
    const bool derived = cp_t != nullptr;
    cudaStream_t stream = ctx.stream();
    // The census arms synchronise the stream and copy device counters to the host.  A captured
    // decode graph refuses both ("operation not permitted when stream is capturing"), and the
    // decode-width fused op now also runs inside a captured decode graph, so skip the host-side
    // census under capture (the config line still prints, with stats_available=0).
    const bool census_capturing = ctx.capturing;
    ggml_cuda_pool & pool = ctx.pool();

    const int top_k = ggml_get_op_params_i32(dst, 0);
    const int sample_stride_cfg = ggml_get_op_params_i32(dst, 1);
    const int sample_margin_cfg = ggml_get_op_params_i32(dst, 2);
    const int cap_cfg = ggml_get_op_params_i32(dst, 3);

    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];
    const int nem3     = derived ? 1 : (int) m->ne[3];
    if (derived) {
        GGML_ASSERT(lo_t != nullptr && hi_t != nullptr);
        GGML_ASSERT(q->ne[3] == 1 && k->ne[3] == 1);
        GGML_ASSERT(cp_t->ne[0] == n_kv && cp_t->ne[1] == 1);
        GGML_ASSERT(lo_t->ne[0] == n_batch && lo_t->ne[1] == 1);
        GGML_ASSERT(hi_t->ne[0] == n_batch && hi_t->ne[1] == 1);
    }

    const int S = sample_stride_cfg > 0 ? sample_stride_cfg : 16;
    const int base_r = (top_k + S - 1) / S;
    const int margin = sample_margin_cfg > 0 ? sample_margin_cfg : std::max(8, base_r);
    const int n_samp = (n_kv + S - 1) / S;
    int r = base_r + margin;
    if (r > n_samp) r = n_samp;
    if (r < 1) r = 1;
    int cap = cap_cfg > 0 ? std::min(n_kv, cap_cfg) : std::min(n_kv, 3 * top_k);
    if (cap > n_kv) cap = n_kv;
    const int cap_cols = std::max(cap, top_k);
    const int chunk_t = std::min(n_batch, LI_TOPK_CHUNK_ROWS);
    const int max_rows = chunk_t;
    const bool force_fallback = li_topk_force_fallback();
    const bool census = li_topk_env_census() != nullptr && !census_capturing;
    const bool mask_skip = li_topk_mask_skip_enabled();
    // Decode width (<= 7 token rows; at 8 the dense reference takes the tile arithmetic instead of vec):
    // one task per 64-key tile, warp-cooperative score arithmetic matching lightning_indexer_kernel_vec,
    // and a parallel merge over the per-tile candidate lists.
    const bool decode_chunked = n_batch <= LI_TOPK_DECODE_MAX_TOKENS;
    const bool ktile_bound = derived && li_topk_ktile_bound_enabled() && !decode_chunked;
    const bool k_half_predequant = derived && li_topk_predequant_enabled() && (TYPE_K != GGML_TYPE_F16) && !decode_chunked;
    const int d_chunk_keys = LI_TOPK_KV_TILE;
    const int d_chunk_cap  = LI_TOPK_KV_TILE;
    const int d_n_chunks   = (n_kv + LI_TOPK_KV_TILE - 1) / LI_TOPK_KV_TILE;

    ggml_cuda_pool_alloc<float>    sample_scores_alloc(pool, (size_t)max_rows * n_samp);
    ggml_cuda_pool_alloc<int>      sample_idx_alloc(pool, (size_t)max_rows * r);
    ggml_cuda_pool_alloc<uint32_t> thr_alloc(pool, max_rows);
    ggml_cuda_pool_alloc<float>    cand_scores_alloc(pool, (size_t)max_rows * cap_cols);
    ggml_cuda_pool_alloc<int>      cand_idx_alloc(pool, (size_t)max_rows * cap_cols);
    ggml_cuda_pool_alloc<int>      cand_pos_alloc(pool, (size_t)max_rows * top_k);
    ggml_cuda_pool_alloc<int>      row_count_alloc(pool, max_rows);
    ggml_cuda_pool_alloc<int>      row_flag_alloc(pool, max_rows);
    ggml_cuda_pool_alloc<unsigned long long> mask_skip_alloc(pool, 1);
    ggml_cuda_pool_alloc<unsigned long long> ktile_skip_alloc(pool, 1);
    ggml_cuda_pool_alloc<half2> k_half_alloc(pool);
    ggml_cuda_pool_alloc<float> part_scores_alloc(pool);
    ggml_cuda_pool_alloc<int>   part_idx_alloc(pool);
    ggml_cuda_pool_alloc<int>   part_count_alloc(pool);
    if (k_half_predequant) {
        k_half_alloc.alloc((size_t) n_kv * LI_TOPK_EMBD_H2);
    }
    if (decode_chunked) {
        part_scores_alloc.alloc((size_t) max_rows * d_n_chunks * d_chunk_cap);
        part_idx_alloc.alloc((size_t) max_rows * d_n_chunks * d_chunk_cap);
        part_count_alloc.alloc((size_t) max_rows * d_n_chunks);
    }

    float    * sample_scores = sample_scores_alloc.get();
    int      * sample_idx    = sample_idx_alloc.get();
    uint32_t * thr_key       = thr_alloc.get();
    float    * cand_scores   = cand_scores_alloc.get();
    int      * cand_idx      = cand_idx_alloc.get();
    int      * cand_pos      = cand_pos_alloc.get();
    int      * row_count     = row_count_alloc.get();
    int      * row_flag      = row_flag_alloc.get();
    unsigned long long * mask_skip_counter = census ? mask_skip_alloc.get() : nullptr;
    unsigned long long * ktile_skip_counter = (census && ktile_bound) ? ktile_skip_alloc.get() : nullptr;
    half2 * k_half = k_half_predequant ? k_half_alloc.get() : nullptr;
    float * part_scores = decode_chunked ? part_scores_alloc.get() : nullptr;
    int   * part_idx    = decode_chunked ? part_idx_alloc.get() : nullptr;
    int   * part_count  = decode_chunked ? part_count_alloc.get() : nullptr;
    if (census) {
        CUDA_CHECK(cudaMemsetAsync(mask_skip_counter, 0, sizeof(unsigned long long), stream));
        if (ktile_skip_counter != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(ktile_skip_counter, 0, sizeof(unsigned long long), stream));
        }
    }

    const float * q_d = (const float *) q->data;
    const char  * k_d = (const char  *) k->data;
    const float * w_d = (const float *) w->data;
    const half  * m_d = derived ? nullptr : (const half  *) m->data;
    const int   * cp_d = derived ? (const int *) cp_t->data : nullptr;
    const int   * lo_d = derived ? (const int *) lo_t->data : nullptr;
    const int   * hi_d = derived ? (const int *) hi_t->data : nullptr;
    const size_t  m_nb1 = derived ? 0 : m->nb[1];
    const size_t  m_nb3 = derived ? 0 : m->nb[3];
    int         * dst_d = (int *) dst->data;

    li_topk_stats stats;
    stats.ktile_bound = ktile_bound ? 1 : 0;
    stats.k_half_predequant = k_half_predequant ? 1 : 0;

    if (k_half_predequant) {
        const dim3 tgrid_pdq((n_kv + LI_TOPK_WARPS - 1) / LI_TOPK_WARPS, 1, 1);
        li_topk_predequant_kernel<TYPE_K><<<tgrid_pdq, 256, 0, stream>>>(
                k_d, k_half, n_kv, k->nb[2], k->nb[3], 0);
        CUDA_CHECK(cudaGetLastError());
    }

    for (int s = 0; s < n_stream; ++s) {
        for (int t0 = 0; t0 < n_batch; t0 += chunk_t) {
            const int nt = std::min(chunk_t, n_batch - t0);
            const dim3 tgrid((nt + LI_TOPK_TOKENS - 1) / LI_TOPK_TOKENS, 1, 1);
            if (ktile_bound) {
                stats.ktile_total += (unsigned long long) ((nt + LI_TOPK_TOKENS - 1) / LI_TOPK_TOKENS) *
                                     (unsigned long long) ((n_kv + LI_TOPK_KV_TILE - 1) / LI_TOPK_KV_TILE);
            }

            if (force_fallback && decode_chunked) {
                // The forced-fallback arm skips the merge kernel that writes row_flag; mark the
                // rows with an unknown (non-VALID, non-SPECIAL) flag so special_fill declines and
                // the decode sort_invalid kernel still orders the fallback output ascending.
                CUDA_CHECK(cudaMemsetAsync(row_flag, 0xFF, (size_t) nt * sizeof(int), stream));
            }

            if (!force_fallback) {
                if (decode_chunked) {
                    const int n_samp_tiles = (n_samp + 64 - 1) / 64;
                    li_topk_decode_sample_kernel<TYPE_K><<<dim3(n_samp_tiles, nt, 1), dim3(32, 8), 0, stream>>>(
                            q_d, k_d, w_d, m_d, cp_d, lo_d, hi_d, sample_scores,
                            n_batch, n_kv, n_samp, S, t0, nt, s, nem3,
                            q->nb[1], q->nb[2], q->nb[3],
                            k->nb[2], k->nb[3],
                            w->nb[1], w->nb[3],
                            m_nb1, m_nb3);
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    li_topk_sample_kernel<TYPE_K><<<tgrid, dim3(32, LI_TOPK_WARPS), 0, stream>>>(
                            q_d, k_d, k_half, w_d, m_d, cp_d, lo_d, hi_d, sample_scores,
                            n_batch, n_kv, n_samp, S, t0, nt, s, nem3,
                            q->nb[1], q->nb[2], q->nb[3],
                            k->nb[2], k->nb[3],
                            w->nb[1], w->nb[3],
                            m_nb1, m_nb3);
                    CUDA_CHECK(cudaGetLastError());
                }

                {
                    const int use_idx = (r < n_samp) ? 1 : 0;
                    if (use_idx) {
                        ggml_cuda_op_top_k_f32_radix(pool, sample_scores, sample_idx, n_samp, nt, r, stream);
                    }
                    li_topk_threshold_kernel<<<nt, 256, 0, stream>>>(
                            sample_scores, sample_idx, thr_key, r, n_samp, use_idx);
                    CUDA_CHECK(cudaGetLastError());
                }

                if (decode_chunked) {
                    li_topk_decode_filter_kernel<TYPE_K><<<dim3(d_n_chunks, nt, 1), dim3(32, 8), 0, stream>>>(
                            q_d, k_d, w_d, m_d, cp_d, lo_d, hi_d, thr_key,
                            part_scores, part_idx, part_count,
                            mask_skip ? 1 : 0, mask_skip_counter,
                            n_batch, n_kv, t0, nt, s, nem3,
                            d_n_chunks, d_chunk_cap,
                            q->nb[1], q->nb[2], q->nb[3],
                            k->nb[2], k->nb[3],
                            w->nb[1], w->nb[3],
                            m_nb1, m_nb3);
                    CUDA_CHECK(cudaGetLastError());

                    li_topk_decode_merge_kernel<<<nt, 1024, 0, stream>>>(
                            part_scores, part_idx, part_count, thr_key,
                            cand_scores, cand_idx, row_count, row_flag,
                            d_n_chunks, d_chunk_cap, top_k, cap, cap_cols, nt);
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    li_topk_filter_kernel<TYPE_K><<<tgrid, dim3(32, LI_TOPK_WARPS), 0, stream>>>(
                            q_d, k_d, k_half, w_d, m_d, cp_d, lo_d, hi_d, thr_key, cand_scores, cand_idx, row_count, row_flag,
                            mask_skip ? 1 : 0, ktile_bound ? 1 : 0, mask_skip_counter, ktile_skip_counter,
                            n_batch, n_kv, top_k, cap, cap_cols, t0, nt, s, nem3,
                            q->nb[1], q->nb[2], q->nb[3],
                            k->nb[2], k->nb[3],
                            w->nb[1], w->nb[3],
                            m_nb1, m_nb3);
                    CUDA_CHECK(cudaGetLastError());
                }

                if (decode_chunked) {
                    li_topk_decode_select_kernel<<<nt, 1024, 0, stream>>>(
                            cand_scores, cand_idx, dst_d, top_k, cap_cols, t0, nt, s,
                            dst->nb[1], dst->nb[3]);
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    ggml_cuda_op_top_k_f32_radix(pool, cand_scores, cand_pos, cap_cols, nt, top_k, stream);

                    li_topk_map_kernel<<<nt, 256, 0, stream>>>(
                            cand_pos, cand_idx, dst_d, top_k, cap_cols, nt, t0, s, dst->nb[1], dst->nb[3]);
                    CUDA_CHECK(cudaGetLastError());
                }

                li_topk_special_fill_kernel<<<nt, 256, 0, stream>>>(
                        cand_idx, row_count, row_flag, m_d, cp_d, lo_d, hi_d, dst_d,
                        top_k, cap_cols, n_kv, t0, nt, s, nem3,
                        m_nb1, m_nb3, dst->nb[1], dst->nb[3]);
                CUDA_CHECK(cudaGetLastError());
            }

            li_topk_fallback_kernel<TYPE_K><<<nt, 256, 0, stream>>>(
                    q_d, k_d, w_d, m_d, cp_d, lo_d, hi_d, dst_d, row_flag, force_fallback ? 1 : 0,
                    n_batch, n_kv, top_k, t0, nt, s, nem3,
                    q->nb[1], q->nb[2], q->nb[3],
                    k->nb[2], k->nb[3],
                    w->nb[1], w->nb[3],
                    m_nb1, m_nb3,
                    dst->nb[1], dst->nb[3]);
            CUDA_CHECK(cudaGetLastError());
            if (decode_chunked) {
                li_topk_decode_sort_invalid_kernel<<<nt, 1024, 0, stream>>>(
                        dst_d, row_flag, top_k, t0, nt, s, dst->nb[1], dst->nb[3]);
                CUDA_CHECK(cudaGetLastError());
            }

            if (census) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                stats.rows += nt;
                if (force_fallback) {
                    stats.forced += nt;
                } else {
                    std::vector<int> hcnt(nt), hflg(nt);
                    CUDA_CHECK(cudaMemcpy(hcnt.data(), row_count, (size_t)nt * sizeof(int), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(hflg.data(), row_flag, (size_t)nt * sizeof(int), cudaMemcpyDeviceToHost));
                    static const bool dbg_rows = [] {
                        const char * e = getenv("LLAMA_NEMOCHONK_INDEXER_TOPK_DEBUG");
                        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
                    }();
                    static int dbg_printed = 0;
                    for (int i = 0; i < nt; ++i) {
                        stats.cand_sum += hcnt[i];
                        if (hcnt[i] < stats.cand_min) stats.cand_min = hcnt[i];
                        if (hcnt[i] > stats.cand_max) stats.cand_max = hcnt[i];
                        switch (hflg[i]) {
                            case LI_TOPK_FLAG_VALID:     stats.valid++; break;
                            case LI_TOPK_FLAG_UNDERFLOW:
                                stats.underflow++;
                                if (dbg_rows && dbg_printed < 24) {
                                    dbg_printed++;
                                    fprintf(stderr, "li-debug underflow token=%d count=%d t0=%d nt=%d n_kv=%d s=%d\n",
                                            t0 + i, hcnt[i], t0, nt, n_kv, s);
                                }
                                break;
                            case LI_TOPK_FLAG_OVERFLOW:
                                stats.overflow++;
                                if (dbg_rows && dbg_printed < 24) {
                                    dbg_printed++;
                                    fprintf(stderr, "li-debug overflow token=%d count=%d t0=%d nt=%d n_kv=%d s=%d\n",
                                            t0 + i, hcnt[i], t0, nt, n_kv, s);
                                }
                                break;
                            case LI_TOPK_FLAG_SPECIAL:   stats.special++; break;
                            default: break;
                        }
                    }
                }
            }
        }
    }

    if (census) {
        unsigned long long h_skip = 0;
        CUDA_CHECK(cudaMemcpy(&h_skip, mask_skip_counter, sizeof(h_skip), cudaMemcpyDeviceToHost));
        stats.mask_skipped = h_skip;
        if (ktile_skip_counter != nullptr) {
            unsigned long long h_ktile = 0;
            CUDA_CHECK(cudaMemcpy(&h_ktile, ktile_skip_counter, sizeof(h_ktile), cudaMemcpyDeviceToHost));
            stats.ktile_skipped = h_ktile;
        }
    }

    li_topk_census_report(dst, n_kv, n_batch, n_stream, top_k, n_samp, S, r, cap, cap_cols,
            max_rows, force_fallback, census ? &stats : nullptr);
}

void ggml_cuda_lightning_indexer_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];

    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(k->ne[0] == LI_TOPK_EMBD);
    GGML_ASSERT(q->ne[1] == LI_TOPK_HEAD);

    switch (k->type) {
        case GGML_TYPE_F16:    li_topk_launch_typed<GGML_TYPE_F16   >(ctx, dst); break;
        case GGML_TYPE_Q4_0:   li_topk_launch_typed<GGML_TYPE_Q4_0  >(ctx, dst); break;
        case GGML_TYPE_Q4_1:   li_topk_launch_typed<GGML_TYPE_Q4_1  >(ctx, dst); break;
        case GGML_TYPE_Q5_0:   li_topk_launch_typed<GGML_TYPE_Q5_0  >(ctx, dst); break;
        case GGML_TYPE_Q5_1:   li_topk_launch_typed<GGML_TYPE_Q5_1  >(ctx, dst); break;
        case GGML_TYPE_Q8_0:   li_topk_launch_typed<GGML_TYPE_Q8_0  >(ctx, dst); break;
        case GGML_TYPE_F8_E4M3:li_topk_launch_typed<GGML_TYPE_F8_E4M3>(ctx, dst); break;
        case GGML_TYPE_BF16:   li_topk_launch_typed<GGML_TYPE_BF16  >(ctx, dst); break;
        case GGML_TYPE_F32:    li_topk_launch_typed<GGML_TYPE_F32   >(ctx, dst); break;
        default: GGML_ABORT("lightning_indexer_top_k: unsupported key type");
    }
}

bool ggml_cuda_lightning_indexer_topk_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    const ggml_tensor * cp = dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_CELL_POS];
    const ggml_tensor * lo = dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_LO];
    const ggml_tensor * hi = dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_HI];
    const bool derived = cp != nullptr;
    if (dst->src[0] == nullptr || dst->src[1] == nullptr || dst->src[2] == nullptr ||
            (dst->src[3] == nullptr && !derived)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32) {
        return false;
    }
    if (!derived && m->type != GGML_TYPE_F16) {
        return false;
    }
    if (q->ne[0] != LI_TOPK_EMBD || q->ne[1] != LI_TOPK_HEAD || k->ne[0] != LI_TOPK_EMBD || k->ne[1] != 1) {
        return false;
    }
    if (q->ne[2] < 1 || q->ne[2] > INT_MAX || q->ne[3] < 1 || q->ne[3] > INT_MAX ||
            k->ne[2] < 1 || k->ne[2] > INT_MAX ||
            (!derived && (m->ne[3] < 1 || q->ne[3] % m->ne[3] != 0))) {
        return false;
    }
    if (q->ne[3] != k->ne[3] || q->ne[3] != w->ne[3] ||
            w->ne[0] != LI_TOPK_HEAD || w->ne[1] != q->ne[2] || w->ne[2] != 1) {
        return false;
    }
    if (derived) {
        if (lo == nullptr || hi == nullptr || dst->src[3] != nullptr) {
            return false;
        }
        if (q->ne[3] != 1 || k->ne[3] != 1) {
            return false;
        }
        if (cp->type != GGML_TYPE_I32 || lo->type != GGML_TYPE_I32 || hi->type != GGML_TYPE_I32) {
            return false;
        }
        if (cp->ne[0] != k->ne[2] || cp->ne[1] != 1 || cp->nb[0] != sizeof(int) ||
                lo->ne[0] != q->ne[2] || lo->ne[1] != 1 || lo->nb[0] != sizeof(int) ||
                hi->ne[0] != q->ne[2] || hi->ne[1] != 1 || hi->nb[0] != sizeof(int)) {
            return false;
        }
    } else {
        if (m->ne[0] != k->ne[2] || m->ne[1] != q->ne[2] || m->ne[2] != 1) {
            return false;
        }
        if (m->nb[0] != sizeof(half)) {
            return false;
        }
    }
    const int top_k = ggml_get_op_params_i32(dst, 0);
    if (top_k <= 0 || top_k > k->ne[2]) {
        return false;
    }
    if (dst->ne[0] != top_k || dst->ne[1] != q->ne[2] || dst->ne[2] != 1 || dst->ne[3] != q->ne[3]) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) ||
            k->nb[0] != (size_t) ggml_type_size(k->type) || dst->nb[0] != sizeof(int)) {
        return false;
    }
    switch (k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}

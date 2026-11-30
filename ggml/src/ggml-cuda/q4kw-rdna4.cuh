#pragma once

// RDNA4 (gfx1201) layout-preserving Q4_K/Q5_K/Q6_K prefill (default ON; kill switch GGML_CUDA_Q4KW=0;
// A/B kills: GGML_CUDA_Q4KW_GLU=0, GGML_CUDA_Q4KW_MULTI=0; census GGML_CUDA_Q4KW_CENSUS=1).
// RDNA3/RDNA3.5 (gfx11) has the Q4_K prefill-only port of the same Path B kernels, opt-in default OFF
// (GGML_CUDA_Q4KW=1 enables it; =0 keeps it off; RDNA4 stays default ON).
// Serves T > 32 with the narrow-width performance guard in ggml_cuda_q4kw_should_use: FP16 WMMA prefill
// and fused SwiGLU/multi-projection prefill reading the original
// block_q4_K / block_q5_K / block_q6_K weight layout directly, with dequantisation into WMMA fragments
// on the fly.  On gfx11 only the Q4_K kernels are instantiated (Q5_K/Q6_K are RDNA4-only breadth).  No weight repack, no decode change: T <= 32 stays on the stock MMVQ/few-row path
// (bit-identical decode).
//
// Q8_0 and IQ4_XS are deliberately NOT included on this path: on gfx1201 the stock prefill paths for
// these types are already faster than this FP16-WMMA family -- Q8_0 exact MMB i8 and IQ4_XS MMQ both
// measure ~98 TFLOPS at the 27B FFN prefill shape (m=17408,n=512,k=5120) where Q4KW reaches
// 83.8 / 81.2 TFLOPS, i.e. the family loses 15-21 %.  Model-level the Q8_0-only Qwen3.8 run drops pp512
// 1804 -> 1491 t/s (-17 %) and enabling them on UD-Q4_K_M/UD-Q4_K_XL cuts the Q4_K/Q5_K/Q6_K arm's
// +8-11 % prefill gain down to +0.7-5.6 %.  Q8_0's stock path is also exact (prefill KLD 0.000000/100 %).
// Do not re-add them without first measuring the stock per-type throughput; beating it would need an
// INT8-WMMA/exact family, not this FP16-WMMA path.
//
// The remaining types were screened the same way (stock TFLOPS at the 27B FFN prefill shape up/down,
// n=512): IQ4_NL 99.6/99.1, Q4_0 98.2/95.1, Q5_0 93.6/93.5, IQ3_S 89.1/86.6 -- all at or near this
// FP16-WMMA family's ~95/90 maximum and served by existing exact default-on RDNA4 paths, so they are not
// carried either.  Q3_K is slower (68.4/66.8) but appears on only 7/3 partial tensors in UD-Q4_K_M/
// UD-Q4_K_XL with no pure local model, so it is not carried.  Do not add those loaders without new
// measurements.  Records: archive/work/q4kw-rdna4-general/README.md.

#include "common.cuh"
#include "mmq-few.cuh"

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <set>
#include <string>

#if defined(GGML_USE_HIP)

struct alignas(16) f16_tile {
    int4 h[16][32];
};

static __device__ __forceinline__ void q4kw_unpack_sc_m(const int4 hdr, uint32_t & sc0, uint32_t & sc1, uint32_t & m0, uint32_t & m1) {
    const uint32_t u0 = (uint32_t) hdr.y;
    const uint32_t u1 = (uint32_t) hdr.z;
    const uint32_t u2 = (uint32_t) hdr.w;
    sc0 = u0 & 0x3F3F3F3Fu;
    m0  = u1 & 0x3F3F3F3Fu;
    sc1 = (u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u);
    m1  = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u);
}

template <int QT> struct q4kw_block_t;
template <> struct q4kw_block_t<0> { using type = block_q4_K; };
template <> struct q4kw_block_t<1> { using type = block_q5_K; };
template <> struct q4kw_block_t<2> { using type = block_q6_K; };

// Path B (layout-preserving prefill): read one lane's (row_in = lane & 15, half = lane >> 4) 16 bytes from
// a 32-byte qs/qh group in the byte arrangement the WMMA fragments expect.
static __device__ __forceinline__ int4 q4kw_load_group32(const uint8_t * __restrict__ base, int lane) {
    const int half = lane >> 4;
    const int2 lo = *(const int2 *) (base + half * 8);
    const int2 hi = *(const int2 *) (base + 16 + half * 8);
    return make_int4(lo.x, lo.y, hi.x, hi.y);
}
static __device__ __forceinline__ int4 q4kw_load_qs(const block_q4_K * __restrict__ b, int p, int lane) {
    return q4kw_load_group32(b->qs + 32 * p, lane);
}
static __device__ __forceinline__ int4 q4kw_load_qs(const block_q5_K * __restrict__ b, int p, int lane) {
    return q4kw_load_group32(b->qs + 32 * p, lane);
}
static __device__ __forceinline__ int4 q4kw_load_qh(const block_q4_K *, int) {
    return make_int4(0, 0, 0, 0);
}
static __device__ __forceinline__ int4 q4kw_load_qh(const block_q5_K * __restrict__ b, int lane) {
    return q4kw_load_group32(b->qh, lane);
}

static __global__ void k_f32_to_f16_tile(
        const float * __restrict__ x,
        f16_tile    * __restrict__ out,
        int ncols, int nunits, int64_t s11) {
    const int cg      = blockIdx.x;
    const int iu      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int tok     = tid >> 4;
    const int kc      = tid & 15;
    const int abs_tok = cg * 16 + tok;
    f16_tile * dst = out + int64_t(cg) * nunits + iu;
    if (abs_tok < ncols) {
        const float * xp = x + int64_t(abs_tok) * s11 + iu * 256 + kc * 16;
        __half2 h0[4], h1[4];
        if (((uintptr_t) xp & 15u) == 0u) {
            const float4 * x4 = (const float4 *) xp;
            float4 a = x4[0], b = x4[1], c = x4[2], d = x4[3];
            h0[0] = __floats2half2_rn(a.x, a.y); h0[1] = __floats2half2_rn(a.z, a.w);
            h0[2] = __floats2half2_rn(b.x, b.y); h0[3] = __floats2half2_rn(b.z, b.w);
            h1[0] = __floats2half2_rn(c.x, c.y); h1[1] = __floats2half2_rn(c.z, c.w);
            h1[2] = __floats2half2_rn(d.x, d.y); h1[3] = __floats2half2_rn(d.z, d.w);
        } else {
            h0[0] = __floats2half2_rn(xp[0],  xp[1]);  h0[1] = __floats2half2_rn(xp[2],  xp[3]);
            h0[2] = __floats2half2_rn(xp[4],  xp[5]);  h0[3] = __floats2half2_rn(xp[6],  xp[7]);
            h1[0] = __floats2half2_rn(xp[8],  xp[9]);  h1[1] = __floats2half2_rn(xp[10], xp[11]);
            h1[2] = __floats2half2_rn(xp[12], xp[13]); h1[3] = __floats2half2_rn(xp[14], xp[15]);
        }
        dst->h[kc][tok]      = *(int4 *) h0;
        dst->h[kc][16 + tok] = *(int4 *) h1;
    } else {
        dst->h[kc][tok]      = make_int4(0, 0, 0, 0);
        dst->h[kc][16 + tok] = make_int4(0, 0, 0, 0);
    }
}

using q4kw_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using q4kw_i32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using q4kw_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
using q4kw_f16x8_t = __attribute__((ext_vector_type(8))) _Float16;
using q4kw_f16x16_t = __attribute__((ext_vector_type(16))) _Float16;
using q4kw_f32x8_t = __attribute__((ext_vector_type(8))) float;

#if defined(RDNA4)
static __device__ __forceinline__ q4kw_f16x8_t q4kw_dequant8_f16_raw(uint32_t q_lo, uint32_t q_hi, __half2 sc2, __half2 mn2) {
    const __half2 h1024 = __float2half2_rn(-1024.0f);
    uint32_t p0 = __builtin_amdgcn_perm(0x00000064u, q_lo, 0x04010400u);
    uint32_t p1 = __builtin_amdgcn_perm(0x00000064u, q_lo, 0x04030402u);
    uint32_t p2 = __builtin_amdgcn_perm(0x00000064u, q_hi, 0x04010400u);
    uint32_t p3 = __builtin_amdgcn_perm(0x00000064u, q_hi, 0x04030402u);
    __half2 out[4];
    out[0] = __hfma2(__hadd2(*(__half2 *) &p0, h1024), sc2, mn2);
    out[1] = __hfma2(__hadd2(*(__half2 *) &p1, h1024), sc2, mn2);
    out[2] = __hfma2(__hadd2(*(__half2 *) &p2, h1024), sc2, mn2);
    out[3] = __hfma2(__hadd2(*(__half2 *) &p3, h1024), sc2, mn2);
    return *(q4kw_f16x8_t *) out;
}

// Dequantise 8 weight values from two 4-byte qs words (q0,q1) plus, for Q5_K (QT==1), two 4-byte qh words
// (h0,h1) whose `bit` supplies the 5th bit.  hi_nib selects the high 4-bit nibble (Q4_K/Q5_K sub-block s1).
template <int QT>
static __device__ __forceinline__ q4kw_f16x8_t q4kw_dequant_qs8(
        uint32_t q0, uint32_t q1, uint32_t h0, uint32_t h1,
        int bit, int hi_nib, __half2 sc2, __half2 mn2) {
    if (hi_nib) { q0 = (q0 >> 4) & 0x0F0F0F0Fu; q1 = (q1 >> 4) & 0x0F0F0F0Fu; }
    else        { q0 &= 0x0F0F0F0Fu; q1 &= 0x0F0F0F0Fu; }
    if (QT == 1) {
        q0 |= (((h0 >> bit) & 0x01010101u) << 4);
        q1 |= (((h1 >> bit) & 0x01010101u) << 4);
    }
    return q4kw_dequant8_f16_raw(q0, q1, sc2, mn2);
}

#endif // defined(RDNA4)

#if defined(RDNA3)
// gfx11 (RDNA3 / RDNA3.5) prefill-only Q4_K arm: the same layout-preserving Path B arithmetic, using
// the first-generation WMMA fragment layout (16 halfs per lane; the two lane halves mirror the row).
#define Q4KW_TOK(v, half) (2 * (v) + (half))
static __device__ __forceinline__ q4kw_f16x8_t q4kw_dequant8_f16(uint32_t q_lo, uint32_t q_hi, __half2 sc2, __half2 mn2) {
    const __half2 h1024 = __float2half2_rn(-1024.0f);
    const uint32_t m_lo = q_lo & 0x0F0F0F0Fu;
    const uint32_t m_hi = q_hi & 0x0F0F0F0Fu;
    uint32_t p0 = __builtin_amdgcn_perm(0x00000064u, m_lo, 0x04010400u);
    uint32_t p1 = __builtin_amdgcn_perm(0x00000064u, m_lo, 0x04030402u);
    uint32_t p2 = __builtin_amdgcn_perm(0x00000064u, m_hi, 0x04010400u);
    uint32_t p3 = __builtin_amdgcn_perm(0x00000064u, m_hi, 0x04030402u);
    __half2 out[4];
    out[0] = __hfma2(__hadd2(*(__half2 *) &p0, h1024), sc2, mn2);
    out[1] = __hfma2(__hadd2(*(__half2 *) &p1, h1024), sc2, mn2);
    out[2] = __hfma2(__hadd2(*(__half2 *) &p2, h1024), sc2, mn2);
    out[3] = __hfma2(__hadd2(*(__half2 *) &p3, h1024), sc2, mn2);
    return *(q4kw_f16x8_t *) out;
}
static __device__ __forceinline__ q4kw_f16x16_t q4kw_dequant16_f16(const int4 w, const bool high, __half2 sc2, __half2 mn2) {
    uint32_t q0 = (uint32_t) w.x, q1 = (uint32_t) w.y, q2 = (uint32_t) w.z, q3 = (uint32_t) w.w;
    if (high) { q0 >>= 4; q1 >>= 4; q2 >>= 4; q3 >>= 4; }
    const q4kw_f16x8_t lo = q4kw_dequant8_f16(q0, q1, sc2, mn2);
    const q4kw_f16x8_t hi = q4kw_dequant8_f16(q2, q3, sc2, mn2);
    union { q4kw_f16x8_t h[2]; q4kw_f16x16_t v; } u;
    u.h[0] = lo; u.h[1] = hi;
    return u.v;
}
static __device__ __forceinline__ q4kw_f16x16_t q4kw_pair_i4_f16(const int4 a, const int4 b) {
    union { int4 i[2]; q4kw_f16x16_t v; } u;
    u.i[0] = a; u.i[1] = b;
    return u.v;
}
typedef q4kw_f16x16_t q4kw_f16_frag_t;
static __device__ __forceinline__ q4kw_f32x8_t q4kw_wmma_f16(q4kw_f16_frag_t a, q4kw_f16_frag_t b, q4kw_f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
static __device__ __forceinline__ q4kw_f16_frag_t q4kw_load_frag8(const int4 * base, int lane, int row_in) {
    (void) lane;
    return q4kw_pair_i4_f16(base[row_in], base[16 + row_in]);
}
static __device__ __forceinline__ q4kw_f16_frag_t q4kw_dequant_lo(const int4 * row, int lane, int row_in, __half2 sc2, __half2 mn2) {
    (void) lane;
    return q4kw_dequant16_f16(row[row_in], false, sc2, mn2);
}
static __device__ __forceinline__ q4kw_f16_frag_t q4kw_dequant_l1(const int4 * row, int lane, int row_in, __half2 sc2, __half2 mn2) {
    (void) lane;
    return q4kw_dequant16_f16(row[16 + row_in], false, sc2, mn2);
}
static __device__ __forceinline__ q4kw_f16_frag_t q4kw_dequant_h0(const int4 * row, int lane, int row_in, __half2 sc2, __half2 mn2) {
    (void) lane;
    return q4kw_dequant16_f16(row[row_in], true, sc2, mn2);
}
static __device__ __forceinline__ q4kw_f16_frag_t q4kw_dequant_h1(const int4 * row, int lane, int row_in, __half2 sc2, __half2 mn2) {
    (void) lane;
    return q4kw_dequant16_f16(row[16 + row_in], true, sc2, mn2);
}
// Read the original block_q4_K layout directly (no repack on gfx11): 16-row tile header and the lane's
// 16-byte half of one 32-byte qs group.
static __device__ __forceinline__ int4 q4kw_rdna3_w_hdr(const void * W, int64_t tile_n, int iu, int nunits, int row_in) {
    const block_q4_K * b = (const block_q4_K *) W + (tile_n * 16 + row_in) * nunits + iu;
    return *reinterpret_cast<const int4 *>(b);
}
static __device__ __forceinline__ int4 q4kw_rdna3_w_qs_half(const void * W, int64_t tile_n, int iu, int nunits, int p, int ln) {
    const int row  = (int) (tile_n * 16 + (ln & 15));
    const int half = ln >> 4;
    const block_q4_K * b = (const block_q4_K *) W + int64_t(row) * nunits + iu;
    return *reinterpret_cast<const int4 *>(b->qs + 32 * p + 16 * half);
}
#endif // defined(RDNA3)

// Kernel 4: MALL-Swizzled FP16 WMMA Prefill (T >= 33)
// <4, 2, 2, 4> -> 128x128 tile (8 warps, 20 KB LDS, 117.7+ TFLOPS @ 210W)
// <8, 1, 1, 3> -> 128x48  tile (8 warps, 10 KB LDS, for T=33..48)
// <8, 1, 1, 4> -> 128x64  tile (8 warps, 12 KB LDS, for T=49..64)
template <int QT, int WM, int WN, int NT_M, int NT_N>
__launch_bounds__(WM * WN * 32, 2)
static __global__ void k_q4kw_prefill_f16(
        const typename q4kw_block_t<QT>::type * __restrict__ W,
        const f16_tile   * __restrict__ Y,
        float            * __restrict__ dst,
        int nunits, int nrows, int ncols) {
#if defined(RDNA4)
    constexpr int NWARPS  = WM * WN;
    constexpr int TILES_M = WM * NT_M;
    constexpr int TILES_N = WN * NT_N;

    const int grid_m = (nrows + TILES_M * 16 - 1) / (TILES_M * 16);
    const int grid_n = (ncols + TILES_N * 16 - 1) / (TILES_N * 16);
    const int lin = blockIdx.x;
    constexpr int GROUP_N = 8;
    const int group_id = lin / (grid_m * GROUP_N);
    const int first_n  = group_id * GROUP_N;
    const int group_w  = min(GROUP_N, grid_n - first_n);
    const int in_grp   = lin - group_id * (grid_m * GROUP_N);
    const int bm       = in_grp / group_w;
    const int bn       = first_n + (in_grp % group_w);

    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y;
    const int wm     = wid / WN;
    const int wn     = wid % WN;
    const int tid    = wid * 32 + lane;
    const int row_in = lane & 15;
    const int half   = lane >> 4;

    __shared__ int4 sY[TILES_N][4][32];
    __shared__ int4 sW[TILES_M][32];

    q4kw_f32x8_t acc[NT_M][NT_N];
#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm)
#pragma unroll
        for (int tn = 0; tn < NT_N; ++tn) acc[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_tile0      = bm * TILES_M;
    const int n_tile0      = bn * TILES_N;
    const int ntiles_m_tot = nrows / 16;
    const int ntiles_n_tot = (ncols + 15) / 16;

    for (int iu = 0; iu < nunits; ++iu) {
        float2 dm[NT_M];
        uint32_t sc0[NT_M], sc1[NT_M], m0[NT_M], m1[NT_M];
        int4 qh[NT_M];
#pragma unroll
        for (int tm = 0; tm < NT_M; ++tm) {
            const int gt = min(m_tile0 + wm * NT_M + tm, ntiles_m_tot - 1);
            const typename q4kw_block_t<QT>::type * b = W + (int64_t) (gt * 16 + row_in) * nunits + iu;
            const int4 hdr = *(const int4 *) b;
            dm[tm] = __half22float2(*(const __half2 *) &hdr.x);
            q4kw_unpack_sc_m(hdr, sc0[tm], sc1[tm], m0[tm], m1[tm]);
            qh[tm] = q4kw_load_qh(b, lane);
        }

#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int kc0 = p * 4;
            constexpr int TOT_Y = TILES_N * 4 * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                const int tn = idx >> 7;
                const int kc = (idx >> 5) & 3;
                const int ln = idx & 31;
                const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
            }
            constexpr int TOT_W = TILES_M * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_W; idx += NWARPS * 32) {
                const int tm = idx >> 5;
                const int ln = idx & 31;
                const int gt = min(m_tile0 + tm, ntiles_m_tot - 1);
                const typename q4kw_block_t<QT>::type * b = W + (int64_t) (gt * 16 + (ln & 15)) * nunits + iu;
                sW[tm][ln] = q4kw_load_qs(b, p, ln);
            }
            __syncthreads();

            const int s0 = 2 * p;
            const int s1 = 2 * p + 1;
#pragma unroll
            for (int tm = 0; tm < NT_M; ++tm) {
                const int4 w = sW[wm * NT_M + tm][lane];
                const __half2 sc2_a = __float2half2_rn(dm[tm].x * (float) ((p < 2 ? (sc0[tm] >> (8 * s0)) : (sc1[tm] >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 mn2_a = __float2half2_rn(-dm[tm].y * (float) ((p < 2 ? (m0[tm]  >> (8 * s0)) : (m1[tm]  >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 sc2_b = __float2half2_rn(dm[tm].x * (float) ((p < 2 ? (sc0[tm] >> (8 * s1)) : (sc1[tm] >> (8 * (s1 - 4)))) & 0xFFu));
                const __half2 mn2_b = __float2half2_rn(-dm[tm].y * (float) ((p < 2 ? (m0[tm]  >> (8 * s1)) : (m1[tm]  >> (8 * (s1 - 4)))) & 0xFFu));

                const q4kw_f16x8_t b0 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) qh[tm].x, (uint32_t) qh[tm].y, 2 * p, 0, sc2_a, mn2_a);
                const q4kw_f16x8_t b1 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) qh[tm].z, (uint32_t) qh[tm].w, 2 * p, 0, sc2_a, mn2_a);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][0][lane], b0, acc[tm][tn]);
                    acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][1][lane], b1, acc[tm][tn]);
                }
                const q4kw_f16x8_t b2 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) qh[tm].x, (uint32_t) qh[tm].y, 2 * p + 1, 1, sc2_b, mn2_b);
                const q4kw_f16x8_t b3 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) qh[tm].z, (uint32_t) qh[tm].w, 2 * p + 1, 1, sc2_b, mn2_b);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][2][lane], b2, acc[tm][tn]);
                    acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][3][lane], b3, acc[tm][tn]);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm) {
        const int i = (m_tile0 + wm * NT_M + tm) * 16 + row_in;
        if (i < nrows) {
#pragma unroll
            for (int tn = 0; tn < NT_N; ++tn)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = (n_tile0 + wn * NT_N + tn) * 16 + 8 * half + v;
                    if (j < ncols) dst[int64_t(j) * nrows + i] = acc[tm][tn][v];
                }
        }
    }
#elif defined(RDNA3)
    if constexpr (QT == 0) {
    constexpr int NWARPS  = WM * WN;
    constexpr int TILES_M = WM * NT_M;
    constexpr int TILES_N = WN * NT_N;

    const int grid_m = (nrows + TILES_M * 16 - 1) / (TILES_M * 16);
    const int grid_n = (ncols + TILES_N * 16 - 1) / (TILES_N * 16);
    const int lin = blockIdx.x;
    constexpr int GROUP_N = 8;
    const int group_id = lin / (grid_m * GROUP_N);
    const int first_n  = group_id * GROUP_N;
    const int group_w  = min(GROUP_N, grid_n - first_n);
    const int in_grp   = lin - group_id * (grid_m * GROUP_N);
    const int bm       = in_grp / group_w;
    const int bn       = first_n + (in_grp % group_w);

    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y;
    const int wm     = wid / WN;
    const int wn     = wid % WN;
    const int tid    = wid * 32 + lane;
    const int row_in = lane & 15;
    const int half   = lane >> 4;

    __shared__ int4 sY[TILES_N][4][32];
    __shared__ int4 sW[TILES_M][32];

    q4kw_f32x8_t acc[NT_M][NT_N];
#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm)
#pragma unroll
        for (int tn = 0; tn < NT_N; ++tn) acc[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_tile0      = bm * TILES_M;
    const int n_tile0      = bn * TILES_N;
    const int ntiles_m_tot = nrows / 16;
    const int ntiles_n_tot = (ncols + 15) / 16;

    for (int iu = 0; iu < nunits; ++iu) {
        float2 dm[NT_M];
        uint32_t sc0[NT_M], sc1[NT_M], m0[NT_M], m1[NT_M];
#pragma unroll
        for (int tm = 0; tm < NT_M; ++tm) {
            const int gt = min(m_tile0 + wm * NT_M + tm, ntiles_m_tot - 1);
            const int4 hdr = q4kw_rdna3_w_hdr((const void *) W, gt, iu, nunits, row_in);
            dm[tm] = __half22float2(*(const __half2 *) &hdr.x);
            q4kw_unpack_sc_m(hdr, sc0[tm], sc1[tm], m0[tm], m1[tm]);
        }

#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int kc0 = p * 4;
            constexpr int TOT_Y = TILES_N * 4 * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                const int tn = idx >> 7;
                const int kc = (idx >> 5) & 3;
                const int ln = idx & 31;
                const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
            }
            constexpr int TOT_W = TILES_M * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_W; idx += NWARPS * 32) {
                const int tm = idx >> 5;
                const int ln = idx & 31;
                const int gt = min(m_tile0 + tm, ntiles_m_tot - 1);
                sW[tm][ln] = q4kw_rdna3_w_qs_half((const void *) W, gt, iu, nunits, p, ln);
            }
            __syncthreads();

            const int s0 = 2 * p;
            const int s1 = 2 * p + 1;
#pragma unroll
            for (int tm = 0; tm < NT_M; ++tm) {
                const int4 * wrow = sW[wm * NT_M + tm];
                const __half2 sc2_a = __float2half2_rn(dm[tm].x * (float) ((p < 2 ? (sc0[tm] >> (8 * s0)) : (sc1[tm] >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 mn2_a = __float2half2_rn(-dm[tm].y * (float) ((p < 2 ? (m0[tm]  >> (8 * s0)) : (m1[tm]  >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 sc2_b = __float2half2_rn(dm[tm].x * (float) ((p < 2 ? (sc0[tm] >> (8 * s1)) : (sc1[tm] >> (8 * (s1 - 4)))) & 0xFFu));
                const __half2 mn2_b = __float2half2_rn(-dm[tm].y * (float) ((p < 2 ? (m0[tm]  >> (8 * s1)) : (m1[tm]  >> (8 * (s1 - 4)))) & 0xFFu));

                const q4kw_f16_frag_t b0 = q4kw_dequant_lo(wrow, lane, row_in, sc2_a, mn2_a);
                const q4kw_f16_frag_t b1 = q4kw_dequant_l1(wrow, lane, row_in, sc2_a, mn2_a);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc[tm][tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][0], lane, row_in), b0, acc[tm][tn]);
                    acc[tm][tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][1], lane, row_in), b1, acc[tm][tn]);
                }
                const q4kw_f16_frag_t b2 = q4kw_dequant_h0(wrow, lane, row_in, sc2_b, mn2_b);
                const q4kw_f16_frag_t b3 = q4kw_dequant_h1(wrow, lane, row_in, sc2_b, mn2_b);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc[tm][tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][2], lane, row_in), b2, acc[tm][tn]);
                    acc[tm][tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][3], lane, row_in), b3, acc[tm][tn]);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm) {
        const int i = (m_tile0 + wm * NT_M + tm) * 16 + row_in;
        if (i < nrows) {
#pragma unroll
            for (int tn = 0; tn < NT_N; ++tn)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = (n_tile0 + wn * NT_N + tn) * 16 + Q4KW_TOK(v, half);
                    if (j < ncols) dst[int64_t(j) * nrows + i] = acc[tm][tn][v];
                }
        }
    }
    } else {
        GGML_UNUSED_VARS(W, Y, dst, nunits, nrows, ncols);
    }
#else
    GGML_UNUSED_VARS(W, Y, dst, nunits, nrows, ncols);
#endif
}

// Kernel 5: Fused SwiGLU Prefill (gate + up -> silu(gate)*up, shares sY across gate & up -> 2x Y reuse, 0 intermediate DRAM!)
// Uses WM=4, WN=2, NT_N=4 -> 64 output rows x 128 cols (128 weight rows = 64 up + 64 gate, EXACT same 20 KB LDS & 64 acc VGPRs!)
template <int QT, int WM, int WN, int NT_N>
__launch_bounds__(WM * WN * 32, 2)
static __global__ void k_q4kw_prefill_f16_swiglu(
        const typename q4kw_block_t<QT>::type * __restrict__ W_up,
        const typename q4kw_block_t<QT>::type * __restrict__ W_gate,
        const f16_tile   * __restrict__ Y,
        float            * __restrict__ dst,
        int nunits, int nrows, int ncols) {
#if defined(RDNA4)
    constexpr int NWARPS  = WM * WN;
    constexpr int TILES_M = WM;
    constexpr int TILES_N = WN * NT_N;

    const int grid_m = (nrows + TILES_M * 16 - 1) / (TILES_M * 16);
    const int grid_n = (ncols + TILES_N * 16 - 1) / (TILES_N * 16);
    const int lin = blockIdx.x;
    constexpr int GROUP_N = 8;
    const int group_id = lin / (grid_m * GROUP_N);
    const int first_n  = group_id * GROUP_N;
    const int group_w  = min(GROUP_N, grid_n - first_n);
    const int in_grp   = lin - group_id * (grid_m * GROUP_N);
    const int bm       = in_grp / group_w;
    const int bn       = first_n + (in_grp % group_w);

    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y;
    const int wm     = wid / WN;
    const int wn     = wid % WN;
    const int tid    = wid * 32 + lane;
    const int row_in = lane & 15;
    const int half   = lane >> 4;

    __shared__ int4 sY[TILES_N][4][32];
    __shared__ int4 sWu[TILES_M][32];
    __shared__ int4 sWg[TILES_M][32];

    q4kw_f32x8_t acc_u[NT_N];
    q4kw_f32x8_t acc_g[NT_N];
#pragma unroll
    for (int tn = 0; tn < NT_N; ++tn) {
        acc_u[tn] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_g[tn] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int m_tile0      = bm * TILES_M;
    const int n_tile0      = bn * TILES_N;
    const int ntiles_m_tot = nrows / 16;
    const int ntiles_n_tot = (ncols + 15) / 16;
    const int my_gt_m      = min(m_tile0 + wm, ntiles_m_tot - 1);

    for (int iu = 0; iu < nunits; ++iu) {
        const int64_t row_off = (int64_t) (my_gt_m * 16 + row_in) * nunits + iu;
        const typename q4kw_block_t<QT>::type * bu = W_up + row_off;
        const int4 hdr_u = *(const int4 *) bu;
        const float2 dm_u = __half22float2(*(const __half2 *) &hdr_u.x);
        uint32_t scu0, scu1, mu0, mu1;
        q4kw_unpack_sc_m(hdr_u, scu0, scu1, mu0, mu1);
        const int4 qh_u = q4kw_load_qh(bu, lane);

        const typename q4kw_block_t<QT>::type * bg = W_gate + row_off;
        const int4 hdr_g = *(const int4 *) bg;
        const float2 dm_g = __half22float2(*(const __half2 *) &hdr_g.x);
        uint32_t scg0, scg1, mg0, mg1;
        q4kw_unpack_sc_m(hdr_g, scg0, scg1, mg0, mg1);
        const int4 qh_g = q4kw_load_qh(bg, lane);

#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int kc0 = p * 4;
            constexpr int TOT_Y = TILES_N * 4 * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                const int tn = idx >> 7;
                const int kc = (idx >> 5) & 3;
                const int ln = idx & 31;
                const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
            }
            constexpr int TOT_W = TILES_M * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_W; idx += NWARPS * 32) {
                const int tm = idx >> 5;
                const int ln = idx & 31;
                const int gt = min(m_tile0 + tm, ntiles_m_tot - 1);
                const int64_t rowoff = (int64_t) (gt * 16 + (ln & 15)) * nunits + iu;
                sWu[tm][ln] = q4kw_load_qs(W_up + rowoff, p, ln);
                sWg[tm][ln] = q4kw_load_qs(W_gate + rowoff, p, ln);
            }
            __syncthreads();

            const int s0 = 2 * p;
            const int s1 = 2 * p + 1;

            // UP tile
            {
                const int4 w = sWu[wm][lane];
                const __half2 sc2_a = __float2half2_rn(dm_u.x * (float) ((p < 2 ? (scu0 >> (8 * s0)) : (scu1 >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 mn2_a = __float2half2_rn(-dm_u.y * (float) ((p < 2 ? (mu0  >> (8 * s0)) : (mu1  >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 sc2_b = __float2half2_rn(dm_u.x * (float) ((p < 2 ? (scu0 >> (8 * s1)) : (scu1 >> (8 * (s1 - 4)))) & 0xFFu));
                const __half2 mn2_b = __float2half2_rn(-dm_u.y * (float) ((p < 2 ? (mu0  >> (8 * s1)) : (mu1  >> (8 * (s1 - 4)))) & 0xFFu));

                const q4kw_f16x8_t b0 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) qh_u.x, (uint32_t) qh_u.y, 2 * p, 0, sc2_a, mn2_a);
                const q4kw_f16x8_t b1 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) qh_u.z, (uint32_t) qh_u.w, 2 * p, 0, sc2_a, mn2_a);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc_u[tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][0][lane], b0, acc_u[tn]);
                    acc_u[tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][1][lane], b1, acc_u[tn]);
                }
                const q4kw_f16x8_t b2 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) qh_u.x, (uint32_t) qh_u.y, 2 * p + 1, 1, sc2_b, mn2_b);
                const q4kw_f16x8_t b3 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) qh_u.z, (uint32_t) qh_u.w, 2 * p + 1, 1, sc2_b, mn2_b);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc_u[tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][2][lane], b2, acc_u[tn]);
                    acc_u[tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][3][lane], b3, acc_u[tn]);
                }
            }
            // GATE tile (reuses sY!)
            {
                const int4 w = sWg[wm][lane];
                const __half2 sc2_a = __float2half2_rn(dm_g.x * (float) ((p < 2 ? (scg0 >> (8 * s0)) : (scg1 >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 mn2_a = __float2half2_rn(-dm_g.y * (float) ((p < 2 ? (mg0  >> (8 * s0)) : (mg1  >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 sc2_b = __float2half2_rn(dm_g.x * (float) ((p < 2 ? (scg0 >> (8 * s1)) : (scg1 >> (8 * (s1 - 4)))) & 0xFFu));
                const __half2 mn2_b = __float2half2_rn(-dm_g.y * (float) ((p < 2 ? (mg0  >> (8 * s1)) : (mg1  >> (8 * (s1 - 4)))) & 0xFFu));

                const q4kw_f16x8_t b0 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) qh_g.x, (uint32_t) qh_g.y, 2 * p, 0, sc2_a, mn2_a);
                const q4kw_f16x8_t b1 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) qh_g.z, (uint32_t) qh_g.w, 2 * p, 0, sc2_a, mn2_a);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc_g[tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][0][lane], b0, acc_g[tn]);
                    acc_g[tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][1][lane], b1, acc_g[tn]);
                }
                const q4kw_f16x8_t b2 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) qh_g.x, (uint32_t) qh_g.y, 2 * p + 1, 1, sc2_b, mn2_b);
                const q4kw_f16x8_t b3 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) qh_g.z, (uint32_t) qh_g.w, 2 * p + 1, 1, sc2_b, mn2_b);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc_g[tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][2][lane], b2, acc_g[tn]);
                    acc_g[tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][3][lane], b3, acc_g[tn]);
                }
            }
            __syncthreads();
        }
    }

    const int i = (m_tile0 + wm) * 16 + row_in;
    if (i < nrows) {
#pragma unroll
        for (int tn = 0; tn < NT_N; ++tn)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int j = (n_tile0 + wn * NT_N + tn) * 16 + 8 * half + v;
                if (j < ncols) {
                    const float g = acc_g[tn][v];
                    dst[int64_t(j) * nrows + i] = (g / (1.0f + __expf(-g))) * acc_u[tn][v];
                }
            }
    }
#elif defined(RDNA3)
    if constexpr (QT == 0) {
    constexpr int NWARPS  = WM * WN;
    constexpr int TILES_M = WM;
    constexpr int TILES_N = WN * NT_N;

    const int grid_m = (nrows + TILES_M * 16 - 1) / (TILES_M * 16);
    const int grid_n = (ncols + TILES_N * 16 - 1) / (TILES_N * 16);
    const int lin = blockIdx.x;
    constexpr int GROUP_N = 8;
    const int group_id = lin / (grid_m * GROUP_N);
    const int first_n  = group_id * GROUP_N;
    const int group_w  = min(GROUP_N, grid_n - first_n);
    const int in_grp   = lin - group_id * (grid_m * GROUP_N);
    const int bm       = in_grp / group_w;
    const int bn       = first_n + (in_grp % group_w);

    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y;
    const int wm     = wid / WN;
    const int wn     = wid % WN;
    const int tid    = wid * 32 + lane;
    const int row_in = lane & 15;
    const int half   = lane >> 4;

    __shared__ int4 sY[TILES_N][4][32];
    __shared__ int4 sWu[TILES_M][32];
    __shared__ int4 sWg[TILES_M][32];

    q4kw_f32x8_t acc_u[NT_N];
    q4kw_f32x8_t acc_g[NT_N];
#pragma unroll
    for (int tn = 0; tn < NT_N; ++tn) {
        acc_u[tn] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_g[tn] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int m_tile0      = bm * TILES_M;
    const int n_tile0      = bn * TILES_N;
    const int ntiles_m_tot = nrows / 16;
    const int ntiles_n_tot = (ncols + 15) / 16;
    const int my_gt_m      = min(m_tile0 + wm, ntiles_m_tot - 1);

    for (int iu = 0; iu < nunits; ++iu) {
        const int4 hdr_u = q4kw_rdna3_w_hdr((const void *) W_up, my_gt_m, iu, nunits, row_in);
        const float2 dm_u = __half22float2(*(const __half2 *) &hdr_u.x);
        uint32_t scu0, scu1, mu0, mu1;
        q4kw_unpack_sc_m(hdr_u, scu0, scu1, mu0, mu1);

        const int4 hdr_g = q4kw_rdna3_w_hdr((const void *) W_gate, my_gt_m, iu, nunits, row_in);
        const float2 dm_g = __half22float2(*(const __half2 *) &hdr_g.x);
        uint32_t scg0, scg1, mg0, mg1;
        q4kw_unpack_sc_m(hdr_g, scg0, scg1, mg0, mg1);

#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int kc0 = p * 4;
            constexpr int TOT_Y = TILES_N * 4 * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                const int tn = idx >> 7;
                const int kc = (idx >> 5) & 3;
                const int ln = idx & 31;
                const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
            }
            constexpr int TOT_W = TILES_M * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_W; idx += NWARPS * 32) {
                const int tm = idx >> 5;
                const int ln = idx & 31;
                const int gt = min(m_tile0 + tm, ntiles_m_tot - 1);
                sWu[tm][ln] = q4kw_rdna3_w_qs_half((const void *) W_up, gt, iu, nunits, p, ln);
                sWg[tm][ln] = q4kw_rdna3_w_qs_half((const void *) W_gate, gt, iu, nunits, p, ln);
            }
            __syncthreads();

            const int s0 = 2 * p;
            const int s1 = 2 * p + 1;

            // UP tile
            {
                const int4 * wrow = sWu[wm];
                const __half2 sc2_a = __float2half2_rn(dm_u.x * (float) ((p < 2 ? (scu0 >> (8 * s0)) : (scu1 >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 mn2_a = __float2half2_rn(-dm_u.y * (float) ((p < 2 ? (mu0  >> (8 * s0)) : (mu1  >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 sc2_b = __float2half2_rn(dm_u.x * (float) ((p < 2 ? (scu0 >> (8 * s1)) : (scu1 >> (8 * (s1 - 4)))) & 0xFFu));
                const __half2 mn2_b = __float2half2_rn(-dm_u.y * (float) ((p < 2 ? (mu0  >> (8 * s1)) : (mu1  >> (8 * (s1 - 4)))) & 0xFFu));

                const q4kw_f16_frag_t b0 = q4kw_dequant_lo(wrow, lane, row_in, sc2_a, mn2_a);
                const q4kw_f16_frag_t b1 = q4kw_dequant_l1(wrow, lane, row_in, sc2_a, mn2_a);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc_u[tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][0], lane, row_in), b0, acc_u[tn]);
                    acc_u[tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][1], lane, row_in), b1, acc_u[tn]);
                }
                const q4kw_f16_frag_t b2 = q4kw_dequant_h0(wrow, lane, row_in, sc2_b, mn2_b);
                const q4kw_f16_frag_t b3 = q4kw_dequant_h1(wrow, lane, row_in, sc2_b, mn2_b);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc_u[tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][2], lane, row_in), b2, acc_u[tn]);
                    acc_u[tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][3], lane, row_in), b3, acc_u[tn]);
                }
            }
            // GATE tile (reuses sY!)
            {
                const int4 * wrow = sWg[wm];
                const __half2 sc2_a = __float2half2_rn(dm_g.x * (float) ((p < 2 ? (scg0 >> (8 * s0)) : (scg1 >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 mn2_a = __float2half2_rn(-dm_g.y * (float) ((p < 2 ? (mg0  >> (8 * s0)) : (mg1  >> (8 * (s0 - 4)))) & 0xFFu));
                const __half2 sc2_b = __float2half2_rn(dm_g.x * (float) ((p < 2 ? (scg0 >> (8 * s1)) : (scg1 >> (8 * (s1 - 4)))) & 0xFFu));
                const __half2 mn2_b = __float2half2_rn(-dm_g.y * (float) ((p < 2 ? (mg0  >> (8 * s1)) : (mg1  >> (8 * (s1 - 4)))) & 0xFFu));

                const q4kw_f16_frag_t b0 = q4kw_dequant_lo(wrow, lane, row_in, sc2_a, mn2_a);
                const q4kw_f16_frag_t b1 = q4kw_dequant_l1(wrow, lane, row_in, sc2_a, mn2_a);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc_g[tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][0], lane, row_in), b0, acc_g[tn]);
                    acc_g[tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][1], lane, row_in), b1, acc_g[tn]);
                }
                const q4kw_f16_frag_t b2 = q4kw_dequant_h0(wrow, lane, row_in, sc2_b, mn2_b);
                const q4kw_f16_frag_t b3 = q4kw_dequant_h1(wrow, lane, row_in, sc2_b, mn2_b);
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    acc_g[tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][2], lane, row_in), b2, acc_g[tn]);
                    acc_g[tn] = q4kw_wmma_f16(q4kw_load_frag8(sY[wn * NT_N + tn][3], lane, row_in), b3, acc_g[tn]);
                }
            }
            __syncthreads();
        }
    }

    const int i = (m_tile0 + wm) * 16 + row_in;
    if (i < nrows) {
#pragma unroll
        for (int tn = 0; tn < NT_N; ++tn)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int j = (n_tile0 + wn * NT_N + tn) * 16 + Q4KW_TOK(v, half);
                if (j < ncols) {
                    const float g = acc_g[tn][v];
                    dst[int64_t(j) * nrows + i] = (g / (1.0f + __expf(-g))) * acc_u[tn][v];
                }
            }
    }
    } else {
        GGML_UNUSED_VARS(W_up, W_gate, Y, dst, nunits, nrows, ncols);
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, Y, dst, nunits, nrows, ncols);
#endif
}

// Kernel 4B: 16KB 1-Subblock (32K/stage) Cooperative-Dequant FP16 WMMA Prefill (2x4 warps, 4x2 tiles/warp -> 128x128 tile!)
// 16 KB LDS (8 KB sY + 8 KB sWf) -> 4 blocks/WGP (2x occupancy), 124.7 TFLOPS @ 210W on cold DRAM!
template <int QT, int WM, int WN, int NT_M, int NT_N>
__launch_bounds__(WM * WN * 32, 2)
static __global__ void k_q4kw_prefill_f16_coop(
        const typename q4kw_block_t<QT>::type * __restrict__ W,
        const f16_tile   * __restrict__ Y,
        float            * __restrict__ dst,
        int nunits, int nrows, int ncols) {
#if defined(RDNA4)
    constexpr int NWARPS  = WM * WN;
    constexpr int TILES_M = WM * NT_M;
    constexpr int TILES_N = WN * NT_N;
    static_assert(NWARPS == TILES_M, "NWARPS must equal TILES_M");

    const int grid_m = (nrows + TILES_M * 16 - 1) / (TILES_M * 16);
    const int grid_n = (ncols + TILES_N * 16 - 1) / (TILES_N * 16);
    const int lin = blockIdx.x;
    constexpr int GROUP_N = 8;
    const int group_id = lin / (grid_m * GROUP_N);
    const int first_n  = group_id * GROUP_N;
    const int group_w  = min(GROUP_N, grid_n - first_n);
    const int in_grp   = lin - group_id * (grid_m * GROUP_N);
    const int bm       = in_grp / group_w;
    const int bn       = first_n + (in_grp % group_w);

    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y;
    const int wm     = wid / WN;
    const int wn     = wid % WN;
    const int tid    = wid * 32 + lane;
    const int row_in = lane & 15;
    const int half   = lane >> 4;

    __shared__ int4 sY[TILES_N][2][32];  // 8 KB
    __shared__ int4 sWf[TILES_M][2][32]; // 8 KB -> 16 KB total!

    q4kw_f32x8_t acc[NT_M][NT_N];
#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm)
#pragma unroll
        for (int tn = 0; tn < NT_N; ++tn) acc[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_tile0      = bm * TILES_M;
    const int n_tile0      = bn * TILES_N;
    const int ntiles_m_tot = nrows / 16;
    const int ntiles_n_tot = (ncols + 15) / 16;
    const int my_w_gt      = min(m_tile0 + wid, ntiles_m_tot - 1);

    for (int iu = 0; iu < nunits; ++iu) {
        const typename q4kw_block_t<QT>::type * my_wt = W + (int64_t) (my_w_gt * 16 + row_in) * nunits + iu;
        const int4 hdr = *(const int4 *) my_wt;
        const float2 dm = __half22float2(*(const __half2 *) &hdr.x);
        uint32_t sc0, sc1, m0, m1;
        q4kw_unpack_sc_m(hdr, sc0, sc1, m0, m1);
        const int4 my_qh = q4kw_load_qh(my_wt, lane);

#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int4 w = q4kw_load_qs(my_wt, p, lane);
            const int s0 = 2 * p, s1 = 2 * p + 1;
            const __half2 sc2_a = __float2half2_rn(dm.x * (float) ((p < 2 ? (sc0 >> (8 * s0)) : (sc1 >> (8 * (s0 - 4)))) & 0xFFu));
            const __half2 mn2_a = __float2half2_rn(-dm.y * (float) ((p < 2 ? (m0  >> (8 * s0)) : (m1  >> (8 * (s0 - 4)))) & 0xFFu));
            const __half2 sc2_b = __float2half2_rn(dm.x * (float) ((p < 2 ? (sc0 >> (8 * s1)) : (sc1 >> (8 * (s1 - 4)))) & 0xFFu));
            const __half2 mn2_b = __float2half2_rn(-dm.y * (float) ((p < 2 ? (m0  >> (8 * s1)) : (m1  >> (8 * (s1 - 4)))) & 0xFFu));

            // Sub-block s0 (kc = 4*p + 0..1)
            {
                const int kc0 = p * 4;
                constexpr int TOT_Y = TILES_N * 2 * 32;
#pragma unroll
                for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                    const int tn = idx >> 6, kc = (idx >> 5) & 1, ln = idx & 31;
                    const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                    sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
                }
                const q4kw_f16x8_t b0 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) my_qh.x, (uint32_t) my_qh.y, 2 * p, 0, sc2_a, mn2_a);
                const q4kw_f16x8_t b1 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) my_qh.z, (uint32_t) my_qh.w, 2 * p, 0, sc2_a, mn2_a);
                sWf[wid][0][lane] = *(const int4 *) &b0;
                sWf[wid][1][lane] = *(const int4 *) &b1;
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    q4kw_f16x8_t bw[NT_M];
#pragma unroll
                    for (int tm = 0; tm < NT_M; ++tm) bw[tm] = *(const q4kw_f16x8_t *) &sWf[wm * NT_M + tm][k][lane];
#pragma unroll
                    for (int tn = 0; tn < NT_N; ++tn) {
                        const q4kw_f16x8_t ay = *(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][k][lane];
#pragma unroll
                        for (int tm = 0; tm < NT_M; ++tm) {
                            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bw[tm], acc[tm][tn]);
                        }
                    }
                }
                __syncthreads();
            }
            // Sub-block s1 (kc = 4*p + 2..3)
            {
                const int kc0 = p * 4 + 2;
                constexpr int TOT_Y = TILES_N * 2 * 32;
#pragma unroll
                for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                    const int tn = idx >> 6, kc = (idx >> 5) & 1, ln = idx & 31;
                    const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                    sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
                }
                const q4kw_f16x8_t b2 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) my_qh.x, (uint32_t) my_qh.y, 2 * p + 1, 1, sc2_b, mn2_b);
                const q4kw_f16x8_t b3 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) my_qh.z, (uint32_t) my_qh.w, 2 * p + 1, 1, sc2_b, mn2_b);
                sWf[wid][0][lane] = *(const int4 *) &b2;
                sWf[wid][1][lane] = *(const int4 *) &b3;
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    q4kw_f16x8_t bw[NT_M];
#pragma unroll
                    for (int tm = 0; tm < NT_M; ++tm) bw[tm] = *(const q4kw_f16x8_t *) &sWf[wm * NT_M + tm][k][lane];
#pragma unroll
                    for (int tn = 0; tn < NT_N; ++tn) {
                        const q4kw_f16x8_t ay = *(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][k][lane];
#pragma unroll
                        for (int tm = 0; tm < NT_M; ++tm) {
                            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bw[tm], acc[tm][tn]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm) {
        const int i = (m_tile0 + wm * NT_M + tm) * 16 + row_in;
        if (i < nrows) {
#pragma unroll
            for (int tn = 0; tn < NT_N; ++tn)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = (n_tile0 + wn * NT_N + tn) * 16 + 8 * half + v;
                    if (j < ncols) dst[int64_t(j) * nrows + i] = acc[tm][tn][v];
                }
        }
    }
#else
    GGML_UNUSED_VARS(W, Y, dst, nunits, nrows, ncols);
#endif
}

// Kernel 4C: Fused Multi-Projection 16KB Cooperative-Dequant FP16 Prefill (Q+K+V+gate in 1 grid -> 100% CU occupancy on K/V!)
template <int QT> struct q4kw_pf_multi_args {
    const typename q4kw_block_t<QT>::type * W[4];
    float            * dst[4];
    int                nrows[4];
    int                bm_off[5];
    int                n_items;
    int                tot_bm;
};

template <int QT>
__launch_bounds__(256, 2)
static __global__ void k_q4kw_prefill_f16_coop_multi(
        const q4kw_pf_multi_args<QT> args,
        const f16_tile * __restrict__ Y,
        int nunits, int ncols) {
#if defined(RDNA4)
    constexpr int WM = 2, WN = 4, NT_M = 4, NT_N = 2;
    constexpr int NWARPS  = 8;
    constexpr int TILES_M = 8;
    constexpr int TILES_N = 8;

    const int grid_m = args.tot_bm;
    const int grid_n = (ncols + TILES_N * 16 - 1) / (TILES_N * 16);
    const int lin = blockIdx.x;
    constexpr int GROUP_N = 8;
    const int group_id = lin / (grid_m * GROUP_N);
    const int first_n  = group_id * GROUP_N;
    const int group_w  = min(GROUP_N, grid_n - first_n);
    const int in_grp   = lin - group_id * (grid_m * GROUP_N);
    const int bm_glob  = in_grp / group_w;
    const int bn       = first_n + (in_grp % group_w);

    int item = 0;
#pragma unroll
    for (int k = 1; k < 4; ++k) {
        if (k < args.n_items && bm_glob >= args.bm_off[k]) item = k;
    }
    const int bm    = bm_glob - args.bm_off[item];
    const int nrows = args.nrows[item];
    const typename q4kw_block_t<QT>::type * W = args.W[item];
    float * dst          = args.dst[item];

    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y;
    const int wm     = wid / WN;
    const int wn     = wid % WN;
    const int tid    = wid * 32 + lane;
    const int row_in = lane & 15;
    const int half   = lane >> 4;

    __shared__ int4 sY[TILES_N][2][32];
    __shared__ int4 sWf[TILES_M][2][32];

    q4kw_f32x8_t acc[NT_M][NT_N];
#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm)
#pragma unroll
        for (int tn = 0; tn < NT_N; ++tn) acc[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_tile0      = bm * TILES_M;
    const int n_tile0      = bn * TILES_N;
    const int ntiles_m_tot = nrows / 16;
    const int ntiles_n_tot = (ncols + 15) / 16;
    const int my_w_gt      = min(m_tile0 + wid, ntiles_m_tot - 1);

    for (int iu = 0; iu < nunits; ++iu) {
        const typename q4kw_block_t<QT>::type * my_wt = W + (int64_t) (my_w_gt * 16 + row_in) * nunits + iu;
        const int4 hdr = *(const int4 *) my_wt;
        const float2 dm = __half22float2(*(const __half2 *) &hdr.x);
        uint32_t sc0, sc1, m0, m1;
        q4kw_unpack_sc_m(hdr, sc0, sc1, m0, m1);
        const int4 my_qh = q4kw_load_qh(my_wt, lane);

#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int4 w = q4kw_load_qs(my_wt, p, lane);
            const int s0 = 2 * p, s1 = 2 * p + 1;
            const __half2 sc2_a = __float2half2_rn(dm.x * (float) ((p < 2 ? (sc0 >> (8 * s0)) : (sc1 >> (8 * (s0 - 4)))) & 0xFFu));
            const __half2 mn2_a = __float2half2_rn(-dm.y * (float) ((p < 2 ? (m0  >> (8 * s0)) : (m1  >> (8 * (s0 - 4)))) & 0xFFu));
            const __half2 sc2_b = __float2half2_rn(dm.x * (float) ((p < 2 ? (sc0 >> (8 * s1)) : (sc1 >> (8 * (s1 - 4)))) & 0xFFu));
            const __half2 mn2_b = __float2half2_rn(-dm.y * (float) ((p < 2 ? (m0  >> (8 * s1)) : (m1  >> (8 * (s1 - 4)))) & 0xFFu));

            {
                const int kc0 = p * 4;
                constexpr int TOT_Y = TILES_N * 2 * 32;
#pragma unroll
                for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                    const int tn = idx >> 6, kc = (idx >> 5) & 1, ln = idx & 31;
                    const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                    sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
                }
                const q4kw_f16x8_t b0 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) my_qh.x, (uint32_t) my_qh.y, 2 * p, 0, sc2_a, mn2_a);
                const q4kw_f16x8_t b1 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) my_qh.z, (uint32_t) my_qh.w, 2 * p, 0, sc2_a, mn2_a);
                sWf[wid][0][lane] = *(const int4 *) &b0;
                sWf[wid][1][lane] = *(const int4 *) &b1;
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    q4kw_f16x8_t bw[NT_M];
#pragma unroll
                    for (int tm = 0; tm < NT_M; ++tm) bw[tm] = *(const q4kw_f16x8_t *) &sWf[wm * NT_M + tm][k][lane];
#pragma unroll
                    for (int tn = 0; tn < NT_N; ++tn) {
                        const q4kw_f16x8_t ay = *(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][k][lane];
#pragma unroll
                        for (int tm = 0; tm < NT_M; ++tm)
                            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bw[tm], acc[tm][tn]);
                    }
                }
                __syncthreads();
            }
            {
                const int kc0 = p * 4 + 2;
                constexpr int TOT_Y = TILES_N * 2 * 32;
#pragma unroll
                for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                    const int tn = idx >> 6, kc = (idx >> 5) & 1, ln = idx & 31;
                    const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                    sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
                }
                const q4kw_f16x8_t b2 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) my_qh.x, (uint32_t) my_qh.y, 2 * p + 1, 1, sc2_b, mn2_b);
                const q4kw_f16x8_t b3 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) my_qh.z, (uint32_t) my_qh.w, 2 * p + 1, 1, sc2_b, mn2_b);
                sWf[wid][0][lane] = *(const int4 *) &b2;
                sWf[wid][1][lane] = *(const int4 *) &b3;
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    q4kw_f16x8_t bw[NT_M];
#pragma unroll
                    for (int tm = 0; tm < NT_M; ++tm) bw[tm] = *(const q4kw_f16x8_t *) &sWf[wm * NT_M + tm][k][lane];
#pragma unroll
                    for (int tn = 0; tn < NT_N; ++tn) {
                        const q4kw_f16x8_t ay = *(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][k][lane];
#pragma unroll
                        for (int tm = 0; tm < NT_M; ++tm)
                            acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bw[tm], acc[tm][tn]);
                    }
                }
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm) {
        const int i = (m_tile0 + wm * NT_M + tm) * 16 + row_in;
        if (i < nrows) {
#pragma unroll
            for (int tn = 0; tn < NT_N; ++tn)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = (n_tile0 + wn * NT_N + tn) * 16 + 8 * half + v;
                    if (j < ncols) dst[int64_t(j) * nrows + i] = acc[tm][tn][v];
                }
        }
    }
#else
    GGML_UNUSED_VARS(args, Y, nunits, ncols);
#endif
}

// Kernel 5B: 16KB 1-Subblock Cooperative-Dequant Fused SwiGLU Prefill (2x4 warps -> 64 output rows x 128 tokens)
template <int QT>
__launch_bounds__(256, 2)
static __global__ void k_q4kw_prefill_f16_coop_swiglu(
        const typename q4kw_block_t<QT>::type * __restrict__ W_up,
        const typename q4kw_block_t<QT>::type * __restrict__ W_gate,
        const f16_tile   * __restrict__ Y,
        float            * __restrict__ dst,
        int nunits, int nrows, int ncols) {
#if defined(RDNA4)
    constexpr int WM = 2, WN = 4, NT_M = 2, NT_N = 2;
    constexpr int NWARPS  = 8;
    constexpr int TILES_M = 4;
    constexpr int TILES_N = 8;

    const int grid_m = (nrows + TILES_M * 16 - 1) / (TILES_M * 16);
    const int grid_n = (ncols + TILES_N * 16 - 1) / (TILES_N * 16);
    const int lin = blockIdx.x;
    constexpr int GROUP_N = 8;
    const int group_id = lin / (grid_m * GROUP_N);
    const int first_n  = group_id * GROUP_N;
    const int group_w  = min(GROUP_N, grid_n - first_n);
    const int in_grp   = lin - group_id * (grid_m * GROUP_N);
    const int bm       = in_grp / group_w;
    const int bn       = first_n + (in_grp % group_w);

    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y;
    const int wm     = wid / WN;
    const int wn     = wid % WN;
    const int tid    = wid * 32 + lane;
    const int row_in = lane & 15;
    const int half   = lane >> 4;

    __shared__ int4 sY[TILES_N][2][32];  // 8 KB
    __shared__ int4 sWf[8][2][32];       // 8 KB ([0..3]=up, [4..7]=gate) -> 16 KB total!

    q4kw_f32x8_t acc_u[NT_M][NT_N];
    q4kw_f32x8_t acc_g[NT_M][NT_N];
#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm)
#pragma unroll
        for (int tn = 0; tn < NT_N; ++tn) {
            acc_u[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};
            acc_g[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};
        }

    const int m_tile0      = bm * TILES_M;
    const int n_tile0      = bn * TILES_N;
    const int ntiles_m_tot = nrows / 16;
    const int ntiles_n_tot = (ncols + 15) / 16;
    const typename q4kw_block_t<QT>::type * my_W_base = (wid < 4) ? W_up : W_gate;
    const int my_w_gt = min(m_tile0 + (wid & 3), ntiles_m_tot - 1);

    for (int iu = 0; iu < nunits; ++iu) {
        const typename q4kw_block_t<QT>::type * my_wt = my_W_base + (int64_t) (my_w_gt * 16 + row_in) * nunits + iu;
        const int4 hdr = *(const int4 *) my_wt;
        const float2 dm = __half22float2(*(const __half2 *) &hdr.x);
        uint32_t sc0, sc1, m0, m1;
        q4kw_unpack_sc_m(hdr, sc0, sc1, m0, m1);
        const int4 my_qh = q4kw_load_qh(my_wt, lane);

#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int4 w = q4kw_load_qs(my_wt, p, lane);
            const int s0 = 2 * p, s1 = 2 * p + 1;
            const __half2 sc2_a = __float2half2_rn(dm.x * (float) ((p < 2 ? (sc0 >> (8 * s0)) : (sc1 >> (8 * (s0 - 4)))) & 0xFFu));
            const __half2 mn2_a = __float2half2_rn(-dm.y * (float) ((p < 2 ? (m0  >> (8 * s0)) : (m1  >> (8 * (s0 - 4)))) & 0xFFu));
            const __half2 sc2_b = __float2half2_rn(dm.x * (float) ((p < 2 ? (sc0 >> (8 * s1)) : (sc1 >> (8 * (s1 - 4)))) & 0xFFu));
            const __half2 mn2_b = __float2half2_rn(-dm.y * (float) ((p < 2 ? (m0  >> (8 * s1)) : (m1  >> (8 * (s1 - 4)))) & 0xFFu));

            {
                const int kc0 = p * 4;
                constexpr int TOT_Y = TILES_N * 2 * 32;
#pragma unroll
                for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                    const int tn = idx >> 6, kc = (idx >> 5) & 1, ln = idx & 31;
                    const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                    sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
                }
                const q4kw_f16x8_t b0 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) my_qh.x, (uint32_t) my_qh.y, 2 * p, 0, sc2_a, mn2_a);
                const q4kw_f16x8_t b1 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) my_qh.z, (uint32_t) my_qh.w, 2 * p, 0, sc2_a, mn2_a);
                sWf[wid][0][lane] = *(const int4 *) &b0;
                sWf[wid][1][lane] = *(const int4 *) &b1;
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const q4kw_f16x8_t bu0 = *(const q4kw_f16x8_t *) &sWf[wm * 2 + 0][k][lane];
                    const q4kw_f16x8_t bu1 = *(const q4kw_f16x8_t *) &sWf[wm * 2 + 1][k][lane];
                    const q4kw_f16x8_t bg0 = *(const q4kw_f16x8_t *) &sWf[4 + wm * 2 + 0][k][lane];
                    const q4kw_f16x8_t bg1 = *(const q4kw_f16x8_t *) &sWf[4 + wm * 2 + 1][k][lane];
#pragma unroll
                    for (int tn = 0; tn < NT_N; ++tn) {
                        const q4kw_f16x8_t ay = *(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][k][lane];
                        acc_u[0][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bu0, acc_u[0][tn]);
                        acc_u[1][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bu1, acc_u[1][tn]);
                        acc_g[0][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bg0, acc_g[0][tn]);
                        acc_g[1][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bg1, acc_g[1][tn]);
                    }
                }
                __syncthreads();
            }
            {
                const int kc0 = p * 4 + 2;
                constexpr int TOT_Y = TILES_N * 2 * 32;
#pragma unroll
                for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                    const int tn = idx >> 6, kc = (idx >> 5) & 1, ln = idx & 31;
                    const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                    sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
                }
                const q4kw_f16x8_t b2 = q4kw_dequant_qs8<QT>((uint32_t) w.x, (uint32_t) w.y, (uint32_t) my_qh.x, (uint32_t) my_qh.y, 2 * p + 1, 1, sc2_b, mn2_b);
                const q4kw_f16x8_t b3 = q4kw_dequant_qs8<QT>((uint32_t) w.z, (uint32_t) w.w, (uint32_t) my_qh.z, (uint32_t) my_qh.w, 2 * p + 1, 1, sc2_b, mn2_b);
                sWf[wid][0][lane] = *(const int4 *) &b2;
                sWf[wid][1][lane] = *(const int4 *) &b3;
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const q4kw_f16x8_t bu0 = *(const q4kw_f16x8_t *) &sWf[wm * 2 + 0][k][lane];
                    const q4kw_f16x8_t bu1 = *(const q4kw_f16x8_t *) &sWf[wm * 2 + 1][k][lane];
                    const q4kw_f16x8_t bg0 = *(const q4kw_f16x8_t *) &sWf[4 + wm * 2 + 0][k][lane];
                    const q4kw_f16x8_t bg1 = *(const q4kw_f16x8_t *) &sWf[4 + wm * 2 + 1][k][lane];
#pragma unroll
                    for (int tn = 0; tn < NT_N; ++tn) {
                        const q4kw_f16x8_t ay = *(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][k][lane];
                        acc_u[0][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bu0, acc_u[0][tn]);
                        acc_u[1][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bu1, acc_u[1][tn]);
                        acc_g[0][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bg0, acc_g[0][tn]);
                        acc_g[1][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bg1, acc_g[1][tn]);
                    }
                }
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm) {
        const int i = (m_tile0 + wm * NT_M + tm) * 16 + row_in;
        if (i < nrows) {
#pragma unroll
            for (int tn = 0; tn < NT_N; ++tn)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = (n_tile0 + wn * NT_N + tn) * 16 + 8 * half + v;
                    if (j < ncols) {
                        const float g = acc_g[tm][tn][v];
                        dst[int64_t(j) * nrows + i] = (g / (1.0f + __expf(-g))) * acc_u[tm][tn][v];
                    }
                }
        }
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, Y, dst, nunits, nrows, ncols);
#endif
}


// =========================================================================
// K-family layout-preserving prefill (Q6_K)
// The cooperative kernels below group 256 values of a weight row into 16-value chunks (kc = 0..15)
// and run a phase loop over 8 pairs (ph = 0..7, kc0 = 2*ph), with the per-phase block pointer,
// scale and 16-value fragment loader supplied by qkw_traits<QT>.  Q8_0 and IQ4_XS loaders were
// tried and dropped (measurements above) -- Q6_K is the only K-family type carried here.
// =========================================================================
#if defined(RDNA4)
static __device__ __forceinline__ uint32_t q6kw_ld_u32(const uint8_t * p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
static __device__ __forceinline__ float qkw_d(const block_q6_K * __restrict__ b) {
    return __half2float(*(const __half *)((const char *) b + offsetof(block_q6_K, d)));
}

static __device__ __forceinline__ q4kw_f16x8_t q6kw_load_frag(
        const block_q6_K * __restrict__ b, int kc, int lane, float d) {
    const int ip   = kc >> 3;
    const int kk0  = (kc & 7) * 16;
    const int half = lane >> 4;
    const uint8_t * qlp = b->ql + 64 * ip + (kk0 & 63) + half * 8;
    const uint8_t * qhp = b->qh + 32 * ip + (kk0 & 31) + half * 8;
    const uint32_t ql0 = q6kw_ld_u32(qlp);
    const uint32_t ql1 = q6kw_ld_u32(qlp + 4);
    const uint32_t qh0 = q6kw_ld_u32(qhp);
    const uint32_t qh1 = q6kw_ld_u32(qhp + 4);
    const bool hi_nib = (kk0 & 64) != 0;
    const int shift   = ((kk0 >> 5) & 3) * 2;
    uint32_t q0, q1;
    if (hi_nib) { q0 = (ql0 >> 4) & 0x0F0F0F0Fu; q1 = (ql1 >> 4) & 0x0F0F0F0Fu; }
    else        { q0 =  ql0       & 0x0F0F0F0Fu; q1 =  ql1       & 0x0F0F0F0Fu; }
    q0 |= (((qh0 >> shift) & 0x03030303u) << 4);
    q1 |= (((qh1 >> shift) & 0x03030303u) << 4);
    const float sc = d * (float) b->scales[kc];
    const __half2 sc2 = __float2half2_rn(sc);
    const __half2 mn2 = __float2half2_rn(-32.0f * sc);
    return q4kw_dequant8_f16_raw(q0, q1, sc2, mn2);
}

template <int QT> struct qkw_traits;

// Q6_K: one 256-value block per unit; scales are per 16-value chunk (inside load_frag), d per unit.
template <> struct qkw_traits<2> {
    using BLK = block_q6_K;
    static __device__ __forceinline__ const BLK * unit_ptr(const BLK * W, int64_t row, int nunits, int iu) {
        return W + row * nunits + iu;
    }
    static __device__ __forceinline__ float unit_scale(const BLK * unit) { return qkw_d(unit); }
    static __device__ __forceinline__ const BLK * phase_ptr(const BLK * unit, int) { return unit; }
    static __device__ __forceinline__ float phase_scale(const BLK *, int, float unit_d) { return unit_d; }
    static __device__ __forceinline__ q4kw_f16x8_t load_frag(const BLK * pb, int ph, int sub, int lane, float d) {
        return q6kw_load_frag(pb, 2 * ph + sub, lane, d);
    }
};

#endif // defined(RDNA4)

template <int QT, int WM, int WN, int NT_M, int NT_N>
__launch_bounds__(WM * WN * 32, 2)
static __global__ void k_qkw_prefill_f16_coop(
        const typename q4kw_block_t<QT>::type * __restrict__ W,
        const f16_tile    * __restrict__ Y,
        float             * __restrict__ dst,
        int nunits, int nrows, int ncols) {
#if defined(RDNA4)
    using BLK = typename q4kw_block_t<QT>::type;
    using TR  = qkw_traits<QT>;
    constexpr int NWARPS  = WM * WN;
    constexpr int TILES_M = WM * NT_M;
    constexpr int TILES_N = WN * NT_N;
    static_assert(NWARPS == TILES_M, "QK coop requires NWARPS == TILES_M");

    const int grid_m = (nrows + TILES_M * 16 - 1) / (TILES_M * 16);
    const int grid_n = (ncols + TILES_N * 16 - 1) / (TILES_N * 16);
    const int lin = blockIdx.x;
    constexpr int GROUP_N = 8;
    const int group_id = lin / (grid_m * GROUP_N);
    const int first_n  = group_id * GROUP_N;
    const int group_w  = min(GROUP_N, grid_n - first_n);
    const int in_grp   = lin - group_id * (grid_m * GROUP_N);
    const int bm       = in_grp / group_w;
    const int bn       = first_n + (in_grp % group_w);

    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y;
    const int wm     = wid / WN;
    const int wn     = wid % WN;
    const int tid    = wid * 32 + lane;
    const int row_in = lane & 15;
    const int half   = lane >> 4;

    __shared__ int4 sY[TILES_N][2][32];
    __shared__ int4 sWf[TILES_M][2][32];

    q4kw_f32x8_t acc[NT_M][NT_N];
#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm)
#pragma unroll
        for (int tn = 0; tn < NT_N; ++tn) acc[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_tile0      = bm * TILES_M;
    const int n_tile0      = bn * TILES_N;
    const int ntiles_m_tot = nrows / 16;
    const int ntiles_n_tot = (ncols + 15) / 16;
    const int my_w_gt      = min(m_tile0 + wid, ntiles_m_tot - 1);

    for (int iu = 0; iu < nunits; ++iu) {
        const BLK * my_unit = TR::unit_ptr(W, (int64_t) (my_w_gt * 16 + row_in), nunits, iu);
        const float unit_d = TR::unit_scale(my_unit);
#pragma unroll 1
        for (int ph = 0; ph < 8; ++ph) {
            const int kc0 = 2 * ph;
            constexpr int TOT_Y = TILES_N * 2 * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                const int tn = idx >> 6, kc = (idx >> 5) & 1, ln = idx & 31;
                const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
            }
            const BLK * pb = TR::phase_ptr(my_unit, ph);
            const float ph_scale = TR::phase_scale(pb, ph, unit_d);
            const q4kw_f16x8_t b0 = TR::load_frag(pb, ph, 0, lane, ph_scale);
            const q4kw_f16x8_t b1 = TR::load_frag(pb, ph, 1, lane, ph_scale);
            sWf[wid][0][lane] = *(const int4 *) &b0;
            sWf[wid][1][lane] = *(const int4 *) &b1;
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                q4kw_f16x8_t bw[NT_M];
#pragma unroll
                for (int tm = 0; tm < NT_M; ++tm) bw[tm] = *(const q4kw_f16x8_t *) &sWf[wm * NT_M + tm][k][lane];
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    const q4kw_f16x8_t ay = *(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][k][lane];
#pragma unroll
                    for (int tm = 0; tm < NT_M; ++tm) {
                        acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bw[tm], acc[tm][tn]);
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm) {
        const int i = (m_tile0 + wm * NT_M + tm) * 16 + row_in;
        if (i < nrows) {
#pragma unroll
            for (int tn = 0; tn < NT_N; ++tn)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = (n_tile0 + wn * NT_N + tn) * 16 + 8 * half + v;
                    if (j < ncols) dst[int64_t(j) * nrows + i] = acc[tm][tn][v];
                }
        }
    }
#else
    GGML_UNUSED_VARS(W, Y, dst, nunits, nrows, ncols);
#endif
}

template <int QT>
__launch_bounds__(256, 2)
static __global__ void k_qkw_prefill_f16_coop_swiglu(
        const typename q4kw_block_t<QT>::type * __restrict__ W_up,
        const typename q4kw_block_t<QT>::type * __restrict__ W_gate,
        const f16_tile    * __restrict__ Y,
        float             * __restrict__ dst,
        int nunits, int nrows, int ncols) {
#if defined(RDNA4)
    using BLK = typename q4kw_block_t<QT>::type;
    using TR  = qkw_traits<QT>;
    constexpr int WM = 2, WN = 4, NT_M = 2, NT_N = 2;
    constexpr int NWARPS  = 8;
    constexpr int TILES_M = 4;
    constexpr int TILES_N = 8;

    const int grid_m = (nrows + TILES_M * 16 - 1) / (TILES_M * 16);
    const int grid_n = (ncols + TILES_N * 16 - 1) / (TILES_N * 16);
    const int lin = blockIdx.x;
    constexpr int GROUP_N = 8;
    const int group_id = lin / (grid_m * GROUP_N);
    const int first_n  = group_id * GROUP_N;
    const int group_w  = min(GROUP_N, grid_n - first_n);
    const int in_grp   = lin - group_id * (grid_m * GROUP_N);
    const int bm       = in_grp / group_w;
    const int bn       = first_n + (in_grp % group_w);

    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y;
    const int wm     = wid / WN;
    const int wn     = wid % WN;
    const int tid    = wid * 32 + lane;
    const int row_in = lane & 15;
    const int half   = lane >> 4;

    __shared__ int4 sY[TILES_N][2][32];
    __shared__ int4 sWf[8][2][32];

    q4kw_f32x8_t acc_u[NT_M][NT_N];
    q4kw_f32x8_t acc_g[NT_M][NT_N];
#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm)
#pragma unroll
        for (int tn = 0; tn < NT_N; ++tn) {
            acc_u[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};
            acc_g[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};
        }

    const int m_tile0      = bm * TILES_M;
    const int n_tile0      = bn * TILES_N;
    const int ntiles_m_tot = nrows / 16;
    const int ntiles_n_tot = (ncols + 15) / 16;
    const BLK * my_W_base = (wid < 4) ? W_up : W_gate;
    const int my_w_gt = min(m_tile0 + (wid & 3), ntiles_m_tot - 1);

    for (int iu = 0; iu < nunits; ++iu) {
        const BLK * my_unit = TR::unit_ptr(my_W_base, (int64_t) (my_w_gt * 16 + row_in), nunits, iu);
        const float unit_d = TR::unit_scale(my_unit);
#pragma unroll 1
        for (int ph = 0; ph < 8; ++ph) {
            const int kc0 = 2 * ph;
            constexpr int TOT_Y = TILES_N * 2 * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                const int tn = idx >> 6, kc = (idx >> 5) & 1, ln = idx & 31;
                const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
            }
            const BLK * pb = TR::phase_ptr(my_unit, ph);
            const float ph_scale = TR::phase_scale(pb, ph, unit_d);
            const q4kw_f16x8_t b0 = TR::load_frag(pb, ph, 0, lane, ph_scale);
            const q4kw_f16x8_t b1 = TR::load_frag(pb, ph, 1, lane, ph_scale);
            sWf[wid][0][lane] = *(const int4 *) &b0;
            sWf[wid][1][lane] = *(const int4 *) &b1;
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const q4kw_f16x8_t bu0 = *(const q4kw_f16x8_t *) &sWf[wm * 2 + 0][k][lane];
                const q4kw_f16x8_t bu1 = *(const q4kw_f16x8_t *) &sWf[wm * 2 + 1][k][lane];
                const q4kw_f16x8_t bg0 = *(const q4kw_f16x8_t *) &sWf[4 + wm * 2 + 0][k][lane];
                const q4kw_f16x8_t bg1 = *(const q4kw_f16x8_t *) &sWf[4 + wm * 2 + 1][k][lane];
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    const q4kw_f16x8_t ay = *(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][k][lane];
                    acc_u[0][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bu0, acc_u[0][tn]);
                    acc_u[1][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bu1, acc_u[1][tn]);
                    acc_g[0][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bg0, acc_g[0][tn]);
                    acc_g[1][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bg1, acc_g[1][tn]);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm) {
        const int i = (m_tile0 + wm * NT_M + tm) * 16 + row_in;
        if (i < nrows) {
#pragma unroll
            for (int tn = 0; tn < NT_N; ++tn)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = (n_tile0 + wn * NT_N + tn) * 16 + 8 * half + v;
                    if (j < ncols) {
                        const float g = acc_g[tm][tn][v];
                        dst[int64_t(j) * nrows + i] = (g / (1.0f + __expf(-g))) * acc_u[tm][tn][v];
                    }
                }
        }
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, Y, dst, nunits, nrows, ncols);
#endif
}

template <int QT>
__launch_bounds__(256, 2)
static __global__ void k_qkw_prefill_f16_coop_multi(
        const q4kw_pf_multi_args<QT> args,
        const f16_tile * __restrict__ Y,
        int nunits, int ncols) {
#if defined(RDNA4)
    using BLK = typename q4kw_block_t<QT>::type;
    using TR  = qkw_traits<QT>;
    constexpr int WM = 2, WN = 4, NT_M = 4, NT_N = 2;
    constexpr int NWARPS  = 8;
    constexpr int TILES_M = 8;
    constexpr int TILES_N = 8;

    const int grid_m = args.tot_bm;
    const int grid_n = (ncols + TILES_N * 16 - 1) / (TILES_N * 16);
    const int lin = blockIdx.x;
    constexpr int GROUP_N = 8;
    const int group_id = lin / (grid_m * GROUP_N);
    const int first_n  = group_id * GROUP_N;
    const int group_w  = min(GROUP_N, grid_n - first_n);
    const int in_grp   = lin - group_id * (grid_m * GROUP_N);
    const int bm_glob  = in_grp / group_w;
    const int bn       = first_n + (in_grp % group_w);

    int item = 0;
#pragma unroll
    for (int k = 1; k < 4; ++k) {
        if (k < args.n_items && bm_glob >= args.bm_off[k]) item = k;
    }
    const int bm    = bm_glob - args.bm_off[item];
    const int nrows = args.nrows[item];
    const BLK * W = args.W[item];
    float * dst          = args.dst[item];

    const int lane   = threadIdx.x;
    const int wid    = threadIdx.y;
    const int wm     = wid / WN;
    const int wn     = wid % WN;
    const int tid    = wid * 32 + lane;
    const int row_in = lane & 15;
    const int half   = lane >> 4;

    __shared__ int4 sY[TILES_N][2][32];
    __shared__ int4 sWf[TILES_M][2][32];

    q4kw_f32x8_t acc[NT_M][NT_N];
#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm)
#pragma unroll
        for (int tn = 0; tn < NT_N; ++tn) acc[tm][tn] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_tile0      = bm * TILES_M;
    const int n_tile0      = bn * TILES_N;
    const int ntiles_m_tot = nrows / 16;
    const int ntiles_n_tot = (ncols + 15) / 16;
    const int my_w_gt      = min(m_tile0 + wid, ntiles_m_tot - 1);

    for (int iu = 0; iu < nunits; ++iu) {
        const BLK * my_unit = TR::unit_ptr(W, (int64_t) (my_w_gt * 16 + row_in), nunits, iu);
        const float unit_d = TR::unit_scale(my_unit);
#pragma unroll 1
        for (int ph = 0; ph < 8; ++ph) {
            const int kc0 = 2 * ph;
            constexpr int TOT_Y = TILES_N * 2 * 32;
#pragma unroll
            for (int idx = tid; idx < TOT_Y; idx += NWARPS * 32) {
                const int tn = idx >> 6, kc = (idx >> 5) & 1, ln = idx & 31;
                const int gt = min(n_tile0 + tn, ntiles_n_tot - 1);
                sY[tn][kc][ln] = Y[int64_t(gt) * nunits + iu].h[kc0 + kc][ln];
            }
            const BLK * pb = TR::phase_ptr(my_unit, ph);
            const float ph_scale = TR::phase_scale(pb, ph, unit_d);
            const q4kw_f16x8_t b0 = TR::load_frag(pb, ph, 0, lane, ph_scale);
            const q4kw_f16x8_t b1 = TR::load_frag(pb, ph, 1, lane, ph_scale);
            sWf[wid][0][lane] = *(const int4 *) &b0;
            sWf[wid][1][lane] = *(const int4 *) &b1;
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                q4kw_f16x8_t bw[NT_M];
#pragma unroll
                for (int tm = 0; tm < NT_M; ++tm) bw[tm] = *(const q4kw_f16x8_t *) &sWf[wm * NT_M + tm][k][lane];
#pragma unroll
                for (int tn = 0; tn < NT_N; ++tn) {
                    const q4kw_f16x8_t ay = *(const q4kw_f16x8_t *) &sY[wn * NT_N + tn][k][lane];
#pragma unroll
                    for (int tm = 0; tm < NT_M; ++tm)
                        acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ay, bw[tm], acc[tm][tn]);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int tm = 0; tm < NT_M; ++tm) {
        const int i = (m_tile0 + wm * NT_M + tm) * 16 + row_in;
        if (i < nrows) {
#pragma unroll
            for (int tn = 0; tn < NT_N; ++tn)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = (n_tile0 + wn * NT_N + tn) * 16 + 8 * half + v;
                    if (j < ncols) dst[int64_t(j) * nrows + i] = acc[tm][tn][v];
                }
        }
    }
#else
    GGML_UNUSED_VARS(args, Y, nunits, ncols);
#endif
}

// =========================================================================
// Host dispatch (Path B: layout-preserving prefill only)
// =========================================================================

static inline int q4kw_env_value() {
    static const int v = []() {
        const char * e = getenv("GGML_CUDA_Q4KW");
        return e == nullptr ? -1 : atoi(e);
    }();
    return v;
}
// RDNA4: default ON (GGML_CUDA_Q4KW=0 is the kill switch).  RDNA3/RDNA3.5: opt-in default OFF
// (GGML_CUDA_Q4KW=1 enables the gfx11 Q4_K prefill-only arm).  Absent/other arches: off.
static inline bool q4kw_enabled_rdna4() { return q4kw_env_value() != 0; }
static inline bool q4kw_enabled_rdna3() { return q4kw_env_value() == 1; }

// Opt-in mechanism census (GGML_CUDA_Q4KW_CENSUS=1): one INFO line per (op, weight type, shape class).
static inline bool q4kw_census_on() {
    static const bool on = []() {
        const char * e = getenv("GGML_CUDA_Q4KW_CENSUS");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}
static inline void q4kw_census_note(const char * op, ggml_type t, int nrows, int ncols, int nunits) {
    if (!q4kw_census_on()) {
        return;
    }
    static std::set<std::string> seen;
    const std::string key = std::string(op) + ":" + ggml_type_name(t);
    if (seen.emplace(key).second) {
        GGML_LOG_INFO("Q4KW CENSUS %s type=%s nrows=%d ncols=%d nunits=%d\n", op, ggml_type_name(t), nrows, ncols, nunits);
    }
}

static const f16_tile * q4kw_get_y_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        ggml_cuda_pool_alloc<f16_tile> & alloc) {
    const int ne10    = (int) src1->ne[0];
    const int ne11    = (int) src1->ne[1];
    const int nunits  = ne10 / QK_K;
    const int ncg     = (ne11 + 15) / 16;
    const int64_t s11 = src1->nb[1] / src1->nb[0];
    alloc.alloc((size_t) ncg * nunits);
    k_f32_to_f16_tile<<<dim3(ncg, nunits), 256, 0, ctx.stream()>>>(
        (const float *) src1->data, alloc.get(), ne11, nunits, s11);
    return alloc.get();
}

bool ggml_cuda_q4kw_should_use(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    const bool rdna4 = GGML_CUDA_CC_IS_RDNA4(cc);
    const bool rdna3 = GGML_CUDA_CC_IS_RDNA3(cc);
    if (!rdna4 && !rdna3) return false;
    if (rdna4 ? !q4kw_enabled_rdna4() : !q4kw_enabled_rdna3()) return false;
    if (!src0 || !src1 || !dst) return false;
    // The gfx11 arm is Q4_K only (Q5_K/Q6_K are RDNA4-only breadth); it reads the original block_q4_K layout.
    if (rdna3 ? src0->type != GGML_TYPE_Q4_K
              : (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K) ||
         src0->view_src != nullptr || !src0->data) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    // Path B: stock decode/verify path for T <= 32; Q4KW prefill only above it.
    if (src1->ne[1] <= 32) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (!ggml_is_contiguous(src0)) return false;
    if (src0->ne[0] % QK_K != 0 || src0->ne[1] % 16 != 0 || src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!src0->buffer || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    if (strncmp(src0->name, "token_embd", 10) == 0) return false;
    if (ggml_get_src_scale(dst, 0) != nullptr) return false;

    // Narrow-width performance guard (gfx1201 measurements; shared by the gfx11 opt-in arm):
    // the 128x128 cooperative tile pads the token width up to a multiple of 128, and a 128-row
    // tile needs enough 128-row blocks to fill the card.  At narrow widths the padded work and/or
    // the low block count made Q4KW slower than stock on the 27B FFN down shape (and Q6_K on
    // both shapes): e.g. n=48 Q4_K down 29.5 vs 48.8 TFLOPS; n=160 Q4_K up 61.3 vs 70.6;
    // n=320 Q6_K up 54.3 vs 57.3.  Keep Q4KW only where the selected tile is efficient (>=85 %
    // useful columns), there are at least 64 blocks (2 per WGP on gfx1201), and for Q6_K only at
    // 128-column-multiple widths >= 256 where it wins.  Tiny op-matrix fixtures (<4096 weight
    // blocks) bypass the guard so the weighted census probe still exercises the kernels.
    const int64_t nrows = src0->ne[1];
    const int64_t ncols = src1->ne[1];
    const int64_t nunits = src0->ne[0] / QK_K;
    if (nrows * nunits >= 4096) {
        if (src0->type == GGML_TYPE_Q6_K) {
            if (ncols < 256 || (ncols % 128) != 0) return false;
        }
        int tile_tokens = 128;
        int grid_n = (int) ((ncols + 127) / 128);
        if (ncols <= 48) {
            tile_tokens = 48;
            grid_n = 1;
        } else if (ncols <= 64) {
            tile_tokens = 64;
            grid_n = 1;
        } else if (ncols * 100 < (int64_t) grid_n * tile_tokens * 85) {
            return false;
        }
        const int64_t grid_m = (nrows + 127) / 128;
        if (grid_m * grid_n < 64) return false;
    }
    return true;
}

template <int QT>
static void q4kw_launch_prefill_f16(
        const typename q4kw_block_t<QT>::type * W, const f16_tile * Y, float * dst,
        int nunits, int nrows, int ncols, cudaStream_t stream) {
    if (ncols <= 48) {
        const int grid = ((nrows + 127) / 128) * ((ncols + 47) / 48);
        k_q4kw_prefill_f16<QT, 8, 1, 1, 3><<<grid, dim3(32, 8), 0, stream>>>(W, Y, dst, nunits, nrows, ncols);
    } else if (ncols <= 64) {
        const int grid = ((nrows + 127) / 128) * ((ncols + 63) / 64);
        k_q4kw_prefill_f16<QT, 8, 1, 1, 4><<<grid, dim3(32, 8), 0, stream>>>(W, Y, dst, nunits, nrows, ncols);
    } else {
        const int grid = ((nrows + 127) / 128) * ((ncols + 127) / 128);
        k_q4kw_prefill_f16_coop<QT, 2, 4, 4, 2><<<grid, dim3(32, 8), 0, stream>>>(W, Y, dst, nunits, nrows, ncols);
    }
}

template <int QT>
static void q4kw_launch_prefill_f16_rdna3(
        const typename q4kw_block_t<QT>::type * W, const f16_tile * Y, float * dst,
        int nunits, int nrows, int ncols, cudaStream_t stream) {
    if (ncols <= 48) {
        const int grid = ((nrows + 127) / 128) * ((ncols + 47) / 48);
        k_q4kw_prefill_f16<QT, 8, 1, 1, 3><<<grid, dim3(32, 8), 0, stream>>>(W, Y, dst, nunits, nrows, ncols);
    } else if (ncols <= 64) {
        const int grid = ((nrows + 127) / 128) * ((ncols + 63) / 64);
        k_q4kw_prefill_f16<QT, 8, 1, 1, 4><<<grid, dim3(32, 8), 0, stream>>>(W, Y, dst, nunits, nrows, ncols);
    } else {
        const int grid = ((nrows + 127) / 128) * ((ncols + 127) / 128);
        k_q4kw_prefill_f16<QT, 8, 1, 1, 8><<<grid, dim3(32, 8), 0, stream>>>(W, Y, dst, nunits, nrows, ncols);
    }
}

template <int QT>
static void qkw_launch_prefill_f16(
        const typename q4kw_block_t<QT>::type * W, const f16_tile * Y, float * dst,
        int nunits, int nrows, int ncols, cudaStream_t stream) {
    if (ncols <= 48) {
        const int grid = ((nrows + 127) / 128) * ((ncols + 47) / 48);
        k_qkw_prefill_f16_coop<QT, 8, 1, 1, 3><<<grid, dim3(32, 8), 0, stream>>>(W, Y, dst, nunits, nrows, ncols);
    } else if (ncols <= 64) {
        const int grid = ((nrows + 127) / 128) * ((ncols + 63) / 64);
        k_qkw_prefill_f16_coop<QT, 8, 1, 1, 4><<<grid, dim3(32, 8), 0, stream>>>(W, Y, dst, nunits, nrows, ncols);
    } else {
        const int grid = ((nrows + 127) / 128) * ((ncols + 127) / 128);
        k_qkw_prefill_f16_coop<QT, 2, 4, 4, 2><<<grid, dim3(32, 8), 0, stream>>>(W, Y, dst, nunits, nrows, ncols);
    }
}

template <int QT>
static void qkw_launch_multi_f16(
        const ggml_cuda_mmq_few_multi_item * items, int n_items,
        const f16_tile * Y, int nunits, int ncols, cudaStream_t stream) {
    using BLK = typename q4kw_block_t<QT>::type;
    q4kw_pf_multi_args<QT> args{};
    args.n_items = n_items;
    int tot_bm = 0;
    for (int k = 0; k < n_items; ++k) {
        args.W[k]      = (const BLK *) items[k].src0->data;
        args.dst[k]    = (float *) items[k].dst->data;
        args.nrows[k]  = (int) items[k].src0->ne[1];
        args.bm_off[k] = tot_bm;
        tot_bm        += (args.nrows[k] + 127) / 128;
    }
    args.bm_off[n_items] = tot_bm;
    args.tot_bm = tot_bm;
    const int grid = tot_bm * ((ncols + 127) / 128);
    k_qkw_prefill_f16_coop_multi<QT><<<grid, dim3(32, 8), 0, stream>>>(args, Y, nunits, ncols);
}

template <int QT>
static void qkw_launch_swiglu_f16(
        const ggml_tensor * up, const ggml_tensor * gate,
        const f16_tile * Y, float * dst, int nunits, int nrows, int ncols, cudaStream_t stream) {
    using BLK = typename q4kw_block_t<QT>::type;
    const int grid = ((nrows + 63) / 64) * ((ncols + 127) / 128);
    k_qkw_prefill_f16_coop_swiglu<QT><<<grid, dim3(32, 8), 0, stream>>>(
        (const BLK *) up->data, (const BLK *) gate->data, Y, dst, nunits, nrows, ncols);
}

void ggml_cuda_q4kw_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int nunits = (int) (src0->ne[0] / QK_K);
    const int nrows  = (int) src0->ne[1];
    const int ncols  = (int) src1->ne[1];
    cudaStream_t stream = ctx.stream();
    GGML_ASSERT(ncols > 32);
    q4kw_census_note("mul_mat", src0->type, nrows, ncols, nunits);
    ggml_cuda_pool_alloc<f16_tile> y_alloc(ctx.pool());
    const f16_tile * Y = q4kw_get_y_f16(ctx, src1, y_alloc);
    if (GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)) {
        GGML_ASSERT(src0->type == GGML_TYPE_Q4_K);
        q4kw_launch_prefill_f16_rdna3<0>((const block_q4_K *) src0->data, Y, (float *) dst->data, nunits, nrows, ncols, stream);
        return;
    }
    if (src0->type == GGML_TYPE_Q6_K) {
        qkw_launch_prefill_f16<2>((const block_q6_K *) src0->data, Y, (float *) dst->data, nunits, nrows, ncols, stream);
    } else if (src0->type == GGML_TYPE_Q5_K) {
        q4kw_launch_prefill_f16<1>((const block_q5_K *) src0->data, Y, (float *) dst->data, nunits, nrows, ncols, stream);
    } else {
        q4kw_launch_prefill_f16<0>((const block_q4_K *) src0->data, Y, (float *) dst->data, nunits, nrows, ncols, stream);
    }
}

void ggml_cuda_q4kw_mul_mat_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int nunits = (int) (src0_up->ne[0] / QK_K);
    const int nrows  = (int) src0_up->ne[1];
    const int ncols  = (int) src1->ne[1];
    cudaStream_t stream = ctx.stream();
    GGML_ASSERT(ncols > 32);
    GGML_ASSERT(src0_up->type == src0_gate->type);
    q4kw_census_note("swiglu", src0_up->type, nrows, ncols, nunits);
    ggml_cuda_pool_alloc<f16_tile> y_alloc(ctx.pool());
    const f16_tile * Y = q4kw_get_y_f16(ctx, src1, y_alloc);
    if (GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)) {
        GGML_ASSERT(src0_up->type == GGML_TYPE_Q4_K);
        const block_q4_K * Wu = (const block_q4_K *) src0_up->data;
        const block_q4_K * Wg = (const block_q4_K *) src0_gate->data;
        if (ncols <= 48) {
            const int grid = ((nrows + 63) / 64) * ((ncols + 47) / 48);
            k_q4kw_prefill_f16_swiglu<0, 4, 1, 3><<<grid, dim3(32, 4), 0, stream>>>(Wu, Wg, Y, (float *) dst->data, nunits, nrows, ncols);
        } else if (ncols <= 64) {
            const int grid = ((nrows + 63) / 64) * ((ncols + 63) / 64);
            k_q4kw_prefill_f16_swiglu<0, 4, 1, 4><<<grid, dim3(32, 4), 0, stream>>>(Wu, Wg, Y, (float *) dst->data, nunits, nrows, ncols);
        } else {
            const int grid = ((nrows + 63) / 64) * ((ncols + 127) / 128);
            k_q4kw_prefill_f16_swiglu<0, 4, 2, 4><<<grid, dim3(32, 8), 0, stream>>>(Wu, Wg, Y, (float *) dst->data, nunits, nrows, ncols);
        }
        return;
    }
    if (src0_up->type == GGML_TYPE_Q6_K) {
        qkw_launch_swiglu_f16<2>(src0_up, src0_gate, Y, (float *) dst->data, nunits, nrows, ncols, stream);
    } else if (src0_up->type == GGML_TYPE_Q5_K) {
        const block_q5_K * Wu = (const block_q5_K *) src0_up->data;
        const block_q5_K * Wg = (const block_q5_K *) src0_gate->data;
        if (ncols <= 48) {
            const int grid = ((nrows + 63) / 64) * ((ncols + 47) / 48);
            k_q4kw_prefill_f16_swiglu<1, 4, 1, 3><<<grid, dim3(32, 4), 0, stream>>>(Wu, Wg, Y, (float *) dst->data, nunits, nrows, ncols);
        } else if (ncols <= 64) {
            const int grid = ((nrows + 63) / 64) * ((ncols + 63) / 64);
            k_q4kw_prefill_f16_swiglu<1, 4, 1, 4><<<grid, dim3(32, 4), 0, stream>>>(Wu, Wg, Y, (float *) dst->data, nunits, nrows, ncols);
        } else {
            const int grid = ((nrows + 63) / 64) * ((ncols + 127) / 128);
            k_q4kw_prefill_f16_coop_swiglu<1><<<grid, dim3(32, 8), 0, stream>>>(Wu, Wg, Y, (float *) dst->data, nunits, nrows, ncols);
        }
    } else {
        const block_q4_K * Wu = (const block_q4_K *) src0_up->data;
        const block_q4_K * Wg = (const block_q4_K *) src0_gate->data;
        if (ncols <= 48) {
            const int grid = ((nrows + 63) / 64) * ((ncols + 47) / 48);
            k_q4kw_prefill_f16_swiglu<0, 4, 1, 3><<<grid, dim3(32, 4), 0, stream>>>(Wu, Wg, Y, (float *) dst->data, nunits, nrows, ncols);
        } else if (ncols <= 64) {
            const int grid = ((nrows + 63) / 64) * ((ncols + 63) / 64);
            k_q4kw_prefill_f16_swiglu<0, 4, 1, 4><<<grid, dim3(32, 4), 0, stream>>>(Wu, Wg, Y, (float *) dst->data, nunits, nrows, ncols);
        } else {
            const int grid = ((nrows + 63) / 64) * ((ncols + 127) / 128);
            k_q4kw_prefill_f16_coop_swiglu<0><<<grid, dim3(32, 8), 0, stream>>>(Wu, Wg, Y, (float *) dst->data, nunits, nrows, ncols);
        }
    }
}

void ggml_cuda_q4kw_mul_mat_multi(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_mmq_few_multi_item * items,
        int n_items,
        const ggml_tensor * src1) {
    const int nunits = (int) (items[0].src0->ne[0] / QK_K);
    const int ncols  = (int) src1->ne[1];
    cudaStream_t stream = ctx.stream();
    GGML_ASSERT(ncols > 32);
    ggml_cuda_pool_alloc<f16_tile> y_alloc(ctx.pool());
    const f16_tile * Y = q4kw_get_y_f16(ctx, src1, y_alloc);
    const ggml_type qtype = items[0].src0->type;
    q4kw_census_note("multi", qtype, (int) items[0].src0->ne[1], ncols, nunits);
    for (int k = 1; k < n_items; ++k) GGML_ASSERT(items[k].src0->type == qtype);
    if (GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)) {
        GGML_ASSERT(qtype == GGML_TYPE_Q4_K);
        for (int k = 0; k < n_items; ++k) {
            q4kw_launch_prefill_f16_rdna3<0>((const block_q4_K *) items[k].src0->data, Y, (float *) items[k].dst->data,
                nunits, (int) items[k].src0->ne[1], ncols, stream);
        }
        return;
    }
    if (qtype == GGML_TYPE_Q6_K) {
        qkw_launch_multi_f16<2>(items, n_items, Y, nunits, ncols, stream);
    } else if (qtype == GGML_TYPE_Q5_K) {
        if (ncols > 64) {
            q4kw_pf_multi_args<1> args{};
            args.n_items = n_items;
            int tot_bm = 0;
            for (int k = 0; k < n_items; ++k) {
                args.W[k]      = (const block_q5_K *) items[k].src0->data;
                args.dst[k]    = (float *) items[k].dst->data;
                args.nrows[k]  = (int) items[k].src0->ne[1];
                args.bm_off[k] = tot_bm;
                tot_bm        += (args.nrows[k] + 127) / 128;
            }
            args.bm_off[n_items] = tot_bm;
            args.tot_bm = tot_bm;
            const int grid = tot_bm * ((ncols + 127) / 128);
            k_q4kw_prefill_f16_coop_multi<1><<<grid, dim3(32, 8), 0, stream>>>(args, Y, nunits, ncols);
        } else {
            for (int k = 0; k < n_items; ++k) {
                q4kw_launch_prefill_f16<1>((const block_q5_K *) items[k].src0->data, Y, (float *) items[k].dst->data, nunits, (int) items[k].src0->ne[1], ncols, stream);
            }
        }
    } else {
        if (ncols > 64) {
            q4kw_pf_multi_args<0> args{};
            args.n_items = n_items;
            int tot_bm = 0;
            for (int k = 0; k < n_items; ++k) {
                args.W[k]      = (const block_q4_K *) items[k].src0->data;
                args.dst[k]    = (float *) items[k].dst->data;
                args.nrows[k]  = (int) items[k].src0->ne[1];
                args.bm_off[k] = tot_bm;
                tot_bm        += (args.nrows[k] + 127) / 128;
            }
            args.bm_off[n_items] = tot_bm;
            args.tot_bm = tot_bm;
            const int grid = tot_bm * ((ncols + 127) / 128);
            k_q4kw_prefill_f16_coop_multi<0><<<grid, dim3(32, 8), 0, stream>>>(args, Y, nunits, ncols);
        } else {
            for (int k = 0; k < n_items; ++k) {
                q4kw_launch_prefill_f16<0>((const block_q4_K *) items[k].src0->data, Y, (float *) items[k].dst->data, nunits, (int) items[k].src0->ne[1], ncols, stream);
            }
        }
    }
}

#else // !GGML_USE_HIP

bool ggml_cuda_q4kw_should_use(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) { return false; }
void ggml_cuda_q4kw_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {}
void ggml_cuda_q4kw_mul_mat_glu(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {}
void ggml_cuda_q4kw_mul_mat_multi(ggml_backend_cuda_context &, const ggml_cuda_mmq_few_multi_item *, int, const ggml_tensor *) {}

#endif // GGML_USE_HIP

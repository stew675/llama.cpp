#include "common-context.cuh"
#include "common-float.cuh"
#include "common.cuh"
#include "common-rdna-host.cuh"
#include "mmb.cuh"
#include "moe-expert-cache.h"
#include "unary.cuh"
#include <unordered_map>
#include <map>
#include <utility>
#include "mmid.cuh"
#include "mmvf.cuh"
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unordered_set>
#include <mutex>
#include <atomic>
#include <cstdint>
#include <string>

namespace {

typedef float v8f  __attribute__((ext_vector_type(8)));

// Fragment-layout shim.  Both gens compute a 16x16x16 tile with fp32 accumulation; only the lane
// bookkeeping differs (gated_delta_net_chunked_bf16.cu vs ..._gfx11.cu):
//   gfx11: 16 halfs/lane (the whole K row), accumulator m = 2*e + hi
//   gfx12:  8 halfs/lane ("two runs of four": k = 4*hi + {0..3} and 4*hi + 8 + {0..3}), m = 8*hi + e
#if defined(RDNA4)
typedef short    mmb_frag_t      __attribute__((ext_vector_type(8)));
typedef __bf16   mmb_bf16_frag_t __attribute__((ext_vector_type(8)));
typedef _Float16 mmb_f16_frag_t  __attribute__((ext_vector_type(8)));
#define MMB_ACC_M(e, hi) (8*(hi) + (e))
// K-contiguous fragment from a 16-wide LDS row: this lane's two runs of four.
__device__ __forceinline__ mmb_frag_t mmb_ld_frag(const uint16_t * p, const int hi) {
    const uint16_t * q = p + 4 * hi;
    return __builtin_bit_cast(mmb_frag_t, (uint2[2]){*reinterpret_cast<const uint2 *>(q), *reinterpret_cast<const uint2 *>(q + 8)});
}
#else
typedef short mmb_frag_t      __attribute__((ext_vector_type(16)));
typedef short mmb_bf16_frag_t __attribute__((ext_vector_type(16)));
typedef short mmb_f16_frag_t  __attribute__((ext_vector_type(16)));
#define MMB_ACC_M(e, hi) (2*(e) + (hi))
// gfx11 keeps the whole 16-half row in one lane.  A macro (not a function) so the preprocessed
// source at every call site is the original expression -- the gfx11 asm stays bit-identical.
#define mmb_ld_frag(p, hi) (__builtin_bit_cast(mmb_frag_t, (uint4[2]){*reinterpret_cast<const uint4 *>(p), *reinterpret_cast<const uint4 *>((p) + 8)}))
#endif
constexpr int MMB_BK = 64, MMB_NT = 256, MMB_LDS_STRIDE = MMB_BK + 8;

__device__ __forceinline__ uint16_t mmb_f2bf(float f) { uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
// RNE float->bf16.  `v_cvt_pk_bf16_f32` does not exist on gfx11, and `__bf16` lowers to a
// truncating convert (10/4096 values differ from RNE), so the rounding is done in integer and the
// pair is assembled with `v_perm_b32` (bytes 2,3 of each rounded word) -- one instruction where the
// shift/or form needed two, and no `>>16` per value.  Selector 0x03020706 = {ua.b2, ua.b3, ub.b2,
// ub.b3}: v_perm's byte 0..3 come from its second operand, 4..7 from its first.  Bit-identical
// (incl. +0/-0, `d == 0` weights) -- verified 1M random pairs, `PPL`/greedy/width gates.
// The shift/or form.  Kept for the IQ3 dequants: they are LUT-latency bound and the v_perm form,
// which needs all eight rounded words before it can start, is measurably slower there
// (IQ3_S GLU 1318 -> 1355 ms without DBUF, 1225 -> 1258 with).  Every other dequant prefers perm.
__device__ __forceinline__ uint32_t mmb_pack2_so(float a, float b) { return (uint32_t)mmb_f2bf(a) | ((uint32_t)mmb_f2bf(b) << 16); }

__device__ __forceinline__ uint32_t mmb_pack2(float a, float b) {
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ua, ub, 0x03020706u);
}
__constant__ int8_t mmb_kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ __forceinline__ float mmb_h2f(uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }

// Portable WMMA dispatch: gfx12 renamed the builtins and uses the 8-half fragment above; gfx11 keeps
// the first-gen builtin and its 16-half fragment.  The kernels are runtime-gated to RDNA3_5/RDNA4
// (mmb_enabled), so only the matching arm is ever launched.
__device__ __forceinline__ v8f mmb_wmma_bf16(mmb_frag_t a, mmb_frag_t b, v8f c) {
#if defined(RDNA4)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(mmb_bf16_frag_t, a), __builtin_bit_cast(mmb_bf16_frag_t, b), c);
#elif defined(RDNA3)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    return c; // RDNA1/RDNA2: no WMMA; mmb_enabled() is false so this is never executed
#endif
}
__device__ __forceinline__ v8f mmb_wmma_f16(mmb_frag_t a, mmb_frag_t b, v8f c) {
#if defined(RDNA4)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(mmb_f16_frag_t, a), __builtin_bit_cast(mmb_f16_frag_t, b), c);
#elif defined(RDNA3)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    return c; // RDNA1/RDNA2: no WMMA; mmb_enabled() is false so this is never executed
#endif
}

__global__ void mmb_cvt_f32_bf16(const float * __restrict__ x, uint16_t * __restrict__ y, const size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n) {
        const float4 a = *(const float4 *)(x + i), b = *(const float4 *)(x + i + 4);
        uint4 o; o.x = mmb_pack2(a.x, a.y); o.y = mmb_pack2(a.z, a.w); o.z = mmb_pack2(b.x, b.y); o.w = mmb_pack2(b.z, b.w);
        *(uint4 *)(y + i) = o;
    } else {
        for (; i < n; ++i) y[i] = mmb_f2bf(x[i]);
    }
}

// dequantize one weight row's 64-value quarter of an IQ4_XS super-block (136 B: half d, uint16
// scales_h, uint8 scales_l[4], qs[128]).  Same nibble LUT as IQ4_NL; the 6-bit sub-block scale is
// split scale = (scales_l[q4] nibble) | (scales_h bits 4*q4 .. +1) << 4, then value = d*(scale-32)*kv.
__device__ __forceinline__ void mmb_dq_row_iq4xs(const uint8_t * base, const int q4, uint32_t * arow) {
    const float dh = mmb_h2f(*(const uint16_t *) base);
    const uint32_t sh = *(const uint16_t *)(base + 2);
    const uint32_t sl = *(const uint8_t  *)(base + 4 + q4);
    const uint32_t * qA = (const uint32_t *)(base + 8 + 32 * q4);
    const uint32_t * qB = (const uint32_t *)(base + 8 + 32 * q4 + 16);
    const int sA = (int)((sl & 0xf) | (((sh >> (4 * q4))     & 3) << 4));
    const int sB = (int)((sl >> 4)  | (((sh >> (4 * q4 + 2)) & 3) << 4));
    const float dA = dh * (float)(sA - 32), dB = dh * (float)(sB - 32);
    const uint32_t L0 = 0x3f2d1801u, L1 = 0x766a5d4fu, L2 = 0xa6998d81u, L3 = 0xf1d9c5b5u;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = blk ? dB : dA; const float md = -128.0f * d; const uint32_t * q = blk ? qB : qA; uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t nib[2] = { v & 0x0F0F0F0Fu, (v >> 4) & 0x0F0F0F0Fu };
            float x[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t n = nib[h];
                const uint32_t sel = n & 0x07070707u;
                const uint32_t pA = __builtin_amdgcn_perm(L1, L0, sel);
                const uint32_t pB = __builtin_amdgcn_perm(L3, L2, sel);
                const uint32_t m  = ((n >> 3) & 0x01010101u) * 0xFFu;
                const uint32_t u  = (pA & ~m) | (pB & m);
                x[h][0] = fmaf((float)(u & 0xFFu), d, md);
                x[h][1] = fmaf((float)((u >> 8) & 0xFFu), d, md);
                x[h][2] = fmaf((float)((u >> 16) & 0xFFu), d, md);
                x[h][3] = fmaf((float)(u >> 24), d, md);
            }
            out[2*w]         = mmb_pack2(x[0][0], x[0][1]); out[2*w + 1]     = mmb_pack2(x[0][2], x[0][3]);
            out[8 + 2*w]     = mmb_pack2(x[1][0], x[1][1]); out[8 + 2*w + 1] = mmb_pack2(x[1][2], x[1][3]);
        }
    }
}

// dequantize one weight row's 64-value quarter of a Q3_K super-block (110 B: hmask[32], qs[64],
// scales[12], half d) into 64 bf16.  Quarter q4: half n = q4>>1; two 32-value groups at j =
// 2*(q4&1)+jj, 2-bit field shift 2*j, high bit hmask bit (4n+j); 16-value sub-blocks is0 carry the
// 6-bit scale.  value = d*(scale-32) * ((qs>>shift)&3 - (high ? 0 : 4)).
__device__ __forceinline__ void mmb_dq_row_q3k(const uint8_t * base, const int q4, uint32_t * arow) {
    const uint8_t * hm = base;
    const uint8_t * qn = base + 32 + 32 * (q4 >> 1);
    const uint8_t * sc = base + 96;
    const float d = mmb_h2f(*(const uint16_t *)(base + 108));
    const int n = q4 >> 1;
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
        const int j = 2 * (q4 & 1) + jj;
        const int shift = 2 * j;
        const uint32_t m = 1u << (4 * n + j);
        uint32_t * out = arow + 16 * jj;
#pragma unroll
        for (int is0 = 0; is0 < 2; ++is0) {
            const int is = 8 * n + 2 * j + is0;
            int us;
            if (is < 4)       us = (sc[is] & 0xF) | (((sc[is + 8] >> 0) & 3) << 4);
            else if (is < 8)  us = (sc[is] & 0xF) | (((sc[is + 4] >> 2) & 3) << 4);
            else if (is < 12) us = (sc[is - 8] >> 4) | (((sc[is]     >> 4) & 3) << 4);
            else              us = (sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3) << 4);
            const float dl = d * (float)(us - 32);
#pragma unroll
            for (int l = 0; l < 16; l += 2) {
                const int li = 16 * is0 + l;
                const float v0 = dl * (float)((int)((qn[li]     >> shift) & 3) - ((hm[li]     & m) ? 0 : 4));
                const float v1 = dl * (float)((int)((qn[li + 1] >> shift) & 3) - ((hm[li + 1] & m) ? 0 : 4));
                out[li / 2] = mmb_pack2(v0, v1);
            }
        }
    }
}

// dequantize one weight row's 64-value quarter of an IQ3_XXS super-block (98 B: half d, qs[96]) into
// 64 bf16.  Quarter q4 = groups ib = 2*q4, 2*q4+1; each group is 4x8 values from the 256-entry grid
// with signs + a 4-bit sub-scale packed into the gas word at qs[64 + 4*ib].
__device__ __forceinline__ void mmb_dq_row_iq3xxs(const uint8_t * base, const int q4, uint32_t * arow) {
    const float d0 = mmb_h2f(*(const uint16_t *) base);
    const uint8_t * qs = base + 2;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2 * q4 + g;
        const uint8_t * q3 = qs + 8 * ib;
        const uint32_t aux32 = *(const uint32_t *)(qs + 64 + 4 * ib);
        const float d = d0 * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint32_t * out = arow + 16 * g;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t grid1 = iq3xxs_grid[q3[2 * il]];
            const uint32_t grid2 = iq3xxs_grid[q3[2 * il + 1]];
            const uint32_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g1 = d * (float)((grid1 >> (8 * j)) & 0xFFu);
                const float g2 = d * (float)((grid2 >> (8 * j)) & 0xFFu);
                v[j]     = (signs >> j)       & 1u ? -g1 : g1;
                v[4 + j] = (signs >> (4 + j)) & 1u ? -g2 : g2;
            }
            out[4 * il + 0] = mmb_pack2_so(v[0], v[1]);
            out[4 * il + 1] = mmb_pack2_so(v[2], v[3]);
            out[4 * il + 2] = mmb_pack2_so(v[4], v[5]);
            out[4 * il + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// dequantize one weight row's two consecutive IQ4_NL blocks (36 bytes) into 64 bf16 in LDS.
// LUT held in registers as (kv + 128) bytes and applied with v_perm_b32 (4 nibbles per op pair) instead of a per-lane
// indexed constant array (which lowers to one scalar-byte memory load per element). The value kv*d is produced as
// fma(kv+128, d, -128*d): -128*d is exact, so the single rounding equals RN(kv*d) -> bitwise the same BF16 as before.
__device__ __forceinline__ void mmb_dq_row36(const uint4 w0, const uint4 w1, const uint32_t w2, uint32_t * arow) {
    const uint32_t ws[9] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2};
    const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xffff)), d1 = mmb_h2f((uint16_t)(ws[4] >> 16));
    const uint32_t q0[4] = { (ws[0] >> 16) | (ws[1] << 16), (ws[1] >> 16) | (ws[2] << 16), (ws[2] >> 16) | (ws[3] << 16), (ws[3] >> 16) | (ws[4] << 16) };
    const uint32_t q1[4] = { ws[5], ws[6], ws[7], ws[8] };
    // kv + 128 = {1,24,45,63,79,93,106,118,129,141,153,166,181,197,217,241} packed little-endian, 4 per dword
    const uint32_t L0 = 0x3f2d1801u, L1 = 0x766a5d4fu, L2 = 0xa6998d81u, L3 = 0xf1d9c5b5u;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = blk ? d1 : d0; const float md = -128.0f * d; const uint32_t * q = blk ? q1 : q0; uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t nib[2] = { v & 0x0F0F0F0Fu, (v >> 4) & 0x0F0F0F0Fu };
            float x[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t n = nib[h];
                const uint32_t sel = n & 0x07070707u;
                const uint32_t pA = __builtin_amdgcn_perm(L1, L0, sel);   // entries 0..7
                const uint32_t pB = __builtin_amdgcn_perm(L3, L2, sel);   // entries 8..15
                const uint32_t m  = ((n >> 3) & 0x01010101u) * 0xFFu;      // 0xFF where the nibble >= 8
                const uint32_t u  = (pA & ~m) | (pB & m);
                x[h][0] = fmaf((float)(u & 0xFFu), d, md);
                x[h][1] = fmaf((float)((u >> 8) & 0xFFu), d, md);
                x[h][2] = fmaf((float)((u >> 16) & 0xFFu), d, md);
                x[h][3] = fmaf((float)(u >> 24), d, md);
            }
            out[2*w] = mmb_pack2(x[0][0], x[0][1]); out[2*w + 1] = mmb_pack2(x[0][2], x[0][3]);
            out[8 + 2*w] = mmb_pack2(x[1][0], x[1][1]); out[8 + 2*w + 1] = mmb_pack2(x[1][2], x[1][3]);
        }
    }
}

// dequantize one weight row's two consecutive Q8_0 blocks (68 bytes: d0 qs0[32] d1 qs1[32]) into 64 bf16 in LDS
__device__ __forceinline__ void mmb_dq_row68(const uint4 w0, const uint4 w1, const uint4 w2, const uint4 w3, const uint32_t w4, uint32_t * arow) {
    const uint32_t ws[17] = {w0.x,w0.y,w0.z,w0.w, w1.x,w1.y,w1.z,w1.w, w2.x,w2.y,w2.z,w2.w, w3.x,w3.y,w3.z,w3.w, w4};
    const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xffff)), d1 = mmb_h2f((uint16_t)(ws[8] >> 16));
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = blk ? d1 : d0; uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = blk ? ws[9 + w] : ((ws[w] >> 16) | (ws[w + 1] << 16));
            const float e0 = d * (float)(int8_t)(v      ), e1 = d * (float)(int8_t)(v >>  8);
            const float e2 = d * (float)(int8_t)(v >> 16), e3 = d * (float)(int8_t)(v >> 24);
            out[2*w] = mmb_pack2(e0, e1); out[2*w + 1] = mmb_pack2(e2, e3);
        }
    }
}

// GGML_TYPE_Q4_K_STRIPS (q4k-strips.cuh): the factors are exact products, so the values equal mmb_dq_row_q4k's
__device__ __forceinline__ void mmb_dq_row_q4k_strip(const float2 f, const uint4 q0, const uint4 q1, uint32_t * arow) {
    const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t v = qs[w];
        const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
        arow[4*w]     = mmb_pack2(fmaf((float)( lo        & 0xFFu), f.x, f.y), fmaf((float)((lo >>  8) & 0xFFu), f.x, f.y));
        arow[4*w + 1] = mmb_pack2(fmaf((float)((lo >> 16) & 0xFFu), f.x, f.y), fmaf((float)((lo >> 24)      ), f.x, f.y));
        arow[4*w + 2] = mmb_pack2(fmaf((float)( hi        & 0xFFu), f.x, f.y), fmaf((float)((hi >>  8) & 0xFFu), f.x, f.y));
        arow[4*w + 3] = mmb_pack2(fmaf((float)((hi >> 16) & 0xFFu), f.x, f.y), fmaf((float)((hi >> 24)      ), f.x, f.y));
    }
}

// dequantize one weight row's 64-value quarter of a Q4_K super-block. A 256-value super-block is
// 144 B: half2 dm at +0, scales[12] at +4, qs[128] at +16; the quarter (ksh & 3) takes qs 32 bytes
// at +16 + 32*(ksh&3). Low nibbles -> values 0..31, high nibbles -> 32..63; sub-block scales are
// is = 2*(ksh&3) and is+1 via get_scale_min_k4. On-the-fly so a 120 GB model needs no bf16 shadow.
__device__ __forceinline__ void mmb_dq_row_q4k(const uint4 hdr, const uint4 q0, const uint4 q1, const int ksh, uint32_t * arow) {
    const float dall = mmb_h2f((uint16_t)(hdr.x & 0xffff));
    const float dmin = mmb_h2f((uint16_t)(hdr.x >> 16));
    auto sbyte = [&](const int i) -> uint32_t {
        const uint32_t w = (i < 4) ? hdr.y : (i < 8) ? hdr.z : hdr.w;
        return (w >> (8 * (i & 3))) & 0xFFu;
    };
    auto gsm = [&](const int j, float & dd, float & mm) {
        const uint32_t q0b = sbyte(j), q4b = sbyte(j + 4);
        uint32_t sc, mi;
        if (j < 4) { sc = q0b & 63u; mi = q4b & 63u; }
        else       { sc = (q4b & 0xFu) | ((sbyte(j - 4) >> 6) << 4); mi = (q4b >> 4) | ((q0b >> 6) << 4); }
        dd = dall * (float) sc; mm = dmin * (float) mi;
    };
    const int is = 2 * (ksh & 3);
    float d1, m1, d2, m2; gsm(is, d1, m1); gsm(is + 1, d2, m2);
    const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t v = qs[w];
        const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
        arow[2*w]             = mmb_pack2(fmaf((float)( lo        & 0xFFu), d1, -m1), fmaf((float)((lo >>  8) & 0xFFu), d1, -m1));
        arow[2*w + 1]         = mmb_pack2(fmaf((float)((lo >> 16) & 0xFFu), d1, -m1), fmaf((float)((lo >> 24)      ), d1, -m1));
        arow[16 + 2*w]        = mmb_pack2(fmaf((float)( hi        & 0xFFu), d2, -m2), fmaf((float)((hi >>  8) & 0xFFu), d2, -m2));
        arow[16 + 2*w + 1]    = mmb_pack2(fmaf((float)((hi >> 16) & 0xFFu), d2, -m2), fmaf((float)((hi >> 24)      ), d2, -m2));
    }
}

// dequantize one weight row's two consecutive Q5_1 blocks (48 B: per 32 values, half2 dm + qh[4] +
// qs[16]) into 64 bf16. value = d * ((qs nibble) | (qh bit << 4)) + m.
__device__ __forceinline__ void mmb_dq_row_q5_1(const uint4 w0, const uint4 w1, const uint4 w2, uint32_t * arow) {
    const uint32_t ws[12] = {w0.x,w0.y,w0.z,w0.w, w1.x,w1.y,w1.z,w1.w, w2.x,w2.y,w2.z,w2.w};
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint32_t * b = ws + blk * 6;
        const float d = mmb_h2f((uint16_t)(b[0] & 0xffff));
        const float m = mmb_h2f((uint16_t)(b[0] >> 16));
        const uint32_t qh = b[1];
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = b[2 + w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            const uint32_t bl = (qh >> (4 * w))      & 0xFu;
            const uint32_t bh = (qh >> (4 * w + 16)) & 0xFu;
            const uint32_t sl = (bl & 1 ? 0x10u : 0u) | (bl & 2 ? 0x1000u : 0u) | (bl & 4 ? 0x100000u : 0u) | (bl & 8 ? 0x10000000u : 0u);
            const uint32_t sh = (bh & 1 ? 0x10u : 0u) | (bh & 2 ? 0x1000u : 0u) | (bh & 4 ? 0x100000u : 0u) | (bh & 8 ? 0x10000000u : 0u);
            const uint32_t vl = lo | sl, vh = hi | sh;
            out[2*w]         = mmb_pack2(fmaf((float)( vl        & 0xFFu), d, m), fmaf((float)((vl >>  8) & 0xFFu), d, m));
            out[2*w + 1]     = mmb_pack2(fmaf((float)((vl >> 16) & 0xFFu), d, m), fmaf((float)((vl >> 24)      ), d, m));
            out[8 + 2*w]     = mmb_pack2(fmaf((float)( vh        & 0xFFu), d, m), fmaf((float)((vh >>  8) & 0xFFu), d, m));
            out[8 + 2*w + 1] = mmb_pack2(fmaf((float)((vh >> 16) & 0xFFu), d, m), fmaf((float)((vh >> 24)      ), d, m));
        }
    }
}

// dequantize one weight row's two consecutive Q4_0 blocks (36 B: per 32 values, half d + qs[16])
// into 64 bf16. value = d * (nibble - 8).  Same 18-byte footprint as IQ4_NL, so the load shape and
// output ordering match mmb_dq_row36; only the value map differs.
__device__ __forceinline__ void mmb_dq_row_q4_0(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 18;
        const float d = mmb_h2f(*(const uint16_t *) b), md = -8.0f * d;
        const uint32_t * q = (const uint32_t *)(b + 2);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            out[2*w]         = mmb_pack2(fmaf((float)( lo        & 0xFFu), d, md), fmaf((float)((lo >>  8) & 0xFFu), d, md));
            out[2*w + 1]     = mmb_pack2(fmaf((float)((lo >> 16) & 0xFFu), d, md), fmaf((float)((lo >> 24)      ), d, md));
            out[8 + 2*w]     = mmb_pack2(fmaf((float)( hi        & 0xFFu), d, md), fmaf((float)((hi >>  8) & 0xFFu), d, md));
            out[8 + 2*w + 1] = mmb_pack2(fmaf((float)((hi >> 16) & 0xFFu), d, md), fmaf((float)((hi >> 24)      ), d, md));
        }
    }
}

// dequantize one weight row's two consecutive Q4_1 blocks (40 B: per 32 values, half2 dm + qs[16])
// into 64 bf16. value = d * nibble + m.
__device__ __forceinline__ void mmb_dq_row_q4_1(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 20;
        const uint32_t dm = *(const uint32_t *) b;
        const float d = mmb_h2f((uint16_t)(dm & 0xffff)), m = mmb_h2f((uint16_t)(dm >> 16));
        const uint32_t * q = (const uint32_t *)(b + 4);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            out[2*w]         = mmb_pack2(fmaf((float)( lo        & 0xFFu), d, m), fmaf((float)((lo >>  8) & 0xFFu), d, m));
            out[2*w + 1]     = mmb_pack2(fmaf((float)((lo >> 16) & 0xFFu), d, m), fmaf((float)((lo >> 24)      ), d, m));
            out[8 + 2*w]     = mmb_pack2(fmaf((float)( hi        & 0xFFu), d, m), fmaf((float)((hi >>  8) & 0xFFu), d, m));
            out[8 + 2*w + 1] = mmb_pack2(fmaf((float)((hi >> 16) & 0xFFu), d, m), fmaf((float)((hi >> 24)      ), d, m));
        }
    }
}

// dequantize one weight row's two consecutive Q5_0 blocks (44 B: per 32 values, half d + qh[4] +
// qs[16]) into 64 bf16. value = d * ((qs nibble) | (qh 5th bit << 4) - 16).  Same field layout as
// Q5_1; the 5th bit selection mirrors mmb_dq_row_q5_1 exactly (qh bit e in both halves).
__device__ __forceinline__ void mmb_dq_row_q5_0(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 22;
        const float d = mmb_h2f(*(const uint16_t *) b), md = -16.0f * d;
        const uint32_t qh = *(const uint32_t *)(b + 2);
        const uint32_t * q = (const uint32_t *)(b + 6);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            const uint32_t bl = (qh >> (4 * w))      & 0xFu;
            const uint32_t bh = (qh >> (4 * w + 16)) & 0xFu;
            const uint32_t sl = (bl & 1 ? 0x10u : 0u) | (bl & 2 ? 0x1000u : 0u) | (bl & 4 ? 0x100000u : 0u) | (bl & 8 ? 0x10000000u : 0u);
            const uint32_t sh = (bh & 1 ? 0x10u : 0u) | (bh & 2 ? 0x1000u : 0u) | (bh & 4 ? 0x100000u : 0u) | (bh & 8 ? 0x10000000u : 0u);
            const uint32_t vl = lo | sl, vh = hi | sh;
            out[2*w]         = mmb_pack2(fmaf((float)( vl        & 0xFFu), d, md), fmaf((float)((vl >>  8) & 0xFFu), d, md));
            out[2*w + 1]     = mmb_pack2(fmaf((float)((vl >> 16) & 0xFFu), d, md), fmaf((float)((vl >> 24)      ), d, md));
            out[8 + 2*w]     = mmb_pack2(fmaf((float)( vh        & 0xFFu), d, md), fmaf((float)((vh >>  8) & 0xFFu), d, md));
            out[8 + 2*w + 1] = mmb_pack2(fmaf((float)((vh >> 16) & 0xFFu), d, md), fmaf((float)((vh >> 24)      ), d, md));
        }
    }
}

// dequantize one weight row's two consecutive MXFP4 blocks (34 B: per 32 values, uint8 e (E8M0)
// shared exponent + qs[16]) into 64 bf16. value = 2^(e-127) * kvalues_mxfp4[nibble] * 0.5 (the
// table holds the doubled E2M1 values).  Same nibble positions as Q4_0, so the output ordering
// mirrors mmb_dq_row_q4_0.
__device__ __forceinline__ void mmb_dq_row_mxfp4(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 17;
        const float d = ggml_cuda_e8m0_to_fp32(b[0]) * 0.5f;
        const uint32_t * q = (const uint32_t *)(b + 1);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            out[2*w]         = mmb_pack2(d * (float)kvalues_mxfp4[ lo        & 0xFu], d * (float)kvalues_mxfp4[(lo >>  8) & 0xFu]);
            out[2*w + 1]     = mmb_pack2(d * (float)kvalues_mxfp4[(lo >> 16) & 0xFu], d * (float)kvalues_mxfp4[(lo >> 24)      & 0xFu]);
            out[8 + 2*w]     = mmb_pack2(d * (float)kvalues_mxfp4[ hi        & 0xFu], d * (float)kvalues_mxfp4[(hi >>  8) & 0xFu]);
            out[8 + 2*w + 1] = mmb_pack2(d * (float)kvalues_mxfp4[(hi >> 16) & 0xFu], d * (float)kvalues_mxfp4[(hi >> 24)      & 0xFu]);
        }
    }
}

// dequantize one weight row's NVFP4 block (36 B: 64 values, uint8 d[4] UE4M3 per-16-element scales
// + qs[32]) into 64 bf16.  value = ue4m3(d[sub]) * kvalues_mxfp4[nibble] (the UE4M3 scale is halved
// and the E2M1 table doubled, so the product is exact).  One 64-value block per K-step.
// The E2M1 values (kvalues_fp4: 0 1 2 3 4 6 8 12, then the negatives) of the 4 nibble indices in the bytes of `idx` (each
// 0..15), as 4 int8 bytes: byte selects from the table held in registers, not one table load per value (GGML_CUDA_MMB_FP4_PERM=0:
// the table loads).  Same values, so the same products and bf16 roundings.
__device__ __forceinline__ uint32_t mmb_fp4_lut4(const uint32_t idx) {
    const uint32_t lo  = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx & 0x07070707u);  // table[0..7]
    const uint32_t hi  = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx & 0x07070707u);  // table[8..15]
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((idx & 0x08080808u) >> 1));
}
__device__ __forceinline__ float mmb_s8(const uint32_t x, const int j) { return (float) (int8_t) (x >> (8*j)); }
// bf16 pair of two floats that bf16 holds exactly (the low 16 bits are zero): mmb_pack2's round-to-nearest adds nothing, so
// this is the same bits without the rounding adds.  An NVFP4 value d * e2m1 is such a float: the UE4M3 scale has at most 4
// significant bits and the E2M1 value (0, 1, 1.5 times a power of two) at most 2, so the product has at most 6 (bf16 has 8),
// and its exponent stays inside bf16's (= fp32's) range.
__device__ __forceinline__ uint32_t mmb_pack2_exact(float a, float b) {
    return __builtin_amdgcn_perm(__float_as_uint(a), __float_as_uint(b), 0x03020706u);  // as mmb_pack2: a low, b high
}

// ggml_cuda_ue4m3_to_fp32 without branches (the same values for all 256 codes): exponent field e, mantissa m;
// e > 0: (1 + m/8) * 2^(e-7) / 2 built as fp32 bits, e == 0: m * 2^-10 (exact), 0x7F (NaN) -> 0.
__device__ __forceinline__ float mmb_ue4m3_f32(const uint32_t x) {
    const uint32_t e = (x >> 3) & 0xFu, m = x & 0x7u;
    const float r = e != 0 ? __uint_as_float(((e + 119u) << 23) | (m << 20)) : (float) m * 0x1p-10f;
    return x == 0x7Fu ? 0.0f : r;
}

// mmb_dq_row_mxfp4 with the E2M1 table held in registers (mmb_fp4_lut4) and the exact bf16 pack (WTYPE 14; WTYPE 20 =
// mmb_dq_row_mxfp4, GGML_CUDA_MMB_FP4_PERM=0).  Same float products d * e2m1: d = 2^(e-127) * 0.5 is a power of two (e = 0:
// 2^-128, e = 255: inf) and the E2M1 value has at most 2 significant bits, so every product (inf * 0 = NaN included) has its
// low 16 bits zero and mmb_pack2's rounding adds nothing: the same bf16 bits.
__device__ __forceinline__ void mmb_dq_row_mxfp4_perm(const uint8_t * base, uint32_t * arow) {
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t * b = base + blk * 17;
        const float d = ggml_cuda_e8m0_to_fp32(b[0]) * 0.5f;
        const uint32_t * q = (const uint32_t *)(b + 1);
        uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t vl = mmb_fp4_lut4(v & 0x0F0F0F0Fu), vh = mmb_fp4_lut4((v >> 4) & 0x0F0F0F0Fu);
            out[2*w]         = mmb_pack2_exact(d * mmb_s8(vl, 0), d * mmb_s8(vl, 1));
            out[2*w + 1]     = mmb_pack2_exact(d * mmb_s8(vl, 2), d * mmb_s8(vl, 3));
            out[8 + 2*w]     = mmb_pack2_exact(d * mmb_s8(vh, 0), d * mmb_s8(vh, 1));
            out[8 + 2*w + 1] = mmb_pack2_exact(d * mmb_s8(vh, 2), d * mmb_s8(vh, 3));
        }
    }
}

// mmb_dq_row_nvfp4 from the block already in registers (load_regs prefetch, the WTYPE 0 layout: w0 = bytes 0-15,
// w1 = 16-31, w2 = 32-35): d[4] is w0.x, the 8 qs words follow.  Same values and bf16 bits as the pointer form.
__device__ __forceinline__ void mmb_dq_regs_nvfp4(const uint4 w0, const uint4 w1, const uint32_t w2, uint32_t * arow) {
    const uint32_t q[8] = { w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2 };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float d = mmb_ue4m3_f32((w0.x >> (8*s)) & 0xFFu);
        uint32_t * out = arow + s * 8;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t v = q[s * 2 + w];
            const uint32_t vl = mmb_fp4_lut4(v & 0x0F0F0F0Fu), vh = mmb_fp4_lut4((v >> 4) & 0x0F0F0F0Fu);
            out[2*w]         = mmb_pack2_exact(d * mmb_s8(vl, 0), d * mmb_s8(vl, 1));
            out[2*w + 1]     = mmb_pack2_exact(d * mmb_s8(vl, 2), d * mmb_s8(vl, 3));
            out[4 + 2*w]     = mmb_pack2_exact(d * mmb_s8(vh, 0), d * mmb_s8(vh, 1));
            out[4 + 2*w + 1] = mmb_pack2_exact(d * mmb_s8(vh, 2), d * mmb_s8(vh, 3));
        }
    }
}

__device__ __forceinline__ void mmb_dq_row_nvfp4(const uint8_t * base, uint32_t * arow, const bool fp4_perm) {
    const uint8_t * sc = base;
    const uint32_t * q = (const uint32_t *)(base + 4);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float d = ggml_cuda_ue4m3_to_fp32(sc[s]);
        uint32_t * out = arow + s * 8;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t v = q[s * 2 + w];
            const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
            if (fp4_perm) {
                const uint32_t vl = mmb_fp4_lut4(lo), vh = mmb_fp4_lut4(hi);
                out[2*w]         = mmb_pack2_exact(d * mmb_s8(vl, 0), d * mmb_s8(vl, 1));
                out[2*w + 1]     = mmb_pack2_exact(d * mmb_s8(vl, 2), d * mmb_s8(vl, 3));
                out[4 + 2*w]     = mmb_pack2_exact(d * mmb_s8(vh, 0), d * mmb_s8(vh, 1));
                out[4 + 2*w + 1] = mmb_pack2_exact(d * mmb_s8(vh, 2), d * mmb_s8(vh, 3));
                continue;
            }
            out[2*w]     = mmb_pack2(d * (float)kvalues_mxfp4[ lo        & 0xFu], d * (float)kvalues_mxfp4[(lo >>  8) & 0xFu]);
            out[2*w + 1] = mmb_pack2(d * (float)kvalues_mxfp4[(lo >> 16) & 0xFu], d * (float)kvalues_mxfp4[(lo >> 24)      & 0xFu]);
            out[4 + 2*w]     = mmb_pack2(d * (float)kvalues_mxfp4[ hi        & 0xFu], d * (float)kvalues_mxfp4[(hi >>  8) & 0xFu]);
            out[4 + 2*w + 1] = mmb_pack2(d * (float)kvalues_mxfp4[(hi >> 16) & 0xFu], d * (float)kvalues_mxfp4[(hi >> 24)      & 0xFu]);
        }
    }
}

// dequantize one weight row's 64-value quarter of an IQ3_S super-block (110 B: half d, qs[64],
// qh[8], signs[32], scales[4]) into 64 bf16. q4 = ksh & 3 selects the 64-value quarter
// (groups ib = 2*q4, 2*q4+1). Fields are non-contiguous, so this loads straight from the row base
// (called from store_lds, not the register prefetch).  value = d*(1+2*scale_nibble) * grid[3-bit]*sign.
__device__ __forceinline__ void mmb_dq_row_iq3s(const uint8_t * base, const int q4, uint32_t * arow) {
    const float d = mmb_h2f(*(const uint16_t *) base);
    const uint8_t sc = *(const uint8_t *)(base + 106 + q4);
    const uint8_t * qs = base + 2 + 16 * q4;
    const uint8_t * qh = base + 66 + 2 * q4;
    const uint8_t * sg = base + 74 + 8 * q4;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float dg = d * (float)(1 + 2 * ((sc >> (4 * g)) & 0xf));
        uint32_t * out = arow + 16 * g;
        const uint32_t qhg = qh[g];
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t grid1 = iq3s_grid[qs[8*g + 2*il    ] | ((qhg << (8 - 2*il)) & 256)];
            const uint32_t grid2 = iq3s_grid[qs[8*g + 2*il + 1] | ((qhg << (7 - 2*il)) & 256)];
            const uint32_t signs = sg[4*g + il];
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g1 = dg * (float)((grid1 >> (8*j)) & 0xFFu);
                const float g2 = dg * (float)((grid2 >> (8*j)) & 0xFFu);
                v[j]     = (signs >> j)     & 1u ? -g1 : g1;
                v[4 + j] = (signs >> (4+j)) & 1u ? -g2 : g2;
            }
            out[4*il + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*il + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*il + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*il + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// dequantize one weight row's 64-value quarter of an IQ2_S super-block (82 B: half d, qs[64],
// qh[8], scales[8]) into 64 bf16.  q4 = ksh & 3 selects the 64-value quarter (sub-blocks
// ib = 2*q4, 2*q4+1); each 32-value sub-block is 4 groups of 8.  Fields are non-contiguous, so this
// loads straight from the row base.  value = d*(0.5 + scale_nibble)*0.25 * iq2s_grid[idx][j] * sign,
// idx = qs[4*ib+l] | ((qh[ib] << (8-2*l)) & 0x300).
__device__ __forceinline__ void mmb_dq_row_iq2s(const uint8_t * base, const int q4, uint32_t * arow) {
    const float d = mmb_h2f(*(const uint16_t *) base);
    const uint8_t * qs     = base + 2;    // [0..31] grid-index low byte, [32..63] signs
    const uint8_t * qh     = base + 66;   // 8 x 2-bit index highs
    const uint8_t * scales = base + 74;   // 8 x 2 x 4-bit
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2*q4 + g;
        const uint8_t sc = scales[ib];
        uint32_t * out = arow + 16*g;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = d * (0.5f + (float)((sc >> (4*(l/2))) & 0xf)) * 0.25f;
            const uint64_t grid = iq2s_grid[qs[4*ib + l] | ((qh[ib] << (8 - 2*l)) & 0x300)];
            const uint8_t signs = qs[32 + 4*ib + l];
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = dl * (float)((grid >> (8*j)) & 0xFFu);
                v[j] = (signs >> j) & 1u ? -gv : gv;
            }
            out[4*l + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*l + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*l + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*l + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// dequantize one weight row's 64-value quarter of an IQ2_XS super-block (74 B: half d, qs[64],
// scales[8]) into 64 bf16.  q4 = ksh & 3 selects the quarter (sub-blocks ib = 2*q4, 2*q4+1); each
// sub-block is 4 uint16 = 4 groups of 8.  idx = q2[l]: low 9 bits -> iq2xs_grid[512], bits 9..15 ->
// ksigns_iq2xs[128]; value = d*(0.5 + scales[ib] nibble)*0.25 * grid[j] * sign.
__device__ __forceinline__ void mmb_dq_row_iq2xs(const uint8_t * base, const int q4, uint32_t * arow) {
    const float d = mmb_h2f(*(const uint16_t *) base);
    const uint16_t * qs = (const uint16_t *)(base + 2);   // QK_K/8 uint16
    const uint8_t  * scales = base + 66;                  // QK_K/32
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2*q4 + g;
        const uint16_t * q2 = qs + 4*ib;
        const uint8_t sc = scales[ib];
        uint32_t * out = arow + 16*g;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx  = q2[l];
            const uint64_t grid = iq2xs_grid[idx & 511];
            const float    dl   = d * (0.5f + (float)((sc >> (4*(l/2))) & 0xf)) * 0.25f;
            const uint8_t signs = ksigns_iq2xs[idx >> 9];
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = dl * (float)((grid >> (8*j)) & 0xFFu);
                v[j] = (signs >> j) & 1u ? -gv : gv;
            }
            out[4*l + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*l + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*l + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*l + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// dequantize one weight row's 64-value quarter of an IQ2_XXS super-block (66 B: half d, qs[32] as
// uint16) into 64 bf16.  q4 = ksh & 3 selects the quarter (sub-blocks ib = 2*q4, 2*q4+1); each
// sub-block is 8 bytes = 2 uint32: bytes 0..3 are four 8-bit iq2xxs_grid[256] indices, the second
// uint32 holds the 4-bit scale (bits 28..31) and four 7-bit ksigns_iq2xs indices (bits 0,7,14,21).
__device__ __forceinline__ void mmb_dq_row_iq2xxs(const uint8_t * base, const int q4, uint32_t * arow) {
    const float d = mmb_h2f(*(const uint16_t *) base);
    const uint8_t * qs = base + 2;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2*q4 + g;
        const uint32_t a0 = *(const uint32_t *)(qs + 8*ib);
        const uint32_t a1 = *(const uint32_t *)(qs + 8*ib + 4);
        const uint8_t * aux8 = (const uint8_t *) &a0;
        const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
        uint32_t * out = arow + 16*g;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = iq2xxs_grid[aux8[l]];
            const uint8_t signs = ksigns_iq2xs[(a1 >> (7*l)) & 127];
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = db * (float)((grid >> (8*j)) & 0xFFu);
                v[j] = (signs >> j) & 1u ? -gv : gv;
            }
            out[4*l + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*l + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*l + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*l + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// PARTS-way split of the above across the threads that share one A row, so that a BM < MMB_NT tile
// (the GLU's BM=64) does not run the A dequant on only MMB_NT/BM of the warps.  Thread `p` takes the
// `il` groups {p, p+PARTS, ...} for both g, writing the same LDS dwords as the whole-row form.
template <int PARTS>
__device__ __forceinline__ void mmb_dq_row_iq3s_p(const uint8_t * base, const int q4, uint32_t * arow, const int p) {
    const float d = mmb_h2f(*(const uint16_t *) base);
    const uint8_t sc = *(const uint8_t *)(base + 106 + q4);
    const uint8_t * qs = base + 2 + 16 * q4;
    const uint8_t * qh = base + 66 + 2 * q4;
    const uint8_t * sg = base + 74 + 8 * q4;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float dg = d * (float)(1 + 2 * ((sc >> (4 * g)) & 0xf));
        uint32_t * out = arow + 16 * g;
        const uint32_t qhg = qh[g];
#pragma unroll
        for (int il = p; il < 4; il += PARTS) {
            const uint32_t grid1 = iq3s_grid[qs[8*g + 2*il    ] | ((qhg << (8 - 2*il)) & 256)];
            const uint32_t grid2 = iq3s_grid[qs[8*g + 2*il + 1] | ((qhg << (7 - 2*il)) & 256)];
            const uint32_t signs = sg[4*g + il];
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g1 = dg * (float)((grid1 >> (8*j)) & 0xFFu);
                const float g2 = dg * (float)((grid2 >> (8*j)) & 0xFFu);
                v[j]     = (signs >> j)     & 1u ? -g1 : g1;
                v[4 + j] = (signs >> (4+j)) & 1u ? -g2 : g2;
            }
            out[4*il + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*il + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*il + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*il + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// Register-resident form of the split dequant above.  `mmb_iq3s_preload` runs inside the
// `load_regs` prefetch (which overlaps the previous K-step's WMMA) and `mmb_dq_iq3s_r` then works
// purely out of registers, so the dequant phase that runs exposed between the WMMA phases issues no
// global loads at all.  Only the `il` groups this thread owns are fetched (4/PARTS of them), and the
// two `qs` bytes a grid lookup needs are adjacent, so they come back as one uint16.
template <int PARTS>
struct mmb_iq3s_r {
    uint32_t d, sc, qh;
    uint16_t qs[2][4 / PARTS];
    uint8_t  sg[2][4 / PARTS];
};

template <int PARTS>
__device__ __forceinline__ mmb_iq3s_r<PARTS> mmb_iq3s_preload(const uint8_t * base, const int q4, const int p) {
    mmb_iq3s_r<PARTS> r;
    r.d  = *(const uint16_t *) base;
    r.sc = *(const uint8_t *)(base + 106 + q4);
    r.qh = *(const uint16_t *)(base + 66 + 2 * q4);
    const uint8_t * qs = base + 2 + 16 * q4;
    const uint8_t * sg = base + 74 + 8 * q4;
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int it = 0; it < 4 / PARTS; ++it) {
            const int il = p + it * PARTS;
            r.qs[g][it] = *(const uint16_t *)(qs + 8 * g + 2 * il);
            r.sg[g][it] = sg[4 * g + il];
        }
    return r;
}

template <int PARTS>
__device__ __forceinline__ void mmb_dq_iq3s_r(const mmb_iq3s_r<PARTS> & R, uint32_t * arow, const int p) {
    const float d = mmb_h2f((uint16_t) R.d);
    const uint8_t sc = (uint8_t) R.sc;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float dg = d * (float)(1 + 2 * ((sc >> (4 * g)) & 0xf));
        uint32_t * out = arow + 16 * g;
        const uint32_t qhg = (R.qh >> (8 * g)) & 0xff;
#pragma unroll
        for (int it = 0; it < 4 / PARTS; ++it) {
            const int il = p + it * PARTS;
            const uint32_t qs2 = R.qs[g][it];
            const uint32_t grid1 = iq3s_grid[(qs2 & 0xffu)     | ((qhg << (8 - 2*il)) & 256)];
            const uint32_t grid2 = iq3s_grid[(qs2 >> 8)        | ((qhg << (7 - 2*il)) & 256)];
            const uint32_t signs = R.sg[g][it];
            float v[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g1 = dg * (float)((grid1 >> (8*j)) & 0xFFu);
                const float g2 = dg * (float)((grid2 >> (8*j)) & 0xFFu);
                v[j]     = (signs >> j)     & 1u ? -g1 : g1;
                v[4 + j] = (signs >> (4+j)) & 1u ? -g2 : g2;
            }
            out[4*il + 0] = mmb_pack2_so(v[0], v[1]);
            out[4*il + 1] = mmb_pack2_so(v[2], v[3]);
            out[4*il + 2] = mmb_pack2_so(v[4], v[5]);
            out[4*il + 3] = mmb_pack2_so(v[6], v[7]);
        }
    }
}

// dequantize one weight row's 64-value quarter of a Q5_K super-block (176 B: half2 dm, scales[12],
// qh[32], qs[128]) into 64 bf16.  Same affine form as Q4_K plus the 5th bit from qh (bit 2*q4 for
// the low nibbles, 2*q4+1 for the high nibbles).  Loaded from the row base in store_lds.
__device__ __forceinline__ void mmb_dq_row_q5k(const uint8_t * base, const int q4, uint32_t * arow) {
    const uint4 hdr = *(const uint4 *) base;
    const float dall = mmb_h2f((uint16_t)(hdr.x & 0xffff));
    const float dmin = mmb_h2f((uint16_t)(hdr.x >> 16));
    auto sbyte = [&](const int i) -> uint32_t {
        const uint32_t w = (i < 4) ? hdr.y : (i < 8) ? hdr.z : hdr.w;
        return (w >> (8 * (i & 3))) & 0xFFu;
    };
    auto gsm = [&](const int j, float & dd, float & mm) {
        const uint32_t q0b = sbyte(j), q4b = sbyte(j + 4);
        uint32_t sc, mi;
        if (j < 4) { sc = q0b & 63u; mi = q4b & 63u; }
        else       { sc = (q4b & 0xFu) | ((sbyte(j - 4) >> 6) << 4); mi = (q4b >> 4) | ((q0b >> 6) << 4); }
        dd = dall * (float) sc; mm = dmin * (float) mi;
    };
    const int is = 2 * q4;
    float d1, m1, d2, m2; gsm(is, d1, m1); gsm(is + 1, d2, m2);
    const uint8_t * qh = base + 16;
    const uint8_t * qs = base + 48 + 32 * q4;
    const int bit_lo = 2 * q4, bit_hi = 2 * q4 + 1;
#pragma unroll
    for (int j = 0; j < 32; j += 2) {
        const uint8_t p0 = qs[j], p1 = qs[j+1], h0 = qh[j], h1 = qh[j+1];
        const float lo0 = fmaf((float)((p0 & 0xF) + (((h0 >> bit_lo) & 1) ? 16 : 0)), d1, -m1);
        const float lo1 = fmaf((float)((p1 & 0xF) + (((h1 >> bit_lo) & 1) ? 16 : 0)), d1, -m1);
        const float hi0 = fmaf((float)((p0 >> 4) + (((h0 >> bit_hi) & 1) ? 16 : 0)), d2, -m2);
        const float hi1 = fmaf((float)((p1 >> 4) + (((h1 >> bit_hi) & 1) ? 16 : 0)), d2, -m2);
        arow[j/2]      = mmb_pack2(lo0, lo1);
        arow[16 + j/2] = mmb_pack2(hi0, hi1);
    }
}

// dequantize one weight row's 64-value quarter of a Q6_K super-block (210 B: ql[128], qh[64],
// scales[16] int8, half d) into 64 bf16.  value = d * scales[..] * (q6 - 32); q6 = 4-bit ql |
// (2-bit qh << 4).  Quarter q4: ip = q4>>1 (half), high = q4&1 (ql nibble), bit sh = high?4:0.
__device__ __forceinline__ void mmb_dq_row_q6k(const uint8_t * base, const int q4, uint32_t * arow) {
    const int ip = q4 >> 1, high = q4 & 1;
    const float d = mmb_h2f(*(const uint16_t *)(base + 208));
    const uint8_t * ql = base + 64 * ip;
    const uint8_t * qh = base + 128 + 32 * ip;
    const int8_t  * sc = (const int8_t *)(base + 192);
    const int sh = high ? 4 : 0;
    const int ib = 8 * ip + (high ? 4 : 0);
#pragma unroll
    for (int il = 0; il < 32; il += 2) {
        float va[2], vb[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int j = il + t;
            const uint8_t qa = ql[j], qb = ql[32 + j], h = qh[j];
            const int sa = ib + (j >> 4);
            const int a6 = (high ? (qa >> 4) : (qa & 0xF)) | (((h >> sh)       & 3) << 4);
            const int b6 = (high ? (qb >> 4) : (qb & 0xF)) | (((h >> (sh + 2)) & 3) << 4);
            va[t] = d * (float) sc[sa]     * (float)(a6 - 32);
            vb[t] = d * (float) sc[sa + 2] * (float)(b6 - 32);
        }
        arow[il/2]      = mmb_pack2(va[0], va[1]);
        arow[16 + il/2] = mmb_pack2(vb[0], vb[1]);
    }
}

template <typename DRowFn>
__device__ __forceinline__ void mmb_store_tile(const v8f & acc, float * __restrict__ stg, float * __restrict__ D, uint16_t * __restrict__ Dh,
        const bool store_f32, const int M, DRowFn drow, const int n_base, const int m_base, const int lane) {
    const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
    for (int e = 0; e < 8; ++e) { stg[MMB_ACC_M(e, cn) * 16 + cm] = acc[e]; }
    __syncthreads();
    const int n = lane >> 1, half = lane & 1;
    const int dr = drow(n_base + n);
    if (dr >= 0) {
        const float4 v0 = *(const float4 *)(stg + n * 16 + half * 8), v1 = *(const float4 *)(stg + n * 16 + half * 8 + 4);
        const size_t base = (size_t)dr * M + m_base + half * 8;
        const bool full = m_base + 16 <= M;
        if (store_f32) {
            if (full && (M & 3) == 0) { *(float4 *)(D + base) = v0; *(float4 *)(D + base + 4) = v1; }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) D[base + k] = vv[k]; } }
        }
        if (Dh) {
            if (full && (M & 7) == 0) { *(uint4 *)(Dh + base) = make_uint4(mmb_pack2(v0.x, v0.y), mmb_pack2(v0.z, v0.w), mmb_pack2(v1.x, v1.y), mmb_pack2(v1.z, v1.w)); }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) Dh[base + k] = mmb_f2bf(vv[k]); } }
        }
    }
    __syncthreads();
}
template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DBUF, bool DBUF2, typename XRowFn, typename DRowFn>
__device__ __forceinline__ void mmb_tile_gemm(const uint8_t * __restrict__ Wbase, const size_t wrow_bytes, const int a_rows,
        const uint16_t * __restrict__ Xh, const int K, XRowFn xrow, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, DRowFn drow, const int m0,
        const int n_cols, uint16_t * As, uint16_t * Bs) {
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int A_ITEMS = (BM + MMB_NT - 1) / MMB_NT;
    // WTYPE 5 (IQ3_S): when BM < MMB_NT the row-per-thread A mapping leaves warps idle, so the
    // threads sharing a row split its 8 (g,il) groups instead (see mmb_dq_row_iq3s_p).
    constexpr bool SPLIT_A = (WTYPE == 5 && MMB_NT > BM && MMB_NT % BM == 0);
    constexpr int PARTS = SPLIT_A ? (MMB_NT / BM) : 1;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % WAVES_M, wn = wave / WAVES_M;
    uint4 a0[A_ITEMS], a1[A_ITEMS], a3[A_ITEMS], a4[A_ITEMS], a5[A_ITEMS], a6[A_ITEMS], a7[A_ITEMS], a8[A_ITEMS]; uint32_t a2[A_ITEMS];
    uint4 bst[B_ITEMS];
    int brow[B_ITEMS];
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; brow[i] = xrow(c >> 3); }

    auto load_regs = [&](const int ks) {
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * MMB_NT;
            if (row < BM && row < a_rows) {
                if constexpr (WTYPE == 0) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 36;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a2[i] = *(const uint32_t *)(p + 32); }
                else if constexpr (WTYPE == 1) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 68;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a3[i] = *(const uint4 *)(p + 32); a4[i] = *(const uint4 *)(p + 48); a2[i] = *(const uint32_t *)(p + 64); }
                else if constexpr (WTYPE == 3) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)(ks >> 2) * 144;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16 + (size_t)(ks & 3) * 32); a3[i] = *(const uint4 *)(p + 32 + (size_t)(ks & 3) * 32); }
                else if constexpr (WTYPE == 21) { const uint8_t * p = Wbase + (size_t)(row & ~15) * wrow_bytes; const int sr = row & 15;
                    const float2 f = ((const float2 *)(p + (wrow_bytes / 144) * 2048))[(ks >> 2) * 16 + sr];
                    a0[i] = make_uint4(__float_as_uint(f.x), __float_as_uint(f.y), 0, 0);
                    a1[i] = ((const uint4 *) p)[ks * 32 + sr]; a3[i] = ((const uint4 *) p)[ks * 32 + 16 + sr]; }
                else if constexpr (WTYPE == 4) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 48;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a3[i] = *(const uint4 *)(p + 32); }
                else if constexpr (WTYPE == 15) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 36;   // NVFP4: prefetched like WTYPE 0
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a2[i] = *(const uint32_t *)(p + 32); }
                else if constexpr (WTYPE == 5) { /* IQ3_S: fields non-contiguous, store_lds loads from Wbase */ }
                else if constexpr (WTYPE >= 6) { /* K-quant / i-quant: store_lds loads from Wbase */ }
                else { const uint4 * p = (const uint4 *)(Wbase + (size_t)row * wrow_bytes + (size_t)ks * 128);
                    a0[i] = p[0]; a1[i] = p[1]; a3[i] = p[2]; a4[i] = p[3]; a5[i] = p[4]; a6[i] = p[5]; a7[i] = p[6]; a8[i] = p[7]; }
            } else { a0[i] = make_uint4(0,0,0,0); a1[i] = make_uint4(0,0,0,0); a3[i] = make_uint4(0,0,0,0); a4[i] = make_uint4(0,0,0,0); a5[i] = a6[i] = a7[i] = a8[i] = make_uint4(0,0,0,0); a2[i] = 0; }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Xh + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0);
        }
    };
    auto store_lds_a = [&](int ksh, const int abo) {
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) { const int row = SPLIT_A ? (tid % BM) : (tid + i * MMB_NT); if (row < BM) {
            if constexpr (WTYPE == 0) mmb_dq_row36(a0[i], a1[i], a2[i], (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 1) mmb_dq_row68(a0[i], a1[i], a3[i], a4[i], a2[i], (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 3) mmb_dq_row_q4k(a0[i], a1[i], a3[i], ksh, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 21) mmb_dq_row_q4k_strip(make_float2(__uint_as_float(a0[i].x), __uint_as_float(a0[i].y)), a1[i], a3[i], (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 4) mmb_dq_row_q5_1(a0[i], a1[i], a3[i], (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (SPLIT_A) {
                constexpr int PARTS = MMB_NT / BM;
                mmb_dq_row_iq3s_p<PARTS>(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 110, ksh & 3,
                                         (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE), tid / BM);
            }
            else if constexpr (WTYPE == 5) mmb_dq_row_iq3s(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 110, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 6) mmb_dq_row_q5k(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 176, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 7) mmb_dq_row_q6k(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 210, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 8) mmb_dq_row_iq4xs(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 136, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 9) mmb_dq_row_q3k(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 110, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 10) mmb_dq_row_iq3xxs(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 98, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 11) mmb_dq_row_q4_0(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 36, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 12) mmb_dq_row_q4_1(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 40, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 13) mmb_dq_row_q5_0(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 44, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 14) mmb_dq_row_mxfp4_perm(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 34, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 20) mmb_dq_row_mxfp4(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 34, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 15) mmb_dq_regs_nvfp4(a0[i], a1[i], a2[i], (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 19) mmb_dq_row_nvfp4(Wbase + (size_t)row * wrow_bytes + (size_t)ksh * 36, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE), false);
            else if constexpr (WTYPE == 16) mmb_dq_row_iq2s(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 82, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 17) mmb_dq_row_iq2xs(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 74, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 18) mmb_dq_row_iq2xxs(Wbase + (size_t)row * wrow_bytes + (size_t)(ksh >> 2) * 66, ksh & 3, (uint32_t *)(As + (abo + row) * MMB_LDS_STRIDE));
            else { uint4 * d = (uint4 *)(As + (abo + row) * MMB_LDS_STRIDE); d[0] = a0[i]; d[1] = a1[i]; d[2] = a3[i]; d[3] = a4[i]; d[4] = a5[i]; d[5] = a6[i]; d[6] = a7[i]; d[7] = a8[i]; } } }
    };
    auto store_lds_b = [&](const int bbo) {
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (bbo + (c >> 3)) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }
    };

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = !TAIL || (wn * WTN + j * 16) < n_cols;   // whole fragments past the valid columns are never stored
    const int nks = K / MMB_BK;
    load_regs(0); store_lds_a(0, 0); store_lds_b(0); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
        // DBUF: the NEXT K-step's weight dequant writes the other A buffer, so it overlaps this
        // step's WMMA instead of serializing behind the A single-buffer barrier hazard (this is the
        // session-21 win; it requires As to be 2x).  DBUF2 additionally double-buffers B to drop the
        // second barrier -- MEASURED REFUTED (GLU 1225 -> 1433 ms): the extra LDS traffic costs more
        // than the removed barrier buys.  Kept guarded so it can be re-tested cheaply.
        if (DBUF && ks + 1 < nks) store_lds_a(ks + 1, ((ks + 1) & 1) * BM);
        if (DBUF2 && ks + 1 < nks) store_lds_b(((ks + 1) & 1) * BN);
        const int ab = DBUF ? ((ks & 1) * BM) : 0;
        const int bb = DBUF2 ? ((ks & 1) * BN) : 0;
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            mmb_frag_t a[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const uint16_t * p = As + (ab + wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                a[i] = mmb_ld_frag(p, lane >> 4); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (bb + wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = mmb_ld_frag(p, lane >> 4); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } acc[i][j] = mmb_wmma_bf16(b[j], a[i], acc[i][j]); }
        }
        __syncthreads();
        if constexpr (!DBUF2) {
            if (!DBUF && ks + 1 < nks) store_lds_a(ks + 1, 0);
            if (ks + 1 < nks) store_lds_b(0);
            __syncthreads();
        }
    }
    // epilogue through LDS (per-wave 1 KB stage in the now-free A/B tile area); tiles are 16 rows, a_rows is a
    // multiple of 32 in this model, so whole tiles are either valid or beyond a_rows
    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= MMB_NT / 32 * 1024) ? Bs : As) + wave * 256;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) mmb_store_tile(acc[i][j], stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            else { __syncthreads(); __syncthreads(); }
        }
    }
}

// Exact-order BF16 dense GEMM for the RDNA4 pinned chain (ROCBLAS_USE_HIPBLASLT=0).  rocBLAS/TensileLite
// selects Cijk_..._MT64x32x8_SE_AMAS2_..._GSU1 for the general shapes (T>64; M>64 or M<=64 with K<768):
// FP32 FMA on widened BF16 operands, one accumulator per output, DepthU=8 K blocks visited cyclically per
// 64-row M tile with StaggerU offset ((tile & (P/16-1))*16) blocks (P = largest pow2 <= K/8), sequential
// fmaf j=0..7 inside each block.  A cyclic block rotation is an ascending K pass split at
// start_k = offset_blocks*8, so the flat panel loop below walks the panels from start_panel cyclically
// and accumulates in exactly that order.  Verified bit-identical against the pinned rocBLAS chain on all
// model shapes and on the full M=1..140 / N=33..4096 / K=64..10240 selection sweep.
//
// Two thread tilings share the same arithmetic:
//   * 64x128 tile, 128 threads, TM=8/TN=8 (64 accumulators): shortest unpack/FMA ratio, VGPR 203, two
//     blocks/SM; 20-35 % faster than the 4x4 tiling on the large shapes;
//   * 64x64 tile, 256 threads, TM=4/TN=4 (16 accumulators): half the tile so a short-token or small-M
//     launch still fills the CUs (used when the 64x128 grid is below 3*nsm workgroups).
// A panel is loaded BF16 into LDS and widened in registers (u<<16 / u&0xFFFF0000) once per thread; both
// FMAs and the widen instructions VOPD-pair, and the 8x8 tile's 16 widen ops per K against 64 FMAs is the
// best ratio available for a BM=64 StaggerU tile without doubles/register spills.
__device__ __forceinline__ void mmb_bf16_exact_panel(uint16_t * __restrict__ dst, const uint16_t * __restrict__ src,
                                                     const int tid, const int nrows, const int row0, const int total_rows,
                                                     const int K, const int k0, const int LD, const int ROWS_PER, const int VECS) {
    const int rbase = tid / VECS, c8 = (tid % VECS) * 8;
    for (int r = rbase; r < nrows; r += ROWS_PER) {
        const int gr = row0 + r;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gr < total_rows) v = *reinterpret_cast<const uint4 *>(src + (size_t) gr * K + k0 + c8);
        *reinterpret_cast<uint4 *>(dst + r * LD + c8) = v;
    }
}

template <int TM, int TN, int BK, int BLOCK>
__global__ void __launch_bounds__(BLOCK, 2)
mmb_bf16_exact_kernel(const uint16_t * __restrict__ W, const uint16_t * __restrict__ X,
                      float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32,
                      const int M, const int K, const int T, const int64_t dld) {
    constexpr int BM = 64, MSTEP = BM / TM, TSTEP = BLOCK / MSTEP, BN = TSTEP * TN;
    constexpr int LD = BK + 8, VECS = BK / 8, ROWS_PER = BLOCK / VECS;
    static_assert(BK % 8 == 0 && BM % TM == 0 && MSTEP * TSTEP == BLOCK, "exact BF16 tile geometry");
    __shared__ __align__(16) uint16_t As[BM * LD];
    __shared__ __align__(16) uint16_t Bs[BN * LD];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    const int nb = K >> 3;
    int P = 1;
    while ((P << 1) <= nb) P <<= 1;
    int pmask = (P >> 4) - 1;
    if (pmask < 0) pmask = 0;
    const int start_k = ((int) blockIdx.x & pmask) * 128;
    const int npanels = K / BK, start_panel = start_k / BK;
    const int tx = tid % MSTEP, ty = tid / MSTEP;
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    for (int panel = 0; panel < npanels; ++panel) {
        const int k0 = ((start_panel + panel) % npanels) * BK;
        mmb_bf16_exact_panel(As, W, tid, BM, m0, M, K, k0, LD, ROWS_PER, VECS);
        mmb_bf16_exact_panel(Bs, X, tid, BN, t0, T, K, k0, LD, ROWS_PER, VECS);
        __syncthreads();
#pragma unroll 1
        for (int kk = 0; kk < BK; kk += 8) {
            uint4 wv[TM], xv[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) wv[i] = *reinterpret_cast<const uint4 *>(As + (tx + i * MSTEP) * LD + kk);
#pragma unroll
            for (int j = 0; j < TN; ++j) xv[j] = *reinterpret_cast<const uint4 *>(Bs + (ty + j * TSTEP) * LD + kk);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t wlo[TM], whi[TM], xlo[TN], xhi[TN];
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const uint32_t u = (p == 0) ? wv[i].x : (p == 1) ? wv[i].y : (p == 2) ? wv[i].z : wv[i].w;
                    wlo[i] = u << 16; whi[i] = u & 0xFFFF0000u;
                }
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const uint32_t u = (p == 0) ? xv[j].x : (p == 1) ? xv[j].y : (p == 2) ? xv[j].z : xv[j].w;
                    xlo[j] = u << 16; xhi[j] = u & 0xFFFF0000u;
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float wl = __uint_as_float(wlo[i]);
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(wl, __uint_as_float(xlo[j]), acc[i][j]);
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float wh = __uint_as_float(whi[i]);
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(wh, __uint_as_float(xhi[j]), acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int m = m0 + tx + i * MSTEP;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int t = t0 + ty + j * TSTEP;
            if (t < T) {
                const float v = acc[i][j];
                if (store_f32) D[(size_t) t * dld + m] = v;
                if (Dh) Dh[(size_t) t * dld + m] = mmb_f2bf(v);
            }
        }
    }
}

// Exact-order BF16 dense GEMM for the pinned chain's small-M kernel
// (Cijk_..._MT128x32x16_SE_AMAS0_..._GSU3 + Cijk_S_PostGSU3).  Pinned arithmetic: K blocks of 16 are
// dealt to 3 partial accumulators by block index % 3, each partial accumulates its blocks in
// increasing block order with sequential fmaf inside each 16-K block, and PostGSU3 reduces
// (p0 + p1) + p2.  Selection (measured sweep, K=64..10240, M=1..140, N=33..4096): pinned rocBLAS
// takes GSU3 when M <= 64, K >= 768, and (M < 64 or N >= 128); M == 64 with 64 <= N <= 127 takes
// the GSU1 order instead, and M > 64 takes GSU1 for every K/N with N > 64.  The admission still
// declines T <= 64 to stock rocBLAS (pinned switches kernel there).  BM is chosen from M so a
// small-M GEMM does not pad to 64 rows.
template <int BM, int BN, int BK>
__global__ void __launch_bounds__(256, 2)
mmb_bf16_exact_gsu3_kernel(const uint16_t * __restrict__ W, const uint16_t * __restrict__ X,
                           float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32,
                           const int M, const int K, const int T) {
    constexpr int LD = BK + 8, TM = BM / 16, TN = BN / 16;
    static_assert(BM % 16 == 0 && BN % 16 == 0, "GSU3 tile geometry");
    __shared__ __align__(16) uint16_t As[BM * LD];
    __shared__ __align__(16) uint16_t Bs[BN * LD];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    const int tx = tid & 15, ty = tid >> 4;
    float a0[TM][TN], a1[TM][TN], a2[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) { a0[i][j] = 0.f; a1[i][j] = 0.f; a2[i][j] = 0.f; }
    auto load_panel = [&](uint16_t * dst, const int nrows, const int row0, const int total_rows, const uint16_t * src, const int k0) {
        constexpr int VECS = BK / 8, ROWS_PER = 256 / VECS;
        const int rbase = tid / VECS, c8 = (tid % VECS) * 8;
        for (int r = rbase; r < nrows; r += ROWS_PER) {
            const int gr = row0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (gr < total_rows) v = *reinterpret_cast<const uint4 *>(src + (size_t) gr * K + k0 + c8);
            *reinterpret_cast<uint4 *>(dst + r * LD + c8) = v;
        }
    };
    auto compute_block = [&](float (&acc)[TM][TN], const int kk0) {
#pragma unroll
        for (int kk = kk0; kk < kk0 + 16; kk += 8) {
            uint4 wv[TM], xv[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) wv[i] = *reinterpret_cast<const uint4 *>(As + (tx + i * 16) * LD + kk);
#pragma unroll
            for (int j = 0; j < TN; ++j) xv[j] = *reinterpret_cast<const uint4 *>(Bs + (ty + j * 16) * LD + kk);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t wlo[TM], whi[TM], xlo[TN], xhi[TN];
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const uint32_t u = (p == 0) ? wv[i].x : (p == 1) ? wv[i].y : (p == 2) ? wv[i].z : wv[i].w;
                    wlo[i] = u << 16; whi[i] = u & 0xFFFF0000u;
                }
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const uint32_t u = (p == 0) ? xv[j].x : (p == 1) ? xv[j].y : (p == 2) ? xv[j].z : xv[j].w;
                    xlo[j] = u << 16; xhi[j] = u & 0xFFFF0000u;
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float wl = __uint_as_float(wlo[i]);
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(wl, __uint_as_float(xlo[j]), acc[i][j]);
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float wh = __uint_as_float(whi[i]);
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(wh, __uint_as_float(xhi[j]), acc[i][j]);
                }
            }
        }
    };
    const int nb = K / 16;
    for (int b0 = 0; b0 < nb; b0 += BK / 16) {
        load_panel(As, BM, m0, M, W, b0 * 16);
        load_panel(Bs, BN, t0, T, X, b0 * 16);
        __syncthreads();
        const int nblk = (b0 + BK / 16 <= nb) ? (BK / 16) : (nb - b0);
        for (int s = 0; s < nblk; ++s) {
            const int block_idx = b0 + s;
            const int p = block_idx % 3;
            const int kk0 = s * 16;
            if (p == 0)      compute_block(a0, kk0);
            else if (p == 1) compute_block(a1, kk0);
            else             compute_block(a2, kk0);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int m = m0 + tx + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int t = t0 + ty + j * 16;
            if (t < T) {
                const float v = __fadd_rn(__fadd_rn(a0[i][j], a1[i][j]), a2[i][j]);
                if (store_f32) D[(size_t) t * M + m] = v;
                if (Dh) Dh[(size_t) t * M + m] = mmb_f2bf(v);
            }
        }
    }
}

template <int BM, int BN, int WTM, int WTN, int WTYPE, bool DBUF = false, bool DBUF2 = false>
__global__ void __launch_bounds__(MMB_NT, 2)
mmb_dense_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Xh, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, const int K, const int T) {
    __shared__ __align__(16) uint16_t As[(DBUF ? 2 : 1) * BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[(DBUF2 ? 2 : 1) * BN * MMB_LDS_STRIDE];
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    const size_t wrow_bytes = WTYPE == 2 ? (size_t) K * 2 :
                              WTYPE == 3 ? (size_t)(K / 256) * 144 :
                              WTYPE == 21 ? (size_t)(K / 256) * 144 :
                              WTYPE == 4 ? (size_t)(K / 32) * 24 :
                              WTYPE == 5 ? (size_t)(K / 256) * 110 :
                              WTYPE == 6 ? (size_t)(K / 256) * 176 :
                              WTYPE == 7 ? (size_t)(K / 256) * 210 :
                              WTYPE == 8 ? (size_t)(K / 256) * 136 :
                              WTYPE == 9 ? (size_t)(K / 256) * 110 :
                              WTYPE == 10 ? (size_t)(K / 256) * 98 :
                              WTYPE == 11 ? (size_t)(K / 32) * 18 :
                              WTYPE == 12 ? (size_t)(K / 32) * 20 :
                              WTYPE == 13 ? (size_t)(K / 32) * 22 :
                              (WTYPE == 14 || WTYPE == 20) ? (size_t)(K / 32) * 17 :
                              (WTYPE == 15 || WTYPE == 19) ? (size_t)(K / 64) * 36 :
                              WTYPE == 16 ? (size_t)(K / 256) * 82 :
                              WTYPE == 17 ? (size_t)(K / 256) * 74 :
                              WTYPE == 18 ? (size_t)(K / 256) * 66 :
                              (size_t)(K / 32) * (WTYPE == 0 ? 18 : 34);
    mmb_tile_gemm<BM, BN, WTM, WTN, WTYPE, false, DBUF, DBUF2>(W + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, D, Dh, store_f32, M, [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, m0, T - t0, As, Bs);
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float gm_mul_rn(const float a, const float b) { float r; asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
__device__ __forceinline__ float gm_add_rn(const float a, const float b) { float r; asm("v_add_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
#else
__device__ __forceinline__ float gm_mul_rn(const float a, const float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float gm_add_rn(const float a, const float b) { return __fadd_rn(a, b); }
#endif
__device__ __forceinline__ float gm_sigmoid(const float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float gm_bf2f(const uint16_t h) { return __uint_as_float(((uint32_t) h) << 16); }

__device__ __forceinline__ uint4 gm_ld_u4_4b(const uint8_t * p) {
    const uint32_t * w = reinterpret_cast<const uint32_t *>(p);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// WTYPE mapping (3 validated layouts): 0=IQ4_NL, 1=Q8_0, 2=BF16.
template <int HC, int WTYPE, bool XN_BF16>
__global__ void __launch_bounds__(MMB_NT, 2)
hc_gate_mix_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Lo,
        const uint16_t * __restrict__ Xn16, const float * __restrict__ XnF32,
        float * __restrict__ Out, uint16_t * __restrict__ OutH, const bool store_f32,
        const int E, const int K, const int T, const float scale, const float bias, const bool use_fma) {
    // BN=64 keeps LDS at (128+64)*72*2 = 27 KiB <= 32 KiB and halves acc VGPRs (32 vs 64),
    // unlocking 2 workgroups/CU occupancy while keeping full K-loop prefetch and bit-identical WMMA order.
    constexpr int CH = 32, BN = 64, BM = HC * CH;
    static_assert(BM <= MMB_NT, "one A row per thread");
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 1, wn = wave >> 1;                 // wave: 16 channels (all HC streams) x 16 tokens
    const int e0 = blockIdx.x * CH, t0 = blockIdx.y * BN;
    const size_t wrow_bytes =
        WTYPE == 2 ? (size_t)K * 2 :
        WTYPE == 0 ? (size_t)(K / 32) * 18 :
                     (size_t)(K / 32) * 34; // WTYPE == 1 (Q8_0)
    constexpr int B_ITEMS = (BN * 8) / MMB_NT; // 2 items/thread
    uint4 a0 = make_uint4(0,0,0,0), a1 = make_uint4(0,0,0,0), a3 = make_uint4(0,0,0,0), a4 = make_uint4(0,0,0,0);
    uint32_t a2 = 0;
    uint4 bst[B_ITEMS]; int brow[B_ITEMS];
    constexpr bool SPLIT_A2 = (WTYPE == 2) && (MMB_NT == 2 * BM);
    const int a_row_idx = SPLIT_A2 ? (tid >> 1) : tid;
    const int a_half    = SPLIT_A2 ? (tid & 1) : 0;
    const uint8_t * arow = W;
    if (a_row_idx < BM) {
        const int c = a_row_idx / CH, i = a_row_idx - c * CH;
        arow = W + (size_t)(c * E + e0 + i) * wrow_bytes;
    }
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; const int t = t0 + (c >> 3); brow[i] = t < T ? t : -1; }
    auto load_regs = [&](const int ks) {
        if constexpr (SPLIT_A2) {
            const uint4 * p = reinterpret_cast<const uint4 *>(arow + (size_t)ks * 128 + (size_t)a_half * 64);
            a0 = p[0]; a1 = p[1]; a3 = p[2]; a4 = p[3];
        } else if (tid < BM) {
            if constexpr (WTYPE == 0) {
                const uint8_t * p = arow + (size_t)ks * 36;
                a0 = gm_ld_u4_4b(p); a1 = gm_ld_u4_4b(p + 16); a2 = *reinterpret_cast<const uint32_t *>(p + 32);
            } else if constexpr (WTYPE == 1) {
                const uint8_t * p = arow + (size_t)ks * 68;
                a0 = gm_ld_u4_4b(p); a1 = gm_ld_u4_4b(p + 16); a3 = gm_ld_u4_4b(p + 32); a4 = gm_ld_u4_4b(p + 48);
                a2 = *reinterpret_cast<const uint32_t *>(p + 64);
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Lo + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0); }
    };
    auto store_lds = [&]() {
        if constexpr (WTYPE == 2) {
            uint4 * d = reinterpret_cast<uint4 *>(As + a_row_idx * MMB_LDS_STRIDE + a_half * 32);
            d[0] = a0; d[1] = a1; d[2] = a3; d[3] = a4;
        } else if (tid < BM) {
            uint32_t * dst_a = reinterpret_cast<uint32_t *>(As + tid * MMB_LDS_STRIDE);
            if constexpr (WTYPE == 0)      mmb_dq_row36(a0, a1, a2, dst_a);
            else if constexpr (WTYPE == 1) mmb_dq_row68(a0, a1, a3, a4, a2, dst_a);
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }
    };
    v8f acc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[c][e] = 0.f;
    const int nks = K / MMB_BK;
    const int r = lane & 15, hi = lane >> 4;
    load_regs(0); store_lds(); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            const mmb_frag_t b0 = mmb_ld_frag(Bs + (wn * 16 + r) * MMB_LDS_STRIDE + kk, hi);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const mmb_frag_t ac = mmb_ld_frag(As + (c * CH + wm * 16 + r) * MMB_LDS_STRIDE + kk, hi);
                acc[c] = mmb_wmma_bf16(b0, ac, acc[c]);
            }
        }
        __syncthreads();
        if (ks + 1 < nks) store_lds();
        __syncthreads();
    }
    const int cm = lane & 15, cn = lane >> 4; const int ch = e0 + wm * 16 + cm;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int t = t0 + wn * 16 + MMB_ACC_M(e, cn);
        if (t >= T) continue;
        float s = 0.f;
        if constexpr (XN_BF16) {
            const uint16_t * xr = Xn16 + (size_t)t * ((size_t)HC * E) + ch;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float g  = __uint_as_float(((uint32_t) mmb_f2bf(acc[c][e])) << 16);
                const float xv = gm_bf2f(xr[(size_t)c * E]);
                const float wv = gm_sigmoid(g);
                if (use_fma) {
                    s = fmaf(xv, wv, s);
                } else {
                    const float term = gm_mul_rn(xv, wv);
                    s = (c == 0) ? term : gm_add_rn(s, term);
                }
            }
        } else {
            const float * xr = XnF32 + (size_t)t * ((size_t)HC * E) + ch;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float xv = xr[(size_t)c * E];
                const float wv = gm_sigmoid(acc[c][e]);
                if (use_fma) {
                    s = fmaf(xv, wv, s);
                } else {
                    const float term = gm_mul_rn(xv, wv);
                    s = (c == 0) ? term : gm_add_rn(s, term);
                }
            }
        }
        const float o = use_fma
            ? ((bias == 0.f) ? gm_mul_rn(scale, s) : gm_add_rn(gm_mul_rn(scale, s), bias))
            : (scale * s + bias);
        if (store_f32) Out[(size_t)t * E + ch] = o;
        if (OutH) OutH[(size_t)t * E + ch] = mmb_f2bf(o);
    }
}

// F32 x F32 -> F32 GEMM with F32-equivalent precision on WMMA: each operand is split into F16 hi + F16 lo at tile load and
// the product is accumulated as hi*hi + hi*lo + lo*hi in F32 (lo*lo ~2^-22 relative, dropped). Used for the F32 MoE router.
__device__ __forceinline__ void mmb_split2(float x, uint16_t & hi, uint16_t & lo) {
    hi = __builtin_bit_cast(uint16_t, (_Float16) x); lo = __builtin_bit_cast(uint16_t, (_Float16) (x - (float) __builtin_bit_cast(_Float16, hi)));
}

// ---------------------------------------------------------------------------
// tiny-M F32 (the hc *_inject pair: M = hc = 4, K = 10240, T = 2048).
//
// Neither existing tile can help here.  M=4 offers no M parallelism, so rocBLAS launches
// ceil(T/32)=64 blocks and the 128-row MMB tile pads the A panel 32x -- and BOTH read the 84 MB
// activation exactly once (the memory floor is ~0.33 ms) yet measure 1.332 / 1.825 ms, i.e. ~63
// GB/s.  The same part sustains ~330 GB/s on rms_norm_f32 (5.9 % of prefill, 1044 ms for
// 84 MB read + 84 MB write per launch), so this is a *parallelism* wall, not a bandwidth or
// arithmetic one: 16-64 blocks cannot keep enough loads in flight.
//
// The fix is to make the threads the parallelism.  One warp per token; every lane accumulates a
// k-strided partial *for all M rows*, so X is read once, coalesced (consecutive lanes read
// consecutive float4), and reused across M in registers.  grid = ceil(T / (MMB_NT/32)) = 256
// blocks at T=2048, a 4-16x increase.  W is [M][K] and tiny (164 KB), so its panel reads are L2.
//
// Not bit-identical to rocBLAS (different summation order, and plain fp32 FMA rather than the
// f16 hi/lo split) -- a prefill numerics change like the rest of the F32 work, so it is PPL-gated.
// TT tokens per warp, default **1** (measured best).  The motivation for TT>1 was W traffic: each
// lane walks a k-strided slice, so a warp collectively covers all of W (164 KB), and at 2048 warps
// that is 336 MB from L2 against X's 84 MB from DRAM.  Amortising it does not pay: TT=2 and TT=4
// measured *worse* (pp8192 954.8 / 952.3 vs 957.4 at TT=1), so L2 serves the W panels well enough
// that the extra live registers and reduced block count cost more than the traffic saved.  Kept as
// a knob because the balance is a property of this cache, not of the algorithm.
// WBF16: W is a BF16 [M][K] weight -- four values per 8-byte load, widened to F32, the same F32
// accumulation and reduction as the F32 weight (the shared-expert gate M=1 and the BF16 hc inject M=4 of a GSQ
// IQ3_S Flash-Next otherwise pad the 256-row dense tile).
template<int MMAX, int TT, bool XBF16 = false, bool WBF16 = false>
__global__ void __launch_bounds__(MMB_NT)
mmb_tiny_m_f32_kernel(const void * __restrict__ Wv, const float * __restrict__ X,
                      float * __restrict__ D, const int M, const int K, const int T) {
    constexpr int NWARPS = MMB_NT / 32;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int t0 = (blockIdx.x * NWARPS + w) * TT;
    const int nk4 = K >> 2;   // caller guarantees K % 4 == 0
    float4 acc[TT][MMAX];
#pragma unroll
    for (int i = 0; i < TT; ++i)
#pragma unroll
        for (int m = 0; m < MMAX; ++m) acc[i][m] = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4   * xrow[TT];
    const uint16_t * xhrow[TT];
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        const int t = t0 + i;
        // out-of-range tokens get a valid dummy row; their results are dropped on the way out
        const int tr = t < T ? t : 0;
        xrow[i]  = (const float4 *) (X + (size_t) tr * K);
        xhrow[i] = (const uint16_t *) X + (size_t) tr * K;
    }
    for (int k4 = lane; k4 < nk4; k4 += 32) {
        const int k = k4 << 2;
        float4 xv[TT], wv[MMAX];
#pragma unroll
        for (int i = 0; i < TT; ++i) {
            if constexpr (XBF16) {
                // HC16: the producer marked this activation BF16-only, so X is a bf16 buffer (the
                // F32 tensor was never written).  RNE-rounded on the way in, so the value matches
                // exactly what the old F32->bf16 conversion produced (a numerics change vs rocBLAS
                // only in that the GEMM now consumes the same rounded activation as the bf16 path).
                const uint2 p = *(const uint2 *) (xhrow[i] + k);
                xv[i] = make_float4(gm_bf2f((uint16_t) p.x), gm_bf2f((uint16_t) (p.x >> 16)),
                                    gm_bf2f((uint16_t) p.y), gm_bf2f((uint16_t) (p.y >> 16)));
            } else {
                xv[i] = xrow[i][k4];
            }
        }
#pragma unroll
        for (int m = 0; m < MMAX; ++m) {
            if (m >= M) { wv[m] = make_float4(0.f, 0.f, 0.f, 0.f); continue; }
            if constexpr (WBF16) {
                const uint2 p = *(const uint2 *) ((const uint16_t *) Wv + (size_t) m * K + k);   // K % 4 == 0: 8-byte aligned
                wv[m] = make_float4(gm_bf2f((uint16_t) p.x), gm_bf2f((uint16_t) (p.x >> 16)),
                                    gm_bf2f((uint16_t) p.y), gm_bf2f((uint16_t) (p.y >> 16)));
            } else {
                wv[m] = *(const float4 *) ((const float *) Wv + (size_t) m * K + k);
            }
        }
#pragma unroll
        for (int i = 0; i < TT; ++i)
#pragma unroll
            for (int m = 0; m < MMAX; ++m) {
                acc[i][m].x += wv[m].x * xv[i].x; acc[i][m].y += wv[m].y * xv[i].y;
                acc[i][m].z += wv[m].z * xv[i].z; acc[i][m].w += wv[m].w * xv[i].w;
            }
    }
    // lane partial -> warp total, one shuffle tree reused for every (token, row)
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        const int t = t0 + i;
        if (t >= T) continue;
#pragma unroll
        for (int m = 0; m < MMAX; ++m) {
            if (m >= M) break;
            float s = (acc[i][m].x + acc[i][m].y) + (acc[i][m].z + acc[i][m].w);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down(s, off);
            if (lane == 0) D[(size_t) t * M + m] = s;
        }
    }
}
// The tiny-M dispatch (TT / MMAX / bf16-activation variants), shared by the F32 and the BF16 weight.
template <bool WBF16>
static void mmb_tiny_m_launch(const void * W, const float * Xf, const bool xh, float * Df, const int M, const int K, const int T,
                              const int tt, cudaStream_t stream) {
    constexpr int NWARPS = MMB_NT / 32;
    const bool wide = M > 4;   // M <= 4 fits TT accumulators with MMAX=4; above that, one token
    const int eff  = wide ? 1 : (tt >= 4 ? 4 : (tt == 2 ? 2 : 1));
    dim3 tg((T + NWARPS * eff - 1) / (NWARPS * eff));
    if (wide) {
        if (xh)  mmb_tiny_m_f32_kernel<8, 1, true,  WBF16><<<tg, MMB_NT, 0, stream>>>(W, Xf, Df, M, K, T);
        else     mmb_tiny_m_f32_kernel<8, 1, false, WBF16><<<tg, MMB_NT, 0, stream>>>(W, Xf, Df, M, K, T);
    } else if (eff == 4) {
        if (xh)  mmb_tiny_m_f32_kernel<4, 4, true,  WBF16><<<tg, MMB_NT, 0, stream>>>(W, Xf, Df, M, K, T);
        else     mmb_tiny_m_f32_kernel<4, 4, false, WBF16><<<tg, MMB_NT, 0, stream>>>(W, Xf, Df, M, K, T);
    } else if (eff == 2) {
        if (xh)  mmb_tiny_m_f32_kernel<4, 2, true,  WBF16><<<tg, MMB_NT, 0, stream>>>(W, Xf, Df, M, K, T);
        else     mmb_tiny_m_f32_kernel<4, 2, false, WBF16><<<tg, MMB_NT, 0, stream>>>(W, Xf, Df, M, K, T);
    } else {
        if (xh)  mmb_tiny_m_f32_kernel<4, 1, true,  WBF16><<<tg, MMB_NT, 0, stream>>>(W, Xf, Df, M, K, T);
        else     mmb_tiny_m_f32_kernel<4, 1, false, WBF16><<<tg, MMB_NT, 0, stream>>>(W, Xf, Df, M, K, T);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int WTM, int WTN, bool TWO>
__global__ void __launch_bounds__(MMB_NT, 2)
mmb_f32split_kernel(const float * __restrict__ W, const void * __restrict__ X, float * __restrict__ D, const int M, const int K, const int T, const bool x_bf16) {
    constexpr int BKs = 32, LS = BKs + 8, WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    __shared__ __align__(16) uint16_t Ah[BM * LS], Al[BM * LS], Bh[BN * LS], Bl[BN * LS];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave % WAVES_M, wn = wave / WAVES_M;
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;
    constexpr int A_CH = BM * BKs / 4, B_CH = BN * BKs / 4;
    for (int k0 = 0; k0 < K; k0 += BKs) {
        for (int idx = tid; idx < A_CH; idx += MMB_NT) { const int row = idx >> 3, c4 = (idx & 7) * 4; const int m = m0 + row;
            float4 v = make_float4(0.f,0.f,0.f,0.f); if (m < M) v = *(const float4 *)(W + (size_t) m * K + k0 + c4);
            uint16_t h[4], l[4]; mmb_split2(v.x,h[0],l[0]); mmb_split2(v.y,h[1],l[1]); mmb_split2(v.z,h[2],l[2]); mmb_split2(v.w,h[3],l[3]);
            *(uint2 *)(Ah + row * LS + c4) = make_uint2((uint32_t)h[0] | ((uint32_t)h[1] << 16), (uint32_t)h[2] | ((uint32_t)h[3] << 16));
            *(uint2 *)(Al + row * LS + c4) = make_uint2((uint32_t)l[0] | ((uint32_t)l[1] << 16), (uint32_t)l[2] | ((uint32_t)l[3] << 16)); }
        for (int idx = tid; idx < B_CH; idx += MMB_NT) { const int row = idx >> 3, c4 = (idx & 7) * 4; const int t = t0 + row;
            float4 v = make_float4(0.f,0.f,0.f,0.f);
            if (t < T) {
                const int64_t off = (size_t) t * K + k0 + c4;
                if (x_bf16) {
                    const uint2 p = *(const uint2 *) ((const uint16_t *) X + off);
                    v = make_float4(gm_bf2f((uint16_t) p.x), gm_bf2f((uint16_t) (p.x >> 16)),
                                    gm_bf2f((uint16_t) p.y), gm_bf2f((uint16_t) (p.y >> 16)));
                } else {
                    v = *(const float4 *) ((const float *) X + off);
                }
            }
            uint16_t h[4], l[4]; mmb_split2(v.x,h[0],l[0]); mmb_split2(v.y,h[1],l[1]); mmb_split2(v.z,h[2],l[2]); mmb_split2(v.w,h[3],l[3]);
            *(uint2 *)(Bh + row * LS + c4) = make_uint2((uint32_t)h[0] | ((uint32_t)h[1] << 16), (uint32_t)h[2] | ((uint32_t)h[3] << 16));
            *(uint2 *)(Bl + row * LS + c4) = make_uint2((uint32_t)l[0] | ((uint32_t)l[1] << 16), (uint32_t)l[2] | ((uint32_t)l[3] << 16)); }
        __syncthreads();
        const int r = lane & 15;
#pragma unroll
        for (int kk = 0; kk < BKs; kk += 16) {
            mmb_frag_t ah[TM], al[TM], bh[TN], bl[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * LS + kk;
                ah[i] = mmb_ld_frag(Ah + off, lane >> 4);
                al[i] = mmb_ld_frag(Al + off, lane >> 4); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { const int off = (wn * WTN + j * 16 + r) * LS + kk;
                bh[j] = mmb_ld_frag(Bh + off, lane >> 4);
                bl[j] = mmb_ld_frag(Bl + off, lane >> 4); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = mmb_wmma_f16(bh[j], ah[i], acc[i][j]);
                    acc[i][j] = mmb_wmma_f16(bl[j], ah[i], acc[i][j]);
                    if constexpr (!TWO) acc[i][j] = mmb_wmma_f16(bh[j], al[i], acc[i][j]);
                }
        }
        __syncthreads();
    }
    const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
    for (int i = 0; i < TM; ++i) { const int m = m0 + wm * WTM + i * 16 + cm; if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) { const int t = t0 + wn * WTN + j * 16 + MMB_ACC_M(e, cn); if (t < T) D[(size_t) t * M + m] = acc[i][j][e]; } }
}

// two tile classes: experts with >= thresh rows get BN_BIG-row tiles, the rest BN_SMALL-row tiles (fewer wasted rows on tiny experts)
__global__ void mmb_build_desc2(const int32_t * __restrict__ bounds, uint32_t * __restrict__ desc_big, uint32_t * __restrict__ desc_small,
        const int E, const int nbig_max, const int nsmall_max, const int BN_BIG, const int BN_SMALL, const int thresh) {
    __shared__ int sb[1024], ss[1024];
    const int e = threadIdx.x;
    for (int i = e; i < nbig_max;   i += blockDim.x) desc_big[i]   = UINT32_MAX;
    for (int i = e; i < nsmall_max; i += blockDim.x) desc_small[i] = UINT32_MAX;
    int cnt = (e < E) ? bounds[e + 1] - bounds[e] : 0;
    const bool big = cnt >= thresh;
    const int tb = big ? (cnt + BN_BIG - 1) / BN_BIG : 0;
    const int ts = big ? 0 : (cnt + BN_SMALL - 1) / BN_SMALL;
    sb[e] = tb; ss[e] = ts;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        const int vb = (e >= off) ? sb[e - off] : 0, vs = (e >= off) ? ss[e - off] : 0;
        __syncthreads();
        sb[e] += vb; ss[e] += vs;
        __syncthreads();
    }
    const int bb = sb[e] - tb, bs = ss[e] - ts;
    for (int jt = 0; jt < tb; ++jt) { const int idx = bb + jt; if (idx < nbig_max)   desc_big[idx]   = (uint32_t)e | ((uint32_t)jt << 16); }
    for (int jt = 0; jt < ts; ++jt) { const int idx = bs + jt; if (idx < nsmall_max) desc_small[idx] = (uint32_t)e | ((uint32_t)jt << 16); }
}

// WIP STEP 4b: tail-aware grouped tile descriptors for RDNA4 MXFP4.  An expert's rows are covered by
// floor(cnt/128) full BN=128 tiles plus at most one tail tile of the smallest BN in {32,64,96,128}
// that covers the remainder (so e.g. 160 rows = 128+32, 224 = 128+96, 192 = 128+64, 240 = 128+128).
// The high 16 bits carry the tile's row offset within the expert in 32-row units (all BN are
// multiples of 32); the kernel multiplies by off_unit=32.  Classes: BN128 -> desc_big, BN96 -> desc96,
// BN64 -> desc64, BN32 -> desc_small (the existing BM=64/BN=32 kernel).
__global__ void mmb_build_desc_tail(const int32_t * __restrict__ bounds,
        uint32_t * __restrict__ d128, uint32_t * __restrict__ d96,
        uint32_t * __restrict__ d64, uint32_t * __restrict__ d32,
        const int E, const int n128_max, const int nmid_max) {
    __shared__ int s[4][1024];
    const int e = threadIdx.x;
    for (int i = e; i < n128_max; i += blockDim.x) d128[i] = UINT32_MAX;
    for (int i = e; i < nmid_max; i += blockDim.x) {
        d96[i] = UINT32_MAX; d64[i] = UINT32_MAX; d32[i] = UINT32_MAX;
    }
    int n128 = 0, n96 = 0, n64 = 0, n32 = 0;
    if (e < E) {
        const int cnt = bounds[e + 1] - bounds[e];
        if (cnt > 0) {
            if (cnt <= 128) {
                // single tile: smallest BN in {32,64,96,128} that covers the expert (BN96 wins on the
                // 65..96 single-tile band; it is NOT used as a multi-tile tail -- see below).
                if (cnt > 96)      { n128 = 1; }
                else if (cnt > 64) { n96  = 1; }
                else if (cnt > 32) { n64  = 1; }
                else               { n32  = 1; }
            } else {
                n128 = cnt / 128;
                const int rem = cnt % 128;
                // multi-tile tails: 32/64-row tails pay off; a 96-row tail was measured slower than a
                // padded 128 tile (224 rows dimm-bench: 128+96 3.3 % slower than 2x128).
                if (rem > 64)      { n128 += 1; }
                else if (rem > 32) { n64  = 1; }
                else if (rem > 0)  { n32  = 1; }
            }
        }
    }
    s[0][e] = n128; s[1][e] = n96; s[2][e] = n64; s[3][e] = n32;
    __syncthreads();
    for (int c = 0; c < 4; ++c) {
        for (int off = 1; off < 1024; off <<= 1) {
            const int v = (e >= off) ? s[c][e - off] : 0;
            __syncthreads();
            s[c][e] += v;
            __syncthreads();
        }
    }
    const int b128 = s[0][e] - n128, b96 = s[1][e] - n96, b64 = s[2][e] - n64, b32 = s[3][e] - n32;
    for (int k = 0; k < n128; ++k) {
        const int idx = b128 + k;
        if (idx < n128_max) d128[idx] = (uint32_t) e | ((uint32_t) (k * 4) << 16);   // 128 rows = 4 * 32 units
    }
    const uint32_t tail_off = (uint32_t) (n128 * 4) << 16;                            // after the full 128 tiles
    if (n96 && b96 < nmid_max) d96[b96] = (uint32_t) e | tail_off;
    if (n64 && b64 < nmid_max) d64[b64] = (uint32_t) e | tail_off;
    if (n32 && b32 < nmid_max) d32[b32] = (uint32_t) e | tail_off;
}

// WIP STEP 4b diagnostic (LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1, syncs per call; never a timing arm):
// per-expert row-count distribution for this MUL_MAT_ID (bounds from the ids helper).  Buckets match
// the grouped tile classes: <32, 32..63, 64..95, 96..127, 128..191, 192..255, >=256.
__global__ void mmb_nmx_row_stats(const int32_t * __restrict__ bounds, const int E, unsigned long long * __restrict__ out) {
    if (threadIdx.x != 0) return;
    int mn = INT_MAX, mx = 0;
    unsigned long long sum = 0;
    for (int k = 0; k < 10; ++k) out[3 + k] = 0;
    for (int e = 0; e < E; ++e) {
        const int c = bounds[e + 1] - bounds[e];
        if (c < mn) mn = c;
        if (c > mx) mx = c;
        sum += (unsigned long long) c;
        if      (c < 32)  out[3] += 1;
        else if (c < 64)  out[4] += 1;
        else if (c < 96)  out[5] += 1;
        else if (c < 128) out[6] += 1;
        else if (c < 192) out[7] += 1;
        else if (c < 256) out[8] += 1;
        else              out[9] += 1;
    }
    out[0] = (unsigned long long) (mn == INT_MAX ? 0 : mn);
    out[1] = (unsigned long long) mx;
    out[2] = sum;
    for (int k = 10; k < 16; ++k) out[k] = 0;
}

struct mmb_cache_entry { const ggml_tensor * root; const void * data; size_t n; ggml_cuda_pool_alloc<uint16_t> * buf; };
// Pinned producer slots (pinned until the next producer of the same slot): 0 = generic MMB-GEMM
// activation copies, 1 = HC gate, 2 = GLU, 3 = routed MoE output, 4 = HC normalized stream xn.
// Slot 4 exists because xn is the one activation with *delayed* consumers (dsv4_hc_pre src[0] and
// the tiny-M inject GEMMs), so its copy cannot share the aggressively-reused generic slot 0 -- and
// dsv4_hc_pre itself reads x from the slot while writing its own output to slot 0.
static constexpr int MMB_SLOT_COUNT = 5;
// All state the MMB BF16-activation machinery needs for one backend context: the per-graph activation
// cache, the pinned producer slots, the BF16-only/copy marks and their lifetime.  It is per context
// because two llama_contexts (the MTP target and its draft head, say) interleave their
// optimise/compute calls; sharing the cache or the marks across them let one context free the
// other's activation buffers mid-compute or see its marks.  The op implementations run synchronously
// inside a backend compute, so a single "active context" pointer set by
// ggml_backend_cuda_graph_optimize / _graph_compute selects the right state without threading ctx
// through every call site.
struct mmb_ctx_state {
    std::vector<mmb_cache_entry> cache;
    mmb_cache_entry slots[MMB_SLOT_COUNT] = {};
    size_t slot_cap[MMB_SLOT_COUNT] = {0, 0, 0, 0, 0};
    std::unordered_set<const ggml_tensor *> bf16_only;
    // "also emit a BF16 copy" mark: the F32 output stays valid; producers that can emit a BF16 side
    // copy write it into slot 0 and the MMB activation conversion finds and skips it.
    std::unordered_set<const ggml_tensor *> bf16_copy;
    // BF16-only tensors that must not use the generic slot 0 (their copy has to outlive other producers).
    std::unordered_map<const ggml_tensor *, int> bf16_slot;
    // Mark lifetime: set after every backend compute, so the next optimize pass for this context
    // clears and rebuilds the marks.  `first_split` is the first node of the graph whose marks are
    // current, so re-optimizing the same graph (without an intervening compute, e.g. reserve then
    // alloc) clears as well.
    bool after_compute = true;
    const void * first_split = nullptr;
};
static std::unordered_map<const ggml_backend_cuda_context *, mmb_ctx_state> g_mmb_state;
static const ggml_backend_cuda_context * g_mmb_active_ctx = nullptr;
static mmb_ctx_state & mmb_state() {
    static mmb_ctx_state empty;
    if (g_mmb_active_ctx == nullptr) { return empty; }
    return g_mmb_state[g_mmb_active_ctx];
}

// =============================================================================================
// RDNA4 (gfx1201) Native FP8 E4M3 WMMA Dense GEMM & Fused Dense SwiGLU (opt-in: GGML_CUDA_MMB_FP8=1)
// Uses 16x16x16 fp8xfp8->f32 WMMA (383 TFLOPS on R9700, 2x BF16 peak) with per-row static weight
// scales (sw[M], inv_sw[M]) and per-token dynamic activation scales (sx[T], inv_sx[T]).
// Mandatory [-448, 448] clamp before __builtin_amdgcn_cvt_pk_fp8_f32 (gfx12 hardware emits NaN on >448).
//
// LOSSY AND OPT-IN: E4M3 keeps 3 mantissa bits, so this arm exceeds the delivery's 0.005 mean-KLD / 98.0 %
// same-top-p prefill-logit limit and can never be a default (ENVIRONMENT.md S10.3).  A cost-record gate,
// scripts/gate-mmb-fp8.sh, records the measured cost per weight type instead of grading it.
//
// The DEQUANT MATH IS DELIBERATELY A THIRD COPY of the Q4_K / Q6_K / Q8_0 layouts, and it is here for
// register pressure, not for taste: the scale builder walks a whole row once with plain scalar loads, and
// the tile loaders in mmb_fp8_dq64_* keep the raw block in registers so the LDS write is the only traffic.
// What each one mirrors, so a layout change cannot drift silently:
//   Q4_K  -> mmb_dq_row_q4k() below in this file (the gfx1151 MMB BF16 tile's loader), same `gsm` packing;
//   Q6_K  -> mmb_dq_row_q6k() (2-byte-aligned 210 B block, `sh = high ? 4 : 0` nibble split);
//   Q8_0  -> ggml's dequantize_row_q8_0 layout (f16 d + 32 int8), no local helper.
// =============================================================================================
enum mmb_act_kind : uint8_t {
    MMB_ACT_FP8        = 1,
    MMB_ACT_I8_FWHT256 = 2,
    MMB_ACT_Q8_1_PER32 = 3,
    MMB_ACT_Q8_1_DS4   = 4,
    MMB_ACT_Q8_1_D4    = 5,
    // WIP STEP 4b: Q8_1 per-32 activations written in expert-compact row order (row_map gathered).
    MMB_ACT_Q8_1_PER32_COMPACT = 6,
};
struct mmb_fp8_act_entry {
    const ggml_tensor * root;
    const void * data;
    size_t data_bytes;
    int K;
    int T;
    mmb_act_kind kind;
    size_t cap_bytes;
    size_t scale_off;
    ggml_cuda_pool_alloc<uint8_t> * buf;
};
static const ggml_tensor * mmb_fp8_act_root(const ggml_tensor * t) {
    const ggml_tensor * r = t;
    // Walk only through pure view/no-op wrappers so in-place mutating ops (which also set view_src)
    // do not falsely alias a pre-mutation cached activation of their view_src root.
    while (r && r->view_src && ggml_cuda_is_view_or_noop(r)) {
        r = r->view_src;
    }
    return r;
}
struct mmb_fp8_wscale_key {
    int device;
    const ggml_backend_buffer_t buffer;
    const void * data;
    size_t data_bytes;
    int64_t M;
    int64_t K;
    ggml_type type;
    bool operator==(const mmb_fp8_wscale_key & o) const {
        return device == o.device && buffer == o.buffer && data == o.data &&
               data_bytes == o.data_bytes && M == o.M && K == o.K && type == o.type;
    }
};
struct mmb_fp8_wscale_key_hash {
    size_t operator()(const mmb_fp8_wscale_key & k) const {
        size_t h = std::hash<const void *>()(k.data);
        h ^= std::hash<const void *>()(k.buffer) * 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (size_t) k.device * 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (size_t) k.M * 0x517cc1b727220a95ull + (h << 6) + (h >> 2);
        h ^= (size_t) k.K * 0x2545f4914f6cdd1dull + (size_t) k.type;
        return h;
    }
};
struct mmb_fp8_wscale_val {
    float * sw;      // [M] = 448 / amax
    float * inv_sw;  // [M] = amax / 448 (stored at sw + M_aligned)
};
struct mmb_fp8_census_t {
    std::atomic<uint64_t> dense_q4k{0};
    std::atomic<uint64_t> dense_q5k{0};
    std::atomic<uint64_t> dense_q6k{0};
    std::atomic<uint64_t> dense_q80{0};
    std::atomic<uint64_t> dense_iq4xs{0};
    std::atomic<uint64_t> dense_iq4nl{0};
    std::atomic<uint64_t> glu_q4k{0};
    std::atomic<uint64_t> glu_q5k{0};
    std::atomic<uint64_t> glu_q6k{0};
    std::atomic<uint64_t> glu_q80{0};
    std::atomic<uint64_t> glu_iq4xs{0};
    std::atomic<uint64_t> glu_iq4nl{0};
    std::atomic<uint64_t> wscale_built{0};
    std::atomic<uint64_t> act_cvt{0};
    std::atomic<uint64_t> act_hit{0};
    std::atomic<uint64_t> fb_mmb_off{0};
    std::atomic<uint64_t> fb_non_rdna4{0};
    std::atomic<uint64_t> fb_type{0};
    std::atomic<uint64_t> fb_type_mask{0};
    // `shape` is a total plus its four reasons: a bare count cannot tell "K is not a multiple of 256" from
    // "M < 128" (on a GDN model it is always the per-head ssm_alpha/ssm_beta GEMMs at M=32), and the review
    // asked for the reason, not the number.
    std::atomic<uint64_t> fb_shape{0};
    std::atomic<uint64_t> fb_shape_m{0};
    std::atomic<uint64_t> fb_shape_k{0};
    std::atomic<uint64_t> fb_shape_contig{0};
    std::atomic<uint64_t> fb_shape_rows{0};
    std::atomic<uint64_t> fb_short_t{0};
};
static std::mutex g_mmb_fp8_mtx;
static std::unordered_map<const ggml_backend_cuda_context *, std::unordered_map<int, std::vector<mmb_fp8_act_entry>>> g_mmb_fp8_act;
static std::atomic<bool> g_mmb_fp8_act_nonempty{false};
static std::unordered_map<mmb_fp8_wscale_key, mmb_fp8_wscale_val, mmb_fp8_wscale_key_hash> g_mmb_fp8_wscale;
static std::atomic<bool> g_mmb_fp8_wscale_nonempty{false};
static mmb_fp8_census_t g_mmb_fp8_census[GGML_CUDA_MAX_DEVICES];

struct mmb_q80_census_t {
    std::atomic<uint64_t> dense_q80{0};
    std::atomic<uint64_t> glu_q80{0};
    std::atomic<uint64_t> act_cvt{0};
    std::atomic<uint64_t> act_hit{0};
    std::atomic<uint64_t> fb_mmb_off{0};
    std::atomic<uint64_t> fb_non_rdna4{0};
    std::atomic<uint64_t> fb_shape{0};
    std::atomic<uint64_t> fb_shape_m{0};
    std::atomic<uint64_t> fb_shape_k{0};
    std::atomic<uint64_t> fb_shape_contig{0};
    std::atomic<uint64_t> fb_shape_rows{0};
    std::atomic<uint64_t> fb_short_t{0};
};
static mmb_q80_census_t g_mmb_q80_census[GGML_CUDA_MAX_DEVICES];

struct mmb_iq4nl_census_t {
    std::atomic<uint64_t> dense_128{0};
    std::atomic<uint64_t> dense_64{0};
    std::atomic<uint64_t> glu_iq4nl{0};
    std::atomic<uint64_t> fb_mmb_off{0};
    std::atomic<uint64_t> fb_non_rdna4{0};
    std::atomic<uint64_t> fb_shape{0};
    std::atomic<uint64_t> fb_shape_m{0};
    std::atomic<uint64_t> fb_shape_k{0};
    std::atomic<uint64_t> fb_shape_contig{0};
    std::atomic<uint64_t> fb_shape_rows{0};
    std::atomic<uint64_t> fb_short_t{0};
};
static mmb_iq4nl_census_t g_mmb_iq4nl_census[GGML_CUDA_MAX_DEVICES];

struct mmb_q50_census_t {
    std::atomic<uint64_t> dense_128{0};
    std::atomic<uint64_t> dense_64{0};
    std::atomic<uint64_t> glu_q50{0};
    std::atomic<uint64_t> fb_mmb_off{0};
    std::atomic<uint64_t> fb_non_rdna4{0};
    std::atomic<uint64_t> fb_shape{0};
    std::atomic<uint64_t> fb_shape_m{0};
    std::atomic<uint64_t> fb_shape_k{0};
    std::atomic<uint64_t> fb_shape_contig{0};
    std::atomic<uint64_t> fb_shape_rows{0};
    std::atomic<uint64_t> fb_short_t{0};
};
static mmb_q50_census_t g_mmb_q50_census[GGML_CUDA_MAX_DEVICES];

struct mmb_iq3s_census_t {
    std::atomic<uint64_t> dense_128{0};
    std::atomic<uint64_t> dense_64{0};
    std::atomic<uint64_t> glu_iq3s{0};
    std::atomic<uint64_t> fb_mmb_off{0};
    std::atomic<uint64_t> fb_non_rdna4{0};
    std::atomic<uint64_t> fb_shape{0};
    std::atomic<uint64_t> fb_shape_m{0};
    std::atomic<uint64_t> fb_shape_k{0};
    std::atomic<uint64_t> fb_shape_contig{0};
    std::atomic<uint64_t> fb_shape_rows{0};
    std::atomic<uint64_t> fb_short_t{0};
};
static mmb_iq3s_census_t g_mmb_iq3s_census[GGML_CUDA_MAX_DEVICES];

// r558 routed exact IQ4_NL / IQ4_XS INT8-WMMA path (A7): launch counters per kernel family.
struct mmb_routed_exact_census_t {
    std::atomic<uint64_t> iq4nl_gemm_big{0};
    std::atomic<uint64_t> iq4nl_gemm_small{0};
    std::atomic<uint64_t> iq4nl_glu_big{0};
    std::atomic<uint64_t> iq4nl_glu_small{0};
    std::atomic<uint64_t> iq4xs_gemm_big{0};
    std::atomic<uint64_t> iq4xs_gemm_small{0};
    std::atomic<uint64_t> iq4xs_glu_big{0};
    std::atomic<uint64_t> iq4xs_glu_small{0};
    std::atomic<uint64_t> mxfp4_gemm_big{0};
    std::atomic<uint64_t> mxfp4_gemm_small{0};
    std::atomic<uint64_t> iq3s_gemm_big{0};
    std::atomic<uint64_t> iq3s_gemm_small{0};
    std::atomic<uint64_t> iq3s_glu_big{0};
    std::atomic<uint64_t> iq3s_glu_small{0};
    std::atomic<uint64_t> iq3xxs_gemm_big{0};
    std::atomic<uint64_t> iq3xxs_gemm_small{0};
    std::atomic<uint64_t> iq3xxs_glu_big{0};
    std::atomic<uint64_t> iq3xxs_glu_small{0};
    std::atomic<uint64_t> q20_gemm_big{0};
    std::atomic<uint64_t> q20_gemm_small{0};
    std::atomic<uint64_t> q20_glu_big{0};
    std::atomic<uint64_t> q20_glu_small{0};
    std::atomic<uint64_t> iq2s_gemm_big{0};
    std::atomic<uint64_t> iq2s_gemm_small{0};
    std::atomic<uint64_t> iq2s_glu_big{0};
    std::atomic<uint64_t> iq2s_glu_small{0};
    std::atomic<uint64_t> iq2xs_gemm_big{0};
    std::atomic<uint64_t> iq2xs_gemm_small{0};
    std::atomic<uint64_t> iq2xs_glu_big{0};
    std::atomic<uint64_t> iq2xs_glu_small{0};
    std::atomic<uint64_t> iq2xxs_gemm_big{0};
    std::atomic<uint64_t> iq2xxs_gemm_small{0};
    std::atomic<uint64_t> iq2xxs_glu_big{0};
    std::atomic<uint64_t> iq2xxs_glu_small{0};
    std::atomic<uint64_t> q4k_gemm_big{0};
    std::atomic<uint64_t> q4k_gemm_small{0};
    std::atomic<uint64_t> q4k_glu_big{0};
    std::atomic<uint64_t> q4k_glu_small{0};
    std::atomic<uint64_t> q5k_gemm_big{0};
    std::atomic<uint64_t> q5k_gemm_small{0};
    std::atomic<uint64_t> q5k_glu_big{0};
    std::atomic<uint64_t> q5k_glu_small{0};
    std::atomic<uint64_t> q6k_gemm_big{0};
    std::atomic<uint64_t> q6k_gemm_small{0};
    std::atomic<uint64_t> q6k_glu_big{0};
    std::atomic<uint64_t> q6k_glu_small{0};
    // WIP STEP 4 RDNA4 MXFP4 grouped-path census (calls / tokens / slots / experts).
    std::atomic<uint64_t> nmx_calls{0};
    std::atomic<uint64_t> nmx_tokens{0};
    std::atomic<uint64_t> nmx_slots{0};
    std::atomic<uint64_t> nmx_experts{0};
    std::atomic<uint64_t> nmx_act_fused{0};
};
static mmb_routed_exact_census_t g_mmb_routed_exact_census[GGML_CUDA_MAX_DEVICES];


struct hc_gatemix_census_t {
    std::atomic<uint64_t> wtype[3]{}; // 0:iq4_nl, 1:q8_0, 2:bf16
    std::atomic<uint64_t> xn_bf16{0};
    std::atomic<uint64_t> xn_bf16_live{0};
    std::atomic<uint64_t> xn_f32_2d{0};
    std::atomic<uint64_t> xn_f32_3d{0};
    std::atomic<uint64_t> i8_exact{0};
};
static hc_gatemix_census_t g_hc_gatemix_census[GGML_CUDA_MAX_DEVICES];


static void mmb_fp8_buf_del(void * p) { delete (ggml_cuda_pool_alloc<uint8_t> *) p; }

static void mmb_fp8_clear_ctx_act(const ggml_backend_cuda_context * ctx) {
    if (!ctx) return;
    std::vector<ggml_cuda_pool_alloc<uint8_t> *> to_kill;
    {
        std::lock_guard<std::mutex> lk(g_mmb_fp8_mtx);
        auto it = g_mmb_fp8_act.find(ctx);
        if (it != g_mmb_fp8_act.end()) {
            for (auto & skv : it->second) {
                for (auto & e : skv.second) {
                    if (e.buf) to_kill.push_back(e.buf);
                }
            }
            g_mmb_fp8_act.erase(it);
            if (g_mmb_fp8_act.empty()) {
                g_mmb_fp8_act_nonempty.store(false, std::memory_order_release);
            }
        }
    }
    auto * ctx_mut = const_cast<ggml_backend_cuda_context *>(ctx);
    for (auto * b : to_kill) ctx_mut->pool_stack_kill(b);
}

static size_t mmb_tensor_span_bytes(const ggml_tensor * t) {
    if (!t || t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] <= 0) {
        return 0;
    }
    auto sat_add = [](size_t a, size_t b) -> size_t {
        return (b <= SIZE_MAX - a) ? (a + b) : SIZE_MAX;
    };
    auto sat_mul = [](size_t a, size_t b) -> size_t {
        return (a == 0 || b <= SIZE_MAX / a) ? (a * b) : SIZE_MAX;
    };
    const size_t blck_size  = (size_t) ggml_blck_size(t->type);
    const size_t type_size  = ggml_type_size(t->type);
    const size_t row_bytes  = ggml_row_size(t->type, t->ne[0]);
    const size_t dim0_steps = (blck_size <= 1)
                            ? (size_t) (t->ne[0] - 1)
                            : ((size_t) (t->ne[0] - 1) / blck_size);
    const size_t dim0_span  = sat_add(type_size, sat_mul(dim0_steps, t->nb[0]));
    size_t span = (dim0_span > row_bytes) ? dim0_span : row_bytes;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        span = sat_add(span, sat_mul((size_t) (t->ne[i] - 1), t->nb[i]));
    }
    const size_t n = ggml_nbytes(t);
    return (span > n) ? span : n;
}

static void mmb_fp8_invalidate_data(ggml_backend_cuda_context & ctx, const void * data, const size_t bytes) {
    if (!data || !g_mmb_fp8_act_nonempty.load(std::memory_order_acquire)) {
        return;
    }
    const uintptr_t dlo = reinterpret_cast<uintptr_t>(data);
    const uintptr_t dhi = (bytes <= UINTPTR_MAX - dlo) ? (dlo + bytes) : UINTPTR_MAX;
    std::lock_guard<std::mutex> lk(g_mmb_fp8_mtx);
    auto it = g_mmb_fp8_act.find(&ctx);
    if (it == g_mmb_fp8_act.end()) {
        return;
    }
    for (auto & skv : it->second) {
        for (auto & e : skv.second) {
            if (e.data == nullptr) {
                continue;
            }
            const uintptr_t elo = reinterpret_cast<uintptr_t>(e.data);
            const uintptr_t ehi = (e.data_bytes <= UINTPTR_MAX - elo) ? (elo + e.data_bytes) : UINTPTR_MAX;
            const bool hit = (e.data == data) || (bytes > 0 && e.data_bytes > 0 && elo < dhi && dlo < ehi);
            if (hit) {
                // Mark the entry stale but KEEP its buffer on the owning stream's zombie list: an
                // in-flight kernel on another stream must not lose its pool block, and a same-stream
                // recycle must not free the block mid-graph while newer cache blocks sit above it on
                // the LIFO pool stack (issue #290 / gate-hc-base-copy).  The owning stream reuses a
                // zombie buffer on its next acquire; anything left is released at graph end.
                e.root = nullptr;
                e.data = nullptr;
                e.data_bytes = 0;
            }
        }
    }
}

static void mmb_fp8_invalidate_tensor(ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    if (!t || !t->data) return;
    mmb_fp8_invalidate_data(ctx, t->data, mmb_tensor_span_bytes(t));
}

struct mmb_step6_q8_entry {
    const ggml_backend_cuda_context * ctx;
    const ggml_tensor * root;
    const void * data;
    size_t data_bytes;
    int K;
    int T;
    const uint8_t * Y;
    const float2 * S;
};
struct mmb_step6_q8_buf {
    const ggml_backend_cuda_context * ctx;
    uint8_t * ptr;
    size_t cap;
};
static std::mutex g_mmb_step6_mtx;
static std::vector<mmb_step6_q8_entry> g_mmb_step6_q8;
static std::vector<mmb_step6_q8_buf> g_mmb_step6_bufs;
static std::atomic<uint64_t> g_mmb_step6_producers[GGML_CUDA_MAX_DEVICES];
static std::atomic<uint64_t> g_mmb_step6_consumers[GGML_CUDA_MAX_DEVICES];
static std::atomic<uint64_t> g_mmb_step6_bytes[GGML_CUDA_MAX_DEVICES];

static void mmb_fp8_release_all() {
    std::unordered_map<const ggml_backend_cuda_context *, std::unordered_map<int, std::vector<mmb_fp8_act_entry>>> act_local;
    std::unordered_map<mmb_fp8_wscale_key, mmb_fp8_wscale_val, mmb_fp8_wscale_key_hash> ws_local;
    {
        std::lock_guard<std::mutex> lk(g_mmb_fp8_mtx);
        act_local.swap(g_mmb_fp8_act);
        g_mmb_fp8_act_nonempty.store(false, std::memory_order_release);
        ws_local.swap(g_mmb_fp8_wscale);
        g_mmb_fp8_wscale_nonempty.store(false, std::memory_order_release);
    }
    for (auto & kv : act_local) {
        auto * ctx_mut = const_cast<ggml_backend_cuda_context *>(kv.first);
        for (auto & skv : kv.second) {
            for (auto & e : skv.second) {
                if (e.buf) ctx_mut->pool_stack_kill(e.buf);
            }
        }
    }
    int prev_dev = -1;
    (void) cudaGetDevice(&prev_dev);
    for (auto & kv : ws_local) {
        if (kv.second.sw) {
            (void) cudaSetDevice(ggml_cuda_get_physical_device(kv.first.device));
            (void) cudaFree(kv.second.sw);
        }
    }
    // WIP STEP 6 bit 0: the cross-split Q8_1 activation buffers are raw cudaMalloc, one per context.
    std::vector<mmb_step6_q8_buf> step6_bufs;
    {
        std::lock_guard<std::mutex> lk(g_mmb_step6_mtx);
        step6_bufs.swap(g_mmb_step6_bufs);
        g_mmb_step6_q8.clear();
    }
    for (const auto & b : step6_bufs) {
        if (b.ptr) {
            if (b.ctx != nullptr) (void) cudaSetDevice(ggml_cuda_get_physical_device(b.ctx->device));
            (void) cudaFree(b.ptr);
        }
    }
    if (prev_dev >= 0) (void) cudaSetDevice(prev_dev);
}

static bool mmb_enabled_for_device(int device);
static bool mmb_dbg();
bool mmb_dense_flag();
static uint64_t mmb_dense_tmask();
static bool mmb_gfx11_generic_dense_optin(const ggml_type t);

static int mmb_fp8_resolve_device(int device) {
    const int n = ggml_cuda_info().device_count;
    if (device >= 0 && device < n) {
        return device;
    }
    const int cur = ggml_cuda_get_device();
    return (cur >= 0 && cur < n) ? cur : -1;
}

static bool mmb_fp8_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_FP8"); return e ? atoi(e) : 0; }();
    return v != 0;
}
static int mmb_fp8_min_t() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_FP8_MIN_T"); return e ? atoi(e) : 128; }();
    return v;
}
static bool mmb_fp8_glu_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_FP8_GLU"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static bool mmb_i8_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_I8"); return e ? atoi(e) : 0; }();
    return v != 0;
}
static int mmb_i8_min_t() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_I8_MIN_T"); return e ? atoi(e) : 128; }();
    return v;
}
static bool mmb_i8_glu_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_I8_GLU"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static bool mmb_q80_i8_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_Q80_I8"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static int mmb_q80_i8_min_t() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_Q80_I8_MIN_T"); return e ? atoi(e) : 128; }();
    return v;
}
static bool mmb_q80_i8_glu_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_Q80_I8_GLU"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static bool mmb_iq4nl_i8_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_IQ4NL_I8"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static int mmb_iq4nl_i8_min_t() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_IQ4NL_I8_MIN_T"); const int x = e ? atoi(e) : 128; return x > 0 ? x : 128; }();
    return v;
}
static bool mmb_iq4nl_i8_glu_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_IQ4NL_I8_GLU"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static bool mmb_q50_i8_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_Q50_I8"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static int mmb_q50_i8_min_t() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_Q50_I8_MIN_T"); const int x = e ? atoi(e) : 128; return x > 0 ? x : 128; }();
    return v;
}
static bool mmb_q50_i8_glu_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_Q50_I8_GLU"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static bool mmb_iq3s_i8_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_IQ3S_I8"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static int mmb_iq3s_i8_min_t() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_IQ3S_I8_MIN_T"); const int x = e ? atoi(e) : 128; return x > 0 ? x : 128; }();
    return v;
}
static bool mmb_iq3s_i8_glu_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_IQ3S_I8_GLU"); return e ? atoi(e) : 1; }();
    return v != 0;
}
// Routed-expert exact INT8-WMMA IQ3_S on gfx11 (WTYPE 3 in the mmb routed exact harness).  Default ON;
// GGML_CUDA_MMB_ROUTED_IQ3S=0 restores the stock MMQ route for A/B and bisect.
static bool mmb_routed_iq3s_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_ROUTED_IQ3S"); return e ? atoi(e) : 1; }();
    return v != 0;
}
// Routed-expert exact INT8-WMMA IQ3_XXS / Q2_0 on gfx11 (WTYPE 4 / 5); each has its own kill switch.
static bool mmb_routed_iq3xxs_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_ROUTED_IQ3XXS"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static bool mmb_routed_q20_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_ROUTED_Q20"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static bool mmb_routed_iq2s_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_ROUTED_IQ2S"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static bool mmb_routed_iq2xs_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_ROUTED_IQ2XS"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static bool mmb_routed_iq2xxs_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_ROUTED_IQ2XXS"); return e ? atoi(e) : 1; }();
    return v != 0;
}
// Exact-integer dense k-quant path on gfx11 (RDNA3_0, RDNA3_5):
// Q4_K / Q5_K / Q6_K through v_wmma_i32_16x16x16_iu8 with the same per-32 arithmetic as the WMMA MMQ arm
// (DS4 for Q4_K/Q5_K, D4 for Q6_K).  Default ON on RDNA3; GGML_CUDA_MMB_KQUANT_I8=0 is the kill switch.
// RDNA4 (gfx12) is declined: the arm measured 0.5-5 % slower than the stock MMQ route on gfx1201 for
// Q4_K/Q5_K/Q6_K (issue #675), so gfx12 keeps its own MMQ path.
static bool mmb_kquant_i8_enabled() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_KQUANT_I8"); return e ? atoi(e) : 1; }();
    return v != 0;
}
static int mmb_kquant_i8_min_t() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_KQUANT_I8_MIN_T"); const int x = e ? atoi(e) : 128; return x > 0 ? x : 128; }();
    return v;
}
static bool mmb_fp8_wtype_ok(const ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0 ||
           t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ4_NL;
}
// The K granularity each layout's block structure requires: an IQ4_NL block is 32 values, so 64 (two
// blocks) is the natural FP8 tile step; every 256-superblock type needs a whole super-block.
static int64_t mmb_fp8_k_align(const ggml_type t) {
    return (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_IQ4_NL) ? 64 : 256;
}
// Minimum base-pointer alignment each layout's vector loads require: Q4_K/Q5_K dereference uint4
// (16 B); IQ4_XS/Q8_0/IQ4_NL use uint32_t loads (4 B); Q6_K uses uint16_t / offset-aligned 32-bit
// loads (2 B).  The predicates already require contiguity and a K multiple of the type's k_align, so
// the row stride is a multiple of the same width.  A view can still start at a misaligned byte
// offset; reject it here so the caller falls back to MMQ instead of issuing an unaligned load.
static size_t mmb_fp8_walign(const ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:   return 16u; // 144/176 B super-blocks, uint4 loads
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL: return 4u;  // uint32_t loads
        case GGML_TYPE_Q6_K:   return 2u;  // 210 B super-blocks, 16-bit / offset-aligned 32-bit loads
        default:               return 16u;
    }
}
static size_t mmb_i8_walign(const ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_XS: return 8u;  // 144/176/136 B super-blocks, uint2 loads
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL: return 2u;  // uint16_t loads
        default:               return 16u;
    }
}
// `capturing` is ggml_backend_cuda_context::capturing, the caller's own state: the arm ALLOCATES lazily on
// first use (a cudaMalloc for the per-row weight scales in mmb_fp8_get_wscale(), a pool_stack block for the
// per-graph activation buffer), and cudaMalloc/cudaFree are illegal inside a stream capture.  The default
// shape rule (T >= GGML_CUDA_MMB_FP8_MIN_T, i.e. 128) already keeps it out of the <= 16-row captured graphs,
// so this only bites a hand-lowered MIN_T -- the alternative is a capture error on the first weight, which is
// not a state to leave reachable.  Same rule and same member as the FA staging arena's capture guard.
static bool mmb_fp8_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device = -1, bool capturing = false) {
#if defined(GGML_USE_HIP)
    if (capturing || !mmb_fp8_enabled() || !src0 || !src1 || !dst) return false;
    if (!mmb_enabled_for_device(device)) return false;
    const int dev = mmb_fp8_resolve_device(device);
    if (dev < 0 || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[dev].cc)) return false;
    if (!mmb_fp8_wtype_ok(src0->type)) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
    if (src0->data != nullptr && ((uintptr_t) src0->data & (mmb_fp8_walign(src0->type) - 1u)) != 0u) return false;
    if (src1->data != nullptr && ((uintptr_t) src1->data & 15u) != 0u) return false; // mmb_cvt_f32_fp8_row_* reads float4
    if (dst->data  != nullptr && ((uintptr_t) dst->data  & 3u) != 0u) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    const int64_t k_align = mmb_fp8_k_align(src0->type);
    if (K < k_align || (K % k_align) != 0 || M < 128) return false;
    if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) return false;
    if (T < mmb_fp8_min_t() || T > INT32_MAX / 4) return false;
    return true;
#else
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(device); GGML_UNUSED(capturing);
    return false;
#endif
}

// Opt-in RDNA4 FWHT-256 + 1x256 signed INT8 (v_wmma_i32_16x16x16_iu8, 317 TOPS) dense GEMM & fused SwiGLU.
// Uses orthogonal in-register wave32 256-point Walsh-Hadamard rotation on both weights and activations before
// 1x256 symmetric signed int8 quantization, replacing 3-bit-mantissa FP8 E4M3 with 7-bit uniform INT8 and
// eliminating persistent cudaMalloc weight-scale caching (only transient ctx.pool() scratch, M-chunked).
static bool mmb_i8_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device = -1, bool capturing = false) {
#if defined(GGML_USE_HIP)
    if (capturing || !mmb_i8_enabled() || !src0 || !src1 || !dst) return false;
    if (!mmb_enabled_for_device(device)) return false;
    const int dev = mmb_fp8_resolve_device(device);
    if (dev < 0 || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[dev].cc)) return false;
    if (!mmb_fp8_wtype_ok(src0->type)) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
    if (src0->data != nullptr && ((uintptr_t) src0->data & (mmb_i8_walign(src0->type) - 1u)) != 0u) return false;
    if (src1->data != nullptr && ((uintptr_t) src1->data & 15u) != 0u) return false; // mmb_i8_cvt_f32_fwht256_kernel reads float4
    if (dst->data  != nullptr && ((uintptr_t) dst->data  & 3u) != 0u) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (K < 256 || (K % 256) != 0 || M < 128) return false;
    if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) return false;
    if (T < mmb_i8_min_t() || T > INT32_MAX / 4) return false;
    return true;
#else
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(device); GGML_UNUSED(capturing);
    return false;
#endif
}

// Default-on RDNA4 exact per-32 Q8_1 x Q8_0 INT8-WMMA (v_wmma_i32_16x16x16_iu8) dense GEMM & fused SwiGLU.
// Reads native block_q8_0 weights directly with zero rotation and zero weight-staging buffer, quantizes F32
// activations with the exact MMQ D4 per-32 rule (cached per graph), and accumulates in the exact MMQ per-32
// ascending-K order fmaf((float) iacc * dA, dB, acc) -- exact per-32 integer arithmetic (differs from
// Stream-K MMQ only by FP32 split-K reduction order; Mean KLD 0.000000), while adding dense gate+up+SwiGLU
// fusion, cached activation reuse across Q/K/V and gate/up, and software-pipelined global->LDS tiles.
// Subordinate to opt-in GGML_CUDA_MMB_I8=1 / GGML_CUDA_MMB_FP8=1 and GGML_CUDA_MMB=0.
static bool mmb_q80_i8_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device = -1, bool capturing = false) {
#if defined(GGML_USE_HIP)
    if (capturing || !mmb_q80_i8_enabled() || mmb_i8_enabled() || mmb_fp8_enabled() || !src0 || !src1 || !dst) return false;
    if (!mmb_enabled_for_device(device)) return false;
    const int dev = mmb_fp8_resolve_device(device);
    if (dev < 0) return false;
    const int cc = ggml_cuda_info().devices[dev].cc;
    if (!(GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc))) return false;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) && mmb_gfx11_generic_dense_optin(src0->type)) return false;
    if (src0->type != GGML_TYPE_Q8_0) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
    if (src0->data != nullptr && ((uintptr_t) src0->data & 3u) != 0u) return false;
    if (src1->data != nullptr && ((uintptr_t) src1->data & 3u) != 0u) return false;
    if (dst->data  != nullptr && ((uintptr_t) dst->data  & 3u) != 0u) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (K < 64 || (K % 64) != 0 || M < 128) return false;
    if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) return false;
    if (T < mmb_q80_i8_min_t() || T > INT32_MAX / 4) return false;
    return true;
#else
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(device); GGML_UNUSED(capturing);
    return false;
#endif
}

// Default-on RDNA4 exact per-32 Q8_1 x IQ4_NL INT8-WMMA (v_wmma_i32_16x16x16_iu8) dense GEMM & fused SwiGLU.
// Resolves the remaining IQ4_NL precision debt from PR #492 (opt-in 3-bit FP8) and PR #497 (opt-in FWHT-256),
// and replaces RDNA4's default 7-bit BF16 mmb_tall_shape path for IQ4_NL with exact per-32 integer arithmetic
// matching stock MMQ (Mean KLD 0.000000). Reuses PR #501's exact per-32 Q8_1 activation quantizer/cache.
// Subordinate to opt-in GGML_CUDA_MMB_I8=1 / GGML_CUDA_MMB_FP8=1 and GGML_CUDA_MMB=0.
static bool mmb_iq4nl_i8_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device = -1, bool capturing = false) {
#if defined(GGML_USE_HIP)
    if (capturing || !mmb_iq4nl_i8_enabled() || mmb_i8_enabled() || mmb_fp8_enabled() || !src0 || !src1 || !dst) return false;
    if (!mmb_enabled_for_device(device)) return false;
    const int dev = mmb_fp8_resolve_device(device);
    if (dev < 0) return false;
    const int cc = ggml_cuda_info().devices[dev].cc;
    if (!(GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc))) return false;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) && mmb_gfx11_generic_dense_optin(src0->type)) return false;
    if (src0->type != GGML_TYPE_IQ4_NL) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
    if (src0->data != nullptr && ((uintptr_t) src0->data & 3u) != 0u) return false;
    if (src1->data != nullptr && ((uintptr_t) src1->data & 3u) != 0u) return false;
    if (dst->data  != nullptr && ((uintptr_t) dst->data  & 3u) != 0u) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (K < 64 || (K % 64) != 0 || M < 16) return false;
    if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) return false;
    if (T < mmb_iq4nl_i8_min_t() || T > INT32_MAX / 4) return false;
    return true;
#else
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(device); GGML_UNUSED(capturing);
    return false;
#endif
}

// Default-on RDNA4 exact per-32 Q8_1 x Q5_0 INT8-WMMA (v_wmma_i32_16x16x16_iu8) dense GEMM & fused SwiGLU.
// Replaces RDNA4's 7-bit BF16 Q5_0 dense path (which exceeded prefill KLD limits on GDN layers at T=2048:
// Mean KLD 0.016190, Max KLD 12.355, Same top p 97.654% vs MMQ) with exact per-32 signed 5-bit integer
// arithmetic matching stock MMQ (Mean KLD 0.000000). Reuses PR #501's exact per-32 Q8_1 cache.  On RDNA4
// Q5_0 is removed from the generic MMB weight-type/dense sets (r532), so any shape this path declines goes
// to stock MMQ, never the BF16 tile.  RDNA3/RDNA3_5 are unchanged: their generic BF16 dense Q5_0 path is a
// recorded precision debt in wip/rdna3-mmb-bf16-precision/ (not fixed here).
// Subordinate to opt-in GGML_CUDA_MMB_I8=1 / GGML_CUDA_MMB_FP8=1 and GGML_CUDA_MMB=0.
static bool mmb_q50_i8_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device = -1, bool capturing = false) {
#if defined(GGML_USE_HIP)
    if (capturing || !mmb_q50_i8_enabled() || mmb_i8_enabled() || mmb_fp8_enabled() || !src0 || !src1 || !dst) return false;
    if (!mmb_enabled_for_device(device)) return false;
    const int dev = mmb_fp8_resolve_device(device);
    if (dev < 0) return false;
    const int cc = ggml_cuda_info().devices[dev].cc;
    if (!(GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc))) return false;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) && mmb_gfx11_generic_dense_optin(src0->type)) return false;
    if (src0->type != GGML_TYPE_Q5_0) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
    if (src0->data != nullptr && ((uintptr_t) src0->data & 3u) != 0u) return false;
    if (src1->data != nullptr && ((uintptr_t) src1->data & 3u) != 0u) return false;
    if (dst->data  != nullptr && ((uintptr_t) dst->data  & 3u) != 0u) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (K < 64 || (K % 64) != 0 || M < 16) return false;
    if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) return false;
    if (T < mmb_q50_i8_min_t() || T > INT32_MAX / 4) return false;
    return true;
#else
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(device); GGML_UNUSED(capturing);
    return false;
#endif
}

// Default-on RDNA4 exact per-32 Q8_1 x IQ3_S INT8-WMMA (v_wmma_i32_16x16x16_iu8) dense GEMM & fused SwiGLU.
// Replaces RDNA4's remaining default 7-bit BF16 mmb_dense_tmask path for IQ3_S with exact per-32 integer
// grid+sign arithmetic matching stock MMQ (Mean KLD 0.000000), reusing PR #501's exact per-32 Q8_1 cache.
// Subordinate to opt-in GGML_CUDA_MMB_I8=1 / GGML_CUDA_MMB_FP8=1 and GGML_CUDA_MMB=0.
static bool mmb_iq3s_i8_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device = -1, bool capturing = false) {
#if defined(GGML_USE_HIP)
    if (capturing || !mmb_iq3s_i8_enabled() || mmb_i8_enabled() || mmb_fp8_enabled() || !src0 || !src1 || !dst) return false;
    if (!mmb_enabled_for_device(device)) return false;
    const int dev = mmb_fp8_resolve_device(device);
    if (dev < 0) return false;
    const int cc = ggml_cuda_info().devices[dev].cc;
    if (!(GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc))) return false;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) && mmb_gfx11_generic_dense_optin(src0->type)) return false;
    if (src0->type != GGML_TYPE_IQ3_S) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
    if (src0->data != nullptr && ((uintptr_t) src0->data & 1u) != 0u) return false;
    if (src1->data != nullptr && ((uintptr_t) src1->data & 3u) != 0u) return false;
    if (dst->data  != nullptr && ((uintptr_t) dst->data  & 3u) != 0u) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (K < 256 || (K % 256) != 0 || M < 16) return false;
    if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) return false;
    if (T < mmb_iq3s_i8_min_t() || T > INT32_MAX / 4) return false;
    return true;
#else
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(device); GGML_UNUSED(capturing);
    return false;
#endif
}

// Exact per-32 Q8_1 x Q4_K/Q5_K/Q6_K INT8-WMMA dense GEMM on RDNA3_0/RDNA3_5 (gfx11).
// Arithmetic matches the WMMA MMQ arm: Q4_K/Q5_K use the DS4 activation layout with half2(d, sum)
// scales and (d*sc, -dmin*m) half2 weight scales; Q6_K uses the D4 float d layout with per-16
// int8 scales folded into (float)sc*d and one WMMA per 16 values.
static bool mmb_kquant_i8_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device = -1, bool capturing = false) {
#if defined(GGML_USE_HIP)
    if (capturing || !mmb_kquant_i8_enabled() || mmb_i8_enabled() || mmb_fp8_enabled() || !src0 || !src1 || !dst) return false;
    if (!mmb_enabled_for_device(device)) return false;
    const int dev = mmb_fp8_resolve_device(device);
    if (dev < 0) return false;
    const int cc = ggml_cuda_info().devices[dev].cc;
    if (!GGML_CUDA_CC_IS_RDNA3(cc)) return false;    // gfx11 only; RDNA4 (issue #675) and other arches keep their stock paths
    const ggml_type t = src0->type == GGML_TYPE_Q4_K_STRIPS ? GGML_TYPE_Q4_K : src0->type;
    if (t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q5_K && t != GGML_TYPE_Q6_K) return false;
    if (mmb_gfx11_generic_dense_optin(t)) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
    const uintptr_t wmask = (t == GGML_TYPE_Q6_K) ? 1u : 15u;   // Q4_K/Q5_K use 16B header/qs loads
    if (src0->data != nullptr && ((uintptr_t) src0->data & wmask) != 0u) return false;
    if (src1->data != nullptr && ((uintptr_t) src1->data & 3u) != 0u) return false;
    if (dst->data  != nullptr && ((uintptr_t) dst->data  & 3u) != 0u) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (K < 256 || (K % 256) != 0 || M < 1) return false;
    if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) return false;
    if (T < mmb_kquant_i8_min_t() || T > INT32_MAX / 4) return false;
    // Serve only where the arch's OWN stock path is MMQ: above its cutoff (RDNA3_5 Q6_K > 256,
    // RDNA3_0 Q6_K > 128) the stock path is the higher-precision dequant + rocBLAS/hipBLASLt
    // family, and the per-32 INT8-WMMA arithmetic is a lossy family switch there (measured at
    // ub 2048 on RDNA3_5: mean KLD 0.003378 / same-top-p 96.814 % on Q4_K_M, below the 98 %
    // default-on floor).  Stay exact: decline wherever ggml_cuda_should_use_mmq() says the stock
    // route is not MMQ.  On RDNA4 this arm is declined above (measured slower than stock MMQ at
    // T=128/256/512/2048 for all three types, issue #675).
    if (!ggml_cuda_should_use_mmq(t, cc, T, 0, K, M)) return false;
    return true;
#else
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(device); GGML_UNUSED(capturing);
    return false;
#endif
}


#if defined(GGML_USE_HIP)
typedef int mmb_fp8_v2i __attribute__((ext_vector_type(2)));
typedef uint32_t mmb_u32x4_a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef int mmb_i8_v8i  __attribute__((ext_vector_type(8)));

// Exact per-32 Q8_1 x quantized-weight INT8-WMMA fragment shim.
// gfx12 (RDNA4): 8-byte v2i fragment, both halves split the 16-byte K row (8*hi offset),
//                accumulator element e is M row 8*hi + e.
// gfx11 (RDNA3/3.5): 16-byte v4i fragment carrying the full K row (duplicated across hi halves),
//                accumulator element e is M row 2*e + hi.  The fragment is loaded as two 8-byte
//                words so LD=72 keeps every access 8-byte aligned.
#if defined(RDNA4)
typedef int mmb_i8_frag_t __attribute__((ext_vector_type(2)));
#define MMB_I8_FRAG_OFFSET(hi) (8 * (hi))
#define MMB_I8_ACC_M(e, hi) (8 * (hi) + (e))
__device__ __forceinline__ mmb_i8_v8i mmb_i8_wmma(mmb_i8_frag_t a, mmb_i8_frag_t b, mmb_i8_v8i c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
__device__ __forceinline__ mmb_i8_frag_t mmb_i8_ld_frag(const uint8_t * p) {
    const uint2 v = *reinterpret_cast<const uint2 *>(p);
    return __builtin_bit_cast(mmb_i8_frag_t, v);
}
__device__ __forceinline__ void mmb_i8_load_dA(const float * sw, const int base, const int hi, float dA[8]) {
    const float4 lo = *reinterpret_cast<const float4 *>(&sw[base + 8 * hi]);
    const float4 hi4 = *reinterpret_cast<const float4 *>(&sw[base + 8 * hi + 4]);
    dA[0] = lo.x; dA[1] = lo.y; dA[2] = lo.z; dA[3] = lo.w;
    dA[4] = hi4.x; dA[5] = hi4.y; dA[6] = hi4.z; dA[7] = hi4.w;
}
#elif defined(RDNA3)
typedef int mmb_i8_frag_t __attribute__((ext_vector_type(4)));
#define MMB_I8_FRAG_OFFSET(hi) (0)
#define MMB_I8_ACC_M(e, hi) (2 * (e) + (hi))
__device__ __forceinline__ mmb_i8_v8i mmb_i8_wmma(mmb_i8_frag_t a, mmb_i8_frag_t b, mmb_i8_v8i c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
__device__ __forceinline__ mmb_i8_frag_t mmb_i8_ld_frag(const uint8_t * p) {
    const uint2 lo = *reinterpret_cast<const uint2 *>(p);
    const uint2 hi = *reinterpret_cast<const uint2 *>(p + 8);
    const uint4 v = {lo.x, lo.y, hi.x, hi.y};
    return __builtin_bit_cast(mmb_i8_frag_t, v);
}
__device__ __forceinline__ void mmb_i8_load_dA(const float * sw, const int base, const int hi, float dA[8]) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        dA[e] = sw[base + 2 * e + hi];
    }
}
#endif

__device__ __forceinline__ uint32_t mmb_pack4_fp8(float a, float b, float c, float d) {
#if defined(RDNA4)
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, p, true);
#else
    GGML_UNUSED(a); GGML_UNUSED(b); GGML_UNUSED(c); GGML_UNUSED(d);
    return 0u;
#endif
}

__device__ __forceinline__ float mmb_fp8_block_max(float val, float * smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor(val, off, 32));
    }
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor(val, off, 32));
        }
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

// Compute exact per-row max(|W[m, :]|) once per static weight tensor -> sw[m]=448/amax, inv_sw[m]=amax/448.
// WTYPE: 0 = Q4_K, 1 = Q6_K, 2 = Q8_0
template <int WTYPE>
__global__ void mmb_fp8_wscale_kernel(const uint8_t * __restrict__ W, float * __restrict__ sw,
                                      float * __restrict__ inv_sw, const int M, const int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    float amax = 0.0f;
    if constexpr (WTYPE == 0) {
        const int nsb = K >> 8;
        const uint8_t * row_p = W + (size_t) m * (size_t) nsb * 144;
        for (int sb = tid; sb < nsb; sb += blockDim.x) {
            const uint8_t * p = row_p + (size_t) sb * 144;
            const uint4 hdr = *reinterpret_cast<const uint4 *>(p);
            const float dall = mmb_h2f((uint16_t)(hdr.x & 0xffff));
            const float dmin = mmb_h2f((uint16_t)(hdr.x >> 16));
            auto sbyte = [&](const int i) -> uint32_t {
                const uint32_t w = (i < 4) ? hdr.y : (i < 8) ? hdr.z : hdr.w;
                return (w >> (8 * (i & 3))) & 0xFFu;
            };
            auto gsm = [&](const int j, float & dd, float & mm) {
                const uint32_t q0b = sbyte(j), q4b = sbyte(j + 4);
                uint32_t sc, mi;
                if (j < 4) { sc = q0b & 63u; mi = q4b & 63u; }
                else       { sc = (q4b & 0xFu) | ((sbyte(j - 4) >> 6) << 4); mi = (q4b >> 4) | ((q0b >> 6) << 4); }
                dd = dall * (float) sc; mm = dmin * (float) mi;
            };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float d1, m1, d2, m2;
                gsm(2 * q, d1, m1);
                gsm(2 * q + 1, d2, m2);
                const uint32_t * qp = reinterpret_cast<const uint32_t *>(p + 16 + 32 * q);
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t v = qp[w];
                    const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
                    amax = fmaxf(amax, fabsf(fmaf((float)( lo        & 0xFFu), d1, -m1)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((lo >>  8) & 0xFFu), d1, -m1)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((lo >> 16) & 0xFFu), d1, -m1)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((lo >> 24)        ), d1, -m1)));
                    amax = fmaxf(amax, fabsf(fmaf((float)( hi        & 0xFFu), d2, -m2)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((hi >>  8) & 0xFFu), d2, -m2)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((hi >> 16) & 0xFFu), d2, -m2)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((hi >> 24)        ), d2, -m2)));
                }
            }
        }
    } else if constexpr (WTYPE == 1) {
        const int nsb = K >> 8;
        const uint8_t * row_p = W + (size_t) m * (size_t) nsb * 210;
        for (int sb = tid; sb < nsb; sb += blockDim.x) {
            const uint8_t * p = row_p + (size_t) sb * 210;
            uint16_t dh; memcpy(&dh, p + 208, 2);
            const float d = mmb_h2f(dh);
            const int8_t * sc_all = reinterpret_cast<const int8_t *>(p + 192);
            for (int n = 0; n < 2; ++n) {
                const uint8_t * QL = p + 64 * n;
                const uint8_t * QH = p + 128 + 32 * n;
                const int8_t  * S  = sc_all + 8 * n;
                for (int l = 0; l < 32; ++l) {
                    const int is = l >> 4;
                    const uint8_t l0 = QL[l], l1 = QL[l + 32], h0 = QH[l];
                    const int q1 = (int)((l0 & 0xFu) | (((h0 >> 0) & 3u) << 4)) - 32;
                    const int q2 = (int)((l1 & 0xFu) | (((h0 >> 2) & 3u) << 4)) - 32;
                    const int q3 = (int)((l0 >> 4)   | (((h0 >> 4) & 3u) << 4)) - 32;
                    const int q4 = (int)((l1 >> 4)   | (((h0 >> 6) & 3u) << 4)) - 32;
                    amax = fmaxf(amax, fabsf(d * (float) S[is + 0] * (float) q1));
                    amax = fmaxf(amax, fabsf(d * (float) S[is + 2] * (float) q2));
                    amax = fmaxf(amax, fabsf(d * (float) S[is + 4] * (float) q3));
                    amax = fmaxf(amax, fabsf(d * (float) S[is + 6] * (float) q4));
                }
            }
        }
    } else if constexpr (WTYPE == 2) {
        const int nb = K >> 5;
        const uint8_t * row_p = W + (size_t) m * (size_t) nb * 34;
        for (int b = tid; b < nb; b += blockDim.x) {
            const uint8_t * p = row_p + (size_t) b * 34;
            uint16_t dh; memcpy(&dh, p, 2);
            const float d = fabsf(mmb_h2f(dh));
            int qmax = 0;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                int v = (int) reinterpret_cast<const int8_t *>(p + 2)[i];
                int av = v < 0 ? -v : v;
                if (av > qmax) qmax = av;
            }
            amax = fmaxf(amax, d * (float) qmax);
        }
    } else if constexpr (WTYPE == 3) {
        // Q5_K: 256 values = 176 B (16-byte aligned).
        const int nsb = K >> 8;
        const uint8_t * row_p = W + (size_t) m * (size_t) nsb * 176;
        for (int sb = tid; sb < nsb; sb += blockDim.x) {
            const uint8_t * p = row_p + (size_t) sb * 176;
            const uint4 hdr = *reinterpret_cast<const uint4 *>(p);
            const float dall = mmb_h2f((uint16_t)(hdr.x & 0xffff));
            const float dmin = mmb_h2f((uint16_t)(hdr.x >> 16));
            auto sbyte = [&](const int i) -> uint32_t {
                const uint32_t w = (i < 4) ? hdr.y : (i < 8) ? hdr.z : hdr.w;
                return (w >> (8 * (i & 3))) & 0xFFu;
            };
            auto gsm = [&](const int j, float & dd, float & mm) {
                const uint32_t q0b = sbyte(j), q4b = sbyte(j + 4);
                uint32_t sc, mi;
                if (j < 4) { sc = q0b & 63u; mi = q4b & 63u; }
                else       { sc = (q4b & 0xFu) | ((sbyte(j - 4) >> 6) << 4); mi = (q4b >> 4) | ((q0b >> 6) << 4); }
                dd = dall * (float) sc; mm = dmin * (float) mi;
            };
            const uint32_t * qhp = reinterpret_cast<const uint32_t *>(p + 16);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float d1, m1, d2, m2;
                gsm(2 * q, d1, m1);
                gsm(2 * q + 1, d2, m2);
                const uint32_t * qp = reinterpret_cast<const uint32_t *>(p + 48 + 32 * q);
                const int bit_lo = 2 * q, bit_hi = 2 * q + 1;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t v  = qp[w];
                    const uint32_t h  = qhp[w];
                    const uint32_t lo = (v & 0x0F0F0F0Fu) | (((h >> bit_lo) & 0x01010101u) << 4);
                    const uint32_t hi = ((v >> 4) & 0x0F0F0F0Fu) | (((h >> bit_hi) & 0x01010101u) << 4);
                    amax = fmaxf(amax, fabsf(fmaf((float)( lo        & 0xFFu), d1, -m1)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((lo >>  8) & 0xFFu), d1, -m1)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((lo >> 16) & 0xFFu), d1, -m1)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((lo >> 24)        ), d1, -m1)));
                    amax = fmaxf(amax, fabsf(fmaf((float)( hi        & 0xFFu), d2, -m2)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((hi >>  8) & 0xFFu), d2, -m2)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((hi >> 16) & 0xFFu), d2, -m2)));
                    amax = fmaxf(amax, fabsf(fmaf((float)((hi >> 24)        ), d2, -m2)));
                }
            }
        }
    } else if constexpr (WTYPE == 4) {
        // IQ4_XS: 256 values = 136 B.
        const int nsb = K >> 8;
        const uint8_t * row_p = W + (size_t) m * (size_t) nsb * 136;
        for (int sb = tid; sb < nsb; sb += blockDim.x) {
            const uint8_t * p = row_p + (size_t) sb * 136;
            uint16_t dh_u, sh_u;
            memcpy(&dh_u, p, 2);
            memcpy(&sh_u, p + 2, 2);
            const float dh = mmb_h2f(dh_u);
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t sl = p[4 + (ib >> 1)];
                const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xFu) | (((sh_u >> (2 * ib)) & 3u) << 4));
                const float d = fabsf(dh * (float)(ls - 32));
                const uint8_t * qs = p + 8 + 16 * ib;
                int qmax = 0;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const uint8_t b = qs[i];
                    const int v0 = (int) kvalues_iq4nl[b & 0xF];
                    const int v1 = (int) kvalues_iq4nl[b >> 4];
                    const int a0 = v0 < 0 ? -v0 : v0;
                    const int a1 = v1 < 0 ? -v1 : v1;
                    if (a0 > qmax) qmax = a0;
                    if (a1 > qmax) qmax = a1;
                }
                amax = fmaxf(amax, d * (float) qmax);
            }
        }
    } else {
        // WTYPE == 5: IQ4_NL: 32 values = 18 B.
        const int nb = K >> 5;
        const uint8_t * row_p = W + (size_t) m * (size_t) nb * 18;
        for (int b = tid; b < nb; b += blockDim.x) {
            const uint8_t * p = row_p + (size_t) b * 18;
            uint16_t dh; memcpy(&dh, p, 2);
            const float d = fabsf(mmb_h2f(dh));
            int qmax = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t q = p[2 + i];
                const int v0 = (int) kvalues_iq4nl[q & 0xF];
                const int v1 = (int) kvalues_iq4nl[q >> 4];
                const int a0 = v0 < 0 ? -v0 : v0;
                const int a1 = v1 < 0 ? -v1 : v1;
                if (a0 > qmax) qmax = a0;
                if (a1 > qmax) qmax = a1;
            }
            amax = fmaxf(amax, d * (float) qmax);
        }
    }
    __shared__ float smem[16];
    const float row_max = mmb_fp8_block_max(amax, smem);
    if (tid == 0) {
        if (row_max > 1e-12f) {
            sw[m]     = 448.0f / row_max;
            inv_sw[m] = row_max / 448.0f;
        } else {
            sw[m]     = 0.0f;
            inv_sw[m] = 0.0f;
        }
    }
}

// Per-token dynamic FP8 E4M3 quantization: X[T, K] (F32) -> X_fp8[T, K] (uint8) + inv_sx[T] (float).
// Compile-time unrolled NREG keeps buf[] strictly in VGPRs (0 scratch) so X is read only ONCE.
template <int NREG>
__global__ void mmb_cvt_f32_fp8_row_1pass_kernel(const float * __restrict__ X, uint8_t * __restrict__ X_fp8,
                                                 float * __restrict__ inv_sx, const int K, const int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const float4 * xrow = reinterpret_cast<const float4 *>(X + (size_t) t * K);
    uint32_t * orow = reinterpret_cast<uint32_t *>(X_fp8 + (size_t) t * K);
    const int k4 = K >> 2;
    float4 buf[NREG];
    float amax = 0.0f;
#pragma unroll
    for (int s = 0; s < NREG; ++s) {
        const int i = tid + s * 512;
        if (i < k4) {
            const float4 v = xrow[i];
            buf[s] = v;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    __shared__ float smem[32];
    const float row_max = mmb_fp8_block_max(amax, smem);
    const float sx = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
    if (tid == 0) inv_sx[t] = (row_max > 1e-12f) ? (row_max / 448.0f) : 0.0f;
#pragma unroll
    for (int s = 0; s < NREG; ++s) {
        const int i = tid + s * 512;
        if (i < k4) {
            const float4 v = buf[s];
            orow[i] = mmb_pack4_fp8(v.x * sx, v.y * sx, v.z * sx, v.w * sx);
        }
    }
}

__global__ void mmb_cvt_f32_fp8_row_2pass_kernel(const float * __restrict__ X, uint8_t * __restrict__ X_fp8,
                                                 float * __restrict__ inv_sx, const int K, const int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const float4 * xrow = reinterpret_cast<const float4 *>(X + (size_t) t * K);
    uint32_t * orow = reinterpret_cast<uint32_t *>(X_fp8 + (size_t) t * K);
    const int k4 = K >> 2;
    float amax = 0.0f;
    for (int i = tid; i < k4; i += 512) {
        const float4 v = xrow[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    __shared__ float smem[32];
    const float row_max = mmb_fp8_block_max(amax, smem);
    const float sx = (row_max > 1e-12f) ? (448.0f / row_max) : 0.0f;
    if (tid == 0) inv_sx[t] = (row_max > 1e-12f) ? (row_max / 448.0f) : 0.0f;
    for (int i = tid; i < k4; i += 512) {
        const float4 v = xrow[i];
        orow[i] = mmb_pack4_fp8(v.x * sx, v.y * sx, v.z * sx, v.w * sx);
    }
}

// Overlapped Q4_K / Q8_0 raw-weight prefetch helpers for BK=64.
__device__ __forceinline__ void mmb_fp8_dq64_q4k_from_reg(
        const uint4 hdr, const uint4 q0, const uint4 q1, const int q, const float sw_m, uint32_t * dst_u32) {
    const float dall = mmb_h2f((uint16_t)(hdr.x & 0xffff)) * sw_m;
    const float dmin = mmb_h2f((uint16_t)(hdr.x >> 16))    * sw_m;
    auto sbyte = [&](const int i) -> uint32_t {
        const uint32_t w = (i < 4) ? hdr.y : (i < 8) ? hdr.z : hdr.w;
        return (w >> (8 * (i & 3))) & 0xFFu;
    };
    auto gsm = [&](const int j, float & dd, float & mm) {
        const uint32_t q0b = sbyte(j), q4b = sbyte(j + 4);
        uint32_t sc, mi;
        if (j < 4) { sc = q0b & 63u; mi = q4b & 63u; }
        else       { sc = (q4b & 0xFu) | ((sbyte(j - 4) >> 6) << 4); mi = (q4b >> 4) | ((q0b >> 6) << 4); }
        dd = dall * (float) sc; mm = dmin * (float) mi;
    };
    float d1, m1, d2, m2;
    gsm(2 * q, d1, m1);
    gsm(2 * q + 1, d2, m2);
    const uint32_t qs[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t v  = qs[w];
        const uint32_t lo = v & 0x0F0F0F0Fu;
        const uint32_t hi = (v >> 4) & 0x0F0F0F0Fu;
        dst_u32[w] = mmb_pack4_fp8(
            fmaf((float)( lo        & 0xFFu), d1, -m1),
            fmaf((float)((lo >>  8) & 0xFFu), d1, -m1),
            fmaf((float)((lo >> 16) & 0xFFu), d1, -m1),
            fmaf((float)((lo >> 24)        ), d1, -m1));
        dst_u32[8 + w] = mmb_pack4_fp8(
            fmaf((float)( hi        & 0xFFu), d2, -m2),
            fmaf((float)((hi >>  8) & 0xFFu), d2, -m2),
            fmaf((float)((hi >> 16) & 0xFFu), d2, -m2),
            fmaf((float)((hi >> 24)        ), d2, -m2));
    }
}

__device__ __forceinline__ void mmb_fp8_dq64_q80_from_reg(
        const uint32_t ws[17], const float sw_m, uint32_t * dst_u32) {
    const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xffffu)) * sw_m;
    const float d1 = mmb_h2f((uint16_t)(ws[8] >> 16))     * sw_m;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t v0 = (ws[w] >> 16) | (ws[w + 1] << 16);
        dst_u32[w] = mmb_pack4_fp8(
            d0 * (float)(int8_t)(v0),
            d0 * (float)(int8_t)(v0 >> 8),
            d0 * (float)(int8_t)(v0 >> 16),
            d0 * (float)(int8_t)(v0 >> 24));
        const uint32_t v1 = ws[9 + w];
        dst_u32[8 + w] = mmb_pack4_fp8(
            d1 * (float)(int8_t)(v1),
            d1 * (float)(int8_t)(v1 >> 8),
            d1 * (float)(int8_t)(v1 >> 16),
            d1 * (float)(int8_t)(v1 >> 24));
    }
}

// Load 8 consecutive uint32_t (32 bytes) from a 2-byte-aligned address using aligned uint32_t loads
// (avoids Clang lowering unaligned memcpy(..., 4) into 32 scalar global_load_u8 instructions!).
__device__ __forceinline__ void mmb_ld8_u32_2b(const uint8_t * p, uint32_t out[8]) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if ((addr & 3u) == 0u) {
        const uint32_t * a = reinterpret_cast<const uint32_t *>(addr);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = a[i];
    } else {
        const uint32_t * a = reinterpret_cast<const uint32_t *>(addr - 2u);
        uint32_t prev = a[0];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t cur = a[i + 1];
            out[i] = (prev >> 16) | (cur << 16);
            prev = cur;
        }
    }
}

// Dequantize one 64-element K-chunk (k % 64 == 0) of row m into 16 aligned uint32_t (64 FP8 bytes).
// BK=64 keeps LDS at 20 KiB (3 WGs/CU = 3 waves/SIMD on RDNA4) and VGPRs low (zero spills).
template <int WTYPE>
__device__ __forceinline__ void mmb_fp8_dq64_row(const uint8_t * __restrict__ W, const int m, const int M,
                                                 const int K, const int k, const float sw_m, uint32_t * dst_u32) {
    if (m >= M) {
#pragma unroll
        for (int i = 0; i < 16; ++i) dst_u32[i] = 0u;
        return;
    }
    if constexpr (WTYPE == 0) {
        // Q4_K: 256 values = 144 B (16 B aligned). q = (k >> 6) & 3 selects 1 quarter = 64 values.
        const int nsb = K >> 8;
        const int sb  = k >> 8;
        const int q   = (k >> 6) & 3;
        const uint8_t * p = W + ((size_t) m * (size_t) nsb + (size_t) sb) * 144;
        const uint4 hdr = *reinterpret_cast<const uint4 *>(p);
        const float dall = mmb_h2f((uint16_t)(hdr.x & 0xffff)) * sw_m;
        const float dmin = mmb_h2f((uint16_t)(hdr.x >> 16))    * sw_m;
        auto sbyte = [&](const int i) -> uint32_t {
            const uint32_t w = (i < 4) ? hdr.y : (i < 8) ? hdr.z : hdr.w;
            return (w >> (8 * (i & 3))) & 0xFFu;
        };
        auto gsm = [&](const int j, float & dd, float & mm) {
            const uint32_t q0b = sbyte(j), q4b = sbyte(j + 4);
            uint32_t sc, mi;
            if (j < 4) { sc = q0b & 63u; mi = q4b & 63u; }
            else       { sc = (q4b & 0xFu) | ((sbyte(j - 4) >> 6) << 4); mi = (q4b >> 4) | ((q0b >> 6) << 4); }
            dd = dall * (float) sc; mm = dmin * (float) mi;
        };
        float d1, m1, d2, m2;
        gsm(2 * q, d1, m1);
        gsm(2 * q + 1, d2, m2);
        const uint4 q0 = *reinterpret_cast<const uint4 *>(p + 16 + 32 * q);
        const uint4 q1 = *reinterpret_cast<const uint4 *>(p + 32 + 32 * q);
        const uint32_t qs[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t v  = qs[w];
            const uint32_t lo = v & 0x0F0F0F0Fu;
            const uint32_t hi = (v >> 4) & 0x0F0F0F0Fu;
            dst_u32[w] = mmb_pack4_fp8(
                fmaf((float)( lo        & 0xFFu), d1, -m1),
                fmaf((float)((lo >>  8) & 0xFFu), d1, -m1),
                fmaf((float)((lo >> 16) & 0xFFu), d1, -m1),
                fmaf((float)((lo >> 24)        ), d1, -m1));
            dst_u32[8 + w] = mmb_pack4_fp8(
                fmaf((float)( hi        & 0xFFu), d2, -m2),
                fmaf((float)((hi >>  8) & 0xFFu), d2, -m2),
                fmaf((float)((hi >> 16) & 0xFFu), d2, -m2),
                fmaf((float)((hi >> 24)        ), d2, -m2));
        }
    } else if constexpr (WTYPE == 1) {
        // Q6_K: 256 values = 210 B (2-byte aligned). Vectorized aligned uint32_t loads (zero scalar byte loads!).
        const int nsb  = K >> 8;
        const int sb   = k >> 8;
        const int n    = (k >> 7) & 1;
        const int part = (k >> 6) & 1;
        const uint8_t * p = W + ((size_t) m * (size_t) nsb + (size_t) sb) * 210;
        const float d_s = mmb_h2f(*reinterpret_cast<const uint16_t *>(p + 208)) * sw_m;
        const uint8_t * QL = p + 64 * n;
        const uint8_t * QH = p + 128 + 32 * n;
        const int8_t  * S  = reinterpret_cast<const int8_t *>(p + 192 + 8 * n);
        const float sa0 = d_s * (float) S[part ? 4 : 0];
        const float sa1 = d_s * (float) S[part ? 5 : 1];
        const float sb0 = d_s * (float) S[part ? 6 : 2];
        const float sb1 = d_s * (float) S[part ? 7 : 3];
        uint32_t ql0_arr[8], ql1_arr[8], qh_arr[8];
        mmb_ld8_u32_2b(QL,      ql0_arr);
        mmb_ld8_u32_2b(QL + 32, ql1_arr);
        mmb_ld8_u32_2b(QH,      qh_arr);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float sa  = (w < 4) ? sa0 : sa1;
            const float sb_ = (w < 4) ? sb0 : sb1;
            const uint32_t ql0 = ql0_arr[w];
            const uint32_t ql1 = ql1_arr[w];
            const uint32_t qh0 = qh_arr[w];
            const uint32_t nl0 = (part == 0) ? (ql0 & 0x0F0F0F0Fu) : ((ql0 >> 4) & 0x0F0F0F0Fu);
            const uint32_t nl1 = (part == 0) ? (ql1 & 0x0F0F0F0Fu) : ((ql1 >> 4) & 0x0F0F0F0Fu);
            const uint32_t ha  = ((part == 0) ? (qh0 & 0x03030303u) : ((qh0 >> 4) & 0x03030303u)) << 4;
            const uint32_t hb  = ((part == 0) ? ((qh0 >> 2) & 0x03030303u) : ((qh0 >> 6) & 0x03030303u)) << 4;
            const uint32_t qa  = nl0 | ha;
            const uint32_t qb  = nl1 | hb;
            const float ma = -32.0f * sa;
            const float mb = -32.0f * sb_;
            dst_u32[w] = mmb_pack4_fp8(
                fmaf((float)( qa        & 0xFFu), sa, ma),
                fmaf((float)((qa >>  8) & 0xFFu), sa, ma),
                fmaf((float)((qa >> 16) & 0xFFu), sa, ma),
                fmaf((float)((qa >> 24)        ), sa, ma));
            dst_u32[8 + w] = mmb_pack4_fp8(
                fmaf((float)( qb        & 0xFFu), sb_, mb),
                fmaf((float)((qb >>  8) & 0xFFu), sb_, mb),
                fmaf((float)((qb >> 16) & 0xFFu), sb_, mb),
                fmaf((float)((qb >> 24)        ), sb_, mb));
        }
    } else if constexpr (WTYPE == 2) {
        // Q8_0: 2 blocks x 34 B = 68 B per 64 values. Since K%64==0 and k%64==0, p_base is ALWAYS 4-byte aligned!
        const int nb = K >> 5;
        const uint32_t * wp = reinterpret_cast<const uint32_t *>(W + ((size_t) m * (size_t) nb + (size_t)(k >> 5)) * 34);
        uint32_t ws[17];
#pragma unroll
        for (int i = 0; i < 17; ++i) ws[i] = wp[i];
        const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xffffu)) * sw_m;
        const float d1 = mmb_h2f((uint16_t)(ws[8] >> 16))     * sw_m;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t v0 = (ws[w] >> 16) | (ws[w + 1] << 16);
            dst_u32[w] = mmb_pack4_fp8(
                d0 * (float)(int8_t)(v0),
                d0 * (float)(int8_t)(v0 >> 8),
                d0 * (float)(int8_t)(v0 >> 16),
                d0 * (float)(int8_t)(v0 >> 24));
            const uint32_t v1 = ws[9 + w];
            dst_u32[8 + w] = mmb_pack4_fp8(
                d1 * (float)(int8_t)(v1),
                d1 * (float)(int8_t)(v1 >> 8),
                d1 * (float)(int8_t)(v1 >> 16),
                d1 * (float)(int8_t)(v1 >> 24));
        }
    } else if constexpr (WTYPE == 3) {
        // Q5_K: 256 values = 176 B (16 B aligned). q = (k >> 6) & 3 selects 1 quarter = 64 values.
        const int nsb = K >> 8;
        const int sb  = k >> 8;
        const int q   = (k >> 6) & 3;
        const uint8_t * p = W + ((size_t) m * (size_t) nsb + (size_t) sb) * 176;
        const uint4 hdr = *reinterpret_cast<const uint4 *>(p);
        const float dall = mmb_h2f((uint16_t)(hdr.x & 0xffff)) * sw_m;
        const float dmin = mmb_h2f((uint16_t)(hdr.x >> 16))    * sw_m;
        auto sbyte = [&](const int i) -> uint32_t {
            const uint32_t w = (i < 4) ? hdr.y : (i < 8) ? hdr.z : hdr.w;
            return (w >> (8 * (i & 3))) & 0xFFu;
        };
        auto gsm = [&](const int j, float & dd, float & mm) {
            const uint32_t q0b = sbyte(j), q4b = sbyte(j + 4);
            uint32_t sc, mi;
            if (j < 4) { sc = q0b & 63u; mi = q4b & 63u; }
            else       { sc = (q4b & 0xFu) | ((sbyte(j - 4) >> 6) << 4); mi = (q4b >> 4) | ((q0b >> 6) << 4); }
            dd = dall * (float) sc; mm = dmin * (float) mi;
        };
        float d1, m1, d2, m2;
        gsm(2 * q, d1, m1);
        gsm(2 * q + 1, d2, m2);
        const uint4 h0 = *reinterpret_cast<const uint4 *>(p + 16);
        const uint4 h1 = *reinterpret_cast<const uint4 *>(p + 32);
        const uint4 q0 = *reinterpret_cast<const uint4 *>(p + 48 + 32 * q);
        const uint4 q1 = *reinterpret_cast<const uint4 *>(p + 64 + 32 * q);
        const uint32_t hs[8] = { h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w };
        const uint32_t qs[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
        const int bit_lo = 2 * q, bit_hi = 2 * q + 1;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t v  = qs[w];
            const uint32_t h  = hs[w];
            const uint32_t lo = (v & 0x0F0F0F0Fu) | (((h >> bit_lo) & 0x01010101u) << 4);
            const uint32_t hi = ((v >> 4) & 0x0F0F0F0Fu) | (((h >> bit_hi) & 0x01010101u) << 4);
            dst_u32[w] = mmb_pack4_fp8(
                fmaf((float)( lo        & 0xFFu), d1, -m1),
                fmaf((float)((lo >>  8) & 0xFFu), d1, -m1),
                fmaf((float)((lo >> 16) & 0xFFu), d1, -m1),
                fmaf((float)((lo >> 24)        ), d1, -m1));
            dst_u32[8 + w] = mmb_pack4_fp8(
                fmaf((float)( hi        & 0xFFu), d2, -m2),
                fmaf((float)((hi >>  8) & 0xFFu), d2, -m2),
                fmaf((float)((hi >> 16) & 0xFFu), d2, -m2),
                fmaf((float)((hi >> 24)        ), d2, -m2));
        }
    } else if constexpr (WTYPE == 4) {
        // IQ4_XS: 256 values = 136 B (8-byte aligned). q4 = (k >> 6) & 3 selects 2 x 32-value sub-blocks.
        const int nsb = K >> 8;
        const int sb  = k >> 8;
        const int q4  = (k >> 6) & 3;
        const uint8_t * p = W + ((size_t) m * (size_t) nsb + (size_t) sb) * 136;
        const float dh = mmb_h2f(*reinterpret_cast<const uint16_t *>(p)) * sw_m;
        const uint32_t sh = *reinterpret_cast<const uint16_t *>(p + 2);
        const uint32_t sl = p[4 + q4];
        const int sA = (int)((sl & 0xFu) | (((sh >> (4 * q4))     & 3u) << 4));
        const int sB = (int)((sl >> 4)   | (((sh >> (4 * q4 + 2)) & 3u) << 4));
        const float dA = dh * (float)(sA - 32), dB = dh * (float)(sB - 32);
        const uint32_t * qA = reinterpret_cast<const uint32_t *>(p + 8 + 32 * q4);
        const uint32_t * qB = reinterpret_cast<const uint32_t *>(p + 8 + 32 * q4 + 16);
        const uint32_t L0 = 0x3f2d1801u, L1 = 0x766a5d4fu, L2 = 0xa6998d81u, L3 = 0xf1d9c5b5u;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const float d  = blk ? dB : dA;
            const float md = -128.0f * d;
            const uint32_t * qp = blk ? qB : qA;
            uint32_t * out = dst_u32 + 8 * blk;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = qp[w];
                const uint32_t n0 = v & 0x0F0F0F0Fu;
                const uint32_t n1 = (v >> 4) & 0x0F0F0F0Fu;
                auto lut4 = [&](const uint32_t n) -> uint32_t {
                    const uint32_t sel = n & 0x07070707u;
                    const uint32_t pA  = __builtin_amdgcn_perm(L1, L0, sel);
                    const uint32_t pB  = __builtin_amdgcn_perm(L3, L2, sel);
                    const uint32_t msk = ((n >> 3) & 0x01010101u) * 0xFFu;
                    return (pA & ~msk) | (pB & msk);
                };
                const uint32_t u0 = lut4(n0);
                const uint32_t u1 = lut4(n1);
                out[w] = mmb_pack4_fp8(
                    fmaf((float)( u0        & 0xFFu), d, md),
                    fmaf((float)((u0 >>  8) & 0xFFu), d, md),
                    fmaf((float)((u0 >> 16) & 0xFFu), d, md),
                    fmaf((float)((u0 >> 24)        ), d, md));
                out[4 + w] = mmb_pack4_fp8(
                    fmaf((float)( u1        & 0xFFu), d, md),
                    fmaf((float)((u1 >>  8) & 0xFFu), d, md),
                    fmaf((float)((u1 >> 16) & 0xFFu), d, md),
                    fmaf((float)((u1 >> 24)        ), d, md));
            }
        }
    } else {
        // WTYPE == 5: IQ4_NL: 2 blocks x 18 B = 36 B per 64 values (4-byte aligned since K%64==0, k%64==0).
        const int nb = K >> 5;
        const uint32_t * wp = reinterpret_cast<const uint32_t *>(W + ((size_t) m * (size_t) nb + (size_t)(k >> 5)) * 18);
        uint32_t ws[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) ws[i] = wp[i];
        const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xFFFFu)) * sw_m;
        const float d1 = mmb_h2f((uint16_t)(ws[4] >> 16))     * sw_m;
        const uint32_t L0 = 0x3f2d1801u, L1 = 0x766a5d4fu, L2 = 0xa6998d81u, L3 = 0xf1d9c5b5u;
        auto lut4 = [&](const uint32_t n) -> uint32_t {
            const uint32_t sel = n & 0x07070707u;
            const uint32_t pA  = __builtin_amdgcn_perm(L1, L0, sel);
            const uint32_t pB  = __builtin_amdgcn_perm(L3, L2, sel);
            const uint32_t msk = ((n >> 3) & 0x01010101u) * 0xFFu;
            return (pA & ~msk) | (pB & msk);
        };
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const float d  = blk ? d1 : d0;
            const float md = -128.0f * d;
            uint32_t * out = dst_u32 + 8 * blk;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = blk ? ws[5 + w] : ((ws[w] >> 16) | (ws[w + 1] << 16));
                const uint32_t u0 = lut4(v & 0x0F0F0F0Fu);
                const uint32_t u1 = lut4((v >> 4) & 0x0F0F0F0Fu);
                out[w] = mmb_pack4_fp8(
                    fmaf((float)( u0        & 0xFFu), d, md),
                    fmaf((float)((u0 >>  8) & 0xFFu), d, md),
                    fmaf((float)((u0 >> 16) & 0xFFu), d, md),
                    fmaf((float)((u0 >> 24)        ), d, md));
                out[4 + w] = mmb_pack4_fp8(
                    fmaf((float)( u1        & 0xFFu), d, md),
                    fmaf((float)((u1 >>  8) & 0xFFu), d, md),
                    fmaf((float)((u1 >> 16) & 0xFFu), d, md),
                    fmaf((float)((u1 >> 24)        ), d, md));
            }
        }
    }
}

// Dense FP8 WMMA kernel: BM=128, BN=128, BK=64, NT=128 (4 wave32s, 2x2 wave grid, TM=4, TN=4 -> 128 acc VGPRs).
// LDS: As[128*80] + Bs[128*80] = 20,480 B (20 KiB -> up to 3 WGs/CU on RDNA4).
template <int WTYPE>
__launch_bounds__(128)
__global__ void mmb_dense_fp8_kernel(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ sw,
        const float   * __restrict__ inv_sw,
        const uint8_t * __restrict__ X_fp8,
        const float   * __restrict__ inv_sx,
        float         * __restrict__ D,
        const int M, const int K, const int T) {
#if defined(RDNA4)
    constexpr int BM = 128, BN = 128, BK = 64, LD = BK + 16;
    const int n_m = gridDim.x;
    const int n_n = gridDim.y;
    const int linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp_tiles = SWZ * n_n;
    const int grp = linear / grp_tiles;
    const int first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * grp_tiles;
    const int bm_idx = first_m + (rem % cur_swz);
    const int bn_idx = rem / cur_swz;
    const int m0 = bm_idx * BM;
    const int n0 = bn_idx * BN;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid >> 1;   // 0..1 (each covers 64 M-rows = 4x16)
    const int w_n  = wid & 1;    // 0..1 (each covers 64 N-rows = 4x16)

    __shared__ uint8_t As[BM * LD];
    __shared__ uint8_t Bs[BN * LD];

    const int row_m = m0 + tid;
    const int row_t = n0 + tid;
    const float sw_m = (row_m < M) ? sw[row_m] : 0.0f;

    v8f acc[4][4];
#pragma unroll
    for (int im = 0; im < 4; ++im)
#pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Prefetch first X_fp8 row (4 x uint4 = 64 bytes = 16 VGPRs) and first raw weight block
    uint4 x_reg[4];
    if (row_t < T) {
        const uint4 * xp = reinterpret_cast<const uint4 *>(X_fp8 + (size_t) row_t * K);
#pragma unroll
        for (int j = 0; j < 4; ++j) x_reg[j] = xp[j];
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) x_reg[j] = make_uint4(0u, 0u, 0u, 0u);
    }

    uint4 w_hdr = make_uint4(0u, 0u, 0u, 0u), w_q0 = make_uint4(0u, 0u, 0u, 0u), w_q1 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t w8[17];
    if constexpr (WTYPE == 0) {
        if (row_m < M) {
            const uint8_t * p0 = W + (size_t) row_m * (size_t)(K >> 8) * 144;
            w_hdr = *reinterpret_cast<const uint4 *>(p0);
            w_q0  = *reinterpret_cast<const uint4 *>(p0 + 16);
            w_q1  = *reinterpret_cast<const uint4 *>(p0 + 32);
        }
    } else if constexpr (WTYPE == 2) {
        if (row_m < M) {
            const uint32_t * wp0 = reinterpret_cast<const uint32_t *>(W + (size_t) row_m * (size_t)(K >> 5) * 34);
#pragma unroll
            for (int i = 0; i < 17; ++i) w8[i] = wp0[i];
        }
    }

    for (int k = 0; k < K; k += BK) {
        uint4 * b_dst = reinterpret_cast<uint4 *>(Bs + tid * LD);
#pragma unroll
        for (int j = 0; j < 4; ++j) b_dst[j] = x_reg[j];

        uint32_t * a_dst = reinterpret_cast<uint32_t *>(As + tid * LD);
        if constexpr (WTYPE == 0) {
            if (row_m < M) mmb_fp8_dq64_q4k_from_reg(w_hdr, w_q0, w_q1, (k >> 6) & 3, sw_m, a_dst);
            else {
#pragma unroll
                for (int i = 0; i < 16; ++i) a_dst[i] = 0u;
            }
        } else if constexpr (WTYPE == 2) {
            if (row_m < M) mmb_fp8_dq64_q80_from_reg(w8, sw_m, a_dst);
            else {
#pragma unroll
                for (int i = 0; i < 16; ++i) a_dst[i] = 0u;
            }
        } else {
            mmb_fp8_dq64_row<WTYPE>(W, row_m, M, K, k, sw_m, a_dst);
        }
        __syncthreads();

        const int knext = k + BK;
        if (knext < K) {
            if (row_t < T) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(X_fp8 + (size_t) row_t * K + knext);
#pragma unroll
                for (int j = 0; j < 4; ++j) x_reg[j] = xp[j];
            }
            if (row_m < M) {
                if constexpr (WTYPE == 0) {
                    const int sb_n = knext >> 8;
                    const int q_n  = (knext >> 6) & 3;
                    const uint8_t * pn = W + ((size_t) row_m * (size_t)(K >> 8) + (size_t) sb_n) * 144;
                    if (q_n == 0) w_hdr = *reinterpret_cast<const uint4 *>(pn);
                    w_q0 = *reinterpret_cast<const uint4 *>(pn + 16 + 32 * q_n);
                    w_q1 = *reinterpret_cast<const uint4 *>(pn + 32 + 32 * q_n);
                } else if constexpr (WTYPE == 2) {
                    const uint32_t * wpn = reinterpret_cast<const uint32_t *>(W + ((size_t) row_m * (size_t)(K >> 5) + (size_t)(knext >> 5)) * 34);
#pragma unroll
                    for (int i = 0; i < 17; ++i) w8[i] = wpn[i];
                }
            }
        }

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            mmb_fp8_v2i af[4], bf[4];
#pragma unroll
            for (int im = 0; im < 4; ++im) {
                af[im] = *reinterpret_cast<const mmb_fp8_v2i *>(As + (w_m * 64 + im * 16 + l16) * LD + kk + 8 * hi);
            }
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                bf[in] = *reinterpret_cast<const mmb_fp8_v2i *>(Bs + (w_n * 64 + in * 16 + l16) * LD + kk + 8 * hi);
            }
#pragma unroll
            for (int im = 0; im < 4; ++im) {
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(bf[in], af[im], acc[im][in]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int im = 0; im < 4; ++im) {
        const int m = m0 + w_m * 64 + im * 16 + l16;
        if (m < M) {
            const float isw = inv_sw[m];
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int t_base = n0 + w_n * 64 + in * 16 + 8 * hi;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = t_base + e;
                    if (t < T) {
                        D[(size_t) t * M + m] = acc[im][in][e] * (isw * inv_sx[t]);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(sw); GGML_UNUSED(inv_sw); GGML_UNUSED(X_fp8); GGML_UNUSED(inv_sx);
    GGML_UNUSED(D); GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T);
#endif
}

// Fused dense gate + up + SwiGLU FP8 WMMA kernel:
// BM=64, BN=128, BK=64, NT=128 (4 wave32s, 2x2 wave grid, TM=2, TN=4 -> 64+64 = 128 acc VGPRs).
// LDS: As_g[64*80] + As_u[64*80] + Bs[128*80] = 20,480 B (20 KiB -> up to 3 WGs/CU on RDNA4).
template <int WTYPE>
__launch_bounds__(128)
__global__ void mmb_glu_fp8_kernel(
        const uint8_t * __restrict__ Wg,
        const float   * __restrict__ sw_g,
        const float   * __restrict__ inv_sw_g,
        const uint8_t * __restrict__ Wu,
        const float   * __restrict__ sw_u,
        const float   * __restrict__ inv_sw_u,
        const uint8_t * __restrict__ X_fp8,
        const float   * __restrict__ inv_sx,
        float         * __restrict__ D_glu,
        const int M, const int K, const int T) {
#if defined(RDNA4)
    constexpr int BM = 64, BN = 128, BK = 64, LD = BK + 16;
    const int n_m = gridDim.x;
    const int n_n = gridDim.y;
    const int linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp_tiles = SWZ * n_n;
    const int grp = linear / grp_tiles;
    const int first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * grp_tiles;
    const int bm_idx = first_m + (rem % cur_swz);
    const int bn_idx = rem / cur_swz;
    const int m0 = bm_idx * BM;
    const int n0 = bn_idx * BN;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid >> 1;   // 0..1 (each covers 32 M-rows = 2x16)
    const int w_n  = wid & 1;    // 0..1 (each covers 64 N-rows = 4x16)

    __shared__ uint8_t As_g[BM * LD];
    __shared__ uint8_t As_u[BM * LD];
    __shared__ uint8_t Bs[BN * LD];

    const bool is_up = tid >= 64;
    const int  r_w   = tid & 63;
    const int  row_m = m0 + r_w;
    const int  row_t = n0 + tid;
    const uint8_t * W_mine = is_up ? Wu : Wg;
    const float sw_mine = (row_m < M) ? (is_up ? sw_u[row_m] : sw_g[row_m]) : 0.0f;
    uint32_t * As_mine = reinterpret_cast<uint32_t *>((is_up ? As_u : As_g) + r_w * LD);

    v8f acc_g[2][4], acc_u[2][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            acc_g[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc_u[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    uint4 x_reg[4];
    if (row_t < T) {
        const uint4 * xp = reinterpret_cast<const uint4 *>(X_fp8 + (size_t) row_t * K);
#pragma unroll
        for (int j = 0; j < 4; ++j) x_reg[j] = xp[j];
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) x_reg[j] = make_uint4(0u, 0u, 0u, 0u);
    }

    uint4 w_hdr = make_uint4(0u, 0u, 0u, 0u), w_q0 = make_uint4(0u, 0u, 0u, 0u), w_q1 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t w8[17];
    if constexpr (WTYPE == 0) {
        if (row_m < M) {
            const uint8_t * p0 = W_mine + (size_t) row_m * (size_t)(K >> 8) * 144;
            w_hdr = *reinterpret_cast<const uint4 *>(p0);
            w_q0  = *reinterpret_cast<const uint4 *>(p0 + 16);
            w_q1  = *reinterpret_cast<const uint4 *>(p0 + 32);
        }
    } else if constexpr (WTYPE == 2) {
        if (row_m < M) {
            const uint32_t * wp0 = reinterpret_cast<const uint32_t *>(W_mine + (size_t) row_m * (size_t)(K >> 5) * 34);
#pragma unroll
            for (int i = 0; i < 17; ++i) w8[i] = wp0[i];
        }
    }

    for (int k = 0; k < K; k += BK) {
        uint4 * b_dst = reinterpret_cast<uint4 *>(Bs + tid * LD);
#pragma unroll
        for (int j = 0; j < 4; ++j) b_dst[j] = x_reg[j];

        if constexpr (WTYPE == 0) {
            if (row_m < M) mmb_fp8_dq64_q4k_from_reg(w_hdr, w_q0, w_q1, (k >> 6) & 3, sw_mine, As_mine);
            else {
#pragma unroll
                for (int i = 0; i < 16; ++i) As_mine[i] = 0u;
            }
        } else if constexpr (WTYPE == 2) {
            if (row_m < M) mmb_fp8_dq64_q80_from_reg(w8, sw_mine, As_mine);
            else {
#pragma unroll
                for (int i = 0; i < 16; ++i) As_mine[i] = 0u;
            }
        } else {
            mmb_fp8_dq64_row<WTYPE>(W_mine, row_m, M, K, k, sw_mine, As_mine);
        }
        __syncthreads();

        const int knext = k + BK;
        if (knext < K) {
            if (row_t < T) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(X_fp8 + (size_t) row_t * K + knext);
#pragma unroll
                for (int j = 0; j < 4; ++j) x_reg[j] = xp[j];
            }
            if (row_m < M) {
                if constexpr (WTYPE == 0) {
                    const int sb_n = knext >> 8;
                    const int q_n  = (knext >> 6) & 3;
                    const uint8_t * pn = W_mine + ((size_t) row_m * (size_t)(K >> 8) + (size_t) sb_n) * 144;
                    if (q_n == 0) w_hdr = *reinterpret_cast<const uint4 *>(pn);
                    w_q0 = *reinterpret_cast<const uint4 *>(pn + 16 + 32 * q_n);
                    w_q1 = *reinterpret_cast<const uint4 *>(pn + 32 + 32 * q_n);
                } else if constexpr (WTYPE == 2) {
                    const uint32_t * wpn = reinterpret_cast<const uint32_t *>(W_mine + ((size_t) row_m * (size_t)(K >> 5) + (size_t)(knext >> 5)) * 34);
#pragma unroll
                    for (int i = 0; i < 17; ++i) w8[i] = wpn[i];
                }
            }
        }

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            mmb_fp8_v2i ag[2], au[2], bf[4];
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int r = (w_m * 32 + im * 16 + l16) * LD + kk + 8 * hi;
                ag[im] = *reinterpret_cast<const mmb_fp8_v2i *>(As_g + r);
                au[im] = *reinterpret_cast<const mmb_fp8_v2i *>(As_u + r);
            }
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                bf[in] = *reinterpret_cast<const mmb_fp8_v2i *>(Bs + (w_n * 64 + in * 16 + l16) * LD + kk + 8 * hi);
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    acc_g[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(bf[in], ag[im], acc_g[im][in]);
                    acc_u[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(bf[in], au[im], acc_u[im][in]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int m = m0 + w_m * 32 + im * 16 + l16;
        if (m < M) {
            const float iswg = inv_sw_g[m];
            const float iswu = inv_sw_u[m];
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int t_base = n0 + w_n * 64 + in * 16 + 8 * hi;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = t_base + e;
                    if (t < T) {
                        const float isx = inv_sx[t];
                        const float g = acc_g[im][in][e] * (iswg * isx);
                        const float u = acc_u[im][in][e] * (iswu * isx);
                        D_glu[(size_t) t * M + m] = (g / (1.0f + expf(-g))) * u;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(Wg); GGML_UNUSED(sw_g); GGML_UNUSED(inv_sw_g); GGML_UNUSED(Wu); GGML_UNUSED(sw_u);
    GGML_UNUSED(inv_sw_u); GGML_UNUSED(X_fp8); GGML_UNUSED(inv_sx); GGML_UNUSED(D_glu);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T);
#endif
}

static mmb_fp8_wscale_val mmb_fp8_get_wscale(ggml_backend_cuda_context & ctx, const ggml_tensor * w, cudaStream_t stream) {
    const mmb_fp8_wscale_key key{ ctx.device, w->buffer, w->data, ggml_nbytes(w), w->ne[1], w->ne[0], w->type };
    {
        std::lock_guard<std::mutex> lk(g_mmb_fp8_mtx);
        auto it = g_mmb_fp8_wscale.find(key);
        if (it != g_mmb_fp8_wscale.end()) return it->second;
    }
    const int M = (int) w->ne[1];
    const int K = (int) w->ne[0];
    const size_t m_aligned = ((size_t) M + 63) & ~(size_t) 63;
    float * dev_buf = nullptr;
    // Deliberately NOT ctx.pool(): the per-graph cache yield releases every pool_stack block between graphs
    // (wip/slab-transient-absorption), while these scales describe STATIC weights and must outlive the graph.
    // The table is therefore owned here and freed by the buffer/range invalidation hooks or at teardown, and
    // mmb_fp8_supported_mm() refuses the arm while a capture is active because this allocation cannot run inside one.
    CUDA_CHECK(cudaMalloc((void **) &dev_buf, m_aligned * 2 * sizeof(float)));
    mmb_fp8_wscale_val val{ dev_buf, dev_buf + m_aligned };
    const uint8_t * Wp = (const uint8_t *) w->data;
    if (w->type == GGML_TYPE_Q4_K) {
        mmb_fp8_wscale_kernel<0><<<M, 256, 0, stream>>>(Wp, val.sw, val.inv_sw, M, K);
    } else if (w->type == GGML_TYPE_Q6_K) {
        mmb_fp8_wscale_kernel<1><<<M, 256, 0, stream>>>(Wp, val.sw, val.inv_sw, M, K);
    } else if (w->type == GGML_TYPE_Q8_0) {
        mmb_fp8_wscale_kernel<2><<<M, 256, 0, stream>>>(Wp, val.sw, val.inv_sw, M, K);
    } else if (w->type == GGML_TYPE_Q5_K) {
        mmb_fp8_wscale_kernel<3><<<M, 256, 0, stream>>>(Wp, val.sw, val.inv_sw, M, K);
    } else if (w->type == GGML_TYPE_IQ4_XS) {
        mmb_fp8_wscale_kernel<4><<<M, 256, 0, stream>>>(Wp, val.sw, val.inv_sw, M, K);
    } else {
        mmb_fp8_wscale_kernel<5><<<M, 256, 0, stream>>>(Wp, val.sw, val.inv_sw, M, K);
    }
    CUDA_CHECK(cudaGetLastError());
    {
        std::lock_guard<std::mutex> lk(g_mmb_fp8_mtx);
        auto ins = g_mmb_fp8_wscale.emplace(key, val);
        if (!ins.second) {
            (void) cudaFree(dev_buf);
            return ins.first->second;
        }
        g_mmb_fp8_wscale_nonempty.store(true, std::memory_order_release);
    }
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        g_mmb_fp8_census[ctx.device].wscale_built.fetch_add(1, std::memory_order_relaxed);
    }
    return val;
}

struct mmb_fp8_act_slot {
    bool hit;
    uint8_t * base;
    size_t cap_bytes;
    size_t scale_off;
    ggml_cuda_pool_alloc<uint8_t> * buf;
};

// Per-(ctx, stream_no) activation cache lookup/allocation shared by FP8, I8-FWHT256, and Q8_1-PER32.
// Keying by (ctx, ctx.curr_stream_no) prevents concurrent branch streams from reading an in-flight
// quantization from another stream or evicting/reusing a live buffer owned by another stream's pool.
static mmb_fp8_act_slot mmb_fp8_act_acquire(
        ggml_backend_cuda_context & ctx, const ggml_tensor * root, const void * data,
        const size_t data_bytes, const int K, const int T, const mmb_act_kind kind,
        const size_t scale_off, const size_t total_bytes) {
    const int stream_no = ctx.curr_stream_no;
    const uintptr_t dlo = reinterpret_cast<uintptr_t>(data);
    const uintptr_t dhi = (data_bytes <= UINTPTR_MAX - dlo) ? (dlo + data_bytes) : UINTPTR_MAX;
    ggml_cuda_pool_alloc<uint8_t> * reused = nullptr;
    size_t reused_cap = 0;
    std::vector<ggml_cuda_pool_alloc<uint8_t> *> to_kill;
    {
        std::lock_guard<std::mutex> lk(g_mmb_fp8_mtx);
        auto & stream_map = g_mmb_fp8_act[&ctx];
        auto & vec = stream_map[stream_no];
        for (auto & e : vec) {
            if (e.buf && e.data != nullptr && e.root == root && e.data == data && e.data_bytes == data_bytes &&
                e.K == K && e.T == T && e.kind == kind) {
                return { true, e.buf->get(), e.cap_bytes, e.scale_off, e.buf };
            }
        }
        // Miss: mark stale entries whose source buffer is being reused by this activation.  Do NOT
        // kill the buffer here: its block still sits on the LIFO pool stack under newer cache blocks,
        // so a kill can only mark it dead-but-blocked until graph end (the issue #290 pile the
        // per-statement release was added to prevent).  Marking it zombie lets the owning stream
        // reuse the block on its next acquire instead.
        for (auto & skv : stream_map) {
            auto & svec = skv.second;
            for (size_t i = 0; i < svec.size(); ) {
                auto & e = svec[i];
                bool stale = false;
                if (e.data != nullptr && e.root != root) {
                    const uintptr_t elo = reinterpret_cast<uintptr_t>(e.data);
                    const uintptr_t ehi = (e.data_bytes <= UINTPTR_MAX - elo) ? (elo + e.data_bytes) : UINTPTR_MAX;
                    stale = (e.data == data) || (data_bytes > 0 && e.data_bytes > 0 && elo < dhi && dlo < ehi);
                }
                if (stale) {
                    e.root = nullptr;
                    e.data = nullptr;
                    e.data_bytes = 0;
                }
                ++i;
            }
        }
        // Reuse this stream's best-fitting zombie buffer (smallest capacity that still holds the
        // request); a zombie that is too small is left for a later, smaller conversion rather than
        // killed.  All remaining buffers are released together at graph end.
        size_t best = SIZE_MAX;
        size_t best_cap = SIZE_MAX;
        size_t live = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
            const auto & e = vec[i];
            if (e.data != nullptr) {
                ++live;
                continue;
            }
            if (e.buf && e.cap_bytes >= total_bytes && e.cap_bytes < best_cap) {
                best = i;
                best_cap = e.cap_bytes;
            }
        }
        if (best != SIZE_MAX) {
            reused = vec[best].buf;
            reused_cap = vec[best].cap_bytes;
            vec.erase(vec.begin() + best);
        } else if (live >= 4) {
            // The cache holds at most 4 live conversions: FIFO-evict the oldest live entry.  A
            // buffer that is itself too small is still killed only after the cache is full, which is
            // the pre-r549 eviction path (rare and bounded), never the per-write overlap churn.
            for (size_t i = 0; i < vec.size(); ++i) {
                if (vec[i].data == nullptr) {
                    continue;
                }
                auto old = vec[i];
                vec.erase(vec.begin() + i);
                if (old.buf && old.cap_bytes >= total_bytes) {
                    reused = old.buf;
                    reused_cap = old.cap_bytes;
                } else if (old.buf) {
                    to_kill.push_back(old.buf);
                }
                break;
            }
        }
    }
    for (auto * b : to_kill) {
        ctx.pool_stack_kill(b);
    }
    ggml_cuda_pool_alloc<uint8_t> * buf = reused;
    size_t buf_cap = reused_cap;
    if (!buf) {
        buf = new ggml_cuda_pool_alloc<uint8_t>(ctx.pool(), total_bytes);
        buf_cap = total_bytes;
        ctx.pool_stack_push(buf, (void *) buf->get(), mmb_fp8_buf_del, buf->actual_size, ggml_backend_cuda_context::POOL_STACK_MMB);
    }
    return { false, buf->get(), buf_cap, scale_off, buf };
}

static void mmb_fp8_act_commit(
        const ggml_backend_cuda_context & ctx, const ggml_tensor * root, const void * data,
        const size_t data_bytes, const int K, const int T, const mmb_act_kind kind,
        const mmb_fp8_act_slot & slot) {
    std::lock_guard<std::mutex> lk(g_mmb_fp8_mtx);
    g_mmb_fp8_act[&ctx][ctx.curr_stream_no].push_back(
        { root, data, data_bytes, K, T, kind, slot.cap_bytes, slot.scale_off, slot.buf });
    g_mmb_fp8_act_nonempty.store(true, std::memory_order_release);
}

// WIP NEMOCHONK STEP 6 bit 0: cross-split hand-off of a routed-MoE activation that the up+activation
// split produced directly as a Q8_1 activation cache (Y + float2 per-32 scales).  The F32 activation
// is never materialised: the routed down MUL_MAT_ID in the NEXT split of the same graph consumes the
// cache here instead of running its own quantiser kernel (mmb_q80_i8_activation).  The cache lives in
// a per-context persistent device buffer (raw cudaMalloc, freed in mmb_fp8_release_all) because the
// per-split pool stack releases every block at the split boundary; it is reused by every layer/ubatch
// on the graph's stream (producer -> consumer -> next layer's producer, all stream-ordered).  The
// registry entry only maps an activation tensor to its cache layout, so no graph tensor is modified
// and a consumer miss aborts instead of silently quantising sample data.

// Persistent per-context cache buffer for the cross-split Q8_1 hand-off (grows only when a wider
// ubatch needs more, with the stream drained before the old buffer is freed).
static uint8_t * mmb_step6_q8_acquire_buf(ggml_backend_cuda_context & ctx, const size_t bytes) {
    std::lock_guard<std::mutex> lk(g_mmb_step6_mtx);
    for (auto & b : g_mmb_step6_bufs) {
        if (b.ctx == &ctx) {
            if (b.cap >= bytes) return b.ptr;
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            if (b.ptr) { (void) cudaFree(b.ptr); }
            b.ptr = nullptr;
            b.cap = 0;
            uint8_t * np = nullptr;
            if (cudaMalloc(&np, bytes) != cudaSuccess) return nullptr;
            b.ptr = np;
            b.cap = bytes;
            return np;
        }
    }
    uint8_t * np = nullptr;
    if (cudaMalloc(&np, bytes) != cudaSuccess) return nullptr;
    g_mmb_step6_bufs.push_back({ &ctx, np, bytes });
    return np;
}

// Consume the cross-split Q8_1 cache produced for this activation tensor (if any).
static std::pair<const uint8_t *, const float2 *> mmb_step6_q8_take(
        ggml_backend_cuda_context & ctx, const ggml_tensor * root, const void * data,
        const size_t data_bytes, const int K, const int T, bool * hit) {
    *hit = false;
    std::lock_guard<std::mutex> lk(g_mmb_step6_mtx);
    for (size_t i = 0; i < g_mmb_step6_q8.size(); ++i) {
        const auto & e = g_mmb_step6_q8[i];
        if (e.ctx == &ctx && e.root == root && e.data == data && e.data_bytes == data_bytes &&
                e.K == K && e.T == T) {
            const uint8_t * Y = e.Y;
            const float2 * S = e.S;
            g_mmb_step6_q8.erase(g_mmb_step6_q8.begin() + i);
            if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
                g_mmb_step6_consumers[ctx.device].fetch_add(1, std::memory_order_relaxed);
            }
            *hit = true;
            return { Y, S };
        }
    }
    // A miss on an activation the producer already published is a broken pairing: its F32 data
    // was never written, so quantising it would silently read stale compute-buffer bytes.
    const uintptr_t dlo = reinterpret_cast<uintptr_t>(data);
    const uintptr_t dhi = (data_bytes <= UINTPTR_MAX - dlo) ? (dlo + data_bytes) : UINTPTR_MAX;
    for (const auto & e : g_mmb_step6_q8) {
        if (e.ctx != &ctx || e.data == nullptr) continue;
        const uintptr_t elo = reinterpret_cast<uintptr_t>(e.data);
        const uintptr_t ehi = (e.data_bytes <= UINTPTR_MAX - elo) ? (elo + e.data_bytes) : UINTPTR_MAX;
        if (dlo < ehi && elo < dhi) {
            GGML_ABORT("NemoChonk STEP6: cross-split Q8_1 activation cache miss for a published tensor");
        }
    }
    return { nullptr, nullptr };
}

static std::pair<const uint8_t *, const float *> mmb_fp8_activation(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int K, const int T, cudaStream_t stream) {
    const ggml_tensor * root = mmb_fp8_act_root(src1);
    const size_t src1_bytes = (size_t) T * (size_t) K * sizeof(float);
    const size_t x_bytes = (size_t) T * (size_t) K;
    const size_t scale_off = (x_bytes + 255u) & ~(size_t) 255u;
    const size_t total_bytes = scale_off + (size_t) T * sizeof(float);
    const mmb_fp8_act_slot slot = mmb_fp8_act_acquire(
        ctx, root, src1->data, src1_bytes, K, T, MMB_ACT_FP8, scale_off, total_bytes);
    if (slot.hit) {
        if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_fp8_census[ctx.device].act_hit.fetch_add(1, std::memory_order_relaxed);
        }
        return { slot.base, reinterpret_cast<const float *>(slot.base + slot.scale_off) };
    }
    uint8_t * base = slot.base;
    float * inv_sx = reinterpret_cast<float *>(base + scale_off);
    if (K <= 8192) {
        mmb_cvt_f32_fp8_row_1pass_kernel<4><<<T, 512, 0, stream>>>((const float *) src1->data, base, inv_sx, K, T);
    } else if (K <= 20480) {
        mmb_cvt_f32_fp8_row_1pass_kernel<10><<<T, 512, 0, stream>>>((const float *) src1->data, base, inv_sx, K, T);
    } else {
        mmb_cvt_f32_fp8_row_2pass_kernel<<<T, 512, 0, stream>>>((const float *) src1->data, base, inv_sx, K, T);
    }
    CUDA_CHECK(cudaGetLastError());
    mmb_fp8_act_commit(ctx, root, src1->data, src1_bytes, K, T, MMB_ACT_FP8, slot);
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        g_mmb_fp8_census[ctx.device].act_cvt.fetch_add(1, std::memory_order_relaxed);
    }
    return { base, inv_sx };
}

static void mmb_dense_fp8_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                 const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ctx.device >= 0 && ctx.device < ggml_cuda_info().device_count &&
                GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc));
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const auto ws = mmb_fp8_get_wscale(ctx, src0, stream);
    const auto [x_fp8, inv_sx] = mmb_fp8_activation(ctx, src1, K, T, stream);
    const dim3 grid((M + 127) / 128, (T + 127) / 128);
    const uint8_t * W = (const uint8_t *) src0->data;
    float * D = (float *) dst->data;
    if (src0->type == GGML_TYPE_Q4_K) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_q4k.fetch_add(1, std::memory_order_relaxed);
        mmb_dense_fp8_kernel<0><<<grid, 128, 0, stream>>>(W, ws.sw, ws.inv_sw, x_fp8, inv_sx, D, M, K, T);
    } else if (src0->type == GGML_TYPE_Q6_K) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_q6k.fetch_add(1, std::memory_order_relaxed);
        mmb_dense_fp8_kernel<1><<<grid, 128, 0, stream>>>(W, ws.sw, ws.inv_sw, x_fp8, inv_sx, D, M, K, T);
    } else if (src0->type == GGML_TYPE_Q8_0) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_q80.fetch_add(1, std::memory_order_relaxed);
        mmb_dense_fp8_kernel<2><<<grid, 128, 0, stream>>>(W, ws.sw, ws.inv_sw, x_fp8, inv_sx, D, M, K, T);
    } else if (src0->type == GGML_TYPE_Q5_K) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_q5k.fetch_add(1, std::memory_order_relaxed);
        mmb_dense_fp8_kernel<3><<<grid, 128, 0, stream>>>(W, ws.sw, ws.inv_sw, x_fp8, inv_sx, D, M, K, T);
    } else if (src0->type == GGML_TYPE_IQ4_XS) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_iq4xs.fetch_add(1, std::memory_order_relaxed);
        mmb_dense_fp8_kernel<4><<<grid, 128, 0, stream>>>(W, ws.sw, ws.inv_sw, x_fp8, inv_sx, D, M, K, T);
    } else {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_iq4nl.fetch_add(1, std::memory_order_relaxed);
        mmb_dense_fp8_kernel<5><<<grid, 128, 0, stream>>>(W, ws.sw, ws.inv_sw, x_fp8, inv_sx, D, M, K, T);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------- RDNA4 FWHT-256 + 1x256 signed INT8 (v_wmma_i32_16x16x16_iu8) dense GEMM & fused SwiGLU ----------

__device__ __forceinline__ void mmb_i8_fwht256_wave32(float x[8]) {
    const float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
    const float a4 = x[4] + x[5], a5 = x[4] - x[5], a6 = x[6] + x[7], a7 = x[6] - x[7];
    const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    x[0] = b0 + b4; x[1] = b1 + b5; x[2] = b2 + b6; x[3] = b3 + b7;
    x[4] = b0 - b4; x[5] = b1 - b5; x[6] = b2 - b6; x[7] = b3 - b7;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float sgn = (lane & s) ? -1.0f : 1.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor(x[i], s, 32);
            x[i] = peer + sgn * x[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] *= 0.0625f; // 1 / sqrt(256)
    }
}

__device__ __forceinline__ uint32_t mmb_i8_pack4_rn(float a, float b, float c, float d) {
    const int q0 = __float2int_rn(fminf(fmaxf(a, -127.0f), 127.0f));
    const int q1 = __float2int_rn(fminf(fmaxf(b, -127.0f), 127.0f));
    const int q2 = __float2int_rn(fminf(fmaxf(c, -127.0f), 127.0f));
    const int q3 = __float2int_rn(fminf(fmaxf(d, -127.0f), 127.0f));
    return ((uint32_t) q0 & 0xFFu) | (((uint32_t) q1 & 0xFFu) << 8) |
           (((uint32_t) q2 & 0xFFu) << 16) | (((uint32_t) q3 & 0xFFu) << 24);
}

template <int WTYPE>
__device__ __forceinline__ void mmb_i8_dequant8_sb256(const uint8_t * __restrict__ W, int m, int K, int sb, int lane, float x[8]) {
    if constexpr (WTYPE == 0) {
        // Q4_K (144 B / 256 elems, 16 B aligned -> 8 B uint2 coalesced load)
        const uint8_t * p = W + ((size_t) m * (size_t)(K >> 8) + (size_t) sb) * 144;
        const float dall = mmb_h2f(*reinterpret_cast<const uint16_t *>(p));
        const float dmin = mmb_h2f(*reinterpret_cast<const uint16_t *>(p + 2));
        const uint8_t * sc = p + 4;
        const int j = lane >> 2;
        uint32_t sv, mv;
        if (j < 4) { sv = sc[j] & 63u; mv = sc[j + 4] & 63u; }
        else       { sv = (sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4); mv = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        const float dd = dall * (float) sv, mm = dmin * (float) mv;
        const int q = lane >> 3, is_hi = (lane >> 2) & 1, off = (lane & 3) * 8;
        const uint2 qv = *reinterpret_cast<const uint2 *>(p + 16 + q * 32 + off);
        const uint32_t w0 = is_hi ? ((qv.x >> 4) & 0x0F0F0F0Fu) : (qv.x & 0x0F0F0F0Fu);
        const uint32_t w1 = is_hi ? ((qv.y >> 4) & 0x0F0F0F0Fu) : (qv.y & 0x0F0F0F0Fu);
        x[0] = fmaf((float)( w0        & 0xFFu), dd, -mm);
        x[1] = fmaf((float)((w0 >>  8) & 0xFFu), dd, -mm);
        x[2] = fmaf((float)((w0 >> 16) & 0xFFu), dd, -mm);
        x[3] = fmaf((float)( w0 >> 24         ), dd, -mm);
        x[4] = fmaf((float)( w1        & 0xFFu), dd, -mm);
        x[5] = fmaf((float)((w1 >>  8) & 0xFFu), dd, -mm);
        x[6] = fmaf((float)((w1 >> 16) & 0xFFu), dd, -mm);
        x[7] = fmaf((float)( w1 >> 24         ), dd, -mm);
    } else if constexpr (WTYPE == 1) {
        // Q6_K (210 B / 256 elems, 2 B aligned -> 4 x uint16_t loads)
        const uint8_t * p = W + ((size_t) m * (size_t)(K >> 8) + (size_t) sb) * 210;
        const float d_all = mmb_h2f(*reinterpret_cast<const uint16_t *>(p + 208));
        const int8_t * S = reinterpret_cast<const int8_t *>(p + 192);
        const float dd = d_all * (float) S[lane >> 1];
        const int n = lane >> 4, c = (lane >> 2) & 3, off = (lane & 3) * 8;
        const uint16_t * ql = reinterpret_cast<const uint16_t *>(p + 64 * n + ((c & 1) ? 32 : 0) + off);
        const uint16_t * qh = reinterpret_cast<const uint16_t *>(p + 128 + 32 * n + off);
        const int ql_sh = (c >= 2) ? 4 : 0, qh_sh = 2 * c;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lv = ql[i], hv = qh[i];
            const int q0 = (int)(((lv & 0xFFu) >> ql_sh) & 0xFu) | (int)((((hv & 0xFFu) >> qh_sh) & 3u) << 4);
            const int q1 = (int)(((lv >> 8) >> ql_sh) & 0xFu)    | (int)((((hv >> 8) >> qh_sh) & 3u) << 4);
            x[2 * i + 0] = dd * (float)(q0 - 32);
            x[2 * i + 1] = dd * (float)(q1 - 32);
        }
    } else if constexpr (WTYPE == 2) {
        // Q8_0 (34 B / 32 elems, 2 B aligned -> 4 x uint16_t loads)
        const int ib = lane >> 2, off = (lane & 3) * 8;
        const uint8_t * bp = W + ((size_t) m * (size_t)(K >> 5) + (size_t)(sb * 8 + ib)) * 34;
        const float dd = mmb_h2f(*reinterpret_cast<const uint16_t *>(bp));
        const uint16_t * qp = reinterpret_cast<const uint16_t *>(bp + 2 + off);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t v = qp[i];
            x[2 * i + 0] = dd * (float)(int8_t)(v & 0xFFu);
            x[2 * i + 1] = dd * (float)(int8_t)(v >> 8);
        }
    } else if constexpr (WTYPE == 3) {
        // Q5_K (176 B / 256 elems, 16 B aligned -> 8 B uint2 loads)
        const uint8_t * p = W + ((size_t) m * (size_t)(K >> 8) + (size_t) sb) * 176;
        const float dall = mmb_h2f(*reinterpret_cast<const uint16_t *>(p));
        const float dmin = mmb_h2f(*reinterpret_cast<const uint16_t *>(p + 2));
        const uint8_t * sc = p + 4;
        const int j = lane >> 2;
        uint32_t sv, mv;
        if (j < 4) { sv = sc[j] & 63u; mv = sc[j + 4] & 63u; }
        else       { sv = (sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4); mv = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        const float dd = dall * (float) sv, mm = dmin * (float) mv;
        const int q = lane >> 3, is_hi = (lane >> 2) & 1, off = (lane & 3) * 8;
        const uint2 hv = *reinterpret_cast<const uint2 *>(p + 16 + off);
        const uint2 qv = *reinterpret_cast<const uint2 *>(p + 48 + q * 32 + off);
        const int hbit = 2 * q + is_hi;
        const uint32_t w0 = (is_hi ? ((qv.x >> 4) & 0x0F0F0F0Fu) : (qv.x & 0x0F0F0F0Fu)) | (((hv.x >> hbit) & 0x01010101u) << 4);
        const uint32_t w1 = (is_hi ? ((qv.y >> 4) & 0x0F0F0F0Fu) : (qv.y & 0x0F0F0F0Fu)) | (((hv.y >> hbit) & 0x01010101u) << 4);
        x[0] = fmaf((float)( w0        & 0xFFu), dd, -mm);
        x[1] = fmaf((float)((w0 >>  8) & 0xFFu), dd, -mm);
        x[2] = fmaf((float)((w0 >> 16) & 0xFFu), dd, -mm);
        x[3] = fmaf((float)( w0 >> 24         ), dd, -mm);
        x[4] = fmaf((float)( w1        & 0xFFu), dd, -mm);
        x[5] = fmaf((float)((w1 >>  8) & 0xFFu), dd, -mm);
        x[6] = fmaf((float)((w1 >> 16) & 0xFFu), dd, -mm);
        x[7] = fmaf((float)( w1 >> 24         ), dd, -mm);
    } else if constexpr (WTYPE == 4) {
        // IQ4_XS (136 B / 256 elems, 8 B aligned -> uint2 load)
        static constexpr int8_t kv[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        const uint8_t * p = W + ((size_t) m * (size_t)(K >> 8) + (size_t) sb) * 136;
        const float dh = mmb_h2f(*reinterpret_cast<const uint16_t *>(p));
        const uint32_t sh = *reinterpret_cast<const uint16_t *>(p + 2);
        const int ib = lane >> 2, is_hi = (lane >> 1) & 1, off = (lane & 1) * 8;
        const uint8_t sl = p[4 + (ib >> 1)];
        const int ls = ((sl >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dd = dh * (float)(ls - 32);
        const uint2 qv = *reinterpret_cast<const uint2 *>(p + 8 + ib * 16 + off);
        const uint32_t w0 = is_hi ? ((qv.x >> 4) & 0x0F0F0F0Fu) : (qv.x & 0x0F0F0F0Fu);
        const uint32_t w1 = is_hi ? ((qv.y >> 4) & 0x0F0F0F0Fu) : (qv.y & 0x0F0F0F0Fu);
        x[0] = dd * (float) kv[ w0        & 0xFu];
        x[1] = dd * (float) kv[(w0 >>  8) & 0xFu];
        x[2] = dd * (float) kv[(w0 >> 16) & 0xFu];
        x[3] = dd * (float) kv[(w0 >> 24) & 0xFu];
        x[4] = dd * (float) kv[ w1        & 0xFu];
        x[5] = dd * (float) kv[(w1 >>  8) & 0xFu];
        x[6] = dd * (float) kv[(w1 >> 16) & 0xFu];
        x[7] = dd * (float) kv[(w1 >> 24) & 0xFu];
    } else {
        // IQ4_NL (18 B / 32 elems, 2 B aligned -> 4 x uint16_t loads)
        static constexpr int8_t kv[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        const int ib = lane >> 2, is_hi = (lane >> 1) & 1, off = (lane & 1) * 8;
        const uint8_t * bp = W + ((size_t) m * (size_t)(K >> 5) + (size_t)(sb * 8 + ib)) * 18;
        const float dd = mmb_h2f(*reinterpret_cast<const uint16_t *>(bp));
        const uint16_t * qp = reinterpret_cast<const uint16_t *>(bp + 2 + off);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t v = qp[i];
            const uint32_t b0 = v & 0xFFu, b1 = v >> 8;
            x[2 * i + 0] = dd * (float) kv[is_hi ? (b0 >> 4) : (b0 & 0xFu)];
            x[2 * i + 1] = dd * (float) kv[is_hi ? (b1 >> 4) : (b1 & 0xFu)];
        }
    }
}

// Single-pass F32[R, K] -> FWHT-256 -> int8[R, K] + inv_s[K/256, R] (8 wave32s / CTA, zero LDS)
__global__ void mmb_i8_cvt_f32_fwht256_kernel(
        const float * __restrict__ X, uint8_t * __restrict__ Out,
        float * __restrict__ inv_s, int R, int K) {
#if defined(RDNA4)
    const int nsb = K >> 8;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + wid;
    if (idx >= R * nsb) return;
    const int r = idx / nsb, sb = idx - r * nsb;
    const float4 * xp = reinterpret_cast<const float4 *>(X + (size_t) r * K + sb * 256 + lane * 8);
    const float4 v0 = xp[0], v1 = xp[1];
    float x[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
    mmb_i8_fwht256_wave32(x);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(x[i]));
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor(amax, s, 32));
    const float sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    uint32_t * op = reinterpret_cast<uint32_t *>(Out + (size_t) r * K + sb * 256 + lane * 8);
    op[0] = mmb_i8_pack4_rn(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
    op[1] = mmb_i8_pack4_rn(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
    if (lane == 0) inv_s[(size_t) sb * R + r] = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
#else
    GGML_UNUSED(X); GGML_UNUSED(Out); GGML_UNUSED(inv_s); GGML_UNUSED(R); GGML_UNUSED(K);
#endif
}

// Single-pass quantized W[M, K] -> dequant + FWHT-256 -> int8[M, K] + inv_sw[K/256, M] (8 wave32s / CTA, zero LDS)
template <int WTYPE>
__global__ void mmb_i8_cvt_w_fwht256_kernel(
        const uint8_t * __restrict__ W, uint8_t * __restrict__ Out,
        float * __restrict__ inv_s, int M, int K) {
#if defined(RDNA4)
    const int nsb = K >> 8;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + wid;
    if (idx >= M * nsb) return;
    const int m = idx / nsb, sb = idx - m * nsb;
    float x[8];
    mmb_i8_dequant8_sb256<WTYPE>(W, m, K, sb, lane, x);
    mmb_i8_fwht256_wave32(x);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(x[i]));
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor(amax, s, 32));
    const float sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    uint32_t * op = reinterpret_cast<uint32_t *>(Out + (size_t) m * K + sb * 256 + lane * 8);
    op[0] = mmb_i8_pack4_rn(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
    op[1] = mmb_i8_pack4_rn(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
    if (lane == 0) inv_s[(size_t) sb * M + m] = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
#else
    GGML_UNUSED(W); GGML_UNUSED(Out); GGML_UNUSED(inv_s); GGML_UNUSED(M); GGML_UNUSED(K);
#endif
}

// 1x256 block-scaled RDNA4 IU8 dense GEMM (BM=128, BN=128, BK=64, NT=256, 177 VGPRs, 0B spill, 2 WGs/CU)
__launch_bounds__(256, 2)
__global__ void mmb_i8_blk256_gemm_kernel(
        const uint8_t * __restrict__ W, const float * __restrict__ inv_sw,
        const uint8_t * __restrict__ X, const float * __restrict__ inv_sx,
        float * __restrict__ D, int M, int K, int T, int ld_d) {
#if defined(RDNA4)
    constexpr int BM = 128, BN = 128, BK = 64, LD = BK + 16;
    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint8_t As[BM * LD], Bs[BN * LD];
    __shared__ float sw_s[BM], sx_s[BN];
    const bool is_w = (tid >= 128);
    const int r_t = tid, r_m = tid - 128, row_t = n0 + r_t, row_m = m0 + r_m;

    v8f acc[2][4];
    mmb_i8_v8i iacc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) {
        acc[i][j]  = {0,0,0,0,0,0,0,0};
        iacc[i][j] = {0,0,0,0,0,0,0,0};
    }

    uint4 r0 = {0,0,0,0}, r1 = {0,0,0,0}, r2 = {0,0,0,0}, r3 = {0,0,0,0};
    if (is_w) {
        if (row_m < M) { const uint4 * p = reinterpret_cast<const uint4 *>(W + (size_t) row_m * K); r0=p[0]; r1=p[1]; r2=p[2]; r3=p[3]; }
    } else {
        if (row_t < T) { const uint4 * p = reinterpret_cast<const uint4 *>(X + (size_t) row_t * K); r0=p[0]; r1=p[1]; r2=p[2]; r3=p[3]; }
    }
    for (int k = 0; k < K; k += BK) {
        uint4 * ld_dst = reinterpret_cast<uint4 *>(is_w ? (As + r_m * LD) : (Bs + r_t * LD));
        ld_dst[0] = r0; ld_dst[1] = r1; ld_dst[2] = r2; ld_dst[3] = r3;
        if ((k & 192) == 192) {
            const int sb = k >> 8;
            if (is_w) sw_s[r_m] = (row_m < M) ? inv_sw[(size_t) sb * M + row_m] : 0.0f;
            else      sx_s[r_t] = (row_t < T) ? inv_sx[(size_t) sb * T + row_t] : 0.0f;
        }
        __syncthreads();
        if (k + BK < K) {
            if (is_w) {
                if (row_m < M) { const uint4 * p = reinterpret_cast<const uint4 *>(W + (size_t) row_m * K + k + BK); r0=p[0]; r1=p[1]; r2=p[2]; r3=p[3]; }
            } else {
                if (row_t < T) { const uint4 * p = reinterpret_cast<const uint4 *>(X + (size_t) row_t * K + k + BK); r0=p[0]; r1=p[1]; r2=p[2]; r3=p[3]; }
            }
        }
#pragma clang loop unroll(disable)
        for (int kk = 0; kk < BK; kk += 16) {
            const mmb_fp8_v2i a0 = *reinterpret_cast<const mmb_fp8_v2i *>(As + (w_m*32 + 0  + l16)*LD + kk + 8*hi);
            const mmb_fp8_v2i a1 = *reinterpret_cast<const mmb_fp8_v2i *>(As + (w_m*32 + 16 + l16)*LD + kk + 8*hi);
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const mmb_fp8_v2i b = *reinterpret_cast<const mmb_fp8_v2i *>(Bs + (w_n*64 + in*16 + l16)*LD + kk + 8*hi);
                iacc[0][in] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b, true, a0, iacc[0][in], false);
                iacc[1][in] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b, true, a1, iacc[1][in], false);
            }
        }
        if ((k & 192) == 192) {
            const float iw0 = sw_s[w_m*32 + 0  + l16];
            const float iw1 = sw_s[w_m*32 + 16 + l16];
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const float * sxp = sx_s + w_n*64 + in*16 + 8*hi;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float sc = sxp[e];
                    acc[0][in][e] = fmaf((float) iacc[0][in][e], iw0 * sc, acc[0][in][e]);
                    acc[1][in][e] = fmaf((float) iacc[1][in][e], iw1 * sc, acc[1][in][e]);
                }
                iacc[0][in] = {0,0,0,0,0,0,0,0};
                iacc[1][in] = {0,0,0,0,0,0,0,0};
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int m = m0 + w_m*32 + im*16 + l16;
        if (m < M) {
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int tb = n0 + w_n*64 + in*16 + 8*hi;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = tb + e;
                    if (t < T) D[(size_t) t * ld_d + m] = acc[im][in][e];
                }
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(inv_sw); GGML_UNUSED(X); GGML_UNUSED(inv_sx); GGML_UNUSED(D);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

// 1x256 block-scaled RDNA4 IU8 fused gate+up+SwiGLU GEMM (BM=64, BN=128, BK=64, NT=256, 183 VGPRs, 0B spill, 2 WGs/CU)
__launch_bounds__(256, 2)
__global__ void mmb_i8_blk256_glu_kernel(
        const uint8_t * __restrict__ Wg, const float * __restrict__ inv_swg,
        const uint8_t * __restrict__ Wu, const float * __restrict__ inv_swu,
        const uint8_t * __restrict__ X,  const float * __restrict__ inv_sx,
        float * __restrict__ D_glu, int M, int K, int T, int ld_d) {
#if defined(RDNA4)
    constexpr int BM = 64, BN = 128, BK = 64, LD = BK + 16;
    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 2, w_n = wid & 3;

    __shared__ uint8_t As_g[BM * LD], As_u[BM * LD], Bs[BN * LD];
    __shared__ float swg_s[BM], swu_s[BM], sx_s[BN];
    const bool is_x  = (tid >= 128);
    const bool is_up = (!is_x && tid >= 64);
    const int r_w = tid & 63, r_t = tid - 128;
    const int row_m = m0 + r_w, row_t = n0 + r_t;
    const uint8_t * g_src = is_x ? (X + (size_t) row_t * K) : ((is_up ? Wu : Wg) + (size_t) row_m * K);
    const bool g_valid = is_x ? (row_t < T) : (row_m < M);
    uint4 * ld_dst = reinterpret_cast<uint4 *>(is_x ? (Bs + r_t * LD) : ((is_up ? As_u : As_g) + r_w * LD));

    v8f acc_g[2][2], acc_u[2][2];
    mmb_i8_v8i ig[2][2], iu[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) {
        acc_g[i][j] = {0,0,0,0,0,0,0,0}; acc_u[i][j] = {0,0,0,0,0,0,0,0};
        ig[i][j]    = {0,0,0,0,0,0,0,0}; iu[i][j]    = {0,0,0,0,0,0,0,0};
    }

    uint4 r0 = {0,0,0,0}, r1 = {0,0,0,0}, r2 = {0,0,0,0}, r3 = {0,0,0,0};
    if (g_valid) { const uint4 * p = reinterpret_cast<const uint4 *>(g_src); r0=p[0]; r1=p[1]; r2=p[2]; r3=p[3]; }
    for (int k = 0; k < K; k += BK) {
        ld_dst[0] = r0; ld_dst[1] = r1; ld_dst[2] = r2; ld_dst[3] = r3;
        if ((k & 192) == 192) {
            const int sb = k >> 8;
            if (is_x)       sx_s[r_t]  = (row_t < T) ? inv_sx[(size_t) sb * T + row_t] : 0.0f;
            else if (is_up) swu_s[r_w] = (row_m < M) ? inv_swu[(size_t) sb * M + row_m] : 0.0f;
            else            swg_s[r_w] = (row_m < M) ? inv_swg[(size_t) sb * M + row_m] : 0.0f;
        }
        __syncthreads();
        if (k + BK < K && g_valid) {
            const uint4 * p = reinterpret_cast<const uint4 *>(g_src + k + BK);
            r0=p[0]; r1=p[1]; r2=p[2]; r3=p[3];
        }
#pragma clang loop unroll(disable)
        for (int kk = 0; kk < BK; kk += 16) {
            const int ro0 = (w_m*32 + 0  + l16)*LD + kk + 8*hi;
            const int ro1 = (w_m*32 + 16 + l16)*LD + kk + 8*hi;
            const mmb_fp8_v2i ag0 = *reinterpret_cast<const mmb_fp8_v2i *>(As_g + ro0);
            const mmb_fp8_v2i au0 = *reinterpret_cast<const mmb_fp8_v2i *>(As_u + ro0);
            const mmb_fp8_v2i ag1 = *reinterpret_cast<const mmb_fp8_v2i *>(As_g + ro1);
            const mmb_fp8_v2i au1 = *reinterpret_cast<const mmb_fp8_v2i *>(As_u + ro1);
#pragma unroll
            for (int in = 0; in < 2; ++in) {
                const mmb_fp8_v2i b = *reinterpret_cast<const mmb_fp8_v2i *>(Bs + (w_n*32 + in*16 + l16)*LD + kk + 8*hi);
                ig[0][in] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b, true, ag0, ig[0][in], false);
                iu[0][in] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b, true, au0, iu[0][in], false);
                ig[1][in] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b, true, ag1, ig[1][in], false);
                iu[1][in] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b, true, au1, iu[1][in], false);
            }
        }
        if ((k & 192) == 192) {
            const float iwg0 = swg_s[w_m*32 + 0  + l16], iwg1 = swg_s[w_m*32 + 16 + l16];
            const float iwu0 = swu_s[w_m*32 + 0  + l16], iwu1 = swu_s[w_m*32 + 16 + l16];
#pragma unroll
            for (int in = 0; in < 2; ++in) {
                const float * sxp = sx_s + w_n*32 + in*16 + 8*hi;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float sc = sxp[e];
                    acc_g[0][in][e] = fmaf((float) ig[0][in][e], iwg0 * sc, acc_g[0][in][e]);
                    acc_u[0][in][e] = fmaf((float) iu[0][in][e], iwu0 * sc, acc_u[0][in][e]);
                    acc_g[1][in][e] = fmaf((float) ig[1][in][e], iwg1 * sc, acc_g[1][in][e]);
                    acc_u[1][in][e] = fmaf((float) iu[1][in][e], iwu1 * sc, acc_u[1][in][e]);
                }
                ig[0][in] = {0,0,0,0,0,0,0,0}; iu[0][in] = {0,0,0,0,0,0,0,0};
                ig[1][in] = {0,0,0,0,0,0,0,0}; iu[1][in] = {0,0,0,0,0,0,0,0};
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int m = m0 + w_m*32 + im*16 + l16;
        if (m < M) {
#pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int tb = n0 + w_n*32 + in*16 + 8*hi;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = tb + e;
                    if (t < T) {
                        const float g = acc_g[im][in][e];
                        const float u = acc_u[im][in][e];
                        D_glu[(size_t) t * ld_d + m] = u * ggml_cuda_op_silu_single(g);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(Wg); GGML_UNUSED(inv_swg); GGML_UNUSED(Wu); GGML_UNUSED(inv_swu);
    GGML_UNUSED(X); GGML_UNUSED(inv_sx); GGML_UNUSED(D_glu);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

static std::pair<const uint8_t *, const float *> mmb_i8_activation(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int K, const int T, cudaStream_t stream) {
    const ggml_tensor * root = mmb_fp8_act_root(src1);
    const size_t src1_bytes = (size_t) T * (size_t) K * sizeof(float);
    const size_t x_bytes = (size_t) T * (size_t) K;
    const size_t scale_off = (x_bytes + 255u) & ~(size_t) 255u;
    const size_t n_scales = (size_t)(K >> 8) * (size_t) T;
    const size_t total_bytes = scale_off + n_scales * sizeof(float);
    const mmb_fp8_act_slot slot = mmb_fp8_act_acquire(
        ctx, root, src1->data, src1_bytes, K, T, MMB_ACT_I8_FWHT256, scale_off, total_bytes);
    if (slot.hit) {
        if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_fp8_census[ctx.device].act_hit.fetch_add(1, std::memory_order_relaxed);
        }
        return { slot.base, reinterpret_cast<const float *>(slot.base + slot.scale_off) };
    }
    uint8_t * base = slot.base;
    float * inv_sx = reinterpret_cast<float *>(base + scale_off);
    const int blocks_sb = ((int)((size_t) T * (size_t)(K >> 8)) + 7) / 8;
    mmb_i8_cvt_f32_fwht256_kernel<<<blocks_sb, 256, 0, stream>>>((const float *) src1->data, base, inv_sx, T, K);
    CUDA_CHECK(cudaGetLastError());
    mmb_fp8_act_commit(ctx, root, src1->data, src1_bytes, K, T, MMB_ACT_I8_FWHT256, slot);
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        g_mmb_fp8_census[ctx.device].act_cvt.fetch_add(1, std::memory_order_relaxed);
    }
    return { base, inv_sx };
}

static void mmb_dense_i8_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ctx.device >= 0 && ctx.device < ggml_cuda_info().device_count &&
                GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc));
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const auto act = mmb_i8_activation(ctx, src1, K, T, stream);
    const uint8_t * x_i8 = act.first;
    const float * inv_sx = act.second;
    const uint8_t * W = (const uint8_t *) src0->data;
    float * D = (float *) dst->data;
    constexpr int M_CHUNK = 32768;
    const int m_alloc = M < M_CHUNK ? M : M_CHUNK;
    const size_t w_i8_bytes = (size_t) m_alloc * (size_t) K;
    const size_t sw_off = (w_i8_bytes + 255u) & ~(size_t) 255u;
    const size_t n_sw = (size_t)(K >> 8) * (size_t) m_alloc;
    ggml_cuda_pool_alloc<uint8_t> w_buf(ctx.pool(), sw_off + n_sw * sizeof(float));
    uint8_t * w_i8 = w_buf.get();
    float * inv_sw = reinterpret_cast<float *>(w_i8 + sw_off);
    const size_t row_bytes = src0->nb[1];
    auto run_i8 = [&](auto wtag) {
        constexpr int WT = decltype(wtag)::value;
        for (int m_off = 0; m_off < M; m_off += M_CHUNK) {
            const int m_cur = (M - m_off) < M_CHUNK ? (M - m_off) : M_CHUNK;
            const int blocks_sb = ((int)((size_t) m_cur * (size_t)(K >> 8)) + 7) / 8;
            const dim3 gsub((m_cur + 127) / 128, (T + 127) / 128);
            mmb_i8_cvt_w_fwht256_kernel<WT><<<blocks_sb, 256, 0, stream>>>(W + (size_t) m_off * row_bytes, w_i8, inv_sw, m_cur, K);
            mmb_i8_blk256_gemm_kernel<<<gsub, 256, 0, stream>>>(w_i8, inv_sw, x_i8, inv_sx, D + m_off, m_cur, K, T, M);
        }
    };
    if (src0->type == GGML_TYPE_Q4_K) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_q4k.fetch_add(1, std::memory_order_relaxed);
        run_i8(std::integral_constant<int, 0>{});
    } else if (src0->type == GGML_TYPE_Q6_K) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_q6k.fetch_add(1, std::memory_order_relaxed);
        run_i8(std::integral_constant<int, 1>{});
    } else if (src0->type == GGML_TYPE_Q8_0) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_q80.fetch_add(1, std::memory_order_relaxed);
        run_i8(std::integral_constant<int, 2>{});
    } else if (src0->type == GGML_TYPE_Q5_K) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_q5k.fetch_add(1, std::memory_order_relaxed);
        run_i8(std::integral_constant<int, 3>{});
    } else if (src0->type == GGML_TYPE_IQ4_XS) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_iq4xs.fetch_add(1, std::memory_order_relaxed);
        run_i8(std::integral_constant<int, 4>{});
    } else {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].dense_iq4nl.fetch_add(1, std::memory_order_relaxed);
        run_i8(std::integral_constant<int, 5>{});
    }
    CUDA_CHECK(cudaGetLastError());
}

static_assert(sizeof(block_q8_0) == 34 && offsetof(block_q8_0, d) == 0 && offsetof(block_q8_0, qs) == 2,
              "block_q8_0 layout must be 2B half d + 32B int8 qs");

// Exact MMQ D4 per-32 activation quantizer: 256 threads = 16 tokens x 16 lanes (4 floats/lane = 64 floats/row).
// Scales stored coalesced as float2 S[kb64 * T + t] = {d_block0, d_block1} for BK=64 tiles.
__launch_bounds__(256)
__global__ void mmb_q80_quant_act_kernel(
        const float * __restrict__ X, uint8_t * __restrict__ Y, float2 * __restrict__ S, int T, int K,
        const int32_t * __restrict__ row_map = nullptr) {
    const int tid = threadIdx.x;
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;
    const int row = (int) blockIdx.y * 16 + r_loc;
    const int kb64 = (int) blockIdx.x;
    if (row >= T) return;

    const float * xp = X + (size_t) row * K + (size_t) kb64 * 64 + c_loc * 4;
    const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float amax = fabsf(x0);
    amax = fmaxf(amax, fabsf(x1));
    amax = fmaxf(amax, fabsf(x2));
    amax = fmaxf(amax, fabsf(x3));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    // Guard small/subnormal amax: below 127*FLT_MIN (~1.49e-36) 127/amax is not a finite normal
    // (it overflows to +Inf below ~3.73e-37 and the resulting d = 1/d_inv is subnormal or
    // flushed to zero), so x * d_inv can be Inf or NaN and the float->int8 conversion is
    // undefined (the block's d is 0 either way, so its product contribution stays zero).
    // Requiring amax >= 127*FLT_MIN keeps both d_inv and d <= 2^126 (< FLT_MAX / 4) finite
    // normal floats and roundf(x * d_inv) in [-127, 127]; above the threshold this is
    // bit-identical to the stock quantizer.
    const bool  ok    = (amax >= 127.0f * FLT_MIN);
    const float d_inv = ok ? (127.0f / amax) : 0.0f;
    const float d     = ok ? (1.0f / d_inv)  : 0.0f;
    const int8_t q0 = (int8_t) roundf(x0 * d_inv);
    const int8_t q1 = (int8_t) roundf(x1 * d_inv);
    const int8_t q2 = (int8_t) roundf(x2 * d_inv);
    const int8_t q3 = (int8_t) roundf(x3 * d_inv);

    const uint32_t pq = ((uint32_t)(uint8_t) q0)
                      | ((uint32_t)(uint8_t) q1 << 8)
                      | ((uint32_t)(uint8_t) q2 << 16)
                      | ((uint32_t)(uint8_t) q3 << 24);
    // WIP STEP 4b: optional expert-compact row destination (row_map[orig_row] = compact row).
    const int row_out = row_map != nullptr ? row_map[row] : row;
    *reinterpret_cast<uint32_t *>(Y + (size_t) row_out * K + (size_t) kb64 * 64 + c_loc * 4) = pq;

    const float d_hi = __shfl_xor(d, 8, 32);
    if (c_loc == 0) {
        S[(size_t) kb64 * T + row_out] = make_float2(d, d_hi);
    }
}

// BF16-activation form of the exact MMQ D4 per-32 quantizer above: each BF16 value is widened
// exactly to F32 (same as quantize_load4) and then uses the identical per-32 rule, so the Q8_1
// values and scales match stock quantize_mmq_q8_1 for a BF16 src1.  8-byte aligned loads (4 x bf16).
__launch_bounds__(256)
__global__ void mmb_q80_quant_act_bf16_kernel(
        const uint16_t * __restrict__ X, uint8_t * __restrict__ Y, float2 * __restrict__ S, int T, int K,
        const int32_t * __restrict__ row_map = nullptr) {
    const int tid = threadIdx.x;
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;
    const int row = (int) blockIdx.y * 16 + r_loc;
    const int kb64 = (int) blockIdx.x;
    if (row >= T) return;

    const uint16_t * xp = X + (size_t) row * K + (size_t) kb64 * 64 + c_loc * 4;
    const uint2 p = *reinterpret_cast<const uint2 *>(xp);
    const float x0 = __uint_as_float(((uint32_t) (uint16_t) (p.x)) << 16);
    const float x1 = __uint_as_float(((uint32_t) (uint16_t) (p.x >> 16)) << 16);
    const float x2 = __uint_as_float(((uint32_t) (uint16_t) (p.y)) << 16);
    const float x3 = __uint_as_float(((uint32_t) (uint16_t) (p.y >> 16)) << 16);
    float amax = fabsf(x0);
    amax = fmaxf(amax, fabsf(x1));
    amax = fmaxf(amax, fabsf(x2));
    amax = fmaxf(amax, fabsf(x3));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const bool  ok    = (amax >= 127.0f * FLT_MIN);
    const float d_inv = ok ? (127.0f / amax) : 0.0f;
    const float d     = ok ? (1.0f / d_inv)  : 0.0f;
    const int8_t q0 = (int8_t) roundf(x0 * d_inv);
    const int8_t q1 = (int8_t) roundf(x1 * d_inv);
    const int8_t q2 = (int8_t) roundf(x2 * d_inv);
    const int8_t q3 = (int8_t) roundf(x3 * d_inv);

    const uint32_t pq = ((uint32_t)(uint8_t) q0)
                      | ((uint32_t)(uint8_t) q1 << 8)
                      | ((uint32_t)(uint8_t) q2 << 16)
                      | ((uint32_t)(uint8_t) q3 << 24);
    const int row_out = row_map != nullptr ? row_map[row] : row;
    *reinterpret_cast<uint32_t *>(Y + (size_t) row_out * K + (size_t) kb64 * 64 + c_loc * 4) = pq;

    const float d_hi = __shfl_xor(d, 8, 32);
    if (c_loc == 0) {
        S[(size_t) kb64 * T + row_out] = make_float2(d, d_hi);
    }
}

// Exact per-32 Q8_1 x Q8_0 RDNA4 INT8-WMMA dense GEMM (BM=128, BN=128, BK=64, NT=256, J_MAJOR).
// Split 128-W / 128-X wave-uniform loader (zero intra-wave divergence) reads native 68B block_q8_0 pairs
// (17 u32s, 4B-aligned) directly into LDS (RDNA3: row stride LD=72; RDNA4: per-lane row groups, see below).
// J_MAJOR wmma(A, B) loads 16 weight scales (4x float4) once across all 4 N-tiles and 4 activation scales per
// 32-K step.
__launch_bounds__(256, 2)
__global__ void mmb_q80_exact_gemm_kernel(
        const uint32_t * __restrict__ W_u32,
        const uint8_t  * __restrict__ X,
        const float2   * __restrict__ Sx,
        float          * __restrict__ D,
        int M, int K, int T, int ld_d) {
#if defined(RDNA4)
    constexpr int BM = 128, BN = 128, BK = 64;
    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    // Two LDS buffers indexed by step parity, one barrier per 64-K step: step kb + 1 is staged into the buffer that
    // step kb does not read, so the only barrier needed is the one between staging a step and multiplying it (it
    // also orders "everyone finished reading kb - 1" before that buffer is staged again at kb + 1).
    // GA / GB: bytes of one lane's group of 2 weight rows / 4 token rows (see the row order below).
    constexpr int GA = 2 * BK + 8, GB = 4 * BK + 8;
    __shared__ uint8_t As2[2][(BM / 2) * GA], Bs2[2][(BN / 4) * GB];
    __shared__ float sw_s2[2][2][BM], sx_s2[2][2][BN];

    // Loader role, wave-uniform by construction (waves 0-3 stage weight rows, 4-7 activation rows): read it through
    // v_readfirstlane so the compiler sees a scalar and branches on it instead of masking lanes in every step.
    int wid_u;
    asm("v_readfirstlane_b32 %0, %1" : "=s"(wid_u) : "v"(wid));
    const bool is_w = (wid_u < 4);
    const int r = tid & 127;
    const int nb64 = K >> 6;
    // LDS row order: the rows one lane multiplies sit next to each other (its 2 weight rows, its 4 token rows, 64 B
    // each, no padding between them), so a pass reaches all of a lane's weight fragments from one address and all
    // its token fragments from another, and the 4 activation scales of a lane are one 16-byte load.  A lane's group
    // is padded by 8 B (136 B / 264 B = 34 / 66 words, i.e. 2 mod 32), which keeps the 32 lanes of one 8-byte load
    // on the same two-per-bank spread as the old 72-B row stride.  Measured on gfx1201: 16 B of padding is 1 to 4 %
    // slower, no padding (or the old 72-B rows regrouped) 30 % slower, and a group size that is not a multiple of
    // 8 B (8-byte loads at 4 mod 8) 2 to 4 times slower.
    const int o_lds_a = ((r >> 5) * 16 + (r & 15)) * GA + ((r >> 4) & 1) * BK;
    const int o_lds_b = ((r >> 6) * 16 + (r & 15)) * GB + ((r >> 4) & 3) * BK;
    const int r_lds_b = (r & 64) | ((r & 15) << 2) | ((r >> 4) & 3);
    // Every lane fetches unconditionally: a row past M / T re-reads the tile's last valid row (its products are never
    // written back), so the fetch needs no lane mask.  The address is a per-block base that advances with the step
    // plus a per-lane row offset.
    const int r_w = min(r, M - 1 - m0);
    const int r_x = min(r, T - 1 - n0);
    const size_t w_off = (size_t) r_w * ((size_t) nb64 * 68u);
    const size_t x_off = (size_t) r_x * (size_t) K;
    const size_t s_off = (size_t) r_x * sizeof(float2);
    const uint8_t * w_base = reinterpret_cast<const uint8_t *>(W_u32) + (size_t) m0 * (size_t) nb64 * 68u;
    const uint8_t * x_base = X + (size_t) n0 * (size_t) K;
    const uint8_t * s_base = reinterpret_cast<const uint8_t *>(Sx + n0);
    const size_t s_step = (size_t) T * sizeof(float2);

    // Exact int32 -> float without v_cvt_f32_i32: every WMMA chain starts from the integer 0x3E22F983 (the bit pattern
    // of the float 1/(2*pi), an inline constant).  A per-32 int8 dot product is |c| <= 32*128*128 = 2^19, so adding it
    // moves only the mantissa field (0x22F983 +- 2^19 stays inside (0, 2^23)): the result read as a float is exactly
    // 2^-26 * (2^23 + 0x22F983 + c), and subtracting the bias float gives exactly c * 2^-26 (same sign of zero as the
    // convert: +0 for c == 0).  The weight scales are staged as d * 2^26 (exact; Inf / NaN / zero / sign unchanged), so
    // (c * 2^-26) * (d * 2^26) rounds exactly like float(c) * d.  The fmaf into the accumulator is unchanged.
    constexpr int   MMB_Q80_C_BIAS = 0x3E22F983;
    constexpr float MMB_Q80_SW_POW = 67108864.0f;
    const mmb_i8_v8i c_bias = {MMB_Q80_C_BIAS, MMB_Q80_C_BIAS, MMB_Q80_C_BIAS, MMB_Q80_C_BIAS,
                               MMB_Q80_C_BIAS, MMB_Q80_C_BIAS, MMB_Q80_C_BIAS, MMB_Q80_C_BIAS};
    const float f_bias = __builtin_bit_cast(float, (int) MMB_Q80_C_BIAS);

    v8f acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    mmb_u32x4_a4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0}, p2 = {0, 0, 0, 0}, p3 = {0, 0, 0, 0};
    uint32_t p4 = 0, p5 = 0;
    {
        if (is_w) {
            const uint32_t * wp = reinterpret_cast<const uint32_t *>(w_base + w_off);
            p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
            p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
            p2 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 8);
            p3 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 12);
            p4 = wp[16];
        } else {
            const uint4 * xp = reinterpret_cast<const uint4 *>(x_base + x_off);
            const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            p0 = {x0.x, x0.y, x0.z, x0.w};
            p1 = {x1.x, x1.y, x1.z, x1.w};
            p2 = {x2.x, x2.y, x2.z, x2.w};
            p3 = {x3.x, x3.y, x3.z, x3.w};
            const float2 sc = *reinterpret_cast<const float2 *>(s_base + s_off);
            p4 = __float_as_uint(sc.x);
            p5 = __float_as_uint(sc.y);
        }
    }

    // The K loop is instantiated once per loader role (role is a literal in each copy), and each copy runs the steps
    // in pairs so the LDS buffer index is a literal too.
#pragma unroll
    for (int role = 0; role < 2; ++role) {
    if (is_w != (role == 0)) {
        continue;
    }
    for (int kb2 = 0; kb2 < nb64; kb2 += 2) {
#pragma unroll
    for (int par = 0; par < 2; ++par) {
        const int kb = kb2 + par;
        if (kb >= nb64) {
            break;
        }
        uint8_t * const As = As2[par];
        uint8_t * const Bs = Bs2[par];
        float (* const sw_s)[BM] = sw_s2[par];
        float (* const sx_s)[BN] = sx_s2[par];
        if (role == 0) {
            sw_s[0][r] = __half2float(__ushort_as_half((unsigned short) (p0[0] & 0xFFFFu))) * MMB_Q80_SW_POW;
            sw_s[1][r] = __half2float(__ushort_as_half((unsigned short) (p2[0] >> 16))) * MMB_Q80_SW_POW;
            uint2 * a_dst = reinterpret_cast<uint2 *>(As + o_lds_a);
            a_dst[0] = make_uint2((p0[0] >> 16) | (p0[1] << 16), (p0[1] >> 16) | (p0[2] << 16));
            a_dst[1] = make_uint2((p0[2] >> 16) | (p0[3] << 16), (p0[3] >> 16) | (p1[0] << 16));
            a_dst[2] = make_uint2((p1[0] >> 16) | (p1[1] << 16), (p1[1] >> 16) | (p1[2] << 16));
            a_dst[3] = make_uint2((p1[2] >> 16) | (p1[3] << 16), (p1[3] >> 16) | (p2[0] << 16));
            a_dst[4] = make_uint2(p2[1], p2[2]);
            a_dst[5] = make_uint2(p2[3], p3[0]);
            a_dst[6] = make_uint2(p3[1], p3[2]);
            a_dst[7] = make_uint2(p3[3], p4);
        } else {
            sx_s[0][r_lds_b] = __uint_as_float(p4);
            sx_s[1][r_lds_b] = __uint_as_float(p5);
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + o_lds_b);
            b_dst[0] = make_uint2(p0[0], p0[1]);
            b_dst[1] = make_uint2(p0[2], p0[3]);
            b_dst[2] = make_uint2(p1[0], p1[1]);
            b_dst[3] = make_uint2(p1[2], p1[3]);
            b_dst[4] = make_uint2(p2[0], p2[1]);
            b_dst[5] = make_uint2(p2[2], p2[3]);
            b_dst[6] = make_uint2(p3[0], p3[1]);
            b_dst[7] = make_uint2(p3[2], p3[3]);
        }
        // Only LDS is exchanged between the waves of a block, so fence LDS only.
        __barrier(__CLK_LOCAL_MEM_FENCE);

        if (kb + 1 < nb64) {
            const int kb_next = kb + 1;
            if (role == 0) {
                const uint32_t * wp = reinterpret_cast<const uint32_t *>(w_base + (size_t) kb_next * 68u + w_off);
                p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
                p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
                p2 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 8);
                p3 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 12);
                p4 = wp[16];
            } else {
                const uint4 * xp = reinterpret_cast<const uint4 *>(x_base + (size_t) kb_next * 64u + x_off);
                const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                p0 = {x0.x, x0.y, x0.z, x0.w};
                p1 = {x1.x, x1.y, x1.z, x1.w};
                p2 = {x2.x, x2.y, x2.z, x2.w};
                p3 = {x3.x, x3.y, x3.z, x3.w};
                const float2 sc = *reinterpret_cast<const float2 *>(s_base + (size_t) kb_next * s_step + s_off);
                p4 = __float_as_uint(sc.x);
                p5 = __float_as_uint(sc.y);
            }
        }

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            const float4 dB4 = *reinterpret_cast<const float4 *>(&sx_s[ib][w_n * 64 + l16 * 4]);
            const float dBv[4] = {dB4.x, dB4.y, dB4.z, dB4.w};
            mmb_i8_frag_t b0[4], b1[4];
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int bo = (w_n * 16 + l16) * GB + in * BK + k_off + MMB_I8_FRAG_OFFSET(hi);
                b0[in] = mmb_i8_ld_frag(Bs + bo);
                b1[in] = mmb_i8_ld_frag(Bs + bo + 16);
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ao = (w_m * 16 + l16) * GA + im * BK + k_off + MMB_I8_FRAG_OFFSET(hi);
                const mmb_i8_frag_t a0 = mmb_i8_ld_frag(As + ao);
                const mmb_i8_frag_t a1 = mmb_i8_ld_frag(As + ao + 16);
                mmb_i8_v8i c[4];
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    c[in] = mmb_i8_wmma(a0, b0[in], c_bias);
                }
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    c[in] = mmb_i8_wmma(a1, b1[in], c[in]);
                }
                float dA[8];
                mmb_i8_load_dA(sw_s[ib], w_m * 32 + im * 16, hi, dA);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const v8f cf = __builtin_bit_cast(v8f, c[in]);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[im][in][e] = fmaf((cf[e] - f_bias) * dA[e], dBv[in], acc[im][in][e]);
                    }
                }
            }
        }
    }
    }
    }

    // Write-back.  A lane owns, per (im, in), 8 consecutive M rows of one token: on a tile that lies inside M they go
    // out as two 16-byte stores from one row pointer (4x fewer store requests); a tile that crosses M keeps the
    // per-element guarded path.
    typedef float mmb_q80_f32x4_a4 __attribute__((ext_vector_type(4), aligned(4)));
    if (m0 + BM <= M) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int t = n0 + w_n * 64 + in * 16 + l16;
            if (t < T) {
                float * row = D + (size_t) t * ld_d + (m0 + w_m * 32 + 8 * hi);
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const mmb_q80_f32x4_a4 lo4 = {acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]};
                    const mmb_q80_f32x4_a4 hi4 = {acc[im][in][4], acc[im][in][5], acc[im][in][6], acc[im][in][7]};
                    *reinterpret_cast<mmb_q80_f32x4_a4 *>(row + im * 16)     = lo4;
                    *reinterpret_cast<mmb_q80_f32x4_a4 *>(row + im * 16 + 4) = hi4;
                }
            }
        }
    } else {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int t = n0 + w_n * 64 + in * 16 + l16;
            if (t < T) {
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int mb = m0 + w_m * 32 + im * 16;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int m = mb + MMB_I8_ACC_M(e, hi);
                        if (m < M) D[(size_t) t * ld_d + m] = acc[im][in][e];
                    }
                }
            }
        }
    }
#elif defined(RDNA3)
    constexpr int BM = 128, BN = 128, BK = 64, LD = BK + 8;
    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint8_t As[BM * LD], Bs[BN * LD];
    __shared__ float sw_s[2][BM], sx_s[2][BN];

    const bool is_w = (tid < 128);
    const int r = tid & 127;
    const int row_m = m0 + r;
    const int row_t = n0 + r;
    const bool valid = is_w ? (row_m < M) : (row_t < T);
    const int nb64 = K >> 6;
    const size_t w_row_u32 = (size_t) row_m * (size_t) nb64 * 17u;
    const size_t x_row_off = (size_t) row_t * (size_t) K;

    v8f acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    mmb_u32x4_a4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0}, p2 = {0, 0, 0, 0}, p3 = {0, 0, 0, 0};
    uint32_t p4 = 0, p5 = 0;
    if (valid) {
        if (is_w) {
            const uint32_t * wp = W_u32 + w_row_u32;
            p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
            p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
            p2 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 8);
            p3 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 12);
            p4 = wp[16];
        } else {
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off);
            const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            p0 = {x0.x, x0.y, x0.z, x0.w};
            p1 = {x1.x, x1.y, x1.z, x1.w};
            p2 = {x2.x, x2.y, x2.z, x2.w};
            p3 = {x3.x, x3.y, x3.z, x3.w};
            const float2 sc = Sx[row_t];
            p4 = __float_as_uint(sc.x);
            p5 = __float_as_uint(sc.y);
        }
    }

    for (int kb = 0; kb < nb64; ++kb) {
        if (is_w) {
            sw_s[0][r] = __half2float(__ushort_as_half((unsigned short) (p0[0] & 0xFFFFu)));
            sw_s[1][r] = __half2float(__ushort_as_half((unsigned short) (p2[0] >> 16)));
            uint2 * a_dst = reinterpret_cast<uint2 *>(As + r * LD);
            a_dst[0] = make_uint2((p0[0] >> 16) | (p0[1] << 16), (p0[1] >> 16) | (p0[2] << 16));
            a_dst[1] = make_uint2((p0[2] >> 16) | (p0[3] << 16), (p0[3] >> 16) | (p1[0] << 16));
            a_dst[2] = make_uint2((p1[0] >> 16) | (p1[1] << 16), (p1[1] >> 16) | (p1[2] << 16));
            a_dst[3] = make_uint2((p1[2] >> 16) | (p1[3] << 16), (p1[3] >> 16) | (p2[0] << 16));
            a_dst[4] = make_uint2(p2[1], p2[2]);
            a_dst[5] = make_uint2(p2[3], p3[0]);
            a_dst[6] = make_uint2(p3[1], p3[2]);
            a_dst[7] = make_uint2(p3[3], p4);
        } else {
            sx_s[0][r] = __uint_as_float(p4);
            sx_s[1][r] = __uint_as_float(p5);
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r * LD);
            b_dst[0] = make_uint2(p0[0], p0[1]);
            b_dst[1] = make_uint2(p0[2], p0[3]);
            b_dst[2] = make_uint2(p1[0], p1[1]);
            b_dst[3] = make_uint2(p1[2], p1[3]);
            b_dst[4] = make_uint2(p2[0], p2[1]);
            b_dst[5] = make_uint2(p2[2], p2[3]);
            b_dst[6] = make_uint2(p3[0], p3[1]);
            b_dst[7] = make_uint2(p3[2], p3[3]);
        }
        __syncthreads();

        if (kb + 1 < nb64 && valid) {
            const int kb_next = kb + 1;
            if (is_w) {
                const uint32_t * wp = W_u32 + w_row_u32 + (size_t) kb_next * 17u;
                p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
                p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
                p2 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 8);
                p3 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 12);
                p4 = wp[16];
            } else {
                const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off + (size_t) kb_next * 64u);
                const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                p0 = {x0.x, x0.y, x0.z, x0.w};
                p1 = {x1.x, x1.y, x1.z, x1.w};
                p2 = {x2.x, x2.y, x2.z, x2.w};
                p3 = {x3.x, x3.y, x3.z, x3.w};
                const float2 sc = Sx[(size_t) kb_next * T + row_t];
                p4 = __float_as_uint(sc.x);
                p5 = __float_as_uint(sc.y);
            }
        }

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            const float dBv[4] = {
                sx_s[ib][w_n * 64 + 0  + l16], sx_s[ib][w_n * 64 + 16 + l16],
                sx_s[ib][w_n * 64 + 32 + l16], sx_s[ib][w_n * 64 + 48 + l16]
            };
            mmb_i8_frag_t b0[4], b1[4];
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int bo = (w_n * 64 + in * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                b0[in] = mmb_i8_ld_frag(Bs + bo);
                b1[in] = mmb_i8_ld_frag(Bs + bo + 16);
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ao = (w_m * 32 + im * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                const mmb_i8_frag_t a0 = mmb_i8_ld_frag(As + ao);
                const mmb_i8_frag_t a1 = mmb_i8_ld_frag(As + ao + 16);
                mmb_i8_v8i c[4];
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                    c[in] = mmb_i8_wmma(a0, b0[in], z);
                }
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    c[in] = mmb_i8_wmma(a1, b1[in], c[in]);
                }
                float dA[8];
                mmb_i8_load_dA(sw_s[ib], w_m * 32 + im * 16, hi, dA);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[im][in][e] = fmaf((float) c[in][e] * dA[e], dBv[in], acc[im][in][e]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int t = n0 + w_n * 64 + in * 16 + l16;
        if (t < T) {
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int mb = m0 + w_m * 32 + im * 16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mb + MMB_I8_ACC_M(e, hi);
                    if (m < M) D[(size_t) t * ld_d + m] = acc[im][in][e];
                }
            }
        }
    }
#else
    GGML_UNUSED(W_u32); GGML_UNUSED(X); GGML_UNUSED(Sx); GGML_UNUSED(D);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

// Exact per-32 Q8_1 x Q8_0 RDNA4 INT8-WMMA fused gate+up+SwiGLU (BM=64, BN=128, BK=64, LD=72, NT=256, 1x4 J_MAJOR).
// Split 64-Wg / 64-Wu / 128-X wave-uniform loader; each wave covers 16 M x 64 N (1x4 gate + 1x4 up), loading
// only 8 gate + 8 up + 4 act scales per 32-K step while eliminating intermediate gate/up DRAM traffic.
__launch_bounds__(256, 2)
__global__ void mmb_q80_exact_glu_kernel(
        const uint32_t * __restrict__ Wg_u32,
        const uint32_t * __restrict__ Wu_u32,
        const uint8_t  * __restrict__ X,
        const float2   * __restrict__ Sx,
        float          * __restrict__ D_glu,
        int M, int K, int T, int ld_d) {
#if defined(RDNA4) || defined(RDNA3)
    constexpr int BM = 64, BN = 128, BK = 64, LD = BK + 8;
    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint8_t As_g[BM * LD], As_u[BM * LD], Bs[BN * LD];
    __shared__ float swg_s[2][BM], swu_s[2][BM], sx_s[2][BN];

    const bool is_x  = (tid >= 128);
    const bool is_up = (!is_x && tid >= 64);
    const int r_w = tid & 63;
    const int r_t = tid - 128;
    const int row_m = m0 + r_w;
    const int row_t = n0 + r_t;
    const bool valid = is_x ? (row_t < T) : (row_m < M);
    const int nb64 = K >> 6;
    const uint32_t * W_base = is_up ? Wu_u32 : Wg_u32;
    const size_t w_row_u32 = (size_t) row_m * (size_t) nb64 * 17u;
    const size_t x_row_off = (size_t) row_t * (size_t) K;

    v8f acc_g[4], acc_u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc_g[j] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_u[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    mmb_u32x4_a4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0}, p2 = {0, 0, 0, 0}, p3 = {0, 0, 0, 0};
    uint32_t p4 = 0, p5 = 0;
    if (valid) {
        if (!is_x) {
            const uint32_t * wp = W_base + w_row_u32;
            p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
            p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
            p2 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 8);
            p3 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 12);
            p4 = wp[16];
        } else {
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off);
            const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            p0 = {x0.x, x0.y, x0.z, x0.w};
            p1 = {x1.x, x1.y, x1.z, x1.w};
            p2 = {x2.x, x2.y, x2.z, x2.w};
            p3 = {x3.x, x3.y, x3.z, x3.w};
            const float2 sc = Sx[row_t];
            p4 = __float_as_uint(sc.x);
            p5 = __float_as_uint(sc.y);
        }
    }

    for (int kb = 0; kb < nb64; ++kb) {
        if (!is_x) {
            const float d0 = __half2float(__ushort_as_half((unsigned short) (p0[0] & 0xFFFFu)));
            const float d1 = __half2float(__ushort_as_half((unsigned short) (p2[0] >> 16)));
            if (is_up) { swu_s[0][r_w] = d0; swu_s[1][r_w] = d1; }
            else       { swg_s[0][r_w] = d0; swg_s[1][r_w] = d1; }
            uint2 * a_dst = reinterpret_cast<uint2 *>((is_up ? As_u : As_g) + r_w * LD);
            a_dst[0] = make_uint2((p0[0] >> 16) | (p0[1] << 16), (p0[1] >> 16) | (p0[2] << 16));
            a_dst[1] = make_uint2((p0[2] >> 16) | (p0[3] << 16), (p0[3] >> 16) | (p1[0] << 16));
            a_dst[2] = make_uint2((p1[0] >> 16) | (p1[1] << 16), (p1[1] >> 16) | (p1[2] << 16));
            a_dst[3] = make_uint2((p1[2] >> 16) | (p1[3] << 16), (p1[3] >> 16) | (p2[0] << 16));
            a_dst[4] = make_uint2(p2[1], p2[2]);
            a_dst[5] = make_uint2(p2[3], p3[0]);
            a_dst[6] = make_uint2(p3[1], p3[2]);
            a_dst[7] = make_uint2(p3[3], p4);
        } else {
            sx_s[0][r_t] = __uint_as_float(p4);
            sx_s[1][r_t] = __uint_as_float(p5);
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r_t * LD);
            b_dst[0] = make_uint2(p0[0], p0[1]);
            b_dst[1] = make_uint2(p0[2], p0[3]);
            b_dst[2] = make_uint2(p1[0], p1[1]);
            b_dst[3] = make_uint2(p1[2], p1[3]);
            b_dst[4] = make_uint2(p2[0], p2[1]);
            b_dst[5] = make_uint2(p2[2], p2[3]);
            b_dst[6] = make_uint2(p3[0], p3[1]);
            b_dst[7] = make_uint2(p3[2], p3[3]);
        }
        __syncthreads();

        if (kb + 1 < nb64 && valid) {
            const int kb_next = kb + 1;
            if (!is_x) {
                const uint32_t * wp = W_base + w_row_u32 + (size_t) kb_next * 17u;
                p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
                p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
                p2 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 8);
                p3 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 12);
                p4 = wp[16];
            } else {
                const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off + (size_t) kb_next * 64u);
                const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                p0 = {x0.x, x0.y, x0.z, x0.w};
                p1 = {x1.x, x1.y, x1.z, x1.w};
                p2 = {x2.x, x2.y, x2.z, x2.w};
                p3 = {x3.x, x3.y, x3.z, x3.w};
                const float2 sc = Sx[(size_t) kb_next * T + row_t];
                p4 = __float_as_uint(sc.x);
                p5 = __float_as_uint(sc.y);
            }
        }

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            const int ro = (w_m * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
            mmb_i8_v8i cg[4], cu[4];
            {
                const mmb_i8_frag_t ag = mmb_i8_ld_frag(As_g + ro);
                const mmb_i8_frag_t au = mmb_i8_ld_frag(As_u + ro);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const mmb_i8_frag_t b = mmb_i8_ld_frag(Bs + (w_n * 64 + in * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi));
                    mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                    cg[in] = mmb_i8_wmma(ag, b, z);
                    cu[in] = mmb_i8_wmma(au, b, z);
                }
            }
            {
                const mmb_i8_frag_t ag = mmb_i8_ld_frag(As_g + ro + 16);
                const mmb_i8_frag_t au = mmb_i8_ld_frag(As_u + ro + 16);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const mmb_i8_frag_t b = mmb_i8_ld_frag(Bs + (w_n * 64 + in * 16 + l16) * LD + k_off + 16 + MMB_I8_FRAG_OFFSET(hi));
                    cg[in] = mmb_i8_wmma(ag, b, cg[in]);
                    cu[in] = mmb_i8_wmma(au, b, cu[in]);
                }
            }
            const float dBv[4] = {
                sx_s[ib][w_n * 64 + 0  + l16], sx_s[ib][w_n * 64 + 16 + l16],
                sx_s[ib][w_n * 64 + 32 + l16], sx_s[ib][w_n * 64 + 48 + l16]
            };
            {
                float dg[8];
                mmb_i8_load_dA(swg_s[ib], w_m * 16, hi, dg);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc_g[in][e] = fmaf((float) cg[in][e] * dg[e], dBv[in], acc_g[in][e]);
                    }
                }
            }
            {
                float du[8];
                mmb_i8_load_dA(swu_s[ib], w_m * 16, hi, du);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc_u[in][e] = fmaf((float) cu[in][e] * du[e], dBv[in], acc_u[in][e]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int t = n0 + w_n * 64 + in * 16 + l16;
        if (t < T) {
            const int mb = m0 + w_m * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + MMB_I8_ACC_M(e, hi);
                if (m < M) {
                    D_glu[(size_t) t * ld_d + m] = acc_u[in][e] * ggml_cuda_op_silu_single(acc_g[in][e]);
                }
            }
        }
    }
#else
    GGML_UNUSED(Wg_u32); GGML_UNUSED(Wu_u32); GGML_UNUSED(X); GGML_UNUSED(Sx); GGML_UNUSED(D_glu);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

#if defined(RDNA4) || defined(RDNA3)
// Exact signed int8 kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38, 53,69,89,113} via 3x v_perm_b32.
static __device__ __forceinline__ uint32_t gm_iq4nl_i4(const uint32_t q4, const bool hi_nib) {
    constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t q    = hi_nib ? (q4 >> 4) : q4;
    const uint32_t q7   = q & 0x07070707u;
    const uint32_t v_lo = __builtin_amdgcn_perm(t1, t0, q7);
    const uint32_t v_hi = __builtin_amdgcn_perm(t3, t2, q7);
    const uint32_t mask = 0x03020100u | ((q & 0x08080808u) >> 1);
    return __builtin_amdgcn_perm(v_hi, v_lo, mask);
}
#endif

// Exact per-32 Q8_1 x {IQ4_NL, Q8_0} INT8-WMMA (RDNA4 gfx12 / RDNA3/3.5 gfx11 fragment shim) fused
// hc_gate_mix kernel.  Eliminates the 7-bit BF16 quantization loss on IQ4_NL and Q8_0 weights by
// computing exact integer per-32 dot products matching MMQ / mmb_q80_exact_gemm_kernel
// (fmaf((float)ic * dA, dB, acc)) at 15 KiB LDS (WTYPE: 0=IQ4_NL, 1=Q8_0; live F32 xn, or a
// chain-exact BF16 stream in XN_BF16=true: gate rounded to BF16 before sigmoid, BF16 store).
template <int HC, int WTYPE, bool XN_BF16 = false>
__global__ void __launch_bounds__(MMB_NT, 2)
hc_gate_mix_i8_kernel(const uint8_t * __restrict__ W, const uint8_t * __restrict__ LoQ,
        const float2 * __restrict__ LoS, const float * __restrict__ XnF32, const uint16_t * __restrict__ Xn16,
        float * __restrict__ Out, uint16_t * __restrict__ OutH, const bool store_f32,
        const int E, const int K, const int T, const float scale, const float bias, const bool use_fma) {
#if defined(RDNA4) || defined(RDNA3)
    constexpr int CH = 32, BN = 64, BM = HC * CH, BK = 64, LD = BK + 8;
    static_assert(BM == 128 && MMB_NT == 256, "128 W rows + 128 B half-rows");
    __shared__ __align__(16) uint8_t As[BM * LD];
    __shared__ __align__(16) uint8_t Bs[BN * LD];
    __shared__ __align__(16) float sw_s[2][BM];
    __shared__ __align__(16) float sx_s[2][BN];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1; // wave: 16 channels (all HC streams) x 16 tokens
    const int e0 = blockIdx.x * CH, t0 = blockIdx.y * BN;
    const int nb64 = K >> 6;

    const bool is_w = (tid < BM);
    const int r_w = tid;
    const int c_w = r_w / CH, i_w = r_w - c_w * CH;
    const size_t w_u32_per_64 = (WTYPE == 0) ? 9u : 17u;
    const uint32_t * w_row_u32 = reinterpret_cast<const uint32_t *>(W) +
        (size_t)(c_w * E + e0 + i_w) * (size_t) nb64 * w_u32_per_64;

    const int b_row  = (tid - BM) >> 1; // 0..63
    const int b_half = tid & 1;         // 0..1 (32 B each)
    const int t_b    = t0 + b_row;
    const bool valid_b = !is_w && (t_b < T);

    v8f acc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[c][e] = 0.0f;
    }

    mmb_u32x4_a4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0}, p2 = {0, 0, 0, 0}, p3 = {0, 0, 0, 0};
    uint32_t p4 = 0, p5 = 0;

    auto load_regs = [&](const int kb) {
        if (is_w) {
            const uint32_t * wp = w_row_u32 + (size_t) kb * w_u32_per_64;
            if constexpr (WTYPE == 0) {
                p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
                p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
                p4 = wp[8];
            } else {
                p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
                p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
                p2 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 8);
                p3 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 12);
                p4 = wp[16];
            }
        } else if (valid_b) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(LoQ + (size_t) t_b * K + (size_t) kb * 64u + (size_t) b_half * 32u);
            const uint4 x0 = xp[0], x1 = xp[1];
            p0 = {x0.x, x0.y, x0.z, x0.w};
            p1 = {x1.x, x1.y, x1.z, x1.w};
            if (b_half == 0) {
                const float2 sc = LoS[(size_t) kb * T + t_b];
                p4 = __float_as_uint(sc.x);
                p5 = __float_as_uint(sc.y);
            }
        } else {
            p0 = {0, 0, 0, 0}; p1 = {0, 0, 0, 0}; p4 = 0; p5 = 0;
        }
    };

    auto store_lds = [&]() {
        if (is_w) {
            if constexpr (WTYPE == 0) {
                sw_s[0][r_w] = __half2float(__ushort_as_half((unsigned short)(p0[0] & 0xFFFFu)));
                sw_s[1][r_w] = __half2float(__ushort_as_half((unsigned short)(p1[0] >> 16)));
                const uint32_t q0[4] = {
                    (p0[0] >> 16) | (p0[1] << 16), (p0[1] >> 16) | (p0[2] << 16),
                    (p0[2] >> 16) | (p0[3] << 16), (p0[3] >> 16) | (p1[0] << 16)
                };
                const uint32_t q1[4] = { p1[1], p1[2], p1[3], p4 };
                uint32_t * a_dst = reinterpret_cast<uint32_t *>(As + r_w * LD);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    a_dst[w]      = gm_iq4nl_i4(q0[w], false);
                    a_dst[4 + w]  = gm_iq4nl_i4(q0[w], true);
                    a_dst[8 + w]  = gm_iq4nl_i4(q1[w], false);
                    a_dst[12 + w] = gm_iq4nl_i4(q1[w], true);
                }
            } else {
                sw_s[0][r_w] = __half2float(__ushort_as_half((unsigned short)(p0[0] & 0xFFFFu)));
                sw_s[1][r_w] = __half2float(__ushort_as_half((unsigned short)(p2[0] >> 16)));
                uint2 * a_dst = reinterpret_cast<uint2 *>(As + r_w * LD);
                a_dst[0] = make_uint2((p0[0] >> 16) | (p0[1] << 16), (p0[1] >> 16) | (p0[2] << 16));
                a_dst[1] = make_uint2((p0[2] >> 16) | (p0[3] << 16), (p0[3] >> 16) | (p1[0] << 16));
                a_dst[2] = make_uint2((p1[0] >> 16) | (p1[1] << 16), (p1[1] >> 16) | (p1[2] << 16));
                a_dst[3] = make_uint2((p1[2] >> 16) | (p1[3] << 16), (p1[3] >> 16) | (p2[0] << 16));
                a_dst[4] = make_uint2(p2[1], p2[2]);
                a_dst[5] = make_uint2(p2[3], p3[0]);
                a_dst[6] = make_uint2(p3[1], p3[2]);
                a_dst[7] = make_uint2(p3[3], p4);
            }
        } else {
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + b_row * LD + b_half * 32);
            b_dst[0] = make_uint2(p0[0], p0[1]);
            b_dst[1] = make_uint2(p0[2], p0[3]);
            b_dst[2] = make_uint2(p1[0], p1[1]);
            b_dst[3] = make_uint2(p1[2], p1[3]);
            if (b_half == 0) {
                sx_s[0][b_row] = __uint_as_float(p4);
                sx_s[1][b_row] = __uint_as_float(p5);
            }
        }
    };

    load_regs(0);
    store_lds();
    __syncthreads();
    for (int kb = 0; kb < nb64; ++kb) {
        if (kb + 1 < nb64) load_regs(kb + 1);
#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            const int bo = (wn * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
            const mmb_i8_frag_t b0 = mmb_i8_ld_frag(Bs + bo);
            const mmb_i8_frag_t b1 = mmb_i8_ld_frag(Bs + bo + 16);
            const float dB = sx_s[ib][wn * 16 + l16];
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const int ao = (c * CH + wm * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                const mmb_i8_frag_t a0 = mmb_i8_ld_frag(As + ao);
                const mmb_i8_frag_t a1 = mmb_i8_ld_frag(As + ao + 16);
                mmb_i8_v8i ic = {0, 0, 0, 0, 0, 0, 0, 0};
                ic = mmb_i8_wmma(a0, b0, ic);
                ic = mmb_i8_wmma(a1, b1, ic);
                float dA[8];
                mmb_i8_load_dA(sw_s[ib], c * CH + wm * 16, hi, dA);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc[c][e] = fmaf((float) ic[e] * dA[e], dB, acc[c][e]);
                }
            }
        }
        __syncthreads();
        if (kb + 1 < nb64) store_lds();
        __syncthreads();
    }

    const int t = t0 + wn * 16 + l16;
    if (t < T) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int ch = e0 + wm * 16 + MMB_I8_ACC_M(e, hi);
            if constexpr (XN_BF16) {
                // BF16 stream chain (dsv4_hc_pre<bf16>): the gate matmul result was rounded to BF16
                // before sigmoid, the stream values are BF16 widened exactly, and the non-FMA
                // mul/add replay the unfused per-stream rounding.
                const uint16_t * xr = Xn16 + (size_t) t * ((size_t) HC * E) + ch;
                float s = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const float g  = __uint_as_float(((uint32_t) mmb_f2bf(acc[c][e])) << 16);
                    const float xv = gm_bf2f(xr[(size_t) c * E]);
                    const float wv = gm_sigmoid(g);
                    const float term = gm_mul_rn(xv, wv);
                    s = (c == 0) ? term : gm_add_rn(s, term);
                }
                const float o = (bias == 0.f) ? gm_mul_rn(scale, s) : gm_add_rn(gm_mul_rn(scale, s), bias);
                if (store_f32) Out[(size_t) t * E + ch] = o;
                if (OutH) OutH[(size_t) t * E + ch] = mmb_f2bf(o);
            } else {
                const float * xr = XnF32 + (size_t) t * ((size_t) HC * E) + ch;
                float s = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const float xv = xr[(size_t) c * E];
                    const float wv = gm_sigmoid(acc[c][e]);
                    if (use_fma) {
                        s = fmaf(xv, wv, s);
                    } else {
                        const float term = gm_mul_rn(xv, wv);
                        s = (c == 0) ? term : gm_add_rn(s, term);
                    }
                }
                const float o = use_fma
                    ? ((bias == 0.f) ? gm_mul_rn(scale, s) : gm_add_rn(gm_mul_rn(scale, s), bias))
                    : (scale * s + bias);
                if (store_f32) Out[(size_t) t * E + ch] = o;
                if (OutH) OutH[(size_t) t * E + ch] = mmb_f2bf(o);
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(LoQ); GGML_UNUSED(LoS); GGML_UNUSED(XnF32); GGML_UNUSED(Xn16);
    GGML_UNUSED(Out); GGML_UNUSED(OutH); GGML_UNUSED(store_f32);
    GGML_UNUSED(E); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(scale); GGML_UNUSED(bias); GGML_UNUSED(use_fma);
#endif
}


static std::pair<const uint8_t *, const float2 *> mmb_q80_i8_activation(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int K, const int T, cudaStream_t stream) {
    const ggml_tensor * root = mmb_fp8_act_root(src1);
    const size_t src1_bytes = (size_t) T * (size_t) K * sizeof(float);
    const size_t x_bytes = (size_t) T * (size_t) K;
    const size_t scale_off = (x_bytes + 255u) & ~(size_t) 255u;
    const size_t n_pairs = (size_t) (K >> 6) * (size_t) T;
    const size_t total_bytes = scale_off + n_pairs * sizeof(float2);
    {
        // WIP STEP 6 bit 0: an activation the previous split published as Q8_1 is served here
        // without a quantiser kernel or a per-split pool buffer.
        bool hit_xsplit = false;
        const auto xsplit = mmb_step6_q8_take(ctx, root, src1->data, src1_bytes, K, T, &hit_xsplit);
        if (hit_xsplit) {
            return xsplit;
        }
    }
    const mmb_fp8_act_slot slot = mmb_fp8_act_acquire(
        ctx, root, src1->data, src1_bytes, K, T, MMB_ACT_Q8_1_PER32, scale_off, total_bytes);
    if (slot.hit) {
        if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_q80_census[ctx.device].act_hit.fetch_add(1, std::memory_order_relaxed);
        }
        return { slot.base, reinterpret_cast<const float2 *>(slot.base + slot.scale_off) };
    }
    uint8_t * base = slot.base;
    float2 * sx = reinterpret_cast<float2 *>(base + scale_off);
    const dim3 qgrid(K >> 6, (T + 15) / 16);
    mmb_q80_quant_act_kernel<<<qgrid, 256, 0, stream>>>((const float *) src1->data, base, sx, T, K);
    CUDA_CHECK(cudaGetLastError());
    mmb_fp8_act_commit(ctx, root, src1->data, src1_bytes, K, T, MMB_ACT_Q8_1_PER32, slot);
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        g_mmb_q80_census[ctx.device].act_cvt.fetch_add(1, std::memory_order_relaxed);
    }
    return { base, sx };
}

static void mmb_dense_q80_i8_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                    const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ctx.device >= 0 && ctx.device < ggml_cuda_info().device_count &&
                (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
                 GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)));
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const auto act = mmb_q80_i8_activation(ctx, src1, K, T, stream);
    const dim3 grid((M + 127) / 128, (T + 127) / 128);
    if (ctx.device < GGML_CUDA_MAX_DEVICES) {
        g_mmb_q80_census[ctx.device].dense_q80.fetch_add(1, std::memory_order_relaxed);
    }
    mmb_q80_exact_gemm_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint32_t *>(src0->data), act.first, act.second, (float *) dst->data, M, K, T, M);
    CUDA_CHECK(cudaGetLastError());
}

#if defined(GGML_USE_HIP)
// Exact per-32 activation quantiser for the dense k-quant INT8-WMMA path.  DS4 (Q4_K/Q5_K) stores
// half2(d, sum) per 32-value block; D4 (Q6_K) stores float d.  Both are packed as uint2 (.x = first
// 32-block, .y = second) in the transposed S[kb64 * T + row] layout the GEMM reads.
template <bool DS4>
__launch_bounds__(256)
__global__ void mmb_kquant_quant_act_kernel(
        const float * __restrict__ X, uint8_t * __restrict__ Y, uint2 * __restrict__ S, int T, int K) {
    const int tid = threadIdx.x;
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;
    const int row = (int) blockIdx.y * 16 + r_loc;
    const int kb64 = (int) blockIdx.x;
    if (row >= T) return;

    const float * xp = X + (size_t) row * K + (size_t) kb64 * 64 + c_loc * 4;
    const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float amax = fabsf(x0);
    amax = fmaxf(amax, fabsf(x1));
    amax = fmaxf(amax, fabsf(x2));
    amax = fmaxf(amax, fabsf(x3));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float d_inv = 127.0f / amax;
    const float d = 1.0f / d_inv;
    const int8_t q0 = (int8_t) roundf(x0 * d_inv);
    const int8_t q1 = (int8_t) roundf(x1 * d_inv);
    const int8_t q2 = (int8_t) roundf(x2 * d_inv);
    const int8_t q3 = (int8_t) roundf(x3 * d_inv);

    const uint32_t pq = ((uint32_t)(uint8_t) q0)
                      | ((uint32_t)(uint8_t) q1 << 8)
                      | ((uint32_t)(uint8_t) q2 << 16)
                      | ((uint32_t)(uint8_t) q3 << 24);
    *reinterpret_cast<uint32_t *>(Y + (size_t) row * K + (size_t) kb64 * 64 + c_loc * 4) = pq;

    uint32_t sc_bits;
    if constexpr (DS4) {
        int sum_q = int(q0) + int(q1) + int(q2) + int(q3);
        sum_q += __shfl_xor(sum_q, 4, 32);
        sum_q += __shfl_xor(sum_q, 2, 32);
        sum_q += __shfl_xor(sum_q, 1, 32);
        const float sum = d * float(sum_q);
        sc_bits = __builtin_bit_cast(uint32_t, make_half2(d, sum));
    } else {
        sc_bits = __float_as_uint(d);
    }
    const uint32_t other = __shfl_xor(sc_bits, 8, 32);
    if (c_loc == 0) {
        uint2 v;
        v.x = sc_bits;
        v.y = other;
        S[(size_t) kb64 * T + row] = v;
    }
}

template <bool DS4>
static std::pair<const uint8_t *, const uint2 *> mmb_kquant_i8_activation(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int K, const int T, cudaStream_t stream) {
    const ggml_tensor * root = mmb_fp8_act_root(src1);
    const size_t src1_bytes = (size_t) T * (size_t) K * sizeof(float);
    const size_t x_bytes = (size_t) T * (size_t) K;
    const size_t scale_off = (x_bytes + 255u) & ~(size_t) 255u;
    const size_t n_pairs = (size_t) (K >> 6) * (size_t) T;
    const size_t total_bytes = scale_off + n_pairs * sizeof(uint2);
    const mmb_act_kind kind = DS4 ? MMB_ACT_Q8_1_DS4 : MMB_ACT_Q8_1_D4;
    const mmb_fp8_act_slot slot = mmb_fp8_act_acquire(
        ctx, root, src1->data, src1_bytes, K, T, kind, scale_off, total_bytes);
    if (slot.hit) {
        return { slot.base, reinterpret_cast<const uint2 *>(slot.base + slot.scale_off) };
    }
    uint8_t * base = slot.base;
    uint2 * sx = reinterpret_cast<uint2 *>(base + slot.scale_off);
    const dim3 qgrid(K >> 6, (T + 15) / 16);
    mmb_kquant_quant_act_kernel<DS4><<<qgrid, 256, 0, stream>>>((const float *) src1->data, base, sx, T, K);
    CUDA_CHECK(cudaGetLastError());
    mmb_fp8_act_commit(ctx, root, src1->data, src1_bytes, K, T, kind, slot);
    return { base, sx };
}

// Exact per-32 Q8_1 x Q4_K/Q5_K/Q6_K INT8-WMMA dense GEMM (BM=128, BN=128, BK=64, LD=72,
// NT=256).  QT: 0=Q4_K, 1=Q5_K, 2=Q6_K, 3=Q4_K_STRIPS (q4k-strips.cuh).
template <int QT>
__launch_bounds__(256, 2)
__global__ void mmb_kquant_exact_gemm_kernel(
        const uint8_t * __restrict__ W,
        const uint8_t * __restrict__ X,
        const uint2   * __restrict__ Sx,
        float         * __restrict__ D,
        int M, int K, int T, int ld_d) {
#if defined(RDNA4) || defined(RDNA3)
    constexpr int BM = 128, BN = 128, BK = 64, LD = BK + 8;
    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint8_t As[BM * LD], Bs[BN * LD];
    __shared__ uint32_t sw_raw[2][BM];
    __shared__ float    sw_f[4][BM];
    __shared__ uint32_t sx_raw[2][BN];

    const bool is_w = (tid < BM);
    const int r = is_w ? tid : (tid - BM);
    const int row_m = m0 + r;
    const int row_t = n0 + r;
    const bool valid_w = is_w && (row_m < M);
    const bool valid_t = !is_w && (row_t < T);
    const int nb64 = K >> 6;

    v8f acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    struct KPf { uint4 p0, p1, p2, p3, p4, p5; uint2 ps; };
    auto ld32 = [](const uint8_t * p) { uint32_t v; __builtin_memcpy(&v, __builtin_assume_aligned(p, 2), 4); return v; };
    auto fetch = [&](const int kb) -> KPf {
        KPf o = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0}};
        if (is_w) {
            if (!valid_w) return o;
            const int sb = kb >> 2;
            const int j  = kb & 3;
            if constexpr (QT == 3) {
                const uint8_t * strip = W + (size_t) (row_m & ~15) * (size_t)(K >> 8) * sizeof(block_q4_K);
                const uint4 *   q     = reinterpret_cast<const uint4 *>(strip) + (size_t) kb * 32 + (row_m & 15);
                const uint2     f     = reinterpret_cast<const uint2 *>(strip + (size_t)(K >> 8) * 2048)[sb * 16 + (row_m & 15)];
                o.p0 = make_uint4(f.x, f.y, 0, 0);
                o.p1 = q[0];
                o.p2 = q[16];
            } else if constexpr (QT < 2) {
                constexpr int BS = QT == 0 ? int(sizeof(block_q4_K)) : int(sizeof(block_q5_K));
                const uint8_t * base = W + (size_t) row_m * (size_t)(K >> 8) * BS + (size_t) sb * BS;
                o.p0 = *reinterpret_cast<const uint4 *>(base);
                if constexpr (QT == 0) {
                    o.p1 = *reinterpret_cast<const uint4 *>(base + 16 + 32*j);
                    o.p2 = *reinterpret_cast<const uint4 *>(base + 32 + 32*j);
                } else {
                    o.p1 = *reinterpret_cast<const uint4 *>(base + 48 + 32*j);
                    o.p2 = *reinterpret_cast<const uint4 *>(base + 64 + 32*j);
                    o.p3 = *reinterpret_cast<const uint4 *>(base + 16);
                    o.p4 = *reinterpret_cast<const uint4 *>(base + 32);
                }
            } else {
                constexpr int BS = int(sizeof(block_q6_K));
                const uint8_t * base = W + (size_t) row_m * (size_t)(K >> 8) * BS + (size_t) sb * BS;
                const int n = j >> 1;
                const int part = j & 1;
                const uint8_t * qlb = base + 64 * n;
                const uint8_t * qhb = base + 128 + 32 * n;
                o.p0 = make_uint4(ld32(qlb +  0), ld32(qlb +  4), ld32(qlb +  8), ld32(qlb + 12));
                o.p1 = make_uint4(ld32(qlb + 16), ld32(qlb + 20), ld32(qlb + 24), ld32(qlb + 28));
                o.p2 = make_uint4(ld32(qlb + 32), ld32(qlb + 36), ld32(qlb + 40), ld32(qlb + 44));
                o.p3 = make_uint4(ld32(qlb + 48), ld32(qlb + 52), ld32(qlb + 56), ld32(qlb + 60));
                o.p4 = make_uint4(ld32(qhb +  0), ld32(qhb +  4), ld32(qhb +  8), ld32(qhb + 12));
                o.p5 = make_uint4(ld32(qhb + 16), ld32(qhb + 20), ld32(qhb + 24), ld32(qhb + 28));
                o.ps.x = ld32(base + 192 + 8 * n + 4 * part);
                o.ps.y = (uint32_t) ((uint32_t) base[208] | ((uint32_t) base[209] << 8));
            }
        } else if (valid_t) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + (size_t) row_t * (size_t) K + (size_t) kb * 64u);
            o.p0 = xp[0]; o.p1 = xp[1]; o.p2 = xp[2]; o.p3 = xp[3];
            o.ps = Sx[(size_t) kb * (size_t) T + row_t];
        }
        return o;
    };

    for (int kb = 0; kb < nb64; ++kb) {
        KPf pf = fetch(kb);
        if (is_w) {
            if (valid_w) {
                const int j = kb & 3;
                if constexpr (QT == 3) {
                    // the products are exact in F32, so rounding them gives the half2 products of the Q4_K branch
                    const half2 dm = __float22half2_rn(make_float2(__uint_as_float(pf.p0.x), __uint_as_float(pf.p0.y)));
                    sw_raw[0][r] = sw_raw[1][r] = __builtin_bit_cast(uint32_t, dm);
                    const uint32_t q[8] = { pf.p1.x, pf.p1.y, pf.p1.z, pf.p1.w, pf.p2.x, pf.p2.y, pf.p2.z, pf.p2.w };
                    uint2 * ad = reinterpret_cast<uint2 *>(As + r * LD);
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        ad[w] = make_uint2(q[w] & 0x0F0F0F0F, (q[w] >> 4) & 0x0F0F0F0F);
                    }
                } else if constexpr (QT < 2) {
                    uint32_t sc0, m0v, sc1, m1v;
                    const int s0 = 2 * j;
                    if (s0 < 4) {
                        const int sh0 = 8 * s0, sh1 = sh0 + 8;
                        sc0 = (pf.p0.y >> sh0) & 0x3F;  m0v = (pf.p0.z >> sh0) & 0x3F;
                        sc1 = (pf.p0.y >> sh1) & 0x3F;  m1v = (pf.p0.z >> sh1) & 0x3F;
                    } else {
                        const int sh0 = 8 * (s0 - 4), sh1 = sh0 + 8;
                        sc0 = ((pf.p0.w >> sh0) & 0x0F) | ((((pf.p0.y >> sh0) >> 6) & 3) << 4);
                        m0v = (((pf.p0.w >> sh0) >> 4) & 0x0F) | ((((pf.p0.z >> sh0) >> 6) & 3) << 4);
                        sc1 = ((pf.p0.w >> sh1) & 0x0F) | ((((pf.p0.y >> sh1) >> 6) & 3) << 4);
                        m1v = (((pf.p0.w >> sh1) >> 4) & 0x0F) | ((((pf.p0.z >> sh1) >> 6) & 3) << 4);
                    }
                    const half2 dm = __builtin_bit_cast(half2, pf.p0.x) * make_half2(1.0f, -1.0f);
                    sw_raw[0][r] = __builtin_bit_cast(uint32_t, dm * make_half2((uint8_t) sc0, (uint8_t) m0v));
                    sw_raw[1][r] = __builtin_bit_cast(uint32_t, dm * make_half2((uint8_t) sc1, (uint8_t) m1v));
                    uint2 * ad = reinterpret_cast<uint2 *>(As + r * LD);
                    if constexpr (QT == 0) {
                        ad[0] = make_uint2(pf.p1.x & 0x0F0F0F0F, pf.p1.y & 0x0F0F0F0F);
                        ad[1] = make_uint2(pf.p1.z & 0x0F0F0F0F, pf.p1.w & 0x0F0F0F0F);
                        ad[2] = make_uint2(pf.p2.x & 0x0F0F0F0F, pf.p2.y & 0x0F0F0F0F);
                        ad[3] = make_uint2(pf.p2.z & 0x0F0F0F0F, pf.p2.w & 0x0F0F0F0F);
                        ad[4] = make_uint2((pf.p1.x >> 4) & 0x0F0F0F0F, (pf.p1.y >> 4) & 0x0F0F0F0F);
                        ad[5] = make_uint2((pf.p1.z >> 4) & 0x0F0F0F0F, (pf.p1.w >> 4) & 0x0F0F0F0F);
                        ad[6] = make_uint2((pf.p2.x >> 4) & 0x0F0F0F0F, (pf.p2.y >> 4) & 0x0F0F0F0F);
                        ad[7] = make_uint2((pf.p2.z >> 4) & 0x0F0F0F0F, (pf.p2.w >> 4) & 0x0F0F0F0F);
                    } else {
                        const uint32_t sh0 = 2*j, sh1 = 2*j + 1;
                        auto q5pair = [&](const uint32_t wa, const uint32_t wb, const uint32_t ha, const uint32_t hb, const bool high) {
                            const uint32_t qa = high ? ((wa >> 4) & 0x0F0F0F0F) : (wa & 0x0F0F0F0F);
                            const uint32_t qb = high ? ((wb >> 4) & 0x0F0F0F0F) : (wb & 0x0F0F0F0F);
                            const uint32_t sh = high ? sh1 : sh0;
                            return make_uint2(qa | (((ha >> sh) & 0x01010101u) << 4),
                                              qb | (((hb >> sh) & 0x01010101u) << 4));
                        };
                        ad[0] = q5pair(pf.p1.x, pf.p1.y, pf.p3.x, pf.p3.y, false);
                        ad[1] = q5pair(pf.p1.z, pf.p1.w, pf.p3.z, pf.p3.w, false);
                        ad[2] = q5pair(pf.p2.x, pf.p2.y, pf.p4.x, pf.p4.y, false);
                        ad[3] = q5pair(pf.p2.z, pf.p2.w, pf.p4.z, pf.p4.w, false);
                        ad[4] = q5pair(pf.p1.x, pf.p1.y, pf.p3.x, pf.p3.y, true);
                        ad[5] = q5pair(pf.p1.z, pf.p1.w, pf.p3.z, pf.p3.w, true);
                        ad[6] = q5pair(pf.p2.x, pf.p2.y, pf.p4.x, pf.p4.y, true);
                        ad[7] = q5pair(pf.p2.z, pf.p2.w, pf.p4.z, pf.p4.w, true);
                    }
                } else {
                    const int n = j >> 1;
                    const int part = j & 1;
                    const uint32_t qsh = part ? 4u : 0u;
                    auto conv = [&](const uint32_t ql, const uint32_t qh, const uint32_t sh) {
                        uint32_t nb = part ? ((ql >> 4) & 0x0F0F0F0F) : (ql & 0x0F0F0F0F);
                        nb |= ((qh >> sh) & 0x03030303u) << 4;
                        return __vsub4(nb, 0x20202020);
                    };
                    uint2 * ad = reinterpret_cast<uint2 *>(As + r * LD);
                    ad[0] = make_uint2(conv(pf.p0.x, pf.p4.x, qsh), conv(pf.p0.y, pf.p4.y, qsh));
                    ad[1] = make_uint2(conv(pf.p0.z, pf.p4.z, qsh), conv(pf.p0.w, pf.p4.w, qsh));
                    ad[2] = make_uint2(conv(pf.p1.x, pf.p5.x, qsh), conv(pf.p1.y, pf.p5.y, qsh));
                    ad[3] = make_uint2(conv(pf.p1.z, pf.p5.z, qsh), conv(pf.p1.w, pf.p5.w, qsh));
                    ad[4] = make_uint2(conv(pf.p2.x, pf.p4.x, qsh + 2u), conv(pf.p2.y, pf.p4.y, qsh + 2u));
                    ad[5] = make_uint2(conv(pf.p2.z, pf.p4.z, qsh + 2u), conv(pf.p2.w, pf.p4.w, qsh + 2u));
                    ad[6] = make_uint2(conv(pf.p3.x, pf.p5.x, qsh + 2u), conv(pf.p3.y, pf.p5.y, qsh + 2u));
                    ad[7] = make_uint2(conv(pf.p3.z, pf.p5.z, qsh + 2u), conv(pf.p3.w, pf.p5.w, qsh + 2u));
                    GGML_UNUSED(n);
                    const uint16_t draw = (uint16_t) pf.ps.y;
                    const float d_f = (float) __builtin_bit_cast(_Float16, draw);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int8_t scv = (int8_t) ((pf.ps.x >> (8 * c)) & 0xFF);
                        sw_f[c][r] = (float) scv * d_f;
                    }
                }
            }
        } else if (valid_t) {
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r * LD);
            b_dst[0] = make_uint2(pf.p0.x, pf.p0.y); b_dst[1] = make_uint2(pf.p0.z, pf.p0.w);
            b_dst[2] = make_uint2(pf.p1.x, pf.p1.y); b_dst[3] = make_uint2(pf.p1.z, pf.p1.w);
            b_dst[4] = make_uint2(pf.p2.x, pf.p2.y); b_dst[5] = make_uint2(pf.p2.z, pf.p2.w);
            b_dst[6] = make_uint2(pf.p3.x, pf.p3.y); b_dst[7] = make_uint2(pf.p3.z, pf.p3.w);
            sx_raw[0][r] = pf.ps.x;
            sx_raw[1][r] = pf.ps.y;
        }
        __syncthreads();

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ao = (w_m * 32 + im * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                const mmb_i8_frag_t a0 = mmb_i8_ld_frag(As + ao);
                const mmb_i8_frag_t a1 = mmb_i8_ld_frag(As + ao + 16);
                const int mb = w_m * 32 + im * 16;
                if constexpr (QT != 2) {
                    float2 dmf[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rowm = mb + MMB_I8_ACC_M(e, hi);
                        dmf[e] = __half22float2(__builtin_bit_cast(half2, sw_raw[ib][rowm]));
                    }
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        const int t = w_n * 64 + in * 16 + l16;
                        const int bo = t * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                        const mmb_i8_frag_t b0 = mmb_i8_ld_frag(Bs + bo);
                        const mmb_i8_frag_t b1 = mmb_i8_ld_frag(Bs + bo + 16);
                        mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                        mmb_i8_v8i c = mmb_i8_wmma(a0, b0, z);
                        c = mmb_i8_wmma(a1, b1, c);
                        const float2 dsB = __half22float2(__builtin_bit_cast(half2, sx_raw[ib][t]));
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float cf = (float) c[e];
                            acc[im][in][e] += dmf[e].x * dsB.x * cf;
                            acc[im][in][e] += dmf[e].y * dsB.y;
                        }
                    }
                } else {
                    float s0v[8], s1v[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rowm = mb + MMB_I8_ACC_M(e, hi);
                        s0v[e] = sw_f[2 * ib][rowm];
                        s1v[e] = sw_f[2 * ib + 1][rowm];
                    }
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        const int t = w_n * 64 + in * 16 + l16;
                        const int bo = t * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                        const mmb_i8_frag_t b0 = mmb_i8_ld_frag(Bs + bo);
                        const mmb_i8_frag_t b1 = mmb_i8_ld_frag(Bs + bo + 16);
                        mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                        const mmb_i8_v8i c0 = mmb_i8_wmma(a0, b0, z);
                        const mmb_i8_v8i c1 = mmb_i8_wmma(a1, b1, z);
                        const float dB = __uint_as_float(sx_raw[ib][t]);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc[im][in][e] += ((float) c0[e] * s0v[e]) * dB;
                            acc[im][in][e] += ((float) c1[e] * s1v[e]) * dB;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int t = n0 + w_n * 64 + in * 16 + l16;
        if (t < T) {
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int mb = m0 + w_m * 32 + im * 16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mb + MMB_I8_ACC_M(e, hi);
                    if (m < M) D[(size_t) t * ld_d + m] = acc[im][in][e];
                }
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(X); GGML_UNUSED(Sx); GGML_UNUSED(D);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

template <int QT>
static void mmb_dense_kquant_i8_launch_t(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                        const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const auto act = mmb_kquant_i8_activation<(QT != 2)>(ctx, src1, K, T, stream);
    const dim3 grid((M + 127) / 128, (T + 127) / 128);
    if (mmb_dbg()) {
        static unsigned cnt = 0;
        if (cnt++ < 8) fprintf(stderr, "MMB_KQUANT type=%s M=%d K=%d T=%d\n", ggml_type_name(src0->type), M, K, T);
    }
    mmb_kquant_exact_gemm_kernel<QT><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(src0->data), act.first, act.second, (float *) dst->data, M, K, T, M);
    CUDA_CHECK(cudaGetLastError());
}

static void mmb_dense_kquant_i8_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                       const ggml_tensor * src1, ggml_tensor * dst) {
    if (src0->type == GGML_TYPE_Q4_K)      mmb_dense_kquant_i8_launch_t<0>(ctx, src0, src1, dst);
    else if (src0->type == GGML_TYPE_Q4_K_STRIPS) mmb_dense_kquant_i8_launch_t<3>(ctx, src0, src1, dst);
    else if (src0->type == GGML_TYPE_Q5_K) mmb_dense_kquant_i8_launch_t<1>(ctx, src0, src1, dst);
    else                                   mmb_dense_kquant_i8_launch_t<2>(ctx, src0, src1, dst);
}
#endif // GGML_USE_HIP
#if defined(GGML_USE_HIP)
// Fused FFN activation + per-32 Q8_1 activation cache for the exact MMB down projections
// (dense q8_0/q5_0/iq4_nl/iq3_s, dense Q4_K/Q5_K/Q6_K and routed MXFP4/IQ4); RDNA3/RDNA4.  Reads the pre-activation up-GEMM output x,
// writes the SQR F32 output dst (same arithmetic as ffn_act_f32_kernel) and the int8 Q8_1 cache
// (same arithmetic as mmb_q80_quant_act_kernel) that the downstream matmul's mmb_q80_i8_activation
// will hit.
template <bool DS4>
__launch_bounds__(256)
__global__ void mmb_ffn_act_q8_1_kernel(const float * __restrict__ x, const float scale, const float softcap,
        float * __restrict__ dst, uint8_t * __restrict__ Y, uint2 * __restrict__ S, int rows, int K,
        const bool write_dst) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = (int) blockIdx.y * 8 + warp;
    if (row >= rows) return;
    const int kb64 = (int) blockIdx.x;
    const size_t base = (size_t) row * (size_t) K + (size_t) kb64 * 64u;
    const size_t i0 = base + (size_t) lane;
    const size_t i1 = base + 32u + (size_t) lane;

    const float v0 = tanhf(scale * x[i0]) * softcap;
    const float r0 = fmaxf(v0, 0.0f);
    float xi0 = r0 * r0;
    const float v1 = tanhf(scale * x[i1]) * softcap;
    const float r1 = fmaxf(v1, 0.0f);
    float xi1 = r1 * r1;
    asm volatile("" : "+v"(xi0));
    asm volatile("" : "+v"(xi1));
    if (write_dst) {
        dst[i0] = xi0;
        dst[i1] = xi1;
    }

    float amax0 = fabsf(xi0);
    float amax1 = fabsf(xi1);
    amax0 = fmaxf(amax0, __shfl_xor(amax0, 16, 32));
    amax0 = fmaxf(amax0, __shfl_xor(amax0,  8, 32));
    amax0 = fmaxf(amax0, __shfl_xor(amax0,  4, 32));
    amax0 = fmaxf(amax0, __shfl_xor(amax0,  2, 32));
    amax0 = fmaxf(amax0, __shfl_xor(amax0,  1, 32));
    amax1 = fmaxf(amax1, __shfl_xor(amax1, 16, 32));
    amax1 = fmaxf(amax1, __shfl_xor(amax1,  8, 32));
    amax1 = fmaxf(amax1, __shfl_xor(amax1,  4, 32));
    amax1 = fmaxf(amax1, __shfl_xor(amax1,  2, 32));
    amax1 = fmaxf(amax1, __shfl_xor(amax1,  1, 32));

    const bool ok0 = (amax0 >= 127.0f * FLT_MIN);
    const bool ok1 = (amax1 >= 127.0f * FLT_MIN);
    const float dinv0 = ok0 ? (127.0f / amax0) : 0.0f;
    const float dinv1 = ok1 ? (127.0f / amax1) : 0.0f;
    const float d0 = ok0 ? (1.0f / dinv0) : 0.0f;
    const float d1 = ok1 ? (1.0f / dinv1) : 0.0f;
    const int8_t q0 = (int8_t) roundf(xi0 * dinv0);
    const int8_t q1 = (int8_t) roundf(xi1 * dinv1);
    Y[i0] = (uint8_t) q0;
    Y[i1] = (uint8_t) q1;
    uint2 v;
    if constexpr (DS4) {
        int sum0 = (int) q0;
        int sum1 = (int) q1;
        sum0 += __shfl_xor(sum0, 16, 32); sum0 += __shfl_xor(sum0,  8, 32);
        sum0 += __shfl_xor(sum0,  4, 32); sum0 += __shfl_xor(sum0,  2, 32); sum0 += __shfl_xor(sum0,  1, 32);
        sum1 += __shfl_xor(sum1, 16, 32); sum1 += __shfl_xor(sum1,  8, 32);
        sum1 += __shfl_xor(sum1,  4, 32); sum1 += __shfl_xor(sum1,  2, 32); sum1 += __shfl_xor(sum1,  1, 32);
        v.x = __builtin_bit_cast(uint32_t, make_half2(d0, d0 * (float) sum0));
        v.y = __builtin_bit_cast(uint32_t, make_half2(d1, d1 * (float) sum1));
    } else {
        v.x = __float_as_uint(d0);
        v.y = __float_as_uint(d1);
    }
    if (lane == 0) {
        S[(size_t) kb64 * (size_t) rows + row] = v;
    }
}

bool mmb_ffn_act_q8_1_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const float scale,
        const float softcap, ggml_tensor * dst, const ggml_tensor * mm, const bool write_dst) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMB_FFN_ACT_Q8_1"); return e == nullptr || atoi(e) != 0; }();
    if (!on || !x || !dst || !mm) return false;
    const int dev = mmb_fp8_resolve_device(ctx.device);
    if (dev < 0) return false;
    {
        const int cc = ggml_cuda_info().devices[dev].cc;
        if (!(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) return false;   // gfx11/gfx12 only
    }
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) return false;
    if (mm->op != GGML_OP_MUL_MAT && mm->op != GGML_OP_MUL_MAT_ID) return false;
    const ggml_tensor * a = mm->src[1];
    if (!a || a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a)) return false;
    const int64_t k = ggml_nelements(dst);
    if (ggml_nelements(x) != k || ggml_nelements(a) != k) return false;
    if (a->data == nullptr || dst->data == nullptr || a->data != dst->data) return false;
    const int64_t K64 = a->ne[0];
    if (K64 <= 0 || (K64 % 64) != 0) return false;
    const int64_t rows64 = k / K64;
    if (rows64 <= 0 || rows64 > INT_MAX) return false;
    const int K = (int) K64;
    const int rows = (int) rows64;
    bool use = false;
    bool ds4 = false;
    mmb_act_kind kind = MMB_ACT_Q8_1_PER32;
    if (mm->op == GGML_OP_MUL_MAT) {
        if (mmb_q80_i8_supported_mm(mm->src[0], a, mm, ctx.device)
                || mmb_iq4nl_i8_supported_mm(mm->src[0], a, mm, ctx.device)
                || mmb_q50_i8_supported_mm(mm->src[0], a, mm, ctx.device)
                || mmb_iq3s_i8_supported_mm(mm->src[0], a, mm, ctx.device)) {
            use = true;
            kind = MMB_ACT_Q8_1_PER32;
        } else if (mmb_kquant_i8_supported_mm(mm->src[0], a, mm, ctx.device)) {
            use = true;
            if (mm->src[0]->type == GGML_TYPE_Q6_K) {
                kind = MMB_ACT_Q8_1_D4;
                ds4 = false;
            } else {
                kind = MMB_ACT_Q8_1_DS4;
                ds4 = true;
            }
        }
    } else {
        use = ggml_cuda_mmb_supported_mmid(mm->src[0], a, mm->src[2], mm);
        kind = MMB_ACT_Q8_1_PER32;
    }
    if (!use) return false;
    const ggml_tensor * root = mmb_fp8_act_root(a);
    const size_t src1_bytes = (size_t) k * sizeof(float);
    const size_t x_bytes = (size_t) k;
    const size_t scale_off = (x_bytes + 255u) & ~(size_t) 255u;
    const size_t n_pairs = (size_t) (K >> 6) * (size_t) rows;
    const size_t total_bytes = scale_off + n_pairs * sizeof(uint2);
    const mmb_fp8_act_slot slot = mmb_fp8_act_acquire(
        ctx, root, a->data, src1_bytes, K, rows, kind, scale_off, total_bytes);
    uint8_t * Y = slot.base;
    uint2 * S = reinterpret_cast<uint2 *>(slot.base + slot.scale_off);
    cudaStream_t stream = ctx.stream();
    const dim3 grid(K >> 6, (rows + 7) / 8);
    if (ds4) {
        mmb_ffn_act_q8_1_kernel<true><<<grid, 256, 0, stream>>>((const float *) x->data, scale, softcap,
            (float *) dst->data, Y, S, rows, K, write_dst);
    } else {
        mmb_ffn_act_q8_1_kernel<false><<<grid, 256, 0, stream>>>((const float *) x->data, scale, softcap,
            (float *) dst->data, Y, S, rows, K, write_dst);
    }
    CUDA_CHECK(cudaGetLastError());
    if (!slot.hit) {
        mmb_fp8_act_commit(ctx, root, a->data, src1_bytes, K, rows, kind, slot);
    }
    return true;
}

// WIP STEP 6 bit 0: activation + per-32 Q8_1 quantiser as ONE kernel writing the Q8_1 cache into
// the persistent cross-split buffer (Y at offset 0, float2 scales after align256(rows*K)); the F32
// activation is not materialised.  Bit-identical to ffn_act_f32_kernel followed by
// mmb_q80_quant_act_kernel.  Publishes the layout for mmb_q80_i8_activation in the next split.
static bool mmb_ffn_act_q8_1_xsplit_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * x,
        const float scale, const float softcap, ggml_tensor * dst) {
    if (!x || !dst || x->data == nullptr || dst->data == nullptr) return false;
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) return false;
    const int64_t k = ggml_nelements(dst);
    if (k <= 0 || ggml_nelements(x) != k) return false;
    const int64_t K64 = dst->ne[0];
    if (K64 <= 0 || (K64 % 64) != 0 || K64 > INT_MAX) return false;
    const int64_t rows64 = k / K64;
    if (rows64 <= 0 || rows64 > INT_MAX) return false;
    const int K = (int) K64;
    const int rows = (int) rows64;
    const size_t x_bytes = (size_t) rows * (size_t) K;
    const size_t scale_off = (x_bytes + 255u) & ~(size_t) 255u;
    const size_t n_pairs = (size_t) (K >> 6) * (size_t) rows;
    const size_t total_bytes = scale_off + n_pairs * sizeof(float2);

    uint8_t * base = mmb_step6_q8_acquire_buf(ctx, total_bytes);
    if (base == nullptr) return false;
    uint8_t * Y = base;
    float2 *  S = reinterpret_cast<float2 *>(base + scale_off);
    cudaStream_t stream = ctx.stream();
    const dim3 grid(K >> 6, (rows + 7) / 8);
    mmb_ffn_act_q8_1_kernel<false><<<grid, 256, 0, stream>>>((const float *) x->data, scale, softcap,
        nullptr, Y, (uint2 *) S, rows, K, /*write_dst=*/false);
    CUDA_CHECK(cudaGetLastError());

    const ggml_tensor * root = mmb_fp8_act_root(dst);
    const size_t data_bytes = (size_t) rows * (size_t) K * sizeof(float);
    {
        std::lock_guard<std::mutex> lk(g_mmb_step6_mtx);
        for (auto & e : g_mmb_step6_q8) {
            if (e.ctx == &ctx && e.root == root && e.data == dst->data && e.data_bytes == data_bytes &&
                    e.K == K && e.T == rows) {
                e.Y = Y;
                e.S = S;
                if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
                    g_mmb_step6_producers[ctx.device].fetch_add(1, std::memory_order_relaxed);
                    g_mmb_step6_bytes[ctx.device].fetch_add((uint64_t) total_bytes, std::memory_order_relaxed);
                }
                return true;
            }
        }
        g_mmb_step6_q8.push_back({ &ctx, root, dst->data, data_bytes, K, rows, Y, S });
    }
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        g_mmb_step6_producers[ctx.device].fetch_add(1, std::memory_order_relaxed);
        g_mmb_step6_bytes[ctx.device].fetch_add((uint64_t) total_bytes, std::memory_order_relaxed);
    }
    return true;
}
#endif // GGML_USE_HIP

static_assert(sizeof(block_iq4_nl) == 18 && offsetof(block_iq4_nl, d) == 0 && offsetof(block_iq4_nl, qs) == 2,
              "block_iq4_nl layout must be 2B half d + 16B packed nibbles qs");

#if defined(RDNA4) || defined(RDNA3)
// Map 4 packed nibbles (lo or hi) through kvalues_iq4nl[16] to 4 signed int8 bytes via 3x v_perm_b32.
static __device__ __forceinline__ uint32_t mmb_iq4nl_i4(
        const uint32_t q4, const bool hi_nib,
        const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    const uint32_t q    = hi_nib ? (q4 >> 4) : q4;
    const uint32_t q7   = q & 0x07070707u;
    const uint32_t v_lo = __builtin_amdgcn_perm(t1, t0, q7);
    const uint32_t v_hi = __builtin_amdgcn_perm(t3, t2, q7);
    const uint32_t mask = 0x03020100u | ((q & 0x08080808u) >> 1);
    return __builtin_amdgcn_perm(v_hi, v_lo, mask);
}
#endif

// Exact per-32 Q8_1 x IQ4_NL RDNA4 INT8-WMMA dense GEMM (BK=64 = 2 block_iq4_nl = 36B = 9 u32/row, LD=72).
// Parameterized for <128, 128> (NT=256, 8 waves, 2x4 tiles/wave) and <64, 64> (NT=128, 4 waves, 2x2 tiles/wave)
// so both large dense layers and tall-M / narrow-M shapes (e.g. M <= 384 HC down|inject) saturate all CUs.
template <int BM, int BN>
__launch_bounds__(BM + BN, 2)
__global__ void mmb_iq4nl_exact_gemm_kernel(
        const uint32_t * __restrict__ W_u32,
        const uint8_t  * __restrict__ X,
        const float2   * __restrict__ Sx,
        float          * __restrict__ D,
        int M, int K, int T, int ld_d) {
#if defined(RDNA4) || defined(RDNA3)
    static_assert((BM == 128 && BN == 128) || (BM == 64 && BN == 64), "supported IQ4_NL exact tile geometries");
    constexpr int BK = 64, LD = BK + 8;
    constexpr int WN_COLS = BN / 2;
    constexpr int TN = WN_COLS / 16; // 4 for BN=128, 2 for BN=64
    constexpr uint32_t T0 = 0xBFAD9881u; // {-127, -104, -83, -65}
    constexpr uint32_t T1 = 0xF6EADDCFu; // { -49,  -35, -22, -10}
    constexpr uint32_t T2 = 0x26190D01u; // {   1,   13,  25,  38}
    constexpr uint32_t T3 = 0x71594535u; // {  53,   69,  89, 113}

    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint8_t As[BM * LD], Bs[BN * LD];
    __shared__ float sw_s[2][BM], sx_s[2][BN];

    const bool is_w = (tid < BM);
    const int r = is_w ? tid : (tid - BM);
    const int row_m = m0 + r;
    const int row_t = n0 + r;
    const bool valid = is_w ? (row_m < M) : (row_t < T);
    const int nb64 = K >> 6;
    const size_t w_row_u32 = (size_t) row_m * (size_t) nb64 * 9u;
    const size_t x_row_off = (size_t) row_t * (size_t) K;

    v8f acc[2][TN];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    mmb_u32x4_a4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0}, p2 = {0, 0, 0, 0}, p3 = {0, 0, 0, 0};
    uint32_t p4 = 0, p5 = 0;
    if (valid) {
        if (is_w) {
            const uint32_t * wp = W_u32 + w_row_u32;
            p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
            p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
            p4 = wp[8];
        } else {
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off);
            const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            p0 = {x0.x, x0.y, x0.z, x0.w};
            p1 = {x1.x, x1.y, x1.z, x1.w};
            p2 = {x2.x, x2.y, x2.z, x2.w};
            p3 = {x3.x, x3.y, x3.z, x3.w};
            const float2 sc = Sx[row_t];
            p4 = __float_as_uint(sc.x);
            p5 = __float_as_uint(sc.y);
        }
    }

    for (int kb = 0; kb < nb64; ++kb) {
        if (is_w) {
            sw_s[0][r] = __half2float(__ushort_as_half((unsigned short) (p0[0] & 0xFFFFu)));
            sw_s[1][r] = __half2float(__ushort_as_half((unsigned short) (p1[0] >> 16)));
            const uint32_t q00 = (p0[0] >> 16) | (p0[1] << 16);
            const uint32_t q01 = (p0[1] >> 16) | (p0[2] << 16);
            const uint32_t q02 = (p0[2] >> 16) | (p0[3] << 16);
            const uint32_t q03 = (p0[3] >> 16) | (p1[0] << 16);
            uint2 * a_dst = reinterpret_cast<uint2 *>(As + r * LD);
            a_dst[0] = make_uint2(mmb_iq4nl_i4(q00, false, T0, T1, T2, T3), mmb_iq4nl_i4(q01, false, T0, T1, T2, T3));
            a_dst[1] = make_uint2(mmb_iq4nl_i4(q02, false, T0, T1, T2, T3), mmb_iq4nl_i4(q03, false, T0, T1, T2, T3));
            a_dst[2] = make_uint2(mmb_iq4nl_i4(q00, true,  T0, T1, T2, T3), mmb_iq4nl_i4(q01, true,  T0, T1, T2, T3));
            a_dst[3] = make_uint2(mmb_iq4nl_i4(q02, true,  T0, T1, T2, T3), mmb_iq4nl_i4(q03, true,  T0, T1, T2, T3));
            a_dst[4] = make_uint2(mmb_iq4nl_i4(p1[1], false, T0, T1, T2, T3), mmb_iq4nl_i4(p1[2], false, T0, T1, T2, T3));
            a_dst[5] = make_uint2(mmb_iq4nl_i4(p1[3], false, T0, T1, T2, T3), mmb_iq4nl_i4(p4,    false, T0, T1, T2, T3));
            a_dst[6] = make_uint2(mmb_iq4nl_i4(p1[1], true,  T0, T1, T2, T3), mmb_iq4nl_i4(p1[2], true,  T0, T1, T2, T3));
            a_dst[7] = make_uint2(mmb_iq4nl_i4(p1[3], true,  T0, T1, T2, T3), mmb_iq4nl_i4(p4,    true,  T0, T1, T2, T3));
        } else {
            sx_s[0][r] = __uint_as_float(p4);
            sx_s[1][r] = __uint_as_float(p5);
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r * LD);
            b_dst[0] = make_uint2(p0[0], p0[1]);
            b_dst[1] = make_uint2(p0[2], p0[3]);
            b_dst[2] = make_uint2(p1[0], p1[1]);
            b_dst[3] = make_uint2(p1[2], p1[3]);
            b_dst[4] = make_uint2(p2[0], p2[1]);
            b_dst[5] = make_uint2(p2[2], p2[3]);
            b_dst[6] = make_uint2(p3[0], p3[1]);
            b_dst[7] = make_uint2(p3[2], p3[3]);
        }
        __syncthreads();

        if (kb + 1 < nb64 && valid) {
            const int kb_next = kb + 1;
            if (is_w) {
                const uint32_t * wp = W_u32 + w_row_u32 + (size_t) kb_next * 9u;
                p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
                p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
                p4 = wp[8];
            } else {
                const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off + (size_t) kb_next * 64u);
                const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                p0 = {x0.x, x0.y, x0.z, x0.w};
                p1 = {x1.x, x1.y, x1.z, x1.w};
                p2 = {x2.x, x2.y, x2.z, x2.w};
                p3 = {x3.x, x3.y, x3.z, x3.w};
                const float2 sc = Sx[(size_t) kb_next * T + row_t];
                p4 = __float_as_uint(sc.x);
                p5 = __float_as_uint(sc.y);
            }
        }

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            float dBv[TN];
            mmb_i8_frag_t b0[TN], b1[TN];
#pragma unroll
            for (int in = 0; in < TN; ++in) {
                dBv[in] = sx_s[ib][w_n * WN_COLS + in * 16 + l16];
                const int bo = (w_n * WN_COLS + in * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                b0[in] = mmb_i8_ld_frag(Bs + bo);
                b1[in] = mmb_i8_ld_frag(Bs + bo + 16);
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ao = (w_m * 32 + im * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                const mmb_i8_frag_t a0 = mmb_i8_ld_frag(As + ao);
                const mmb_i8_frag_t a1 = mmb_i8_ld_frag(As + ao + 16);
                mmb_i8_v8i c[TN];
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                    c[in] = mmb_i8_wmma(a0, b0[in], z);
                }
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    c[in] = mmb_i8_wmma(a1, b1[in], c[in]);
                }
                float dA[8];
                mmb_i8_load_dA(sw_s[ib], w_m * 32 + im * 16, hi, dA);
#pragma unroll
                for (int in = 0; in < TN; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[im][in][e] = fmaf((float) c[in][e] * dA[e], dBv[in], acc[im][in][e]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < TN; ++in) {
        const int t = n0 + w_n * WN_COLS + in * 16 + l16;
        if (t < T) {
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int mb = m0 + w_m * 32 + im * 16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mb + MMB_I8_ACC_M(e, hi);
                    if (m < M) {
                        D[(size_t) t * ld_d + m] = acc[im][in][e];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(W_u32); GGML_UNUSED(X); GGML_UNUSED(Sx); GGML_UNUSED(D);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

// Fused gate+up+SwiGLU exact per-32 Q8_1 x IQ4_NL INT8-WMMA (BM=64, BN=128, BK=64, LD=72, NT=256).
__launch_bounds__(256, 2)
__global__ void mmb_iq4nl_exact_glu_kernel(
        const uint32_t * __restrict__ Wg_u32,
        const uint32_t * __restrict__ Wu_u32,
        const uint8_t  * __restrict__ X,
        const float2   * __restrict__ Sx,
        float          * __restrict__ D_glu,
        int M, int K, int T, int ld_d) {
#if defined(RDNA4) || defined(RDNA3)
    constexpr int BM = 64, BN = 128, BK = 64, LD = BK + 8;
    constexpr uint32_t T0 = 0xBFAD9881u;
    constexpr uint32_t T1 = 0xF6EADDCFu;
    constexpr uint32_t T2 = 0x26190D01u;
    constexpr uint32_t T3 = 0x71594535u;

    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint8_t As_g[BM * LD], As_u[BM * LD], Bs[BN * LD];
    __shared__ float swg_s[2][BM], swu_s[2][BM], sx_s[2][BN];

    const bool is_x  = (tid >= 128);
    const bool is_up = (!is_x && tid >= 64);
    const int r_w = tid & 63;
    const int r_t = tid - 128;
    const int row_m = m0 + r_w;
    const int row_t = n0 + r_t;
    const bool valid = is_x ? (row_t < T) : (row_m < M);
    const int nb64 = K >> 6;
    const uint32_t * W_base = is_up ? Wu_u32 : Wg_u32;
    const size_t w_row_u32 = (size_t) row_m * (size_t) nb64 * 9u;
    const size_t x_row_off = (size_t) row_t * (size_t) K;

    v8f acc_g[4], acc_u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc_g[j] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_u[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    mmb_u32x4_a4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0}, p2 = {0, 0, 0, 0}, p3 = {0, 0, 0, 0};
    uint32_t p4 = 0, p5 = 0;
    if (valid) {
        if (!is_x) {
            const uint32_t * wp = W_base + w_row_u32;
            p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
            p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
            p4 = wp[8];
        } else {
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off);
            const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            p0 = {x0.x, x0.y, x0.z, x0.w};
            p1 = {x1.x, x1.y, x1.z, x1.w};
            p2 = {x2.x, x2.y, x2.z, x2.w};
            p3 = {x3.x, x3.y, x3.z, x3.w};
            const float2 sc = Sx[row_t];
            p4 = __float_as_uint(sc.x);
            p5 = __float_as_uint(sc.y);
        }
    }

    for (int kb = 0; kb < nb64; ++kb) {
        if (!is_x) {
            float * sw_dst0 = is_up ? swu_s[0] : swg_s[0];
            float * sw_dst1 = is_up ? swu_s[1] : swg_s[1];
            sw_dst0[r_w] = __half2float(__ushort_as_half((unsigned short) (p0[0] & 0xFFFFu)));
            sw_dst1[r_w] = __half2float(__ushort_as_half((unsigned short) (p1[0] >> 16)));
            const uint32_t q00 = (p0[0] >> 16) | (p0[1] << 16);
            const uint32_t q01 = (p0[1] >> 16) | (p0[2] << 16);
            const uint32_t q02 = (p0[2] >> 16) | (p0[3] << 16);
            const uint32_t q03 = (p0[3] >> 16) | (p1[0] << 16);
            uint2 * a_dst = reinterpret_cast<uint2 *>((is_up ? As_u : As_g) + r_w * LD);
            a_dst[0] = make_uint2(mmb_iq4nl_i4(q00, false, T0, T1, T2, T3), mmb_iq4nl_i4(q01, false, T0, T1, T2, T3));
            a_dst[1] = make_uint2(mmb_iq4nl_i4(q02, false, T0, T1, T2, T3), mmb_iq4nl_i4(q03, false, T0, T1, T2, T3));
            a_dst[2] = make_uint2(mmb_iq4nl_i4(q00, true,  T0, T1, T2, T3), mmb_iq4nl_i4(q01, true,  T0, T1, T2, T3));
            a_dst[3] = make_uint2(mmb_iq4nl_i4(q02, true,  T0, T1, T2, T3), mmb_iq4nl_i4(q03, true,  T0, T1, T2, T3));
            a_dst[4] = make_uint2(mmb_iq4nl_i4(p1[1], false, T0, T1, T2, T3), mmb_iq4nl_i4(p1[2], false, T0, T1, T2, T3));
            a_dst[5] = make_uint2(mmb_iq4nl_i4(p1[3], false, T0, T1, T2, T3), mmb_iq4nl_i4(p4,    false, T0, T1, T2, T3));
            a_dst[6] = make_uint2(mmb_iq4nl_i4(p1[1], true,  T0, T1, T2, T3), mmb_iq4nl_i4(p1[2], true,  T0, T1, T2, T3));
            a_dst[7] = make_uint2(mmb_iq4nl_i4(p1[3], true,  T0, T1, T2, T3), mmb_iq4nl_i4(p4,    true,  T0, T1, T2, T3));
        } else {
            sx_s[0][r_t] = __uint_as_float(p4);
            sx_s[1][r_t] = __uint_as_float(p5);
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r_t * LD);
            b_dst[0] = make_uint2(p0[0], p0[1]);
            b_dst[1] = make_uint2(p0[2], p0[3]);
            b_dst[2] = make_uint2(p1[0], p1[1]);
            b_dst[3] = make_uint2(p1[2], p1[3]);
            b_dst[4] = make_uint2(p2[0], p2[1]);
            b_dst[5] = make_uint2(p2[2], p2[3]);
            b_dst[6] = make_uint2(p3[0], p3[1]);
            b_dst[7] = make_uint2(p3[2], p3[3]);
        }
        __syncthreads();

        if (kb + 1 < nb64 && valid) {
            const int kb_next = kb + 1;
            if (!is_x) {
                const uint32_t * wp = W_base + w_row_u32 + (size_t) kb_next * 9u;
                p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
                p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
                p4 = wp[8];
            } else {
                const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off + (size_t) kb_next * 64u);
                const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                p0 = {x0.x, x0.y, x0.z, x0.w};
                p1 = {x1.x, x1.y, x1.z, x1.w};
                p2 = {x2.x, x2.y, x2.z, x2.w};
                p3 = {x3.x, x3.y, x3.z, x3.w};
                const float2 sc = Sx[(size_t) kb_next * T + row_t];
                p4 = __float_as_uint(sc.x);
                p5 = __float_as_uint(sc.y);
            }
        }

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            const int ro = (w_m * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
            mmb_i8_v8i cg[4], cu[4];
            {
                const mmb_i8_frag_t ag = mmb_i8_ld_frag(As_g + ro);
                const mmb_i8_frag_t au = mmb_i8_ld_frag(As_u + ro);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const mmb_i8_frag_t b = mmb_i8_ld_frag(Bs + (w_n * 64 + in * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi));
                    mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                    cg[in] = mmb_i8_wmma(ag, b, z);
                    cu[in] = mmb_i8_wmma(au, b, z);
                }
            }
            {
                const mmb_i8_frag_t ag = mmb_i8_ld_frag(As_g + ro + 16);
                const mmb_i8_frag_t au = mmb_i8_ld_frag(As_u + ro + 16);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const mmb_i8_frag_t b = mmb_i8_ld_frag(Bs + (w_n * 64 + in * 16 + l16) * LD + k_off + 16 + MMB_I8_FRAG_OFFSET(hi));
                    cg[in] = mmb_i8_wmma(ag, b, cg[in]);
                    cu[in] = mmb_i8_wmma(au, b, cu[in]);
                }
            }
            const float dBv[4] = {
                sx_s[ib][w_n * 64 + 0  + l16], sx_s[ib][w_n * 64 + 16 + l16],
                sx_s[ib][w_n * 64 + 32 + l16], sx_s[ib][w_n * 64 + 48 + l16]
            };
            {
                float dg[8];
                mmb_i8_load_dA(swg_s[ib], w_m * 16, hi, dg);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc_g[in][e] = fmaf((float) cg[in][e] * dg[e], dBv[in], acc_g[in][e]);
                    }
                }
            }
            {
                float du[8];
                mmb_i8_load_dA(swu_s[ib], w_m * 16, hi, du);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc_u[in][e] = fmaf((float) cu[in][e] * du[e], dBv[in], acc_u[in][e]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int t = n0 + w_n * 64 + in * 16 + l16;
        if (t < T) {
            const int mb = m0 + w_m * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + MMB_I8_ACC_M(e, hi);
                if (m < M) {
                    D_glu[(size_t) t * ld_d + m] = acc_u[in][e] * ggml_cuda_op_silu_single(acc_g[in][e]);
                }
            }
        }
    }
#else
    GGML_UNUSED(Wg_u32); GGML_UNUSED(Wu_u32); GGML_UNUSED(X); GGML_UNUSED(Sx); GGML_UNUSED(D_glu);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

static void mmb_dense_iq4nl_i8_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                      const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ctx.device >= 0 && ctx.device < ggml_cuda_info().device_count &&
                (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
                 GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)));
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const auto act = mmb_q80_i8_activation(ctx, src1, K, T, stream);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int wg128 = ((M + 127) / 128) * ((T + 127) / 128);
    if (M >= 128 && wg128 >= nsm * 2) {
        const dim3 grid((M + 127) / 128, (T + 127) / 128);
        if (ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_iq4nl_census[ctx.device].dense_128.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_iq4nl_exact_gemm_kernel<128, 128><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t *>(src0->data), act.first, act.second, (float *) dst->data, M, K, T, M);
    } else {
        const dim3 grid((M + 63) / 64, (T + 63) / 64);
        if (ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_iq4nl_census[ctx.device].dense_64.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_iq4nl_exact_gemm_kernel<64, 64><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint32_t *>(src0->data), act.first, act.second, (float *) dst->data, M, K, T, M);
    }
    CUDA_CHECK(cudaGetLastError());
}

static_assert(sizeof(block_q5_0) == 22 && offsetof(block_q5_0, d) == 0 &&
              offsetof(block_q5_0, qh) == 2 && offsetof(block_q5_0, qs) == 6,
              "block_q5_0 layout must be 2B half d + 4B qh + 16B qs");

#if defined(RDNA4) || defined(RDNA3)
// Unpack 4 packed Q5_0 nibbles (lo or hi) + 4 high bits (hb4 in bits 0..3) into 4 exact signed int8 in [-16, +15].
// For u = nib | (bit << 4): u - 16 equals nib (when bit==1) or nib | 0xF0 (when bit==0).
static __device__ __forceinline__ uint32_t mmb_q50_i4(const uint32_t q4, const bool hi_nib, const uint32_t hb4) {
    const uint32_t nib = (hi_nib ? (q4 >> 4) : q4) & 0x0F0F0F0Fu;
    const uint32_t b = ((hb4 & 1u) << 4) | ((hb4 & 2u) << 11) | ((hb4 & 4u) << 18) | ((hb4 & 8u) << 25);
    return nib | (((~b) & 0x10101010u) * 0xFu);
}
#endif

// Exact per-32 Q8_1 x Q5_0 RDNA4 INT8-WMMA dense GEMM (BK=64 = 2 block_q5_0 = 44B = 11 u32/row, LD=72).
// Parameterized for <128, 128> (NT=256) and <64, 64> (NT=128) for narrow/tall-M saturation.
template <int BM, int BN>
__launch_bounds__(BM + BN, 2)
__global__ void mmb_q50_exact_gemm_kernel(
        const uint32_t * __restrict__ W_u32,
        const uint8_t  * __restrict__ X,
        const float2   * __restrict__ Sx,
        float          * __restrict__ D,
        int M, int K, int T, int ld_d) {
#if defined(RDNA4) || defined(RDNA3)
    static_assert((BM == 128 && BN == 128) || (BM == 64 && BN == 64), "supported Q5_0 exact tile geometries");
    constexpr int BK = 64, LD = BK + 8;
    constexpr int WN_COLS = BN / 2;
    constexpr int TN = WN_COLS / 16;

    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint8_t As[BM * LD], Bs[BN * LD];
    __shared__ float sw_s[2][BM], sx_s[2][BN];

    const bool is_w = (tid < BM);
    const int r = is_w ? tid : (tid - BM);
    const int row_m = m0 + r;
    const int row_t = n0 + r;
    const bool valid = is_w ? (row_m < M) : (row_t < T);
    const int nb64 = K >> 6;
    const size_t w_row_u32 = (size_t) row_m * (size_t) nb64 * 11u;
    const size_t x_row_off = (size_t) row_t * (size_t) K;

    v8f acc[2][TN];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    mmb_u32x4_a4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0}, p2 = {0, 0, 0, 0}, p3 = {0, 0, 0, 0};
    uint32_t p4 = 0, p5 = 0;
    if (valid) {
        if (is_w) {
            const uint32_t * wp = W_u32 + w_row_u32;
            p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
            p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
            p2 = {wp[8], wp[9], wp[10], 0u};
        } else {
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off);
            const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            p0 = {x0.x, x0.y, x0.z, x0.w};
            p1 = {x1.x, x1.y, x1.z, x1.w};
            p2 = {x2.x, x2.y, x2.z, x2.w};
            p3 = {x3.x, x3.y, x3.z, x3.w};
            const float2 sc = Sx[row_t];
            p4 = __float_as_uint(sc.x);
            p5 = __float_as_uint(sc.y);
        }
    }

    for (int kb = 0; kb < nb64; ++kb) {
        if (is_w) {
            sw_s[0][r] = __half2float(__ushort_as_half((unsigned short) (p0[0] & 0xFFFFu)));
            sw_s[1][r] = __half2float(__ushort_as_half((unsigned short) (p1[1] >> 16)));
            const uint32_t qh0 = (p0[0] >> 16) | (p0[1] << 16);
            const uint32_t q00 = (p0[1] >> 16) | (p0[2] << 16);
            const uint32_t q01 = (p0[2] >> 16) | (p0[3] << 16);
            const uint32_t q02 = (p0[3] >> 16) | (p1[0] << 16);
            const uint32_t q03 = (p1[0] >> 16) | (p1[1] << 16);
            const uint32_t qh1 = p1[2];
            uint2 * a_dst = reinterpret_cast<uint2 *>(As + r * LD);
            a_dst[0] = make_uint2(mmb_q50_i4(q00, false, qh0),        mmb_q50_i4(q01, false, qh0 >> 4));
            a_dst[1] = make_uint2(mmb_q50_i4(q02, false, qh0 >> 8),   mmb_q50_i4(q03, false, qh0 >> 12));
            a_dst[2] = make_uint2(mmb_q50_i4(q00, true,  qh0 >> 16),  mmb_q50_i4(q01, true,  qh0 >> 20));
            a_dst[3] = make_uint2(mmb_q50_i4(q02, true,  qh0 >> 24),  mmb_q50_i4(q03, true,  qh0 >> 28));
            a_dst[4] = make_uint2(mmb_q50_i4(p1[3], false, qh1),      mmb_q50_i4(p2[0], false, qh1 >> 4));
            a_dst[5] = make_uint2(mmb_q50_i4(p2[1], false, qh1 >> 8), mmb_q50_i4(p2[2], false, qh1 >> 12));
            a_dst[6] = make_uint2(mmb_q50_i4(p1[3], true,  qh1 >> 16),mmb_q50_i4(p2[0], true,  qh1 >> 20));
            a_dst[7] = make_uint2(mmb_q50_i4(p2[1], true,  qh1 >> 24),mmb_q50_i4(p2[2], true,  qh1 >> 28));
        } else {
            sx_s[0][r] = __uint_as_float(p4);
            sx_s[1][r] = __uint_as_float(p5);
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r * LD);
            b_dst[0] = make_uint2(p0[0], p0[1]);
            b_dst[1] = make_uint2(p0[2], p0[3]);
            b_dst[2] = make_uint2(p1[0], p1[1]);
            b_dst[3] = make_uint2(p1[2], p1[3]);
            b_dst[4] = make_uint2(p2[0], p2[1]);
            b_dst[5] = make_uint2(p2[2], p2[3]);
            b_dst[6] = make_uint2(p3[0], p3[1]);
            b_dst[7] = make_uint2(p3[2], p3[3]);
        }
        __syncthreads();

        if (kb + 1 < nb64 && valid) {
            const int kb_next = kb + 1;
            if (is_w) {
                const uint32_t * wp = W_u32 + w_row_u32 + (size_t) kb_next * 11u;
                p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
                p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
                p2 = {wp[8], wp[9], wp[10], 0u};
            } else {
                const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off + (size_t) kb_next * 64u);
                const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                p0 = {x0.x, x0.y, x0.z, x0.w};
                p1 = {x1.x, x1.y, x1.z, x1.w};
                p2 = {x2.x, x2.y, x2.z, x2.w};
                p3 = {x3.x, x3.y, x3.z, x3.w};
                const float2 sc = Sx[(size_t) kb_next * T + row_t];
                p4 = __float_as_uint(sc.x);
                p5 = __float_as_uint(sc.y);
            }
        }

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            float dBv[TN];
            mmb_i8_frag_t b0[TN], b1[TN];
#pragma unroll
            for (int in = 0; in < TN; ++in) {
                dBv[in] = sx_s[ib][w_n * WN_COLS + in * 16 + l16];
                const int bo = (w_n * WN_COLS + in * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                b0[in] = mmb_i8_ld_frag(Bs + bo);
                b1[in] = mmb_i8_ld_frag(Bs + bo + 16);
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ao = (w_m * 32 + im * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                const mmb_i8_frag_t a0 = mmb_i8_ld_frag(As + ao);
                const mmb_i8_frag_t a1 = mmb_i8_ld_frag(As + ao + 16);
                mmb_i8_v8i c[TN];
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                    c[in] = mmb_i8_wmma(a0, b0[in], z);
                }
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    c[in] = mmb_i8_wmma(a1, b1[in], c[in]);
                }
                float dA[8];
                mmb_i8_load_dA(sw_s[ib], w_m * 32 + im * 16, hi, dA);
#pragma unroll
                for (int in = 0; in < TN; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[im][in][e] = fmaf((float) c[in][e] * dA[e], dBv[in], acc[im][in][e]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < TN; ++in) {
        const int t = n0 + w_n * WN_COLS + in * 16 + l16;
        if (t < T) {
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int mb = m0 + w_m * 32 + im * 16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mb + MMB_I8_ACC_M(e, hi);
                    if (m < M) {
                        D[(size_t) t * ld_d + m] = acc[im][in][e];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(W_u32); GGML_UNUSED(X); GGML_UNUSED(Sx); GGML_UNUSED(D);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

// Fused gate+up+SwiGLU exact per-32 Q8_1 x Q5_0 INT8-WMMA (BM=64, BN=128, BK=64, LD=72, NT=256).
__launch_bounds__(256, 2)
__global__ void mmb_q50_exact_glu_kernel(
        const uint32_t * __restrict__ Wg_u32,
        const uint32_t * __restrict__ Wu_u32,
        const uint8_t  * __restrict__ X,
        const float2   * __restrict__ Sx,
        float          * __restrict__ D_glu,
        int M, int K, int T, int ld_d) {
#if defined(RDNA4) || defined(RDNA3)
    constexpr int BM = 64, BN = 128, BK = 64, LD = BK + 8;
    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint8_t As_g[BM * LD], As_u[BM * LD], Bs[BN * LD];
    __shared__ float swg_s[2][BM], swu_s[2][BM], sx_s[2][BN];

    const bool is_x  = (tid >= 128);
    const bool is_up = (!is_x && tid >= 64);
    const int r_w = tid & 63;
    const int r_t = tid - 128;
    const int row_m = m0 + r_w;
    const int row_t = n0 + r_t;
    const bool valid = is_x ? (row_t < T) : (row_m < M);
    const int nb64 = K >> 6;
    const uint32_t * W_base = is_up ? Wu_u32 : Wg_u32;
    const size_t w_row_u32 = (size_t) row_m * (size_t) nb64 * 11u;
    const size_t x_row_off = (size_t) row_t * (size_t) K;

    v8f acc_g[4], acc_u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc_g[j] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_u[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    mmb_u32x4_a4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0}, p2 = {0, 0, 0, 0}, p3 = {0, 0, 0, 0};
    uint32_t p4 = 0, p5 = 0;
    if (valid) {
        if (!is_x) {
            const uint32_t * wp = W_base + w_row_u32;
            p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
            p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
            p2 = {wp[8], wp[9], wp[10], 0u};
        } else {
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off);
            const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            p0 = {x0.x, x0.y, x0.z, x0.w};
            p1 = {x1.x, x1.y, x1.z, x1.w};
            p2 = {x2.x, x2.y, x2.z, x2.w};
            p3 = {x3.x, x3.y, x3.z, x3.w};
            const float2 sc = Sx[row_t];
            p4 = __float_as_uint(sc.x);
            p5 = __float_as_uint(sc.y);
        }
    }

    for (int kb = 0; kb < nb64; ++kb) {
        if (!is_x) {
            float * sw_dst0 = is_up ? swu_s[0] : swg_s[0];
            float * sw_dst1 = is_up ? swu_s[1] : swg_s[1];
            sw_dst0[r_w] = __half2float(__ushort_as_half((unsigned short) (p0[0] & 0xFFFFu)));
            sw_dst1[r_w] = __half2float(__ushort_as_half((unsigned short) (p1[1] >> 16)));
            const uint32_t qh0 = (p0[0] >> 16) | (p0[1] << 16);
            const uint32_t q00 = (p0[1] >> 16) | (p0[2] << 16);
            const uint32_t q01 = (p0[2] >> 16) | (p0[3] << 16);
            const uint32_t q02 = (p0[3] >> 16) | (p1[0] << 16);
            const uint32_t q03 = (p1[0] >> 16) | (p1[1] << 16);
            const uint32_t qh1 = p1[2];
            uint2 * a_dst = reinterpret_cast<uint2 *>((is_up ? As_u : As_g) + r_w * LD);
            a_dst[0] = make_uint2(mmb_q50_i4(q00, false, qh0),        mmb_q50_i4(q01, false, qh0 >> 4));
            a_dst[1] = make_uint2(mmb_q50_i4(q02, false, qh0 >> 8),   mmb_q50_i4(q03, false, qh0 >> 12));
            a_dst[2] = make_uint2(mmb_q50_i4(q00, true,  qh0 >> 16),  mmb_q50_i4(q01, true,  qh0 >> 20));
            a_dst[3] = make_uint2(mmb_q50_i4(q02, true,  qh0 >> 24),  mmb_q50_i4(q03, true,  qh0 >> 28));
            a_dst[4] = make_uint2(mmb_q50_i4(p1[3], false, qh1),      mmb_q50_i4(p2[0], false, qh1 >> 4));
            a_dst[5] = make_uint2(mmb_q50_i4(p2[1], false, qh1 >> 8), mmb_q50_i4(p2[2], false, qh1 >> 12));
            a_dst[6] = make_uint2(mmb_q50_i4(p1[3], true,  qh1 >> 16),mmb_q50_i4(p2[0], true,  qh1 >> 20));
            a_dst[7] = make_uint2(mmb_q50_i4(p2[1], true,  qh1 >> 24),mmb_q50_i4(p2[2], true,  qh1 >> 28));
        } else {
            sx_s[0][r_t] = __uint_as_float(p4);
            sx_s[1][r_t] = __uint_as_float(p5);
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r_t * LD);
            b_dst[0] = make_uint2(p0[0], p0[1]);
            b_dst[1] = make_uint2(p0[2], p0[3]);
            b_dst[2] = make_uint2(p1[0], p1[1]);
            b_dst[3] = make_uint2(p1[2], p1[3]);
            b_dst[4] = make_uint2(p2[0], p2[1]);
            b_dst[5] = make_uint2(p2[2], p2[3]);
            b_dst[6] = make_uint2(p3[0], p3[1]);
            b_dst[7] = make_uint2(p3[2], p3[3]);
        }
        __syncthreads();

        if (kb + 1 < nb64 && valid) {
            const int kb_next = kb + 1;
            if (!is_x) {
                const uint32_t * wp = W_base + w_row_u32 + (size_t) kb_next * 11u;
                p0 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp);
                p1 = *reinterpret_cast<const mmb_u32x4_a4 *>(wp + 4);
                p2 = {wp[8], wp[9], wp[10], 0u};
            } else {
                const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off + (size_t) kb_next * 64u);
                const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                p0 = {x0.x, x0.y, x0.z, x0.w};
                p1 = {x1.x, x1.y, x1.z, x1.w};
                p2 = {x2.x, x2.y, x2.z, x2.w};
                p3 = {x3.x, x3.y, x3.z, x3.w};
                const float2 sc = Sx[(size_t) kb_next * T + row_t];
                p4 = __float_as_uint(sc.x);
                p5 = __float_as_uint(sc.y);
            }
        }

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            const int ro = (w_m * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
            mmb_i8_v8i cg[4], cu[4];
            {
                const mmb_i8_frag_t ag = mmb_i8_ld_frag(As_g + ro);
                const mmb_i8_frag_t au = mmb_i8_ld_frag(As_u + ro);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const mmb_i8_frag_t b = mmb_i8_ld_frag(Bs + (w_n * 64 + in * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi));
                    mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                    cg[in] = mmb_i8_wmma(ag, b, z);
                    cu[in] = mmb_i8_wmma(au, b, z);
                }
            }
            {
                const mmb_i8_frag_t ag = mmb_i8_ld_frag(As_g + ro + 16);
                const mmb_i8_frag_t au = mmb_i8_ld_frag(As_u + ro + 16);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const mmb_i8_frag_t b = mmb_i8_ld_frag(Bs + (w_n * 64 + in * 16 + l16) * LD + k_off + 16 + MMB_I8_FRAG_OFFSET(hi));
                    cg[in] = mmb_i8_wmma(ag, b, cg[in]);
                    cu[in] = mmb_i8_wmma(au, b, cu[in]);
                }
            }
            const float dBv[4] = {
                sx_s[ib][w_n * 64 + 0  + l16], sx_s[ib][w_n * 64 + 16 + l16],
                sx_s[ib][w_n * 64 + 32 + l16], sx_s[ib][w_n * 64 + 48 + l16]
            };
            {
                float dg[8];
                mmb_i8_load_dA(swg_s[ib], w_m * 16, hi, dg);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc_g[in][e] = fmaf((float) cg[in][e] * dg[e], dBv[in], acc_g[in][e]);
                    }
                }
            }
            {
                float du[8];
                mmb_i8_load_dA(swu_s[ib], w_m * 16, hi, du);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc_u[in][e] = fmaf((float) cu[in][e] * du[e], dBv[in], acc_u[in][e]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int t = n0 + w_n * 64 + in * 16 + l16;
        if (t < T) {
            const int mb = m0 + w_m * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + MMB_I8_ACC_M(e, hi);
                if (m < M) {
                    D_glu[(size_t) t * ld_d + m] = acc_u[in][e] * ggml_cuda_op_silu_single(acc_g[in][e]);
                }
            }
        }
    }
#else
    GGML_UNUSED(Wg_u32); GGML_UNUSED(Wu_u32); GGML_UNUSED(X); GGML_UNUSED(Sx); GGML_UNUSED(D_glu);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

static void mmb_dense_q50_i8_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                    const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ctx.device >= 0 && ctx.device < ggml_cuda_info().device_count &&
                (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
                 GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)));
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const auto act = mmb_q80_i8_activation(ctx, src1, K, T, stream);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int wg128 = ((M + 127) / 128) * ((T + 127) / 128);
    if (M >= 128 && wg128 >= nsm * 2) {
        const dim3 grid((M + 127) / 128, (T + 127) / 128);
        if (ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_q50_census[ctx.device].dense_128.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_q50_exact_gemm_kernel<128, 128><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t *>(src0->data), act.first, act.second, (float *) dst->data, M, K, T, M);
    } else {
        const dim3 grid((M + 63) / 64, (T + 63) / 64);
        if (ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_q50_census[ctx.device].dense_64.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_q50_exact_gemm_kernel<64, 64><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint32_t *>(src0->data), act.first, act.second, (float *) dst->data, M, K, T, M);
    }
    CUDA_CHECK(cudaGetLastError());
}

static_assert(sizeof(block_iq3_s) == 110 && offsetof(block_iq3_s, d) == 0 &&
              offsetof(block_iq3_s, qs) == 2 && offsetof(block_iq3_s, qh) == 66 &&
              offsetof(block_iq3_s, signs) == 74 && offsetof(block_iq3_s, scales) == 106,
              "block_iq3_s layout must match 110B super-block");

#if defined(RDNA4) || defined(RDNA3)
static __device__ __forceinline__ uint32_t mmb_iq3s_apply_signs(const uint32_t grid, const uint32_t signs, const int shift) {
    const uint32_t lsb = (((signs >> shift) & 0x0Fu) * 0x00204081u) & 0x01010101u;
    return (grid ^ (lsb * 0xFFu)) + lsb;
}

static __device__ __forceinline__ void mmb_iq3s_load_q64(
        const uint8_t * __restrict__ bp, const int q4,
        const uint32_t * __restrict__ grid_sh,
        uint2 * __restrict__ a_dst, float & d0_out, float & d1_out) {
    const float d = mmb_h2f(*reinterpret_cast<const uint16_t *>(bp));
    const uint8_t sc = bp[106 + q4];
    d0_out = d * (float) (1 + 2 * (sc & 0xFu));
    d1_out = d * (float) (1 + 2 * (sc >> 4));
    const uint16_t * qs16 = reinterpret_cast<const uint16_t *>(bp + 2 + 16 * q4);
    const uint16_t qh16   = *reinterpret_cast<const uint16_t *>(bp + 66 + 2 * q4);
    const uint16_t * sg16 = reinterpret_cast<const uint16_t *>(bp + 74 + 8 * q4);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t qhg = (qh16 >> (8 * g)) & 0xFFu;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t qs2 = qs16[4 * g + il];
            const uint32_t g1  = grid_sh[(qs2 & 0xFFu) | ((qhg << (8 - 2 * il)) & 256u)];
            const uint32_t g2  = grid_sh[(qs2 >> 8)    | ((qhg << (7 - 2 * il)) & 256u)];
            const uint32_t sgn = (sg16[2 * g + (il >> 1)] >> (8 * (il & 1))) & 0xFFu;
            a_dst[4 * g + il]  = make_uint2(mmb_iq3s_apply_signs(g1, sgn, 0), mmb_iq3s_apply_signs(g2, sgn, 4));
        }
    }
}

// IQ3_XXS (98 B / 256): qs[64] grid bytes at +2, scales_and_signs[32] at +66; per-32 sub-block scale
// (0.5 + ls) * 0.5 * d, matching stock MMQ's (ls*d + d/2)/2.  q4 = kb & 3 selects sub-blocks
// ib = 2*q4, 2*q4+1.
static __device__ __forceinline__ void mmb_iq3xxs_load_q64(
        const uint8_t * __restrict__ bp, const int q4,
        const uint32_t * __restrict__ grid_sh,
        uint2 * __restrict__ a_dst, float & d0_out, float & d1_out) {
    const float d = mmb_h2f(*reinterpret_cast<const uint16_t *>(bp));
    const uint8_t * qs  = bp + 2;
    const uint8_t * gas = bp + 66;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2 * q4 + g;
        const uint16_t * g16 = reinterpret_cast<const uint16_t *>(gas + 4 * ib);
        const uint32_t aux32 = (uint32_t) g16[0] | ((uint32_t) g16[1] << 16);
        const float dg = ((float) (aux32 >> 28) * d + d * 0.5f) * 0.5f;
        if (g == 0) d0_out = dg; else d1_out = dg;
        const uint8_t * q3 = qs + 8 * ib;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t g1  = grid_sh[q3[2 * il]];
            const uint32_t g2  = grid_sh[q3[2 * il + 1]];
            const uint32_t sgn = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
            a_dst[4 * g + il] = make_uint2(mmb_iq3s_apply_signs(g1, sgn, 0), mmb_iq3s_apply_signs(g2, sgn, 4));
        }
    }
}

// Q2_0 (18 B / 64 values: half d + qs[16]); each byte = 4 two-bit codes c -> signed (c - 1) d.
// One scale covers the whole 64-value block (both 32-value halves).
static __device__ __forceinline__ void mmb_q2_0_load_q64(
        const uint8_t * __restrict__ bp, uint2 * __restrict__ a_dst, float & d0_out, float & d1_out) {
    const float d = mmb_h2f(*reinterpret_cast<const uint16_t *>(bp));
    uint32_t * out = reinterpret_cast<uint32_t *>(a_dst);
    const uint8_t * q = bp + 2;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t b = q[i];
        const uint32_t idx = (b & 0x03u) | ((b & 0x0Cu) << 6) | ((b & 0x30u) << 12) | ((b & 0xC0u) << 18);
        out[i] = __builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, idx);
    }
    d0_out = d;
    d1_out = d;
}

// IQ2 family: every grid entry byte is in {8, 25, 43}.  Stock MMQ re-quantises a 32-value block to
// one shared scale d*smax/16: the max-scale 16-value half maps the grid to {16, 50, 86} exactly,
// the min half to round({16,50,86} * smin/smax).  Both are reproduced here so the integer dot and
// scale match stock routed MMQ.  mmb_iq2_lut_codes maps 4 grid bytes through a 3-entry LUT.
static __device__ __forceinline__ uint32_t mmb_iq2_lut_codes(const uint32_t g, const uint32_t lut) {
    const uint32_t sel = (g >> 4) & 0x03030303u;
    return __builtin_amdgcn_perm(0u, lut, sel);
}
static __device__ __forceinline__ uint32_t mmb_iq2_min_lut(const int s0, const int s1) {
    const int smax = s0 >= s1 ? s0 : s1, smin = s0 >= s1 ? s1 : s0;
    const float r = (float) smin / (float) smax;
    const uint32_t q0 = (uint32_t) (int) __float2int_rn(16.0f * r) & 0xFFu;
    const uint32_t q1 = (uint32_t) (int) __float2int_rn(50.0f * r) & 0xFFu;
    const uint32_t q2 = (uint32_t) (int) __float2int_rn(86.0f * r) & 0xFFu;
    return q0 | (q1 << 8) | (q2 << 16);
}

// IQ2_S (82 B / 256): d, qs[64] at +2 (signs at +34), qh[8] at +66, scales[8] at +74.
static __device__ __forceinline__ void mmb_iq2s_load_q64(
        const uint8_t * __restrict__ bp, const int q4,
        const uint64_t * __restrict__ grid64,
        uint2 * __restrict__ a_dst, float & d0_out, float & d1_out) {
    const float d = mmb_h2f(*reinterpret_cast<const uint16_t *>(bp));
    const uint8_t * qs    = bp + 2;
    const uint8_t * signs = bp + 34;
    const uint8_t * qh    = bp + 66;
    const uint8_t * sc    = bp + 74;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2 * q4 + g;
        const uint32_t scb = sc[ib];
        const int s0 = 2 * (int) (scb & 0xFu) + 1;
        const int s1 = 2 * (int) (scb >> 4) + 1;
        const bool s0_max = s0 >= s1;
        const float dg = d * (float) (s0 >= s1 ? s0 : s1) * (1.0f / 16.0f);
        if (g == 0) d0_out = dg; else d1_out = dg;
        const uint32_t lut_min = mmb_iq2_min_lut(s0, s1);
        const uint32_t qhb = qh[ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (uint32_t) qs[4 * ib + l] | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = grid64[idx];
            const bool is_max = (l < 2) ? s0_max : !s0_max;
            const uint32_t lut = is_max ? 0x00563210u : lut_min;
            const uint32_t sgn = signs[4 * ib + l];
            const uint32_t c0 = mmb_iq2_lut_codes((uint32_t) g64, lut);
            const uint32_t c1 = mmb_iq2_lut_codes((uint32_t) (g64 >> 32), lut);
            a_dst[4 * g + l] = make_uint2(mmb_iq3s_apply_signs(c0, sgn, 0), mmb_iq3s_apply_signs(c1, sgn, 4));
        }
    }
}

// IQ2_XS (74 B / 256): d, qs[32] uint16 at +2, scales[8] at +66.
static __device__ __forceinline__ void mmb_iq2xs_load_q64(
        const uint8_t * __restrict__ bp, const int q4,
        const uint64_t * __restrict__ grid64,
        uint2 * __restrict__ a_dst, float & d0_out, float & d1_out) {
    const float d = mmb_h2f(*reinterpret_cast<const uint16_t *>(bp));
    const uint16_t * q16 = reinterpret_cast<const uint16_t *>(bp + 2);
    const uint8_t  * sc  = bp + 66;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2 * q4 + g;
        const uint32_t scb = sc[ib];
        const int s0 = 2 * (int) (scb & 0xFu) + 1;
        const int s1 = 2 * (int) (scb >> 4) + 1;
        const bool s0_max = s0 >= s1;
        const float dg = d * (float) (s0 >= s1 ? s0 : s1) * (1.0f / 16.0f);
        if (g == 0) d0_out = dg; else d1_out = dg;
        const uint32_t lut_min = mmb_iq2_min_lut(s0, s1);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q2 = q16[4 * ib + l];
            const uint64_t g64 = grid64[q2 & 0x1FFu];
            const bool is_max = (l < 2) ? s0_max : !s0_max;
            const uint32_t lut = is_max ? 0x00563210u : lut_min;
            const uint32_t sgn = ksigns_iq2xs[q2 >> 9];
            const uint32_t c0 = mmb_iq2_lut_codes((uint32_t) g64, lut);
            const uint32_t c1 = mmb_iq2_lut_codes((uint32_t) (g64 >> 32), lut);
            a_dst[4 * g + l] = make_uint2(mmb_iq3s_apply_signs(c0, sgn, 0), mmb_iq3s_apply_signs(c1, sgn, 4));
        }
    }
}

// IQ2_XXS (66 B / 256): d, qs[32] uint16 at +2 (per 32-block: 4 grid bytes then scale/signs word).
static __device__ __forceinline__ void mmb_iq2xxs_load_q64(
        const uint8_t * __restrict__ bp, const int q4,
        const uint64_t * __restrict__ grid64,
        uint2 * __restrict__ a_dst, float & d0_out, float & d1_out) {
    const float d = mmb_h2f(*reinterpret_cast<const uint16_t *>(bp));
    const uint16_t * q16 = reinterpret_cast<const uint16_t *>(bp + 2);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int ib = 2 * q4 + g;
        const uint32_t a0 = (uint32_t) q16[4 * ib + 0] | ((uint32_t) q16[4 * ib + 1] << 16);
        const uint32_t a1 = (uint32_t) q16[4 * ib + 2] | ((uint32_t) q16[4 * ib + 3] << 16);
        const int ls = (int) ((a1 >> 27) | 1u);
        const float dg = d * (float) ls / 8.0f;
        if (g == 0) d0_out = dg; else d1_out = dg;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = grid64[(a0 >> (8 * l)) & 0xFFu];
            const uint32_t sgn = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
            a_dst[4 * g + l] = make_uint2(mmb_iq3s_apply_signs((uint32_t) g64, sgn, 0), mmb_iq3s_apply_signs((uint32_t) (g64 >> 32), sgn, 4));
        }
    }
}
#endif

// Exact per-32 Q8_1 x IQ3_S RDNA4 INT8-WMMA dense GEMM (BK=64 = 1/4 of 110B block_iq3_s, LD=72).
// Caches iq3s_grid[512] (2 KiB) in LDS once per workgroup.
template <int BM, int BN>
__launch_bounds__(BM + BN, 2)
__global__ void mmb_iq3s_exact_gemm_kernel(
        const uint8_t  * __restrict__ W_bytes,
        const uint8_t  * __restrict__ X,
        const float2   * __restrict__ Sx,
        float          * __restrict__ D,
        int M, int K, int T, int ld_d) {
#if defined(RDNA4) || defined(RDNA3)
    static_assert((BM == 128 && BN == 128) || (BM == 64 && BN == 64), "supported IQ3_S exact tile geometries");
    constexpr int BK = 64, LD = BK + 8, NT = BM + BN;
    constexpr int WN_COLS = BN / 2;
    constexpr int TN = WN_COLS / 16;

    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint32_t grid_sh[512];
    __shared__ uint8_t As[BM * LD], Bs[BN * LD];
    __shared__ float sw_s[2][BM], sx_s[2][BN];

    for (int i = tid; i < 512; i += NT) {
        grid_sh[i] = iq3s_grid[i];
    }
    __syncthreads();

    const bool is_w = (tid < BM);
    const int r = is_w ? tid : (tid - BM);
    const int row_m = m0 + r;
    const int row_t = n0 + r;
    const bool valid = is_w ? (row_m < M) : (row_t < T);
    const int nb64 = K >> 6;
    const size_t w_row_bytes = (size_t) (K >> 8) * 110u;
    const uint8_t * w_row_ptr = W_bytes + (size_t) row_m * w_row_bytes;
    const size_t x_row_off = (size_t) row_t * (size_t) K;

    v8f acc[2][TN];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    uint4 x0 = make_uint4(0,0,0,0), x1 = make_uint4(0,0,0,0), x2 = make_uint4(0,0,0,0), x3 = make_uint4(0,0,0,0);
    float2 sc_cur = make_float2(0.0f, 0.0f);
    if (!is_w && valid) {
        const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off);
        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        sc_cur = Sx[row_t];
    }

    for (int kb = 0; kb < nb64; ++kb) {
        if (is_w) {
            uint2 * a_dst = reinterpret_cast<uint2 *>(As + r * LD);
            if (valid) {
                float d0, d1;
                mmb_iq3s_load_q64(w_row_ptr + (size_t) (kb >> 2) * 110u, kb & 3, grid_sh, a_dst, d0, d1);
                sw_s[0][r] = d0;
                sw_s[1][r] = d1;
            } else {
                sw_s[0][r] = 0.0f;
                sw_s[1][r] = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) a_dst[j] = make_uint2(0u, 0u);
            }
        } else {
            sx_s[0][r] = sc_cur.x;
            sx_s[1][r] = sc_cur.y;
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r * LD);
            b_dst[0] = make_uint2(x0.x, x0.y);
            b_dst[1] = make_uint2(x0.z, x0.w);
            b_dst[2] = make_uint2(x1.x, x1.y);
            b_dst[3] = make_uint2(x1.z, x1.w);
            b_dst[4] = make_uint2(x2.x, x2.y);
            b_dst[5] = make_uint2(x2.z, x2.w);
            b_dst[6] = make_uint2(x3.x, x3.y);
            b_dst[7] = make_uint2(x3.z, x3.w);
        }
        __syncthreads();

        if (!is_w && kb + 1 < nb64 && valid) {
            const int kb_next = kb + 1;
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off + (size_t) kb_next * 64u);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
            sc_cur = Sx[(size_t) kb_next * T + row_t];
        }

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            float dBv[TN];
            mmb_i8_frag_t b0[TN], b1[TN];
#pragma unroll
            for (int in = 0; in < TN; ++in) {
                dBv[in] = sx_s[ib][w_n * WN_COLS + in * 16 + l16];
                const int bo = (w_n * WN_COLS + in * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                b0[in] = mmb_i8_ld_frag(Bs + bo);
                b1[in] = mmb_i8_ld_frag(Bs + bo + 16);
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ao = (w_m * 32 + im * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                const mmb_i8_frag_t a0 = mmb_i8_ld_frag(As + ao);
                const mmb_i8_frag_t a1 = mmb_i8_ld_frag(As + ao + 16);
                mmb_i8_v8i c[TN];
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                    c[in] = mmb_i8_wmma(a0, b0[in], z);
                }
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    c[in] = mmb_i8_wmma(a1, b1[in], c[in]);
                }
                float dA[8];
                mmb_i8_load_dA(sw_s[ib], w_m * 32 + im * 16, hi, dA);
#pragma unroll
                for (int in = 0; in < TN; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[im][in][e] = fmaf((float) c[in][e] * dA[e], dBv[in], acc[im][in][e]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < TN; ++in) {
        const int t = n0 + w_n * WN_COLS + in * 16 + l16;
        if (t < T) {
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int mb = m0 + w_m * 32 + im * 16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mb + MMB_I8_ACC_M(e, hi);
                    if (m < M) {
                        D[(size_t) t * ld_d + m] = acc[im][in][e];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(W_bytes); GGML_UNUSED(X); GGML_UNUSED(Sx); GGML_UNUSED(D);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

// Fused gate+up+SwiGLU exact per-32 Q8_1 x IQ3_S INT8-WMMA (BM=64, BN=128, BK=64, LD=72, NT=256).
__launch_bounds__(256, 2)
__global__ void mmb_iq3s_exact_glu_kernel(
        const uint8_t  * __restrict__ Wg_bytes,
        const uint8_t  * __restrict__ Wu_bytes,
        const uint8_t  * __restrict__ X,
        const float2   * __restrict__ Sx,
        float          * __restrict__ D_glu,
        int M, int K, int T, int ld_d) {
#if defined(RDNA4) || defined(RDNA3)
    constexpr int BM = 64, BN = 128, BK = 64, LD = BK + 8;
    const int n_m = gridDim.x, n_n = gridDim.y, linear = blockIdx.y * n_m + blockIdx.x;
    constexpr int SWZ = 8;
    const int grp = linear / (SWZ * n_n), first_m = grp * SWZ;
    const int cur_swz = (first_m + SWZ <= n_m) ? SWZ : (n_m - first_m);
    const int rem = linear - grp * SWZ * n_n;
    const int m0 = (first_m + (rem % cur_swz)) * BM, n0 = (rem / cur_swz) * BN;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint32_t grid_sh[512];
    __shared__ uint8_t As_g[BM * LD], As_u[BM * LD], Bs[BN * LD];
    __shared__ float swg_s[2][BM], swu_s[2][BM], sx_s[2][BN];

    for (int i = tid; i < 512; i += 256) {
        grid_sh[i] = iq3s_grid[i];
    }
    __syncthreads();

    const bool is_x  = (tid >= 128);
    const bool is_up = (!is_x && tid >= 64);
    const int r_w = tid & 63;
    const int r_t = tid - 128;
    const int row_m = m0 + r_w;
    const int row_t = n0 + r_t;
    const bool valid = is_x ? (row_t < T) : (row_m < M);
    const int nb64 = K >> 6;
    const size_t w_row_bytes = (size_t) (K >> 8) * 110u;
    const uint8_t * w_row_ptr = (is_up ? Wu_bytes : Wg_bytes) + (size_t) row_m * w_row_bytes;
    const size_t x_row_off = (size_t) row_t * (size_t) K;

    v8f acc_g[4], acc_u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc_g[j] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_u[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    uint4 x0 = make_uint4(0,0,0,0), x1 = make_uint4(0,0,0,0), x2 = make_uint4(0,0,0,0), x3 = make_uint4(0,0,0,0);
    float2 sc_cur = make_float2(0.0f, 0.0f);
    if (is_x && valid) {
        const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off);
        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        sc_cur = Sx[row_t];
    }

    for (int kb = 0; kb < nb64; ++kb) {
        if (!is_x) {
            float * sw_dst0 = is_up ? swu_s[0] : swg_s[0];
            float * sw_dst1 = is_up ? swu_s[1] : swg_s[1];
            uint2 * a_dst = reinterpret_cast<uint2 *>((is_up ? As_u : As_g) + r_w * LD);
            if (valid) {
                float d0, d1;
                mmb_iq3s_load_q64(w_row_ptr + (size_t) (kb >> 2) * 110u, kb & 3, grid_sh, a_dst, d0, d1);
                sw_dst0[r_w] = d0;
                sw_dst1[r_w] = d1;
            } else {
                sw_dst0[r_w] = 0.0f;
                sw_dst1[r_w] = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) a_dst[j] = make_uint2(0u, 0u);
            }
        } else {
            sx_s[0][r_t] = sc_cur.x;
            sx_s[1][r_t] = sc_cur.y;
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r_t * LD);
            b_dst[0] = make_uint2(x0.x, x0.y);
            b_dst[1] = make_uint2(x0.z, x0.w);
            b_dst[2] = make_uint2(x1.x, x1.y);
            b_dst[3] = make_uint2(x1.z, x1.w);
            b_dst[4] = make_uint2(x2.x, x2.y);
            b_dst[5] = make_uint2(x2.z, x2.w);
            b_dst[6] = make_uint2(x3.x, x3.y);
            b_dst[7] = make_uint2(x3.z, x3.w);
        }
        __syncthreads();

        if (is_x && kb + 1 < nb64 && valid) {
            const int kb_next = kb + 1;
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + x_row_off + (size_t) kb_next * 64u);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
            sc_cur = Sx[(size_t) kb_next * T + row_t];
        }

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            const int ro = (w_m * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
            mmb_i8_v8i cg[4], cu[4];
            {
                const mmb_i8_frag_t ag = mmb_i8_ld_frag(As_g + ro);
                const mmb_i8_frag_t au = mmb_i8_ld_frag(As_u + ro);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const mmb_i8_frag_t b = mmb_i8_ld_frag(Bs + (w_n * 64 + in * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi));
                    mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                    cg[in] = mmb_i8_wmma(ag, b, z);
                    cu[in] = mmb_i8_wmma(au, b, z);
                }
            }
            {
                const mmb_i8_frag_t ag = mmb_i8_ld_frag(As_g + ro + 16);
                const mmb_i8_frag_t au = mmb_i8_ld_frag(As_u + ro + 16);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const mmb_i8_frag_t b = mmb_i8_ld_frag(Bs + (w_n * 64 + in * 16 + l16) * LD + k_off + 16 + MMB_I8_FRAG_OFFSET(hi));
                    cg[in] = mmb_i8_wmma(ag, b, cg[in]);
                    cu[in] = mmb_i8_wmma(au, b, cu[in]);
                }
            }
            const float dBv[4] = {
                sx_s[ib][w_n * 64 + 0  + l16], sx_s[ib][w_n * 64 + 16 + l16],
                sx_s[ib][w_n * 64 + 32 + l16], sx_s[ib][w_n * 64 + 48 + l16]
            };
            {
                float dg[8];
                mmb_i8_load_dA(swg_s[ib], w_m * 16, hi, dg);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc_g[in][e] = fmaf((float) cg[in][e] * dg[e], dBv[in], acc_g[in][e]);
                    }
                }
            }
            {
                float du[8];
                mmb_i8_load_dA(swu_s[ib], w_m * 16, hi, du);
#pragma unroll
                for (int in = 0; in < 4; ++in) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc_u[in][e] = fmaf((float) cu[in][e] * du[e], dBv[in], acc_u[in][e]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int t = n0 + w_n * 64 + in * 16 + l16;
        if (t < T) {
            const int mb = m0 + w_m * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + MMB_I8_ACC_M(e, hi);
                if (m < M) {
                    D_glu[(size_t) t * ld_d + m] = acc_u[in][e] * ggml_cuda_op_silu_single(acc_g[in][e]);
                }
            }
        }
    }
#else
    GGML_UNUSED(Wg_bytes); GGML_UNUSED(Wu_bytes); GGML_UNUSED(X); GGML_UNUSED(Sx); GGML_UNUSED(D_glu);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(T); GGML_UNUSED(ld_d);
#endif
}

static void mmb_dense_iq3s_i8_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                     const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ctx.device >= 0 && ctx.device < ggml_cuda_info().device_count &&
                (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
                 GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)));
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const auto act = mmb_q80_i8_activation(ctx, src1, K, T, stream);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int wg128 = ((M + 127) / 128) * ((T + 127) / 128);
    if (M >= 128 && wg128 >= nsm * 2) {
        const dim3 grid((M + 127) / 128, (T + 127) / 128);
        if (ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_iq3s_census[ctx.device].dense_128.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_iq3s_exact_gemm_kernel<128, 128><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(src0->data), act.first, act.second, (float *) dst->data, M, K, T, M);
    } else {
        const dim3 grid((M + 63) / 64, (T + 63) / 64);
        if (ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_iq3s_census[ctx.device].dense_64.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_iq3s_exact_gemm_kernel<64, 64><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(src0->data), act.first, act.second, (float *) dst->data, M, K, T, M);
    }
    CUDA_CHECK(cudaGetLastError());
}

// =================================================================================================
// Exact per-32 Q8_1 x {IQ4_NL, IQ4_XS} INT8-WMMA ROUTED-expert kernels (gfx11 exact routed path, r558)
// =================================================================================================
// The routed MMB path served the same BF16 dequantising tile as the old dense path (A8), and its
// diverging IQ4_XS / IQ4_NL routed GEMMs were A7 (0.007396 / 96.667 % on the IQ4_XS MoE point).
// These kernels reuse the dense exact per-32 arithmetic: exact integer IQ4_NL LUT codes in the
// weight harness, the exact Q8_1 D4 per-32 activation quantiser/cache (mmb_q80_i8_activation), and
// fmaf((float)ic * dA, dB, acc) in ascending K-block order.  On RDNA3 the routed predicate admits
// only these exact types; every other weight type keeps the stock routed MMQ path.  The descriptor
// layout is the MMB routed (expert, token-tile) one: big BN=128 / small BN=32 tiles.

template <int BM, int BN, int WTYPE, bool ACT = false>
__launch_bounds__(256, 2)
__global__ void mmb_routed_exact_gemm_kernel(
        const uint8_t  * __restrict__ W, const size_t expert_bytes,
        const uint8_t  * __restrict__ X, const float2 * __restrict__ Sx,
        const int32_t  * __restrict__ ids_src, const int32_t * __restrict__ ids_dst,
        const int32_t  * __restrict__ bounds, const uint32_t * __restrict__ desc,
        float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32,
        const int M, const int K, const int nrows_x,
        const uint8_t  * __restrict__ W_arena = nullptr, const int32_t * __restrict__ prs = nullptr, const int prs_slots = 0,
        const float act_scale = 0.0f, const float act_softcap = 0.0f, const int off_unit = 0,
        const bool compact_x = false) {
#if defined(RDNA4) || defined(RDNA3)
    static_assert((BM == 128 && (BN == 128 || BN == 96 || BN == 64 || BN == 32)) || (BM == 64 && BN == 32), "supported routed exact tile geometries");
    static_assert(WTYPE <= 11, "supported routed exact weight types");
    constexpr int BK = 64, LD = BK + 8;
    constexpr int WN_COLS = BN / 2;
    constexpr int TN = WN_COLS / 16;
    constexpr uint32_t T0 = 0xBFAD9881u;
    constexpr uint32_t T1 = 0xF6EADDCFu;
    constexpr uint32_t T2 = 0x26190D01u;
    constexpr uint32_t T3 = 0x71594535u;
    // kvalues_fp4 (doubled E2M1) as int8 bytes for mmb_iq4nl_i4: {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
    constexpr uint32_t F0 = 0x03020100u;
    constexpr uint32_t F1 = 0x0C080604u;
    constexpr uint32_t F2 = 0xFDFEFF00u;
    constexpr uint32_t F3 = 0xF4F8FAFCu;

    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) return;   // uniform across the block
    const int e = dsc & 0xffff, jt = dsc >> 16;
    // WIP STEP 4b: tail-aware descriptors carry the row offset in 32-row units (off_unit == 32);
    // every older caller leaves off_unit == 0 and keeps the original jt * BN addressing.
    const int r0 = bounds[e] + jt * (off_unit > 0 ? off_unit : BN);
    const int cnt = min(bounds[e + 1] - r0, BN);
    if (cnt <= 0) return;
    const int m0 = blockIdx.x * BM;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint8_t As[BM * LD], Bs[BN * LD];
    __shared__ float sw_s[2][BM], sx_s[2][BN];
    __shared__ uint32_t sw_h2[2][WTYPE >= 9 ? BM : 1], sx_r[2][WTYPE >= 9 ? BN : 1];
    __shared__ float sw_f[4][WTYPE >= 9 ? BM : 1];
    __shared__ uint64_t grid_raw[WTYPE == 3 ? 256 : WTYPE == 4 ? 128 : WTYPE == 6 ? 1024 : WTYPE == 7 ? 512 : WTYPE == 8 ? 256 : 1];
    uint32_t * grid32 = reinterpret_cast<uint32_t *>(grid_raw);
    uint64_t * grid64 = grid_raw;
    if constexpr (WTYPE == 3) {
        for (int i = tid; i < 512; i += (int) blockDim.x) grid32[i] = iq3s_grid[i];
        __syncthreads();
    } else if constexpr (WTYPE == 4) {
        for (int i = tid; i < 256; i += (int) blockDim.x) grid32[i] = iq3xxs_grid[i];
        __syncthreads();
    } else if constexpr (WTYPE == 6) {
        for (int i = tid; i < 1024; i += (int) blockDim.x) grid64[i] = iq2s_grid[i];
        __syncthreads();
    } else if constexpr (WTYPE == 7) {
        for (int i = tid; i < 512; i += (int) blockDim.x) grid64[i] = iq2xs_grid[i];
        __syncthreads();
    } else if constexpr (WTYPE == 8) {
        for (int i = tid; i < 256; i += (int) blockDim.x) grid64[i] = iq2xxs_grid[i];
        __syncthreads();
    }

    const bool is_w = (tid < BM);
    const int r = is_w ? tid : (tid - BM);
    const int row_m = m0 + r;
    const bool valid_w = is_w && (row_m < M);
    const bool valid_x = !is_w && (r < BN) && (r < cnt);
    const int nb64 = K >> 6;
    const size_t w_row_bytes = WTYPE == 0 ? (size_t)(K / 32) * 18u
                            : WTYPE == 1 ? (size_t)(K / 256) * 136u
                            : WTYPE == 3 ? (size_t)(K / 256) * 110u
                            : WTYPE == 4 ? (size_t)(K / 256) * 98u
                            : WTYPE == 5 ? (size_t)(K / 64) * 18u
                            : WTYPE == 6 ? (size_t)(K / 256) * 82u
                            : WTYPE == 7 ? (size_t)(K / 256) * 74u
                            : WTYPE == 8 ? (size_t)(K / 256) * 66u
                            : WTYPE == 9 ? (size_t)(K / 256) * 144u
                            : WTYPE == 10 ? (size_t)(K / 256) * 176u
                            : WTYPE == 11 ? (size_t)(K / 256) * 210u
                                         : (size_t)(K / 32) * 17u;
    const int slot = (prs != nullptr && W_arena != nullptr) ? prs[e] : -1;
    const uint8_t * W_e = (slot >= 0 && slot < prs_slots)
        ? (W_arena + (size_t) slot * expert_bytes)
        : (W + (size_t) e * expert_bytes);
    const uint8_t * w_row_ptr = W_e + (size_t)row_m * w_row_bytes;
    // WIP STEP 4b: with compact_x the activation rows are already expert-compact (r0 + r directly);
    // otherwise ids_src maps the compact row to its original scattered slot row.
    const int src_row = valid_x ? (compact_x ? (r0 + r) : ids_src[r0 + r]) : 0;

    v8f acc[2][TN];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    uint32_t rw[11];
    uint16_t rw16[17];
    uint4 kp0 = make_uint4(0,0,0,0), kp1 = make_uint4(0,0,0,0), kp2 = make_uint4(0,0,0,0);
    uint4 kp3 = make_uint4(0,0,0,0), kp4 = make_uint4(0,0,0,0), kp5 = make_uint4(0,0,0,0);
    uint32_t kps0 = 0, kps1 = 0;
    uint4 rx0 = make_uint4(0,0,0,0), rx1 = make_uint4(0,0,0,0), rx2 = make_uint4(0,0,0,0), rx3 = make_uint4(0,0,0,0);
    float2 rsc = make_float2(0.0f, 0.0f);
    uint2 rsc2 = make_uint2(0u, 0u);
    auto ld32 = [](const uint8_t * p) { uint32_t v; __builtin_memcpy(&v, __builtin_assume_aligned(p, 2), 4); return v; };
    auto prefetch = [&](const int kb) {
        if (is_w) {
            if (valid_w) {
                if constexpr (WTYPE == 0) {
                    const uint32_t * wu = reinterpret_cast<const uint32_t *>(w_row_ptr + (size_t)kb * 36u);
#pragma unroll
                    for (int i = 0; i < 9; ++i) rw[i] = wu[i];
                } else if constexpr (WTYPE == 1) {
                    const int sb = kb >> 2, q4i = kb & 3;
                    const uint8_t * bp = w_row_ptr + (size_t)sb * 136u;
                    rw[0] = *(const uint16_t *) bp;
                    rw[1] = *(const uint16_t *) (bp + 2);
                    rw[2] = bp[4 + q4i];
                    const uint32_t * qp = reinterpret_cast<const uint32_t *>(bp + 8 + 32 * q4i);
#pragma unroll
                    for (int i = 0; i < 8; ++i) rw[3 + i] = qp[i];
                } else if constexpr (WTYPE == 3 || WTYPE == 4 || WTYPE == 5 || WTYPE == 6 || WTYPE == 7 || WTYPE == 8) {
                    // IQ3_S / IQ3_XXS / Q2_0 / IQ2_S / IQ2_XS / IQ2_XXS: non-contiguous or small loads, loaded straight from the row in store_lds
                } else if constexpr (WTYPE == 9 || WTYPE == 10) {
                    const int sb = kb >> 2, j = kb & 3;
                    constexpr int BS = WTYPE == 9 ? 144 : 176;
                    const uint8_t * base = w_row_ptr + (size_t)sb * BS;
                    kp0 = *reinterpret_cast<const uint4 *>(base);
                    if constexpr (WTYPE == 9) {
                        kp1 = *reinterpret_cast<const uint4 *>(base + 16 + 32 * j);
                        kp2 = *reinterpret_cast<const uint4 *>(base + 32 + 32 * j);
                    } else {
                        kp1 = *reinterpret_cast<const uint4 *>(base + 48 + 32 * j);
                        kp2 = *reinterpret_cast<const uint4 *>(base + 64 + 32 * j);
                        kp3 = *reinterpret_cast<const uint4 *>(base + 16);
                        kp4 = *reinterpret_cast<const uint4 *>(base + 32);
                    }
                } else if constexpr (WTYPE == 11) {
                    const int j = kb & 3, n = j >> 1, part = j & 1;
                    const uint8_t * base = w_row_ptr + (size_t)(kb >> 2) * 210u;
                    const uint8_t * qlb = base + 64 * n;
                    const uint8_t * qhb = base + 128 + 32 * n;
                    kp0 = make_uint4(ld32(qlb + 0),  ld32(qlb + 4),  ld32(qlb + 8),  ld32(qlb + 12));
                    kp1 = make_uint4(ld32(qlb + 16), ld32(qlb + 20), ld32(qlb + 24), ld32(qlb + 28));
                    kp2 = make_uint4(ld32(qlb + 32), ld32(qlb + 36), ld32(qlb + 40), ld32(qlb + 44));
                    kp3 = make_uint4(ld32(qlb + 48), ld32(qlb + 52), ld32(qlb + 56), ld32(qlb + 60));
                    kp4 = make_uint4(ld32(qhb + 0),  ld32(qhb + 4),  ld32(qhb + 8),  ld32(qhb + 12));
                    kp5 = make_uint4(ld32(qhb + 16), ld32(qhb + 20), ld32(qhb + 24), ld32(qhb + 28));
                    kps0 = ld32(base + 192 + 8 * n + 4 * part);
                    kps1 = (uint32_t) ((uint32_t) base[208] | ((uint32_t) base[209] << 8));
                } else {
                    // 64 K values = 2 block_mxfp4 = 34 B: [e0][qs0 16][e1][qs1 16], 2-byte aligned.
                    const uint16_t * wp = reinterpret_cast<const uint16_t *>(w_row_ptr + (size_t)kb * 34u);
#pragma unroll
                    for (int i = 0; i < 17; ++i) rw16[i] = wp[i];
                }
            }
        } else if (r < BN && valid_x) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + (size_t)src_row * (size_t)K + (size_t)kb * 64u);
            rx0 = xp[0]; rx1 = xp[1]; rx2 = xp[2]; rx3 = xp[3];
            if constexpr (WTYPE >= 9) {
                rsc2 = reinterpret_cast<const uint2 *>(Sx)[(size_t)kb * nrows_x + src_row];
            } else {
                rsc = Sx[(size_t)kb * nrows_x + src_row];
            }
        }
    };
    auto store_lds = [&](const int kb) {
        if (is_w) {
            uint2 * a_dst = reinterpret_cast<uint2 *>(As + r * LD);
            if (valid_w) {
                if constexpr (WTYPE == 0) {
                    const uint32_t * wu = rw;
                    const uint32_t q00 = (wu[0] >> 16) | (wu[1] << 16);
                    const uint32_t q01 = (wu[1] >> 16) | (wu[2] << 16);
                    const uint32_t q02 = (wu[2] >> 16) | (wu[3] << 16);
                    const uint32_t q03 = (wu[3] >> 16) | (wu[4] << 16);
                    sw_s[0][r] = __half2float(__ushort_as_half((unsigned short) (wu[0] & 0xFFFFu)));
                    sw_s[1][r] = __half2float(__ushort_as_half((unsigned short) (wu[4] >> 16)));
                    a_dst[0] = make_uint2(mmb_iq4nl_i4(q00, false, T0, T1, T2, T3), mmb_iq4nl_i4(q01, false, T0, T1, T2, T3));
                    a_dst[1] = make_uint2(mmb_iq4nl_i4(q02, false, T0, T1, T2, T3), mmb_iq4nl_i4(q03, false, T0, T1, T2, T3));
                    a_dst[2] = make_uint2(mmb_iq4nl_i4(q00, true,  T0, T1, T2, T3), mmb_iq4nl_i4(q01, true,  T0, T1, T2, T3));
                    a_dst[3] = make_uint2(mmb_iq4nl_i4(q02, true,  T0, T1, T2, T3), mmb_iq4nl_i4(q03, true,  T0, T1, T2, T3));
                    a_dst[4] = make_uint2(mmb_iq4nl_i4(wu[5], false, T0, T1, T2, T3), mmb_iq4nl_i4(wu[6], false, T0, T1, T2, T3));
                    a_dst[5] = make_uint2(mmb_iq4nl_i4(wu[7], false, T0, T1, T2, T3), mmb_iq4nl_i4(wu[8], false, T0, T1, T2, T3));
                    a_dst[6] = make_uint2(mmb_iq4nl_i4(wu[5], true,  T0, T1, T2, T3), mmb_iq4nl_i4(wu[6], true,  T0, T1, T2, T3));
                    a_dst[7] = make_uint2(mmb_iq4nl_i4(wu[7], true,  T0, T1, T2, T3), mmb_iq4nl_i4(wu[8], true,  T0, T1, T2, T3));
                } else if constexpr (WTYPE == 1) {
                    const int q4i = kb & 3;
                    const uint16_t dh_bits = (uint16_t) rw[0];
                    const uint32_t sh = rw[1];
                    const uint32_t sl = rw[2];
                    const int sA = (int) ((sl & 0xfu) | (((sh >> (4 * q4i))     & 3u) << 4));
                    const int sB = (int) ((sl >> 4)  | (((sh >> (4 * q4i + 2)) & 3u) << 4));
                    const float dh = mmb_h2f(dh_bits);
                    sw_s[0][r] = dh * (float) (sA - 32);
                    sw_s[1][r] = dh * (float) (sB - 32);
                    const uint32_t * qp = rw + 3;
                    a_dst[0] = make_uint2(mmb_iq4nl_i4(qp[0], false, T0, T1, T2, T3), mmb_iq4nl_i4(qp[1], false, T0, T1, T2, T3));
                    a_dst[1] = make_uint2(mmb_iq4nl_i4(qp[2], false, T0, T1, T2, T3), mmb_iq4nl_i4(qp[3], false, T0, T1, T2, T3));
                    a_dst[2] = make_uint2(mmb_iq4nl_i4(qp[0], true,  T0, T1, T2, T3), mmb_iq4nl_i4(qp[1], true,  T0, T1, T2, T3));
                    a_dst[3] = make_uint2(mmb_iq4nl_i4(qp[2], true,  T0, T1, T2, T3), mmb_iq4nl_i4(qp[3], true,  T0, T1, T2, T3));
                    a_dst[4] = make_uint2(mmb_iq4nl_i4(qp[4], false, T0, T1, T2, T3), mmb_iq4nl_i4(qp[5], false, T0, T1, T2, T3));
                    a_dst[5] = make_uint2(mmb_iq4nl_i4(qp[6], false, T0, T1, T2, T3), mmb_iq4nl_i4(qp[7], false, T0, T1, T2, T3));
                    a_dst[6] = make_uint2(mmb_iq4nl_i4(qp[4], true,  T0, T1, T2, T3), mmb_iq4nl_i4(qp[5], true,  T0, T1, T2, T3));
                    a_dst[7] = make_uint2(mmb_iq4nl_i4(qp[6], true,  T0, T1, T2, T3), mmb_iq4nl_i4(qp[7], true,  T0, T1, T2, T3));
                } else if constexpr (WTYPE == 3) {
                    float d0, d1;
                    mmb_iq3s_load_q64(w_row_ptr + (size_t) (kb >> 2) * 110u, kb & 3, grid32, a_dst, d0, d1);
                    sw_s[0][r] = d0;
                    sw_s[1][r] = d1;
                } else if constexpr (WTYPE == 4) {
                    float d0, d1;
                    mmb_iq3xxs_load_q64(w_row_ptr + (size_t) (kb >> 2) * 98u, kb & 3, grid32, a_dst, d0, d1);
                    sw_s[0][r] = d0;
                    sw_s[1][r] = d1;
                } else if constexpr (WTYPE == 5) {
                    float d0, d1;
                    mmb_q2_0_load_q64(w_row_ptr + (size_t) kb * 18u, a_dst, d0, d1);
                    sw_s[0][r] = d0;
                    sw_s[1][r] = d1;
                } else if constexpr (WTYPE == 6) {
                    float d0, d1;
                    mmb_iq2s_load_q64(w_row_ptr + (size_t) (kb >> 2) * 82u, kb & 3, grid64, a_dst, d0, d1);
                    sw_s[0][r] = d0;
                    sw_s[1][r] = d1;
                } else if constexpr (WTYPE == 7) {
                    float d0, d1;
                    mmb_iq2xs_load_q64(w_row_ptr + (size_t) (kb >> 2) * 74u, kb & 3, grid64, a_dst, d0, d1);
                    sw_s[0][r] = d0;
                    sw_s[1][r] = d1;
                } else if constexpr (WTYPE == 8) {
                    float d0, d1;
                    mmb_iq2xxs_load_q64(w_row_ptr + (size_t) (kb >> 2) * 66u, kb & 3, grid64, a_dst, d0, d1);
                    sw_s[0][r] = d0;
                    sw_s[1][r] = d1;
                } else if constexpr (WTYPE == 9 || WTYPE == 10) {
                    const int j = kb & 3;
                    uint32_t sc0, m0v, sc1, m1v;
                    const int s0 = 2 * j;
                    if (s0 < 4) {
                        const int sh0 = 8 * s0, sh1 = sh0 + 8;
                        sc0 = (kp0.y >> sh0) & 0x3F;  m0v = (kp0.z >> sh0) & 0x3F;
                        sc1 = (kp0.y >> sh1) & 0x3F;  m1v = (kp0.z >> sh1) & 0x3F;
                    } else {
                        const int sh0 = 8 * (s0 - 4), sh1 = sh0 + 8;
                        sc0 = ((kp0.w >> sh0) & 0x0F) | ((((kp0.y >> sh0) >> 6) & 3) << 4);
                        m0v = (((kp0.w >> sh0) >> 4) & 0x0F) | ((((kp0.z >> sh0) >> 6) & 3) << 4);
                        sc1 = ((kp0.w >> sh1) & 0x0F) | ((((kp0.y >> sh1) >> 6) & 3) << 4);
                        m1v = (((kp0.w >> sh1) >> 4) & 0x0F) | ((((kp0.z >> sh1) >> 6) & 3) << 4);
                    }
                    const half2 dm = __builtin_bit_cast(half2, kp0.x) * make_half2(1.0f, -1.0f);
                    sw_h2[0][r] = __builtin_bit_cast(uint32_t, dm * make_half2((uint8_t) sc0, (uint8_t) m0v));
                    sw_h2[1][r] = __builtin_bit_cast(uint32_t, dm * make_half2((uint8_t) sc1, (uint8_t) m1v));
                    if constexpr (WTYPE == 9) {
                        a_dst[0] = make_uint2(kp1.x & 0x0F0F0F0Fu, kp1.y & 0x0F0F0F0Fu);
                        a_dst[1] = make_uint2(kp1.z & 0x0F0F0F0Fu, kp1.w & 0x0F0F0F0Fu);
                        a_dst[2] = make_uint2(kp2.x & 0x0F0F0F0Fu, kp2.y & 0x0F0F0F0Fu);
                        a_dst[3] = make_uint2(kp2.z & 0x0F0F0F0Fu, kp2.w & 0x0F0F0F0Fu);
                        a_dst[4] = make_uint2((kp1.x >> 4) & 0x0F0F0F0Fu, (kp1.y >> 4) & 0x0F0F0F0Fu);
                        a_dst[5] = make_uint2((kp1.z >> 4) & 0x0F0F0F0Fu, (kp1.w >> 4) & 0x0F0F0F0Fu);
                        a_dst[6] = make_uint2((kp2.x >> 4) & 0x0F0F0F0Fu, (kp2.y >> 4) & 0x0F0F0F0Fu);
                        a_dst[7] = make_uint2((kp2.z >> 4) & 0x0F0F0F0Fu, (kp2.w >> 4) & 0x0F0F0F0Fu);
                    } else {
                        const uint32_t sh0 = 2 * j, sh1 = 2 * j + 1;
                        auto q5pair = [&](const uint32_t wa, const uint32_t wb, const uint32_t ha, const uint32_t hb, const bool high) {
                            const uint32_t qa = high ? ((wa >> 4) & 0x0F0F0F0Fu) : (wa & 0x0F0F0F0Fu);
                            const uint32_t qb = high ? ((wb >> 4) & 0x0F0F0F0Fu) : (wb & 0x0F0F0F0Fu);
                            const uint32_t sh = high ? sh1 : sh0;
                            return make_uint2(qa | (((ha >> sh) & 0x01010101u) << 4),
                                              qb | (((hb >> sh) & 0x01010101u) << 4));
                        };
                        a_dst[0] = q5pair(kp1.x, kp1.y, kp3.x, kp3.y, false);
                        a_dst[1] = q5pair(kp1.z, kp1.w, kp3.z, kp3.w, false);
                        a_dst[2] = q5pair(kp2.x, kp2.y, kp4.x, kp4.y, false);
                        a_dst[3] = q5pair(kp2.z, kp2.w, kp4.z, kp4.w, false);
                        a_dst[4] = q5pair(kp1.x, kp1.y, kp3.x, kp3.y, true);
                        a_dst[5] = q5pair(kp1.z, kp1.w, kp3.z, kp3.w, true);
                        a_dst[6] = q5pair(kp2.x, kp2.y, kp4.x, kp4.y, true);
                        a_dst[7] = q5pair(kp2.z, kp2.w, kp4.z, kp4.w, true);
                    }
                } else if constexpr (WTYPE == 11) {
                    const int j = kb & 3;
                    const int part = j & 1;
                    const uint32_t qsh = part ? 4u : 0u;
                    auto conv = [&](const uint32_t ql, const uint32_t qh, const uint32_t sh) {
                        uint32_t nb = part ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                        nb |= ((qh >> sh) & 0x03030303u) << 4;
                        return __vsub4(nb, 0x20202020u);
                    };
                    a_dst[0] = make_uint2(conv(kp0.x, kp4.x, qsh), conv(kp0.y, kp4.y, qsh));
                    a_dst[1] = make_uint2(conv(kp0.z, kp4.z, qsh), conv(kp0.w, kp4.w, qsh));
                    a_dst[2] = make_uint2(conv(kp1.x, kp5.x, qsh), conv(kp1.y, kp5.y, qsh));
                    a_dst[3] = make_uint2(conv(kp1.z, kp5.z, qsh), conv(kp1.w, kp5.w, qsh));
                    a_dst[4] = make_uint2(conv(kp2.x, kp4.x, qsh + 2u), conv(kp2.y, kp4.y, qsh + 2u));
                    a_dst[5] = make_uint2(conv(kp2.z, kp4.z, qsh + 2u), conv(kp2.w, kp4.w, qsh + 2u));
                    a_dst[6] = make_uint2(conv(kp3.x, kp5.x, qsh + 2u), conv(kp3.y, kp5.y, qsh + 2u));
                    a_dst[7] = make_uint2(conv(kp3.z, kp5.z, qsh + 2u), conv(kp3.w, kp5.w, qsh + 2u));
                    const float d_f = (float) __builtin_bit_cast(_Float16, (uint16_t) kps1);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int8_t scv = (int8_t) ((kps0 >> (8 * c)) & 0xFF);
                        sw_f[c][r] = (float) scv * d_f;
                    }
                } else if constexpr (WTYPE == 2) {
                    sw_s[0][r] = ggml_cuda_e8m0_to_fp32((uint8_t) (rw16[0] & 0xFFu)) * 0.5f;
                    sw_s[1][r] = ggml_cuda_e8m0_to_fp32((uint8_t) (rw16[8] >> 8))     * 0.5f;
                    const uint32_t q0[4] = {
                        (uint32_t) (rw16[0] >> 8) | ((uint32_t) rw16[1] << 8) | ((uint32_t) (rw16[2] & 0xFFu) << 24),
                        (uint32_t) (rw16[2] >> 8) | ((uint32_t) rw16[3] << 8) | ((uint32_t) (rw16[4] & 0xFFu) << 24),
                        (uint32_t) (rw16[4] >> 8) | ((uint32_t) rw16[5] << 8) | ((uint32_t) (rw16[6] & 0xFFu) << 24),
                        (uint32_t) (rw16[6] >> 8) | ((uint32_t) rw16[7] << 8) | ((uint32_t) (rw16[8] & 0xFFu) << 24),
                    };
                    const uint32_t q1[4] = {
                        (uint32_t) rw16[9]  | ((uint32_t) rw16[10] << 16),
                        (uint32_t) rw16[11] | ((uint32_t) rw16[12] << 16),
                        (uint32_t) rw16[13] | ((uint32_t) rw16[14] << 16),
                        (uint32_t) rw16[15] | ((uint32_t) rw16[16] << 16),
                    };
                    a_dst[0] = make_uint2(mmb_iq4nl_i4(q0[0], false, F0, F1, F2, F3), mmb_iq4nl_i4(q0[1], false, F0, F1, F2, F3));
                    a_dst[1] = make_uint2(mmb_iq4nl_i4(q0[2], false, F0, F1, F2, F3), mmb_iq4nl_i4(q0[3], false, F0, F1, F2, F3));
                    a_dst[2] = make_uint2(mmb_iq4nl_i4(q0[0], true,  F0, F1, F2, F3), mmb_iq4nl_i4(q0[1], true,  F0, F1, F2, F3));
                    a_dst[3] = make_uint2(mmb_iq4nl_i4(q0[2], true,  F0, F1, F2, F3), mmb_iq4nl_i4(q0[3], true,  F0, F1, F2, F3));
                    a_dst[4] = make_uint2(mmb_iq4nl_i4(q1[0], false, F0, F1, F2, F3), mmb_iq4nl_i4(q1[1], false, F0, F1, F2, F3));
                    a_dst[5] = make_uint2(mmb_iq4nl_i4(q1[2], false, F0, F1, F2, F3), mmb_iq4nl_i4(q1[3], false, F0, F1, F2, F3));
                    a_dst[6] = make_uint2(mmb_iq4nl_i4(q1[0], true,  F0, F1, F2, F3), mmb_iq4nl_i4(q1[1], true,  F0, F1, F2, F3));
                    a_dst[7] = make_uint2(mmb_iq4nl_i4(q1[2], true,  F0, F1, F2, F3), mmb_iq4nl_i4(q1[3], true,  F0, F1, F2, F3));
                }
            } else {
                sw_s[0][r] = 0.0f; sw_s[1][r] = 0.0f;
                if constexpr (WTYPE >= 9) {
                    sw_h2[0][r] = 0u; sw_h2[1][r] = 0u;
#pragma unroll
                    for (int c = 0; c < 4; ++c) sw_f[c][r] = 0.0f;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) a_dst[j] = make_uint2(0u, 0u);
            }
        } else if (r < BN) {
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r * LD);
            if (valid_x) {
                if constexpr (WTYPE >= 9) {
                    sx_r[0][r] = rsc2.x; sx_r[1][r] = rsc2.y;
                } else {
                    sx_s[0][r] = rsc.x; sx_s[1][r] = rsc.y;
                }
                b_dst[0] = make_uint2(rx0.x, rx0.y);
                b_dst[1] = make_uint2(rx0.z, rx0.w);
                b_dst[2] = make_uint2(rx1.x, rx1.y);
                b_dst[3] = make_uint2(rx1.z, rx1.w);
                b_dst[4] = make_uint2(rx2.x, rx2.y);
                b_dst[5] = make_uint2(rx2.z, rx2.w);
                b_dst[6] = make_uint2(rx3.x, rx3.y);
                b_dst[7] = make_uint2(rx3.z, rx3.w);
            } else {
                sx_s[0][r] = 0.0f; sx_s[1][r] = 0.0f;
                if constexpr (WTYPE >= 9) {
                    sx_r[0][r] = 0u; sx_r[1][r] = 0u;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) b_dst[j] = make_uint2(0u, 0u);
            }
        }
    };

    prefetch(0);
    for (int kb = 0; kb < nb64; ++kb) {
        store_lds(kb);
        __syncthreads();
        if (kb + 1 < nb64) prefetch(kb + 1);

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            if constexpr (WTYPE == 11) {
                float dBv[TN];
                mmb_i8_frag_t b0[TN], b1[TN];
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    const int t = w_n * WN_COLS + in * 16 + l16;
                    dBv[in] = __uint_as_float(sx_r[ib][t]);
                    const int bo = t * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                    b0[in] = mmb_i8_ld_frag(Bs + bo);
                    b1[in] = mmb_i8_ld_frag(Bs + bo + 16);
                }
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ao = (w_m * 32 + im * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                    const mmb_i8_frag_t a0 = mmb_i8_ld_frag(As + ao);
                    const mmb_i8_frag_t a1 = mmb_i8_ld_frag(As + ao + 16);
                    const int mb = w_m * 32 + im * 16;
                    float s0v[8], s1v[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rowm = mb + MMB_I8_ACC_M(e, hi);
                        s0v[e] = sw_f[2 * ib][rowm];
                        s1v[e] = sw_f[2 * ib + 1][rowm];
                    }
#pragma unroll
                    for (int in = 0; in < TN; ++in) {
                        mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                        const mmb_i8_v8i c0 = mmb_i8_wmma(a0, b0[in], z);
                        const mmb_i8_v8i c1 = mmb_i8_wmma(a1, b1[in], z);
                        const float dB = dBv[in];
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc[im][in][e] += ((float) c0[e] * s0v[e]) * dB;
                            acc[im][in][e] += ((float) c1[e] * s1v[e]) * dB;
                        }
                    }
                }
            } else if constexpr (WTYPE == 9 || WTYPE == 10) {
                float2 dsBv[TN];
                mmb_i8_frag_t b0[TN], b1[TN];
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    const int t = w_n * WN_COLS + in * 16 + l16;
                    dsBv[in] = __half22float2(__builtin_bit_cast(half2, sx_r[ib][t]));
                    const int bo = t * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                    b0[in] = mmb_i8_ld_frag(Bs + bo);
                    b1[in] = mmb_i8_ld_frag(Bs + bo + 16);
                }
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ao = (w_m * 32 + im * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                    const mmb_i8_frag_t a0 = mmb_i8_ld_frag(As + ao);
                    const mmb_i8_frag_t a1 = mmb_i8_ld_frag(As + ao + 16);
                    const int mb = w_m * 32 + im * 16;
                    float2 dmf[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rowm = mb + MMB_I8_ACC_M(e, hi);
                        dmf[e] = __half22float2(__builtin_bit_cast(half2, sw_h2[ib][rowm]));
                    }
#pragma unroll
                    for (int in = 0; in < TN; ++in) {
                        mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                        mmb_i8_v8i c = mmb_i8_wmma(a0, b0[in], z);
                        c = mmb_i8_wmma(a1, b1[in], c);
                        const float2 dsB = dsBv[in];
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float cf = (float) c[e];
                            acc[im][in][e] += dmf[e].x * dsB.x * cf;
                            acc[im][in][e] += dmf[e].y * dsB.y;
                        }
                    }
                }
            } else {
                float dBv[TN];
                mmb_i8_frag_t b0[TN], b1[TN];
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    dBv[in] = sx_s[ib][w_n * WN_COLS + in * 16 + l16];
                    const int bo = (w_n * WN_COLS + in * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                    b0[in] = mmb_i8_ld_frag(Bs + bo);
                    b1[in] = mmb_i8_ld_frag(Bs + bo + 16);
                }
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ao = (w_m * 32 + im * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                    const mmb_i8_frag_t a0 = mmb_i8_ld_frag(As + ao);
                    const mmb_i8_frag_t a1 = mmb_i8_ld_frag(As + ao + 16);
                    mmb_i8_v8i c[TN];
#pragma unroll
                    for (int in = 0; in < TN; ++in) {
                        mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                        c[in] = mmb_i8_wmma(a0, b0[in], z);
                    }
#pragma unroll
                    for (int in = 0; in < TN; ++in) {
                        c[in] = mmb_i8_wmma(a1, b1[in], c[in]);
                    }
                    float dA[8];
                    mmb_i8_load_dA(sw_s[ib], w_m * 32 + im * 16, hi, dA);
#pragma unroll
                    for (int in = 0; in < TN; ++in) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc[im][in][e] = fmaf((float) c[in][e] * dA[e], dBv[in], acc[im][in][e]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int in = 0; in < TN; ++in) {
        const int lc = w_n * WN_COLS + in * 16 + l16;
        if (lc < cnt) {
            const int dr = ids_dst[r0 + lc];
            if (dr >= 0) {
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int mb = m0 + w_m * 32 + im * 16;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int m = mb + MMB_I8_ACC_M(e, hi);
                        if (m < M) {
                            float v = acc[im][in][e];
                            if constexpr (ACT) {
                                const float t = tanhf(act_scale * v) * act_softcap;
                                const float r = fmaxf(t, 0.0f);
                                v = r * r;
                            }
                            if (store_f32) D[(size_t)dr * (size_t)M + m] = v;
                            if (Dh) Dh[(size_t)dr * (size_t)M + m] = mmb_f2bf(v);
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(expert_bytes); GGML_UNUSED(X); GGML_UNUSED(Sx);
    GGML_UNUSED(ids_src); GGML_UNUSED(ids_dst); GGML_UNUSED(bounds); GGML_UNUSED(desc);
    GGML_UNUSED(D); GGML_UNUSED(Dh); GGML_UNUSED(store_f32); GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(nrows_x);
    GGML_UNUSED(W_arena); GGML_UNUSED(prs); GGML_UNUSED(prs_slots);
#endif
}

template <int BN, int WTYPE>
__launch_bounds__(256, 2)
__global__ void mmb_routed_exact_glu_kernel(
        const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, const size_t expert_bytes,
        const uint8_t * __restrict__ X, const float2 * __restrict__ Sx,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ bounds, const uint32_t * __restrict__ desc,
        float * __restrict__ D_glu, uint16_t * __restrict__ Dh, const bool store_f32,
        const int M, const int K, const int nrows_x,
        const uint8_t * __restrict__ Wg_arena = nullptr, const int32_t * __restrict__ prs_g = nullptr, const int prs_slots_g = 0,
        const uint8_t * __restrict__ Wu_arena = nullptr, const int32_t * __restrict__ prs_u = nullptr, const int prs_slots_u = 0) {
#if defined(RDNA4) || defined(RDNA3)
    static_assert(BN == 128 || BN == 64 || BN == 32, "supported routed exact GLU tile widths");
    static_assert(WTYPE <= 11, "supported routed exact GLU weight types");
    constexpr int BM = 64, BK = 64, LD = BK + 8;
    constexpr int WN_COLS = BN / 2;
    constexpr int TN = BN / 32;
    constexpr uint32_t T0 = 0xBFAD9881u;
    constexpr uint32_t T1 = 0xF6EADDCFu;
    constexpr uint32_t T2 = 0x26190D01u;
    constexpr uint32_t T3 = 0x71594535u;

    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) return;
    const int e = dsc & 0xffff, jt = dsc >> 16;
    const int r0 = bounds[e] + jt * BN;
    const int cnt = min(bounds[e + 1] - r0, BN);
    if (cnt <= 0) return;
    const int m0 = blockIdx.x * BM;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint8_t As_g[BM * LD], As_u[BM * LD], Bs[BN * LD];
    __shared__ float swg_s[2][BM], swu_s[2][BM], sx_s[2][BN];
    __shared__ uint32_t swg_h2[2][WTYPE >= 9 ? BM : 1], swu_h2[2][WTYPE >= 9 ? BM : 1], sx_r[2][WTYPE >= 9 ? BN : 1];
    __shared__ float swg_f[4][WTYPE >= 9 ? BM : 1], swu_f[4][WTYPE >= 9 ? BM : 1];
    __shared__ uint64_t grid_raw[WTYPE == 3 ? 256 : WTYPE == 4 ? 128 : WTYPE == 6 ? 1024 : WTYPE == 7 ? 512 : WTYPE == 8 ? 256 : 1];
    uint32_t * grid32 = reinterpret_cast<uint32_t *>(grid_raw);
    uint64_t * grid64 = grid_raw;
    if constexpr (WTYPE == 3) {
        for (int i = tid; i < 512; i += (int) blockDim.x) grid32[i] = iq3s_grid[i];
        __syncthreads();
    } else if constexpr (WTYPE == 4) {
        for (int i = tid; i < 256; i += (int) blockDim.x) grid32[i] = iq3xxs_grid[i];
        __syncthreads();
    } else if constexpr (WTYPE == 6) {
        for (int i = tid; i < 1024; i += (int) blockDim.x) grid64[i] = iq2s_grid[i];
        __syncthreads();
    } else if constexpr (WTYPE == 7) {
        for (int i = tid; i < 512; i += (int) blockDim.x) grid64[i] = iq2xs_grid[i];
        __syncthreads();
    } else if constexpr (WTYPE == 8) {
        for (int i = tid; i < 256; i += (int) blockDim.x) grid64[i] = iq2xxs_grid[i];
        __syncthreads();
    }

    const bool is_x  = (tid >= 128);
    const bool is_up = (!is_x && tid >= 64);
    const int r_w = tid & 63;
    const int r_t = tid - 128;
    const int row_m = m0 + r_w;
    const bool valid_w = row_m < M;
    const bool valid_x = is_x && r_t < BN && r_t < cnt;
    const int nb64 = K >> 6;
    const size_t w_row_bytes = WTYPE == 0 ? (size_t)(K / 32) * 18u
                            : WTYPE == 3 ? (size_t)(K / 256) * 110u
                            : WTYPE == 4 ? (size_t)(K / 256) * 98u
                            : WTYPE == 5 ? (size_t)(K / 64) * 18u
                            : WTYPE == 6 ? (size_t)(K / 256) * 82u
                            : WTYPE == 7 ? (size_t)(K / 256) * 74u
                            : WTYPE == 8 ? (size_t)(K / 256) * 66u
                            : WTYPE == 9 ? (size_t)(K / 256) * 144u
                            : WTYPE == 10 ? (size_t)(K / 256) * 176u
                            : WTYPE == 11 ? (size_t)(K / 256) * 210u
                                         : (size_t)(K / 256) * 136u;
    const int sg = (prs_g != nullptr && Wg_arena != nullptr) ? prs_g[e] : -1;
    const int su = (prs_u != nullptr && Wu_arena != nullptr) ? prs_u[e] : -1;
    const uint8_t * Wg_e = (sg >= 0 && sg < prs_slots_g)
        ? (Wg_arena + (size_t) sg * expert_bytes)
        : (Wg + (size_t) e * expert_bytes);
    const uint8_t * Wu_e = (su >= 0 && su < prs_slots_u)
        ? (Wu_arena + (size_t) su * expert_bytes)
        : (Wu + (size_t) e * expert_bytes);
    const uint8_t * w_row_ptr = (is_up ? Wu_e : Wg_e) + (size_t)row_m * w_row_bytes;
    const int src_row = valid_x ? ids_src[r0 + r_t] : 0;

    v8f acc_g[TN], acc_u[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        acc_g[j] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_u[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    uint32_t rw[11];
    uint4 kp0 = make_uint4(0,0,0,0), kp1 = make_uint4(0,0,0,0), kp2 = make_uint4(0,0,0,0);
    uint4 kp3 = make_uint4(0,0,0,0), kp4 = make_uint4(0,0,0,0), kp5 = make_uint4(0,0,0,0);
    uint32_t kps0 = 0, kps1 = 0;
    uint4 rx0 = make_uint4(0,0,0,0), rx1 = make_uint4(0,0,0,0), rx2 = make_uint4(0,0,0,0), rx3 = make_uint4(0,0,0,0);
    float2 rsc = make_float2(0.0f, 0.0f);
    uint2 rsc2 = make_uint2(0u, 0u);
    auto ld32 = [](const uint8_t * p) { uint32_t v; __builtin_memcpy(&v, __builtin_assume_aligned(p, 2), 4); return v; };
    auto prefetch = [&](const int kb) {
        if (!is_x) {
            if (valid_w) {
                if constexpr (WTYPE == 0) {
                    const uint32_t * wu = reinterpret_cast<const uint32_t *>(w_row_ptr + (size_t)kb * 36u);
#pragma unroll
                    for (int i = 0; i < 9; ++i) rw[i] = wu[i];
                } else if constexpr (WTYPE == 3 || WTYPE == 4 || WTYPE == 5 || WTYPE == 6 || WTYPE == 7 || WTYPE == 8) {
                    // IQ3_S / IQ3_XXS / Q2_0 / IQ2_S / IQ2_XS / IQ2_XXS: non-contiguous or small loads, loaded straight from the row in store_lds
                } else if constexpr (WTYPE == 9 || WTYPE == 10) {
                    const int sb = kb >> 2, j = kb & 3;
                    constexpr int BS = WTYPE == 9 ? 144 : 176;
                    const uint8_t * base = w_row_ptr + (size_t)sb * BS;
                    kp0 = *reinterpret_cast<const uint4 *>(base);
                    if constexpr (WTYPE == 9) {
                        kp1 = *reinterpret_cast<const uint4 *>(base + 16 + 32 * j);
                        kp2 = *reinterpret_cast<const uint4 *>(base + 32 + 32 * j);
                    } else {
                        kp1 = *reinterpret_cast<const uint4 *>(base + 48 + 32 * j);
                        kp2 = *reinterpret_cast<const uint4 *>(base + 64 + 32 * j);
                        kp3 = *reinterpret_cast<const uint4 *>(base + 16);
                        kp4 = *reinterpret_cast<const uint4 *>(base + 32);
                    }
                } else if constexpr (WTYPE == 11) {
                    const int j = kb & 3, n = j >> 1, part = j & 1;
                    const uint8_t * base = w_row_ptr + (size_t)(kb >> 2) * 210u;
                    const uint8_t * qlb = base + 64 * n;
                    const uint8_t * qhb = base + 128 + 32 * n;
                    kp0 = make_uint4(ld32(qlb + 0),  ld32(qlb + 4),  ld32(qlb + 8),  ld32(qlb + 12));
                    kp1 = make_uint4(ld32(qlb + 16), ld32(qlb + 20), ld32(qlb + 24), ld32(qlb + 28));
                    kp2 = make_uint4(ld32(qlb + 32), ld32(qlb + 36), ld32(qlb + 40), ld32(qlb + 44));
                    kp3 = make_uint4(ld32(qlb + 48), ld32(qlb + 52), ld32(qlb + 56), ld32(qlb + 60));
                    kp4 = make_uint4(ld32(qhb + 0),  ld32(qhb + 4),  ld32(qhb + 8),  ld32(qhb + 12));
                    kp5 = make_uint4(ld32(qhb + 16), ld32(qhb + 20), ld32(qhb + 24), ld32(qhb + 28));
                    kps0 = ld32(base + 192 + 8 * n + 4 * part);
                    kps1 = (uint32_t) ((uint32_t) base[208] | ((uint32_t) base[209] << 8));
                } else {
                    const int sb = kb >> 2, q4i = kb & 3;
                    const uint8_t * bp = w_row_ptr + (size_t)sb * 136u;
                    rw[0] = *(const uint16_t *) bp;
                    rw[1] = *(const uint16_t *) (bp + 2);
                    rw[2] = bp[4 + q4i];
                    const uint32_t * qp = reinterpret_cast<const uint32_t *>(bp + 8 + 32 * q4i);
#pragma unroll
                    for (int i = 0; i < 8; ++i) rw[3 + i] = qp[i];
                }
            }
        } else if (r_t < BN && valid_x) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(X + (size_t)src_row * (size_t)K + (size_t)kb * 64u);
            rx0 = xp[0]; rx1 = xp[1]; rx2 = xp[2]; rx3 = xp[3];
            if constexpr (WTYPE >= 9) {
                rsc2 = reinterpret_cast<const uint2 *>(Sx)[(size_t)kb * nrows_x + src_row];
            } else {
                rsc = Sx[(size_t)kb * nrows_x + src_row];
            }
        }
    };
    auto store_lds = [&](const int kb) {
        if (!is_x) {
            float * sw_dst0 = is_up ? swu_s[0] : swg_s[0];
            float * sw_dst1 = is_up ? swu_s[1] : swg_s[1];
            uint32_t * swh0 = is_up ? swu_h2[0] : swg_h2[0];
            uint32_t * swh1 = is_up ? swu_h2[1] : swg_h2[1];
            float * swf0 = is_up ? swu_f[0] : swg_f[0];
            float * swf1 = is_up ? swu_f[1] : swg_f[1];
            float * swf2 = is_up ? swu_f[2] : swg_f[2];
            float * swf3 = is_up ? swu_f[3] : swg_f[3];
            uint2 * a_dst = reinterpret_cast<uint2 *>((is_up ? As_u : As_g) + r_w * LD);
            if (valid_w) {
                if constexpr (WTYPE == 0) {
                    const uint32_t * wu = rw;
                    const uint32_t q00 = (wu[0] >> 16) | (wu[1] << 16);
                    const uint32_t q01 = (wu[1] >> 16) | (wu[2] << 16);
                    const uint32_t q02 = (wu[2] >> 16) | (wu[3] << 16);
                    const uint32_t q03 = (wu[3] >> 16) | (wu[4] << 16);
                    sw_dst0[r_w] = __half2float(__ushort_as_half((unsigned short) (wu[0] & 0xFFFFu)));
                    sw_dst1[r_w] = __half2float(__ushort_as_half((unsigned short) (wu[4] >> 16)));
                    a_dst[0] = make_uint2(mmb_iq4nl_i4(q00, false, T0, T1, T2, T3), mmb_iq4nl_i4(q01, false, T0, T1, T2, T3));
                    a_dst[1] = make_uint2(mmb_iq4nl_i4(q02, false, T0, T1, T2, T3), mmb_iq4nl_i4(q03, false, T0, T1, T2, T3));
                    a_dst[2] = make_uint2(mmb_iq4nl_i4(q00, true,  T0, T1, T2, T3), mmb_iq4nl_i4(q01, true,  T0, T1, T2, T3));
                    a_dst[3] = make_uint2(mmb_iq4nl_i4(q02, true,  T0, T1, T2, T3), mmb_iq4nl_i4(q03, true,  T0, T1, T2, T3));
                    a_dst[4] = make_uint2(mmb_iq4nl_i4(wu[5], false, T0, T1, T2, T3), mmb_iq4nl_i4(wu[6], false, T0, T1, T2, T3));
                    a_dst[5] = make_uint2(mmb_iq4nl_i4(wu[7], false, T0, T1, T2, T3), mmb_iq4nl_i4(wu[8], false, T0, T1, T2, T3));
                    a_dst[6] = make_uint2(mmb_iq4nl_i4(wu[5], true,  T0, T1, T2, T3), mmb_iq4nl_i4(wu[6], true,  T0, T1, T2, T3));
                    a_dst[7] = make_uint2(mmb_iq4nl_i4(wu[7], true,  T0, T1, T2, T3), mmb_iq4nl_i4(wu[8], true,  T0, T1, T2, T3));
                } else if constexpr (WTYPE == 3) {
                    float d0, d1;
                    mmb_iq3s_load_q64(w_row_ptr + (size_t) (kb >> 2) * 110u, kb & 3, grid32, a_dst, d0, d1);
                    sw_dst0[r_w] = d0;
                    sw_dst1[r_w] = d1;
                } else if constexpr (WTYPE == 4) {
                    float d0, d1;
                    mmb_iq3xxs_load_q64(w_row_ptr + (size_t) (kb >> 2) * 98u, kb & 3, grid32, a_dst, d0, d1);
                    sw_dst0[r_w] = d0;
                    sw_dst1[r_w] = d1;
                } else if constexpr (WTYPE == 5) {
                    float d0, d1;
                    mmb_q2_0_load_q64(w_row_ptr + (size_t) kb * 18u, a_dst, d0, d1);
                    sw_dst0[r_w] = d0;
                    sw_dst1[r_w] = d1;
                } else if constexpr (WTYPE == 6) {
                    float d0, d1;
                    mmb_iq2s_load_q64(w_row_ptr + (size_t) (kb >> 2) * 82u, kb & 3, grid64, a_dst, d0, d1);
                    sw_dst0[r_w] = d0;
                    sw_dst1[r_w] = d1;
                } else if constexpr (WTYPE == 7) {
                    float d0, d1;
                    mmb_iq2xs_load_q64(w_row_ptr + (size_t) (kb >> 2) * 74u, kb & 3, grid64, a_dst, d0, d1);
                    sw_dst0[r_w] = d0;
                    sw_dst1[r_w] = d1;
                } else if constexpr (WTYPE == 8) {
                    float d0, d1;
                    mmb_iq2xxs_load_q64(w_row_ptr + (size_t) (kb >> 2) * 66u, kb & 3, grid64, a_dst, d0, d1);
                    sw_dst0[r_w] = d0;
                    sw_dst1[r_w] = d1;
                } else if constexpr (WTYPE == 9 || WTYPE == 10) {
                    const int j = kb & 3;
                    uint32_t sc0, m0v, sc1, m1v;
                    const int s0 = 2 * j;
                    if (s0 < 4) {
                        const int sh0 = 8 * s0, sh1 = sh0 + 8;
                        sc0 = (kp0.y >> sh0) & 0x3F;  m0v = (kp0.z >> sh0) & 0x3F;
                        sc1 = (kp0.y >> sh1) & 0x3F;  m1v = (kp0.z >> sh1) & 0x3F;
                    } else {
                        const int sh0 = 8 * (s0 - 4), sh1 = sh0 + 8;
                        sc0 = ((kp0.w >> sh0) & 0x0F) | ((((kp0.y >> sh0) >> 6) & 3) << 4);
                        m0v = (((kp0.w >> sh0) >> 4) & 0x0F) | ((((kp0.z >> sh0) >> 6) & 3) << 4);
                        sc1 = ((kp0.w >> sh1) & 0x0F) | ((((kp0.y >> sh1) >> 6) & 3) << 4);
                        m1v = (((kp0.w >> sh1) >> 4) & 0x0F) | ((((kp0.z >> sh1) >> 6) & 3) << 4);
                    }
                    const half2 dm = __builtin_bit_cast(half2, kp0.x) * make_half2(1.0f, -1.0f);
                    swh0[r_w] = __builtin_bit_cast(uint32_t, dm * make_half2((uint8_t) sc0, (uint8_t) m0v));
                    swh1[r_w] = __builtin_bit_cast(uint32_t, dm * make_half2((uint8_t) sc1, (uint8_t) m1v));
                    if constexpr (WTYPE == 9) {
                        a_dst[0] = make_uint2(kp1.x & 0x0F0F0F0Fu, kp1.y & 0x0F0F0F0Fu);
                        a_dst[1] = make_uint2(kp1.z & 0x0F0F0F0Fu, kp1.w & 0x0F0F0F0Fu);
                        a_dst[2] = make_uint2(kp2.x & 0x0F0F0F0Fu, kp2.y & 0x0F0F0F0Fu);
                        a_dst[3] = make_uint2(kp2.z & 0x0F0F0F0Fu, kp2.w & 0x0F0F0F0Fu);
                        a_dst[4] = make_uint2((kp1.x >> 4) & 0x0F0F0F0Fu, (kp1.y >> 4) & 0x0F0F0F0Fu);
                        a_dst[5] = make_uint2((kp1.z >> 4) & 0x0F0F0F0Fu, (kp1.w >> 4) & 0x0F0F0F0Fu);
                        a_dst[6] = make_uint2((kp2.x >> 4) & 0x0F0F0F0Fu, (kp2.y >> 4) & 0x0F0F0F0Fu);
                        a_dst[7] = make_uint2((kp2.z >> 4) & 0x0F0F0F0Fu, (kp2.w >> 4) & 0x0F0F0F0Fu);
                    } else {
                        const uint32_t sh0 = 2 * j, sh1 = 2 * j + 1;
                        auto q5pair = [&](const uint32_t wa, const uint32_t wb, const uint32_t ha, const uint32_t hb, const bool high) {
                            const uint32_t qa = high ? ((wa >> 4) & 0x0F0F0F0Fu) : (wa & 0x0F0F0F0Fu);
                            const uint32_t qb = high ? ((wb >> 4) & 0x0F0F0F0Fu) : (wb & 0x0F0F0F0Fu);
                            const uint32_t sh = high ? sh1 : sh0;
                            return make_uint2(qa | (((ha >> sh) & 0x01010101u) << 4),
                                              qb | (((hb >> sh) & 0x01010101u) << 4));
                        };
                        a_dst[0] = q5pair(kp1.x, kp1.y, kp3.x, kp3.y, false);
                        a_dst[1] = q5pair(kp1.z, kp1.w, kp3.z, kp3.w, false);
                        a_dst[2] = q5pair(kp2.x, kp2.y, kp4.x, kp4.y, false);
                        a_dst[3] = q5pair(kp2.z, kp2.w, kp4.z, kp4.w, false);
                        a_dst[4] = q5pair(kp1.x, kp1.y, kp3.x, kp3.y, true);
                        a_dst[5] = q5pair(kp1.z, kp1.w, kp3.z, kp3.w, true);
                        a_dst[6] = q5pair(kp2.x, kp2.y, kp4.x, kp4.y, true);
                        a_dst[7] = q5pair(kp2.z, kp2.w, kp4.z, kp4.w, true);
                    }
                } else if constexpr (WTYPE == 11) {
                    const int j = kb & 3;
                    const int part = j & 1;
                    const uint32_t qsh = part ? 4u : 0u;
                    auto conv = [&](const uint32_t ql, const uint32_t qh, const uint32_t sh) {
                        uint32_t nb = part ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
                        nb |= ((qh >> sh) & 0x03030303u) << 4;
                        return __vsub4(nb, 0x20202020u);
                    };
                    a_dst[0] = make_uint2(conv(kp0.x, kp4.x, qsh), conv(kp0.y, kp4.y, qsh));
                    a_dst[1] = make_uint2(conv(kp0.z, kp4.z, qsh), conv(kp0.w, kp4.w, qsh));
                    a_dst[2] = make_uint2(conv(kp1.x, kp5.x, qsh), conv(kp1.y, kp5.y, qsh));
                    a_dst[3] = make_uint2(conv(kp1.z, kp5.z, qsh), conv(kp1.w, kp5.w, qsh));
                    a_dst[4] = make_uint2(conv(kp2.x, kp4.x, qsh + 2u), conv(kp2.y, kp4.y, qsh + 2u));
                    a_dst[5] = make_uint2(conv(kp2.z, kp4.z, qsh + 2u), conv(kp2.w, kp4.w, qsh + 2u));
                    a_dst[6] = make_uint2(conv(kp3.x, kp5.x, qsh + 2u), conv(kp3.y, kp5.y, qsh + 2u));
                    a_dst[7] = make_uint2(conv(kp3.z, kp5.z, qsh + 2u), conv(kp3.w, kp5.w, qsh + 2u));
                    const float d_f = (float) __builtin_bit_cast(_Float16, (uint16_t) kps1);
                    swf0[r_w] = (float) (int8_t) ((kps0 >> 0)  & 0xFF) * d_f;
                    swf1[r_w] = (float) (int8_t) ((kps0 >> 8)  & 0xFF) * d_f;
                    swf2[r_w] = (float) (int8_t) ((kps0 >> 16) & 0xFF) * d_f;
                    swf3[r_w] = (float) (int8_t) ((kps0 >> 24) & 0xFF) * d_f;
                } else {
                    const int q4i = kb & 3;
                    const uint16_t dh_bits = (uint16_t) rw[0];
                    const uint32_t sh = rw[1];
                    const uint32_t sl = rw[2];
                    const int sA = (int) ((sl & 0xfu) | (((sh >> (4 * q4i))     & 3u) << 4));
                    const int sB = (int) ((sl >> 4)  | (((sh >> (4 * q4i + 2)) & 3u) << 4));
                    const float dh = mmb_h2f(dh_bits);
                    sw_dst0[r_w] = dh * (float) (sA - 32);
                    sw_dst1[r_w] = dh * (float) (sB - 32);
                    const uint32_t * qp = rw + 3;
                    a_dst[0] = make_uint2(mmb_iq4nl_i4(qp[0], false, T0, T1, T2, T3), mmb_iq4nl_i4(qp[1], false, T0, T1, T2, T3));
                    a_dst[1] = make_uint2(mmb_iq4nl_i4(qp[2], false, T0, T1, T2, T3), mmb_iq4nl_i4(qp[3], false, T0, T1, T2, T3));
                    a_dst[2] = make_uint2(mmb_iq4nl_i4(qp[0], true,  T0, T1, T2, T3), mmb_iq4nl_i4(qp[1], true,  T0, T1, T2, T3));
                    a_dst[3] = make_uint2(mmb_iq4nl_i4(qp[2], true,  T0, T1, T2, T3), mmb_iq4nl_i4(qp[3], true,  T0, T1, T2, T3));
                    a_dst[4] = make_uint2(mmb_iq4nl_i4(qp[4], false, T0, T1, T2, T3), mmb_iq4nl_i4(qp[5], false, T0, T1, T2, T3));
                    a_dst[5] = make_uint2(mmb_iq4nl_i4(qp[6], false, T0, T1, T2, T3), mmb_iq4nl_i4(qp[7], false, T0, T1, T2, T3));
                    a_dst[6] = make_uint2(mmb_iq4nl_i4(qp[4], true,  T0, T1, T2, T3), mmb_iq4nl_i4(qp[5], true,  T0, T1, T2, T3));
                    a_dst[7] = make_uint2(mmb_iq4nl_i4(qp[6], true,  T0, T1, T2, T3), mmb_iq4nl_i4(qp[7], true,  T0, T1, T2, T3));
                }
            } else {
                sw_dst0[r_w] = 0.0f; sw_dst1[r_w] = 0.0f;
                if constexpr (WTYPE >= 9) {
                    swh0[r_w] = 0u; swh1[r_w] = 0u;
                    swf0[r_w] = 0.0f; swf1[r_w] = 0.0f; swf2[r_w] = 0.0f; swf3[r_w] = 0.0f;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) a_dst[j] = make_uint2(0u, 0u);
            }
        } else if (r_t < BN) {
            uint2 * b_dst = reinterpret_cast<uint2 *>(Bs + r_t * LD);
            if (valid_x) {
                if constexpr (WTYPE >= 9) {
                    sx_r[0][r_t] = rsc2.x; sx_r[1][r_t] = rsc2.y;
                } else {
                    sx_s[0][r_t] = rsc.x; sx_s[1][r_t] = rsc.y;
                }
                b_dst[0] = make_uint2(rx0.x, rx0.y);
                b_dst[1] = make_uint2(rx0.z, rx0.w);
                b_dst[2] = make_uint2(rx1.x, rx1.y);
                b_dst[3] = make_uint2(rx1.z, rx1.w);
                b_dst[4] = make_uint2(rx2.x, rx2.y);
                b_dst[5] = make_uint2(rx2.z, rx2.w);
                b_dst[6] = make_uint2(rx3.x, rx3.y);
                b_dst[7] = make_uint2(rx3.z, rx3.w);
            } else {
                sx_s[0][r_t] = 0.0f; sx_s[1][r_t] = 0.0f;
                if constexpr (WTYPE >= 9) {
                    sx_r[0][r_t] = 0u; sx_r[1][r_t] = 0u;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) b_dst[j] = make_uint2(0u, 0u);
            }
        }
    };

    prefetch(0);
    for (int kb = 0; kb < nb64; ++kb) {
        store_lds(kb);
        __syncthreads();
        if (kb + 1 < nb64) prefetch(kb + 1);

#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 2; ++ib) {
            const int k_off = ib * 32;
            const int ro = (w_m * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
            if constexpr (WTYPE == 11) {
                const mmb_i8_frag_t ag0 = mmb_i8_ld_frag(As_g + ro);
                const mmb_i8_frag_t au0 = mmb_i8_ld_frag(As_u + ro);
                const mmb_i8_frag_t ag1 = mmb_i8_ld_frag(As_g + ro + 16);
                const mmb_i8_frag_t au1 = mmb_i8_ld_frag(As_u + ro + 16);
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    const int t = w_n * WN_COLS + in * 16 + l16;
                    const int bo = t * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                    const mmb_i8_frag_t b0 = mmb_i8_ld_frag(Bs + bo);
                    const mmb_i8_frag_t b1 = mmb_i8_ld_frag(Bs + bo + 16);
                    const float dB = __uint_as_float(sx_r[ib][t]);
                    mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                    const mmb_i8_v8i cg0 = mmb_i8_wmma(ag0, b0, z);
                    const mmb_i8_v8i cg1 = mmb_i8_wmma(ag1, b1, z);
                    const mmb_i8_v8i cu0 = mmb_i8_wmma(au0, b0, z);
                    const mmb_i8_v8i cu1 = mmb_i8_wmma(au1, b1, z);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rowm = w_m * 16 + MMB_I8_ACC_M(e, hi);
                        const float sg0 = swg_f[2 * ib][rowm];
                        const float sg1 = swg_f[2 * ib + 1][rowm];
                        const float su0 = swu_f[2 * ib][rowm];
                        const float su1 = swu_f[2 * ib + 1][rowm];
                        acc_g[in][e] += ((float) cg0[e] * sg0) * dB;
                        acc_g[in][e] += ((float) cg1[e] * sg1) * dB;
                        acc_u[in][e] += ((float) cu0[e] * su0) * dB;
                        acc_u[in][e] += ((float) cu1[e] * su1) * dB;
                    }
                }
            } else if constexpr (WTYPE == 9 || WTYPE == 10) {
                const mmb_i8_frag_t ag0 = mmb_i8_ld_frag(As_g + ro);
                const mmb_i8_frag_t au0 = mmb_i8_ld_frag(As_u + ro);
                const mmb_i8_frag_t ag1 = mmb_i8_ld_frag(As_g + ro + 16);
                const mmb_i8_frag_t au1 = mmb_i8_ld_frag(As_u + ro + 16);
                float2 dsBv[TN];
                mmb_i8_frag_t b0[TN], b1[TN];
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    const int t = w_n * WN_COLS + in * 16 + l16;
                    dsBv[in] = __half22float2(__builtin_bit_cast(half2, sx_r[ib][t]));
                    const int bo = t * LD + k_off + MMB_I8_FRAG_OFFSET(hi);
                    b0[in] = mmb_i8_ld_frag(Bs + bo);
                    b1[in] = mmb_i8_ld_frag(Bs + bo + 16);
                }
#pragma unroll
                for (int in = 0; in < TN; ++in) {
                    mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                    mmb_i8_v8i cg = mmb_i8_wmma(ag0, b0[in], z);
                    cg = mmb_i8_wmma(ag1, b1[in], cg);
                    mmb_i8_v8i cu = mmb_i8_wmma(au0, b0[in], z);
                    cu = mmb_i8_wmma(au1, b1[in], cu);
                    const float2 dsB = dsBv[in];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rowm = w_m * 16 + MMB_I8_ACC_M(e, hi);
                        const float2 dg = __half22float2(__builtin_bit_cast(half2, swg_h2[ib][rowm]));
                        const float2 du = __half22float2(__builtin_bit_cast(half2, swu_h2[ib][rowm]));
                        const float cfg = (float) cg[e];
                        const float cfu = (float) cu[e];
                        acc_g[in][e] += dg.x * dsB.x * cfg;
                        acc_g[in][e] += dg.y * dsB.y;
                        acc_u[in][e] += du.x * dsB.x * cfu;
                        acc_u[in][e] += du.y * dsB.y;
                    }
                }
            } else {
                mmb_i8_v8i cg[TN], cu[TN];
                {
                    const mmb_i8_frag_t ag = mmb_i8_ld_frag(As_g + ro);
                    const mmb_i8_frag_t au = mmb_i8_ld_frag(As_u + ro);
#pragma unroll
                    for (int in = 0; in < TN; ++in) {
                        const mmb_i8_frag_t b = mmb_i8_ld_frag(Bs + (w_n * WN_COLS + in * 16 + l16) * LD + k_off + MMB_I8_FRAG_OFFSET(hi));
                        mmb_i8_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                        cg[in] = mmb_i8_wmma(ag, b, z);
                        cu[in] = mmb_i8_wmma(au, b, z);
                    }
                }
                {
                    const mmb_i8_frag_t ag = mmb_i8_ld_frag(As_g + ro + 16);
                    const mmb_i8_frag_t au = mmb_i8_ld_frag(As_u + ro + 16);
#pragma unroll
                    for (int in = 0; in < TN; ++in) {
                        const mmb_i8_frag_t b = mmb_i8_ld_frag(Bs + (w_n * WN_COLS + in * 16 + l16) * LD + k_off + 16 + MMB_I8_FRAG_OFFSET(hi));
                        cg[in] = mmb_i8_wmma(ag, b, cg[in]);
                        cu[in] = mmb_i8_wmma(au, b, cu[in]);
                    }
                }
                float dBv[TN];
#pragma unroll
                for (int in = 0; in < TN; ++in) dBv[in] = sx_s[ib][w_n * WN_COLS + in * 16 + l16];
                {
                    float dg[8];
                    mmb_i8_load_dA(swg_s[ib], w_m * 16, hi, dg);
#pragma unroll
                    for (int in = 0; in < TN; ++in) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc_g[in][e] = fmaf((float) cg[in][e] * dg[e], dBv[in], acc_g[in][e]);
                        }
                    }
                }
                {
                    float du[8];
                    mmb_i8_load_dA(swu_s[ib], w_m * 16, hi, du);
#pragma unroll
                    for (int in = 0; in < TN; ++in) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc_u[in][e] = fmaf((float) cu[in][e] * du[e], dBv[in], acc_u[in][e]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    {
#pragma unroll
        for (int in = 0; in < TN; ++in) {
            const int lc = w_n * WN_COLS + in * 16 + l16;
            if (lc < cnt) {
                const int dr = ids_dst[r0 + lc];
                if (dr >= 0) {
                    const int mb = m0 + w_m * 16;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int m = mb + MMB_I8_ACC_M(e, hi);
                        if (m < M) {
                            const float v = acc_u[in][e] * ggml_cuda_op_silu_single(acc_g[in][e]);
                            if (store_f32) D_glu[(size_t)dr * (size_t)M + m] = v;
                            if (Dh) Dh[(size_t)dr * (size_t)M + m] = mmb_f2bf(v);
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(Wg); GGML_UNUSED(Wu); GGML_UNUSED(expert_bytes); GGML_UNUSED(X); GGML_UNUSED(Sx);
    GGML_UNUSED(ids_src); GGML_UNUSED(ids_dst); GGML_UNUSED(bounds); GGML_UNUSED(desc);
    GGML_UNUSED(D_glu); GGML_UNUSED(Dh); GGML_UNUSED(store_f32); GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(nrows_x);
    GGML_UNUSED(Wg_arena); GGML_UNUSED(prs_g); GGML_UNUSED(prs_slots_g);
    GGML_UNUSED(Wu_arena); GGML_UNUSED(prs_u); GGML_UNUSED(prs_slots_u);
#endif
}

static void mmb_routed_exact_gemm_launch(const ggml_tensor * w, cudaStream_t stream,
        const uint8_t * W, const size_t eb, const uint8_t * X, const float2 * Sx,
        const int32_t * ids_src, const int32_t * ids_dst, const int32_t * bounds,
        const uint32_t * desc_big, const uint32_t * desc_small, float * D, uint16_t * Dh, const bool store_f32,
        const int M, const int K, const int nrows_x, const int nbig_max, const int nsmall_max, const int dev,
        const uint8_t * W_arena = nullptr, const int32_t * prs = nullptr, const int prs_slots = 0,
        const bool act = false, const float act_scale = 0.0f, const float act_softcap = 0.0f,
        const uint32_t * desc96 = nullptr, const uint32_t * desc64 = nullptr, const uint32_t * desc32 = nullptr,
        const bool tail = false, const int nmid_max = 0, const bool compact_x = false) {
    dim3 gbig((M + 127) / 128, nbig_max), gsmall((M + 63) / 64, nsmall_max);
    if (w->type == GGML_TYPE_IQ4_NL) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq4nl_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq4nl_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 0><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 0><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    } else if (w->type == GGML_TYPE_IQ3_S) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq3s_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq3s_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 3><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 3><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    } else if (w->type == GGML_TYPE_IQ3_XXS) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq3xxs_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq3xxs_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 4><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 4><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    } else if (w->type == GGML_TYPE_Q2_0) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].q20_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].q20_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 5><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 5><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    } else if (w->type == GGML_TYPE_IQ2_S) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq2s_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq2s_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 6><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 6><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    } else if (w->type == GGML_TYPE_IQ2_XS) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq2xs_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq2xs_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 7><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 7><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    } else if (w->type == GGML_TYPE_IQ2_XXS) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq2xxs_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq2xxs_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 8><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 8><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    } else if (w->type == GGML_TYPE_MXFP4) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].mxfp4_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].mxfp4_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        if (tail) {
            // WIP STEP 4b: BN=128 full tiles + BN=96 single-tile / BN=64 / BN=32 tails (all BM=128).
            const dim3 gmid((M + 127) / 128, nmid_max);
            const uint32_t * const d96 = desc96 != nullptr ? desc96 : desc_small;
            const uint32_t * const d64 = desc64 != nullptr ? desc64 : desc_small;
            const uint32_t * const d32 = desc32 != nullptr ? desc32 : desc_small;
            if (act) {
                mmb_routed_exact_gemm_kernel<128, 128, 2, true><<<gbig, 256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, act_scale, act_softcap, 32, compact_x);
                mmb_routed_exact_gemm_kernel<128,  96, 2, true><<<gmid, 256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, d96,     D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, act_scale, act_softcap, 32, compact_x);
                mmb_routed_exact_gemm_kernel<128,  64, 2, true><<<gmid, 256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, d64,     D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, act_scale, act_softcap, 32, compact_x);
                mmb_routed_exact_gemm_kernel<128,  32, 2, true><<<gmid, 256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, d32,     D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, act_scale, act_softcap, 32, compact_x);
            } else {
                mmb_routed_exact_gemm_kernel<128, 128, 2><<<gbig, 256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, 0.0f, 0.0f, 32, compact_x);
                mmb_routed_exact_gemm_kernel<128,  96, 2><<<gmid, 256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, d96,     D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, 0.0f, 0.0f, 32, compact_x);
                mmb_routed_exact_gemm_kernel<128,  64, 2><<<gmid, 256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, d64,     D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, 0.0f, 0.0f, 32, compact_x);
                mmb_routed_exact_gemm_kernel<128,  32, 2><<<gmid, 256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, d32,     D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, 0.0f, 0.0f, 32, compact_x);
            }
        } else if (act) {
            mmb_routed_exact_gemm_kernel<128, 128, 2, true><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, act_scale, act_softcap, 0, compact_x);
            mmb_routed_exact_gemm_kernel< 64,  32, 2, true><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, act_scale, act_softcap, 0, compact_x);
        } else {
            mmb_routed_exact_gemm_kernel<128, 128, 2><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, 0.0f, 0.0f, 0, compact_x);
            mmb_routed_exact_gemm_kernel< 64,  32, 2><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots, 0.0f, 0.0f, 0, compact_x);
        }
    } else if (w->type == GGML_TYPE_Q4_K) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].q4k_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].q4k_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 9><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 9><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    } else if (w->type == GGML_TYPE_Q5_K) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].q5k_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].q5k_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 10><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 10><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    } else if (w->type == GGML_TYPE_Q6_K) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].q6k_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].q6k_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 11><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 11><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    } else {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq4xs_gemm_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq4xs_gemm_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_gemm_kernel<128, 128, 1><<<gbig,   256, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
        mmb_routed_exact_gemm_kernel< 64,  32, 1><<<gsmall, 128, 0, stream>>>(W, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, W_arena, prs, prs_slots);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void mmb_routed_exact_glu_launch(const ggml_tensor * gw, cudaStream_t stream,
        const uint8_t * Wg, const uint8_t * Wu, const size_t eb, const uint8_t * X, const float2 * Sx,
        const int32_t * ids_src, const int32_t * ids_dst, const int32_t * bounds,
        const uint32_t * desc_big, const uint32_t * desc_small, float * D, uint16_t * Dh, const bool store_f32,
        const int M, const int K, const int nrows_x, const int nbig_max, const int nsmall_max, const int dev,
        const uint8_t * Wg_arena = nullptr, const int32_t * prs_g = nullptr, const int prs_slots_g = 0,
        const uint8_t * Wu_arena = nullptr, const int32_t * prs_u = nullptr, const int prs_slots_u = 0) {
    dim3 gbig((M + 63) / 64, nbig_max), gsmall((M + 63) / 64, nsmall_max);
    if (gw->type == GGML_TYPE_IQ4_NL) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq4nl_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq4nl_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 0><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 0><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    } else if (gw->type == GGML_TYPE_IQ3_S) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq3s_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq3s_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 3><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 3><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    } else if (gw->type == GGML_TYPE_IQ3_XXS) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq3xxs_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq3xxs_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 4><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 4><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    } else if (gw->type == GGML_TYPE_Q2_0) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].q20_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].q20_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 5><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 5><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    } else if (gw->type == GGML_TYPE_IQ2_S) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq2s_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq2s_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 6><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 6><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    } else if (gw->type == GGML_TYPE_IQ2_XS) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq2xs_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq2xs_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 7><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 7><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    } else if (gw->type == GGML_TYPE_IQ2_XXS) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq2xxs_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq2xxs_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 8><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 8><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    } else if (gw->type == GGML_TYPE_Q4_K) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].q4k_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].q4k_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 9><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 9><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    } else if (gw->type == GGML_TYPE_Q5_K) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].q5k_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].q5k_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 10><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 10><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    } else if (gw->type == GGML_TYPE_Q6_K) {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].q6k_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].q6k_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 11><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 11><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    } else {
        if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            g_mmb_routed_exact_census[dev].iq4xs_glu_big.fetch_add(1, std::memory_order_relaxed);
            g_mmb_routed_exact_census[dev].iq4xs_glu_small.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_routed_exact_glu_kernel<128, 1><<<gbig,   256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_big,   D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
        mmb_routed_exact_glu_kernel< 32, 1><<<gsmall, 256, 0, stream>>>(Wg, Wu, eb, X, Sx, ids_src, ids_dst, bounds, desc_small, D, Dh, store_f32, M, K, nrows_x, Wg_arena, prs_g, prs_slots_g, Wu_arena, prs_u, prs_slots_u);
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif

// ---------------------------------------------------------------------------------------------
// Per-arch tuning defaults (S11 of wip/mmb-general/gfx1201-porting.md, §7 point 3).
//
// Every `mmb_*` tunable is now `env override || arch default`, and the arch default is selected from
// the device cc -- so gfx1151 (RDNA3_5), gfx1201 (RDNA4) and gfx1100 (RDNA3_0) can hold *different*
// values without the user setting anything.  The previous state was env-only with gfx1151 values, so
// no arch could differ without a wall of env vars -- which also made profiler runs hard to trust
// (the porting plan §12.5 env-flakiness note).
//
// The RDNA4 row carries only values that have been **measured** on gfx1201 (records under
// wip/mmb-general/); every other field keeps the gfx1151 value, which is exactly the pre-S11
// behaviour.  There is no invented per-arch tuning here -- this table is what makes the per-arch
// tuning *possible* (and visible: `GGML_CUDA_MMB_CFG=1` dumps the resolved config once).
//
// The two weight-type policies (`mmb_wtype_mask`, `mmb_dense_tmask`) and the master gate
// (`mmb_enabled`) already select on the cc and are left where they are; they are documented in the
// same dump.
enum mmb_geom_id { MMB_GEOM_GFX11_SPLIT = 0, MMB_GEOM_R4_256x128 = 1 };

struct mmb_arch_cfg {
    int  min_t          = 512;   // prefill-only: n_tokens >= this may use mmb
    int  glu_thresh     = 32;    // expert rows >= this take the BN=128 routed-GLU tile
    int  routed_thresh  = 32;    // expert rows >= this take the BN=128 routed tile
    int  tall_mode      = 2;     // 0 off, 1 narrow tall-M tile, 2 wide (iq4_nl HC down/inject)
    int  tiny_m         = 1;     // warp-per-token F32 kernel for M <= 8 (the hc *_inject pair)
    int  tiny_tt        = 1;     // tokens per warp in that kernel
    int  f32split_mode  = 1;     // 0 off, 1 shape-aware, 2 every F32 GEMM through mmb
    int  f32split_min_k = 0;
    int  f32split_min_m = 128;   // the MoE router (M=512) wins on mmb; the M=4 inject pair does not
    int  cache_max      = 4;     // activation-conversion cache entries
    int  shadow_mode    = 0;     // bf16 weight shadow
    int  shadow_cap_mb  = 6144;
    int  iq3xxs_glu     = 0;     // fused IQ3_XXS routed GLU (measured a net loss on gfx1151)
    // hc16 is OFF by default (issue #431, r425).  On gfx1151 the HC16 gate's BF16 producer slot corrupts a
    // LONG PREFILL: the canonical 5.3K-token prose chat, the reporter's ~71K prompt, and a chat continuation
    // chunk of at least mmb_min_t all reach it (the first decoded token becomes a run of one character); a
    // ~600-token prefill does not.  The HC16 marking passes are RDNA3_5-only and RDNA4 already had this off;
    // a build that wants the old arm can opt in with GGML_CUDA_MMB_HC16=1.  Do not flip it back on until the
    // slot/mark lifetime is fixed: scripts/gate-mmb-hc16.sh pins the default and keeps the corrupt arm as its
    // control.
    int  hc16           = 0, down16 = 0, gatemix = 1, blk16 = 0, res16 = 0;   // gatemix default ON (policy 2026-09-21; RDNA3_5-only at its call site)
    int  glu            = 1;     // fused routed gate+up+GLU
    int  bf16w          = 1;     // BF16 dense weights
    int  bf16_dense     = 0;     // BF16 dense weights take MMB even where mmb_dense_flag() is off (see mmb_bf16_dense)
    int  bf16_min_t     = 512;   // n_tokens >= this may take the BF16 dense tile (see mmb_bf16_min_t)
    int  tiny_m_bf16    = 0;     // the tiny-M warp-per-token kernel for BF16 weights with M <= 8 (see mmb_tiny_m_bf16_ok)
    int  small_tile     = 0;     // BF16 dense on the R4 path: smaller tiles when the 256x128 grid is small (see mmb_small_tile_grid)
    int  small_grid     = 64;    // ... the workgroup count a tile must reach to be taken
    int  routed         = 1;     // the routed MoE (MUL_MAT_ID) path + its fused GLU
    int  dense_geom     = MMB_GEOM_GFX11_SPLIT;  // see mmb_geom_id
    int  big_q4k_only   = 0;     // 128x256 dense tile only for Q4_K weights (others take 128x128)
};

static mmb_arch_cfg mmb_arch_defaults(const int cc) {
    mmb_arch_cfg c;   // the gfx1151 / pre-S11 values for every field
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        // S10: the gfx1151-tuned 128x256/128x128 dense split is LDS-bound (55296 B -> 1 workgroup
        // per CU) and leaves half of the 256 threads idle in the A dequant; a single 256x128 tile
        // (WTM=64, WTN=64, TM=TN=4, the same 55296 B) makes the IQ3_S dense GEMM beat the delivery
        // MMQ by 4.5 %.  See wip/mmb-general/gfx1201-s10-dense-geometry.md.
        c.dense_geom = MMB_GEOM_R4_256x128;
        // S12: the routed MoE path LOSES on RDNA4 on every model measured, because the delivery's
        // block-13 `mul_mat_q_routed_compact` is already a good fused expert kernel and standing it
        // down costs an extra `mm_ids_helper` launch.  Interleaved r=3, two rounds (pp8192 /
        // pp32768), routed ON -> OFF:
        //   35B-A3B UD-Q3_K_M (qwen35moe)   -1.44 / -1.39 %  ->  -0.05 / -0.09 %
        //   Flash-Next IQ4_XS (qwen4exp)    +2.3  / +1.8  %  ->  +6.6  / +5.4  %
        // i.e. the routed path was *masking* most of the qwen4exp HC win.  This reverses S7's
        // routed decision -- S7's +6.7 % MoE number does not reproduce on the unmodified S7 binary
        // (it now measures -1.4 %), see gfx1201-s10-dense-geometry.md §6.  The sub-knobs below
        // (glu/iq3xxs_glu/routed_thresh) are therefore inert on RDNA4.
        c.routed = 0;
        // S13: the F32 split tile had been gated behind mmb_dense_flag() (S7 bundled them), which is
        // off on RDNA4 -- so it never ran.  It should: measured against the delivery at each depth it
        // is -0.3 % at pp8192, +0.9 % at pp32768, +1.00 % at pp65536 and +1.22 % at pp98304 on
        // Flash-Next IQ4_XS (interleaved r=3), i.e. it costs a fraction of a percent at the start and
        // pays >1 % once the context is deep -- which is where the time actually goes.  The tiny-M
        // kernel (below) is the bigger win but flatter.  See the f32w comment and
        // wip/mmb-general/gfx1201-s13-f32-hc16.md.
        c.f32split_mode = 1;
        c.tiny_m       = 1;
        // BF16 dense weights (qwen4exp hc mixer, BF16 router, shared-expert gate): with hipBLASLt off
        // (ROCBLAS_USE_HIPBLASLT=0, the determinism control) these GEMMs run on rocBLAS's own Tensile kernels,
        // which cost a GSQ IQ3_S Flash-Next about a third of its prefill.  mmb_dense_flag() stays off on RDNA4
        // (the quantized dense GEMMs are no faster on MMB there), so BF16 gets its own switch, applied only
        // while hipBLASLt is off (mmb_bf16_dense).  Floor 33 = above the MMVF band.
        c.bf16_dense   = 1;
        c.bf16_min_t   = MMVF_MAX_BATCH_SIZE_FLAT + 1;
        // The hc gate's BF16 side copy (slot 1, 2*T*M bytes, ~84 MB at T 4096) is only read where the
        // graph marks the output BF16-only, and those marking passes are RDNA3_5-only -- on RDNA4 it was written and
        // never read.  Off: IQ3_S pf31k +2 %, every hash identical.  GGML_CUDA_MMB_HC16=1 restores it.
        c.hc16         = 0;
        c.tiny_m_bf16  = 1;
        c.small_tile   = 1;
        // gatemix: the kernel's arch-aware `mmb_frag_t`/`mmb_wmma_bf16`/`MMB_ACC_M` shim runs on
        // gfx12 too, and the fusion is bit-identical to the GEMM+sigmoid+mix chain.  Ported to RDNA4
        // 2026-09-24 (gfx1201): +5.8 %/+5.4 %/+5.3 % qwen4exp IQ4_NL prefill at pp8192/32768/65536,
        // byte-identical greedy text.  `LLAMA_HC_GATEMIX=0` is the opt-out.
        c.gatemix      = 1;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        // gfx1100 S6/S7: the F32 MoE-router split TILE is a loss here (gemma-26B-A4B -3.1 %,
        // 35B-A3B -3.0 % at pp8192 and -2.4 % at pp32768), unlike RDNA4 where it wins at depth.
        // Disable the split tile on RDNA3_0; the tiny-M kernel is qwen4exp-only on gfx1100 and
        // keeps its default.  NOTE: gfx1100 was only measured to pp32768 -- re-check pp65536+
        // before finalising (see gfx1100-porting.md 14.5).
        c.f32split_mode = 0;
        // gatemix: the generalized hc_gate_mix path is default ON on RDNA3_0 too (r536): at
        // mmb_min_t() it uses the same BF16-WMMA arithmetic as the non-RDNA4 MMB dense default
        // (Qwen4 UD-IQ4_NL measured -0.000002 / 100.000 % KLD and +1.7 % pp2048 against
        // LLAMA_HC_GATEMIX=0), so it is enabled by default.  LLAMA_HC_GATEMIX=0 is the opt-out.
        c.gatemix       = 1;
        // The 128x256 dense tile spills to scratch on gfx1100 for most weight types (Q6_K 148 B,
        // Q5_K 104, Q3_K 56, BF16 48 per thread; Q4_K does not), and under WSL a spilling MMB prefill
        // kernel together with the spilling head-256 WMMA FA kernel faults the queue with
        // HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION (r62, gfx1100 under WSL2: llama-bench pp2048 4/4
        // runs, 0/4 with this rule; on r59 a server soak also had 0/8 with GGML_CUDA_MMB=0 and 0/8
        // with GGML_CUDA_FA_WMMA_256=0).  The 128x128 tile
        // does not spill; keeping Q4_K on 128x256 is +4.5 % / +3.8 % pp2048 at d0 / d16384 over
        // 128x128 for every type (Qwen3.8-27B Q4_K_M).
        c.big_q4k_only  = 1;
        // The routed MoE (MUL_MAT_ID) prefill loses to the block-13 MMQ ids path on gfx1100: the same
        // "the routed path masks what the delivery's fused expert kernel already does better" pattern the
        // RDNA4 row above records, on the reporter's first-party gfx1100 sweep (GitHub issue #385,
        // @noctrex: pp2048 at d0/d8192/d16384 on an IQ4_XS MoE, routed arm -3.7/-6.9/-8.4 % against
        // upstream and +3.2/+3.9/+3.3 % with it off; the MMB-on run also trailed its own off-run at every
        // depth).  Dense MMB is untouched -- the Q4_K_XL +17-20 % and Q8_0 parity in the same A/B are the
        // dense tile's, not this field.  REPRODUCED on this project's own gfx1100 (7900 XTX, Linux,
        // Ornith-1.5-35B-A3B IQ4_XS, pp2048 r3): routed ON -> OFF reads 4854/4070/3553 ->
        // 5060/4256/3671 t/s at d0/d8192/d16384, +4.2/+4.6/+3.3 %, matching the report.  The same A/B on
        // IQ4_NL is neutral (5117/4267/3692 -> 5104/4246/3683), so the loss is the IQ4_XS routed shape's,
        // not a general RDNA3_0 one.  It is a KERNEL-FAMILY switch, so it moves the prefill logits: on that
        // IQ4_XS model the point reads mean KLD 0.007396 / same-top-p 96.667 % against the routed-on arm,
        // which is OVER the absolute limits but NO WORSE than the same-kernel -ub 256 control measured on
        // the spot (0.010867 / 93.333 %) -- the GREEDY-PURITY 46 calibration, and the same-seed greedy text
        // moves at that near-tie (443 chars -> 428).  On the IQ4_NL arm it is 0.001836 / 99.216 % with the
        // text unchanged.  `GGML_CUDA_MMB_ROUTED=1` restores the routed arm on any build (and reads
        // 0.000001 / 100.000 % against the r375 base, i.e. the rest of r376 is inert).
        // r558 (A7): on RDNA3_0 the routed MMB path is now the exact per-32 IQ4_NL/IQ4_XS INT8-WMMA
        // path; on gfx1100 it measured -0.000004 / 100.000 % vs stock and +7.1 / +6.8 % pp2048/4096,
        // so it is default ON there too.  Other routed types stand down to stock MMQ.
        c.routed        = 1;
    }
    // r558 (A7): on RDNA3/RDNA3_5 the exact routed INT8-WMMA IQ4_NL / IQ4_XS path prefers the
    // small BN=32 descriptor up to 64 compact rows per expert; measured on gfx1151 (IQ4_XS MoE,
    // pp512/2048/4096) 64 beats the old 32 threshold by ~+1.5..2 % and is the value every exact
    // routed launch now uses (RDNA4's opt-in BF16 routed row keeps its old 32).
    if (GGML_CUDA_CC_IS_RDNA3(cc)) {
        c.glu_thresh = 64;
        c.routed_thresh = 64;
    }
    // TODO(S12): the routed/GLU thresholds, `tall_mode`, `tiny_m*`, `f32split_*` and `cache_max` are
    // still the gfx1151 values on every arch.  Give RDNA4 its own once they are measured per arch.
    return c;
}

static const mmb_arch_cfg & mmb_cfg() {
    /* Key the per-arch config to the cc of the device the kernel runs on, not the primary:
       a mixed-arch setup froze the devices[0] config for every device, so a gfx1030 secondary
       behind a gfx1100 primary ran RDNA3-tuned MMB kernels on RDNA2 (no WMMA) and zeroed its
       output projection logits (PPL = vocab).  One magic static per branch is exactly per-arch
       because mmb_arch_defaults() only discriminates RDNA4 and RDNA3_0: every cc that reaches the
       fallback gets the same pre-S11 (gfx1151) table.  Add a branch if that ever changes. */
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        static const mmb_arch_cfg c = mmb_arch_defaults(cc);
        return c;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        static const mmb_arch_cfg c = mmb_arch_defaults(cc);
        return c;
    }
    static const mmb_arch_cfg c = mmb_arch_defaults(cc);
    return c;
}

// The config for ONE device, resolved with that device current (mmb_cfg() reads
// `ggml_cuda_get_device()`).  `device < 0` resolves for whatever is current, uncached.
static const mmb_arch_cfg & mmb_cfg_for_device(int device) {
    static mmb_arch_cfg cfg[GGML_CUDA_MAX_DEVICES];
    static bool         init[GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return mmb_cfg();
    }
    if (!init[device]) {
        // Resolve the row with the device THIS TABLE POSITION names current.  `cudaSetDevice`/
        // `cudaGetDevice` speak the runtime's ORDINAL, which a per-arch variant library renumbers (issue #415),
        // so translate -- otherwise a filtered library resolved one device's row while another GPU was
        // current and the arch-specific kernel choice (tile shape, split mode, thresholds) came from the
        // wrong architecture.
        int prev = -1;
        const int physical_device = ggml_cuda_get_physical_device(device);
        const bool changed = cudaGetDevice(&prev) == cudaSuccess && prev != physical_device &&
                             cudaSetDevice(physical_device) == cudaSuccess;
        cfg[device] = mmb_cfg();
        if (changed) {
            (void) cudaSetDevice(prev);
        }
        init[device] = true;
    }
    return cfg[device];
}

// A lazily-resolved, per-DEVICE copy of one policy value: an env override if it is set,
// otherwise `mmb_cfg_for_device()`.  Every call site is its own template instantiation (a
// distinct lambda type), i.e. its own one-slot-per-device cache.
//
// WHY THIS EXISTS (r245): these used to be `static const T v = [] { ... mmb_cfg() ... }();`,
// i.e. a PROCESS-WIDE cache.  `mmb_cfg()` became per-arch in r132, but the FIRST device to
// touch one of these accessors still decided its value for every later device, so on a
// mixed-arch box (gfx1100 + gfx1201, say) the RDNA3_0-only and RDNA4-only rows leaked across
// the pair: `f32split_mode` 0 vs 1, `gatemix` 0 vs 1, `tiny_m` RDNA4-only, `routed` 0 on
// RDNA4, and `dense_geom` R4_256x128 vs the gfx1151 128x256 tile that spills to scratch on
// gfx1100.  Which device won depended on graph order, i.e. the tree's behaviour was
// order-dependent by construction.  A homogeneous box is unaffected: every device resolves
// the same row.
template <typename T, typename F>
static T mmb_policy(F resolve) {
    static T    val[GGML_CUDA_MAX_DEVICES];
    static bool init[GGML_CUDA_MAX_DEVICES] = {};
    const int device = ggml_cuda_get_device();
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return resolve(device);
    }
    if (!init[device]) {
        val[device]  = resolve(device);
        init[device] = true;
    }
    return val[device];
}


// Diagnostics gate for the "first N hits" prints below: off unless GGML_CUDA_MMB_LOG is set (the file's
// long-standing gate; 2 prints more).  They used to be unconditional, which put them on stderr in every
// server log.
static bool mmb_dbg() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_LOG"); return e ? atoi(e) : 0; }();
    return v != 0;
}

// Print the resolved per-arch config + every env override exactly once (GGML_CUDA_MMB_CFG=1, or
// GGML_CUDA_MMB_LOG=1), so a profiler run records what was actually used.
static void mmb_cfg_dump_once(int device = -1) {
    // Once per DEVICE: on a mixed-arch box the config differs per device, and printing only
    // the first one would hide exactly the leak this dump exists to make visible (r245).
    static bool done[GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0) device = ggml_cuda_get_device();
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || done[device]) return;
    done[device] = true;
    const bool on = [] {
        const char * cfg = getenv("GGML_CUDA_MMB_CFG");
        const char * log = getenv("GGML_CUDA_MMB_LOG");
        return (cfg != nullptr && atoi(cfg) != 0) || (log != nullptr && atoi(log) != 0);
    }();
    if (!on) return;
    const int cc = ggml_cuda_info().devices[device].cc;
    const mmb_arch_cfg & c = mmb_cfg_for_device(device);
    fprintf(stderr, "MMB_CFG device=%d cc=0x%x dense_geom=%d min_t=%d glu_thresh=%d routed_thresh=%d tall=%d "
                    "tiny_m=%d/%d f32split=%d(min_m=%d,min_k=%d) cache=%d shadow=%d/%dMB "
                    "hc16=%d down16=%d gatemix=%d blk16=%d res16=%d glu=%d bf16w=%d iq3xxs_glu=%d routed=%d big_q4k_only=%d\n",
            device, cc, c.dense_geom, c.min_t, c.glu_thresh, c.routed_thresh, c.tall_mode,
            c.tiny_m, c.tiny_tt, c.f32split_mode, c.f32split_min_m, c.f32split_min_k, c.cache_max,
            c.shadow_mode, c.shadow_cap_mb, c.hc16, c.down16, c.gatemix, c.blk16, c.res16,
            c.glu, c.bf16w, c.iq3xxs_glu, c.routed, c.big_q4k_only);
}

// NVFP4 and MXFP4 weights dequantized with the E2M1 table held in registers (mmb_fp4_lut4, WTYPE 15 / 14) instead of a table
// load per value (WTYPE 19 / 20, the same values): bit-identical.  gfx1100 Inkling-2-Mini NVFP4 routed MoE GEMMs: GGML_CUDA_MMB_FP4_PERM=0: off.
static bool mmb_fp4_perm() { static const bool on = [] { const char * e = getenv("GGML_CUDA_MMB_FP4_PERM"); return e == nullptr || atoi(e) != 0; }(); return on; }
static size_t mmb_cache_max() { return (size_t) mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_CACHE"); return e ? atoi(e) : mmb_cfg_for_device(d).cache_max; }); }
static const ggml_tensor * mmb_root(const ggml_tensor * t) { return t->view_src ? t->view_src : t; }
// The pool is a stack (see ggml_backend_cuda_context::pool_stack): these buffers are evicted, grown and
// replaced in an order the pool cannot accept, so they are registered and killed through that stack.
static void mmb_buf_del(void * p) { delete (ggml_cuda_pool_alloc<uint16_t> *) p; }
static uint16_t * mmb_cache_insert(ggml_backend_cuda_context & ctx, const ggml_tensor * t, const size_t n) {
    std::vector<mmb_cache_entry> & cache = mmb_state().cache;
    // The cache holds `cache_max` entries and a prefill graph converts one activation per layer, so the entry
    // that is evicted here was KILLED and then sat dead-but-blocked under the newer blocks for the rest of the
    // graph (a LIFO pool block cannot be freed under a newer one): one dead block per layer, the half of
    // GitHub issue #290 the BF16 src1 cache's own churn used to hide.
    //
    // REUSE the evicted block when it is big enough, re-keyed as the newest entry: on this stream that is
    // exactly what its free + reallocate would have produced, minus the churn.  Its previous consumer was
    // enqueued before this conversion, so the stream order still protects it.
    mmb_cache_entry reused;
    bool have_reused = false;
    if (!cache.empty() && cache.size() >= mmb_cache_max()) {
        mmb_cache_entry & old = cache.front();
        if (old.buf != nullptr && old.n >= n) {
            reused = old;
            have_reused = true;
        } else {
            ctx.pool_stack_kill(old.buf);
        }
        cache.erase(cache.begin());
    }
    if (have_reused) {
        cache.push_back({mmb_root(t), t->data, n, reused.buf});
        return cache.back().buf->get();
    }
    // wip/slab-transient-absorption (step 2b-2): NOT pinned any more -- this buffer is released at the end
    // of the compute (`ggml_cuda_mmb_yield_caches`), so it never outlives the graph and the slab's wide band
    // may serve it (or, when the band is not armed, the pool, exactly as before).
    auto * buf = new ggml_cuda_pool_alloc<uint16_t>(ctx.pool(), n);
    ctx.pool_stack_push(buf, (void *) buf->get(), mmb_buf_del, buf->actual_size, ggml_backend_cuda_context::POOL_STACK_MMB);
    cache.push_back({mmb_root(t), t->data, n, buf});
    return buf->get();
}
static const uint16_t * mmb_bf16_activation(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const size_t n, cudaStream_t stream,
                                             const bool producer_ok = false) {
    const ggml_tensor * root = mmb_root(src1);
    for (auto & e : mmb_state().slots) if (e.buf && e.root == root && e.data == src1->data && e.n == n) return e.buf->get();
    for (auto & e : mmb_state().cache) if (e.root == root && e.data == src1->data && e.n == n) return e.buf->get();
    // The qwen4exp prefill producers (hc_combine_norm's xn, dsv4_hc_pre's mixed stream, the hc_post_rms
    // norm) already write the RNE BF16 copy of their output into bf16_src1_cache for the cuBLAS BF16 GEMMs, with the
    // same rounding as mmb_cvt_f32_bf16 (hc_f2bf32 / dsv4_f2bf == mmb_f2bf).  Take it instead of converting again --
    // same key as the cuBLAS lookup (whole view root, same data, stream and size), so the GEMM is bit-identical.
    // Only for the BF16-weight GEMMs routed here by mmb_bf16_dense() (producer_ok): every other caller keeps inserting
    // the activation into the MMB cache, where later lookups (the hc gate-mix fusion) expect it.
    // GGML_CUDA_MMB_PRODUCER_BF16=0: always convert (old).
    static const bool use_producer = [] { const char * e = getenv("GGML_CUDA_MMB_PRODUCER_BF16"); return e == nullptr || atoi(e) != 0; }();
    if (producer_ok && use_producer && ggml_cuda_bf16_src1_cache_on() && src1->data == root->data && ggml_nelements(root) == (int64_t) n) {
        const auto & c = ctx.bf16_src1_cache;
        if (c.buf && c.src1 == root && c.data == root->data && c.stream_no == ctx.curr_stream_no && c.n == (int64_t) n) {
            return (const uint16_t *) c.buf->get();
        }
    }
    uint16_t * buf = mmb_cache_insert(ctx, src1, n);
    { static const int lg = [] { const char * e = getenv("LLAMA_MMB_CVT_LOG"); return e ? atoi(e) : 0; }(); static unsigned cnt = 0;
      if (lg && (int) cnt++ < (lg > 1 ? lg : 200)) fprintf(stderr, "MMB_CVT %s op=%s ne=[%lld,%lld,%lld,%lld] view_src=%s src0=%s(%s) n=%zu data=%p root=%p\n", src1->name, ggml_op_name(src1->op), (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2], (long long) src1->ne[3], src1->view_src ? src1->view_src->name : "-", src1->src[0] ? src1->src[0]->name : "-", src1->src[0] ? ggml_op_name(src1->src[0]->op) : "-", n, src1->data, (const void *) root); }
    mmb_cvt_f32_bf16<<<(unsigned)((n / 8 + 255) / 256), 256, 0, stream>>>((const float *) src1->data, buf, n);
    return buf;
}

// Shadow BF16 copies of IQ4_NL dense weights: dequantised once (same LUT*scale -> BF16 RNE as mmb_dq_row36, so the
// WMMA inputs are bitwise identical) so the dense GEMM runs the dequant-free WTYPE=2 path.
__global__ void mmb_dq_q6k_bf16_kernel(const uint8_t * __restrict__ W, uint16_t * __restrict__ out, const size_t nblocks) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t * p  = W + b * 210;
    const uint8_t * ql = p, * qh = p + 128;
    const int8_t  * sc = (const int8_t *) (p + 192);
    const float d = mmb_h2f(*(const uint16_t *) (p + 208));
    uint16_t * o = out + b * 256;
    for (int n = 0; n < 2; ++n) {
        const uint8_t * QL = ql + 64 * n; const uint8_t * QH = qh + 32 * n; const int8_t * S = sc + 8 * n; uint16_t * Y = o + 128 * n;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((QL[l +  0] & 0xF) | (((QH[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((QL[l + 32] & 0xF) | (((QH[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((QL[l +  0] >>  4) | (((QH[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((QL[l + 32] >>  4) | (((QH[l] >> 6) & 3) << 4)) - 32;
            Y[l +  0] = mmb_f2bf(d * S[is + 0] * q1);
            Y[l + 32] = mmb_f2bf(d * S[is + 2] * q2);
            Y[l + 64] = mmb_f2bf(d * S[is + 4] * q3);
            Y[l + 96] = mmb_f2bf(d * S[is + 6] * q4);
        }
    }
}

__global__ void mmb_dq_iq4nl_bf16_kernel(const uint8_t * __restrict__ W, uint16_t * __restrict__ out, const size_t nblocks) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t * p = W + b * 18;
    const float d = mmb_h2f(*(const uint16_t *) p);
    const uint32_t * q = (const uint32_t *) (p + 2);
    uint32_t * o = (uint32_t *) (out + b * 32);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = q[w];
        const float l0 = d * mmb_kv_iq4nl[(v      ) & 0xF], h0 = d * mmb_kv_iq4nl[(v >>  4) & 0xF];
        const float l1 = d * mmb_kv_iq4nl[(v >>  8) & 0xF], h1 = d * mmb_kv_iq4nl[(v >> 12) & 0xF];
        const float l2 = d * mmb_kv_iq4nl[(v >> 16) & 0xF], h2 = d * mmb_kv_iq4nl[(v >> 20) & 0xF];
        const float l3 = d * mmb_kv_iq4nl[(v >> 24) & 0xF], h3 = d * mmb_kv_iq4nl[(v >> 28) & 0xF];
        o[2*w] = mmb_pack2(l0, l1); o[2*w + 1] = mmb_pack2(l2, l3); o[8 + 2*w] = mmb_pack2(h0, h1); o[8 + 2*w + 1] = mmb_pack2(h2, h3);
    }
}
static std::unordered_map<const void *, uint16_t *> g_mmb_shadow;
static std::map<std::pair<const void *, const void *>, uint16_t *> g_mmb_shadow_pair;   // concat(w0, w1) along rows -> BF16 copy
static size_t g_mmb_shadow_bytes = 0;
int mmb_shadow_mode() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_SHADOW"); return e ? atoi(e) : mmb_cfg_for_device(d).shadow_mode; }); }
bool   mmb_shadow()    { return mmb_shadow_mode() != 0; }
bool   mmb_shadow_q6k(){ return mmb_shadow_mode() >= 1; }
size_t mmb_shadow_cap(){ return (size_t) mmb_policy<long>([](int d) { const char * e = getenv("GGML_CUDA_MMB_SHADOW_MB"); return e ? atol(e) : (long) mmb_cfg_for_device(d).shadow_cap_mb; }) << 20; }
static bool mmb_is_resident_q6k(const ggml_tensor * w) { return w && w->type == GGML_TYPE_Q6_K && w->op == GGML_OP_NONE && w->data && w->buffer && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) && w->ne[0] % 256 == 0 && w->ne[1] <= 32768; }
static bool mmb_is_resident_iq4(const ggml_tensor * w) { return w && w->type == GGML_TYPE_IQ4_NL && w->op == GGML_OP_NONE && w->data && w->buffer && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w); }
static bool mmb_is_row_concat(const ggml_tensor * w) {
    return w && w->op == GGML_OP_CONCAT && w->type == GGML_TYPE_IQ4_NL && ggml_get_op_params_i32(w, 0) == 1 && mmb_is_resident_iq4(w->src[0]) && mmb_is_resident_iq4(w->src[1]) &&
           w->src[0]->ne[0] == w->src[1]->ne[0] && w->ne[0] == w->src[0]->ne[0] && w->ne[1] == w->src[0]->ne[1] + w->src[1]->ne[1];
}
static const uint16_t * mmb_shadow_lookup(const ggml_tensor * w) {
    if (w->op == GGML_OP_CONCAT) { auto it = g_mmb_shadow_pair.find({w->src[0]->data, w->src[1]->data}); return it == g_mmb_shadow_pair.end() ? nullptr : it->second; }
    auto it = g_mmb_shadow.find(w->data); return it == g_mmb_shadow.end() ? nullptr : it->second;
}

// rdna-boosts port of pwilkin's `mmb` bf16-WMMA dequant weight GEMM (branch strix-halo).
// Master gate: GGML_CUDA_MMB=1 (default off). Sub-feature defaults are the measured-optimal
// values from pwilkin's launcher, so a bare GGML_CUDA_MMB=1 gives the full path; each can be
// overridden with GGML_CUDA_MMB_* for A/B. Prefill-only: mmb_min_t() (default 512) keeps the
// whole decode/verify band (n_tokens <= 8) on the existing kernels, so W = 1..8 stays bit-identical
// with the gate on or off (see GREEDY-PURITY.md).
static bool mmb_enabled_for_device(int device) {
    // DEFAULT ON (maintainer policy 2026-09-21: a beneficial feature is on by default; the env var
    // exists only to disable it for A/B or debugging).  GGML_CUDA_MMB=0 turns the whole campaign off.
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB"); return e ? atoi(e) : 1; }();
    if (v == 0) return false;
    // The kernels select the WMMA builtin + fragment layout at compile time: gfx11 uses the first-gen
    // `..._bf16_w32` builtin and the 16-half row fragment, gfx12 `..._bf16_w32_gfx12` and the 8-half
    // "two runs of four" fragment (see the shim at the top of the file).  RDNA3_5 (gfx1150/gfx1151),
    // RDNA4 (gfx1200/gfx1201) and RDNA3_0 (gfx1100/1101/1102, validated by the gfx1100 port) are on;
    // GGML_CUDA_MMB_RDNA3=0 disables the RDNA3_0 arm.
    const int dev = mmb_fp8_resolve_device(device);
    if (dev < 0) return false;
    const int cc = ggml_cuda_info().devices[dev].cc;
    static const bool allow_rdna3 = [] { const char * e = getenv("GGML_CUDA_MMB_RDNA3"); return e ? atoi(e) != 0 : true; }();
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4(cc) || (allow_rdna3 && GGML_CUDA_CC_IS_RDNA3_0(cc))) { mmb_cfg_dump_once(dev); return true; }
    return false;
}
bool mmb_enabled() {
    return mmb_enabled_for_device(-1);
}
int mmb_min_t() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_MIN_T"); return e ? atoi(e) : mmb_cfg_for_device(d).min_t; }); }
// F32 dense weights: historically DEFAULT OFF (the 2026-09-19 session-4 note); SUPERSEDED by the
// shape-aware default below.  Kept only for the measured history: a 16x256 small-M tile was tried
// and is worse (870/847 vs 895/885 t/s -- BN=256 halves the block count).
// F32 dense weights: SHAPE-AWARE, default ON since 2026-09-19.  These GEMMs are tiny-M and both
// paths cost ~2.1 s at pp8192, but they do not agree on WHICH shape each wins.  Measured per shape
// (the launcher grid is ceil(M/128) x ceil(T/128) workgroups, so the launch identity is exact):
//
//   ffn_gate_inp        M=512 K=2560    rocBLAS 2.044 ms   MMB 0.846 ms   -> MMB 2.4x
//   hc_attn/ffn_inject  M=4   K=10240   rocBLAS 1.332 ms   MMB 1.825 ms   -> rocBLAS 1.37x
//   ssm_alpha/beta      M=48  K=2560    rocBLAS 0.359 ms   MMB (slower)   -> rocBLAS
//
// **The discriminator is M alone -- do not "improve" it with a K rule.**  An earlier version of
// this gate also took MMB for long K (>= 4096), expecting the hc inject pair (K=10240) to benefit
// from the WMMA path; profiling it showed the opposite (1.825 vs 1.332 ms/launch) and cost 375 ms.
// The trap that hid it: a first pass bucketed launches by grid alone, and the M<=128 bucket mixed
// hc_inject (760) + ssm (576) + others into one 1.065 ms average, which looked like a win for MMB.
// Split the bucket before believing a per-shape number.
//
// Why rocBLAS wins the small-M/short-K shapes: its MT32x32x8 kernel split-Ks hard (M=512/K=2560
// launches 262144 blocks for ~1.0M outputs, i.e. ~64 threads per output, so it pays partial-sum
// traffic) and loses the 2.4x there; on M=4/K=10240 the 128-row MMB tile wastes WMMA rows and loses.
// Net with the M>=128 rule: 1947 -> ~1537 ms of F32 (about -3 % prefill).
//
// Modes: 0 = off (all rocBLAS), 1 = shape-aware (default), 2 = every F32 GEMM through MMB (the
// pre-2026-09-19 behaviour, kept for A/B).
int mmb_f32split_mode() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_F32SPLIT"); return e ? atoi(e) : mmb_cfg_for_device(d).f32split_mode; }); }
bool mmb_f32split() { return mmb_f32split_mode() != 0; }
// Defaults: MIN_M = 128 (the router; measured 2.4x better on MMB) and MIN_K = 0 (disabled -- the
// long-K hc inject pair is *worse* on MMB despite the WMMA path; see the table above).
int mmb_f32split_min_k() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_F32SPLIT_MIN_K"); return e ? atoi(e) : mmb_cfg_for_device(d).f32split_min_k; }); }
int mmb_f32split_min_m() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_F32SPLIT_MIN_M"); return e ? atoi(e) : mmb_cfg_for_device(d).f32split_min_m; }); }
// tiny-M F32 (the hc *_inject pair): M=hc=4, K=10240.  Neither tile suits it (see
// mmb_tiny_m_f32_kernel), so it gets its own warp-per-token kernel.  This has to be part of the
// *gate* as well as the launcher -- an M-based rule that only admits M >= 128 would reject the
// shape here and rocBLAS would run, silently, with the kernel never reached.
bool mmb_tiny_m_f32_ok(const int64_t K, const int64_t M) {
    const int v = mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_TINY_M"); return e ? atoi(e) : mmb_cfg_for_device(d).tiny_m; });
    return v != 0 && M >= 1 && M <= 8 && K % 4 == 0;
}
int mmb_tiny_m_f32_tt() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_TINY_TT"); return e ? atoi(e) : mmb_cfg_for_device(d).tiny_tt; }); }
// tiny-M BF16 weights: M <= 8 BF16 dense weights that reach MMB take the warp-per-token kernel
// instead of the dense tile.  GGML_CUDA_MMB_TINY_M_BF16=0: the dense tile (kill switch).
// Small-T BF16 dense GEMMs (hc inject [10240 -> 320], router [2560 -> 512] at T ~360 per GPU) launched
// 2x3 = 6 workgroups of the 256x128 tile on 64 CUs.  Smaller tiles accumulate every output over K in the same order
// (geometry is numerics-neutral, see the R4 dispatch), so this is bit-identical.  0 = off (GGML_CUDA_MMB_SMALL_TILE),
// else the grid threshold (GGML_CUDA_MMB_SMALL_GRID).
static int mmb_small_tile_grid() {
    const int on = mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_SMALL_TILE"); return e ? atoi(e) : mmb_cfg_for_device(d).small_tile; });
    if (on == 0) return 0;
    const int g = mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_SMALL_GRID"); return e ? atoi(e) : mmb_cfg_for_device(d).small_grid; });
    return g > 0 ? g : 0;
}
static bool mmb_tiny_m_bf16_ok(const int64_t K, const int64_t M) {
    const int v = mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_TINY_M_BF16"); return e ? atoi(e) : mmb_cfg_for_device(d).tiny_m_bf16; });
    return v != 0 && M >= 1 && M <= 8 && K % 4 == 0;
}
// True when rocBLAS was told to keep GEMMs off hipBLASLt (ROCBLAS_USE_HIPBLASLT=0, the determinism control).
static bool mmb_hipblaslt_off() {
#if defined(GGML_USE_HIP)
    static const bool off = [] { const char * e = getenv("ROCBLAS_USE_HIPBLASLT"); return e != nullptr && atoi(e) == 0; }();
    return off;
#else
    return false;
#endif
}
// BF16 dense weights on MMB independently of mmb_dense_flag().  The arch default applies only while hipBLASLt is
// off: with hipBLASLt on, these GEMMs stay on it.  GGML_CUDA_MMB_BF16_DENSE=0 / 1 forces off / on.
static bool mmb_bf16_dense() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_BF16_DENSE"); return e ? atoi(e) : (mmb_cfg_for_device(d).bf16_dense && mmb_hipblaslt_off() ? 1 : 0); }) != 0; }
// A/B only: restores the pre-r568 divergent BF16 dense WMMA/tiny-M family (the WMMA tile, the tiny-M
// warp-per-token kernel and the SMALL_TILE geometry) instead of the exact-order FP32-FMA kernel.
// Off by default; the default path is bit-identical to the pinned rocBLAS chain.
static bool mmb_bf16_legacy() {
    static const bool v = [] { const char * e = getenv("GGML_CUDA_MMB_BF16_LEGACY"); return e != nullptr && atoi(e) != 0; }();
    return v;
}
// Lowest n_tokens for a BF16 dense weight on MMB.  Never below MMVF_MAX_BATCH_SIZE_FLAT + 1, like the F32 split
// tile: the decode/verify band must stay on MMVF.  GGML_CUDA_MMB_BF16_MIN_T overrides.
static int mmb_bf16_min_t() {
    const int v = mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_BF16_MIN_T"); return e ? atoi(e) : mmb_cfg_for_device(d).bf16_min_t; });
    return v > MMVF_MAX_BATCH_SIZE_FLAT ? v : MMVF_MAX_BATCH_SIZE_FLAT + 1;
}
bool mmb_bf16w() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_BF16W"); return e ? atoi(e) : mmb_cfg_for_device(d).bf16w; }) != 0; }
bool mmb_hc16() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_HC16"); return e ? atoi(e) : mmb_cfg_for_device(d).hc16; }) != 0; }
int mmb_tall_mode() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_TALL"); return e ? atoi(e) : mmb_cfg_for_device(d).tall_mode; }); }
bool mmb_tall()    { return mmb_tall_mode() != 0; }
int  mmb_gatemix_mode_for_device(int d) { const char * e = getenv("LLAMA_HC_GATEMIX"); return e ? atoi(e) : mmb_cfg_for_device(d).gatemix; }
int  mmb_gatemix_mode() { return mmb_policy<int>([](int d) { return mmb_gatemix_mode_for_device(d); }); }
bool mmb_gatemix_flag() { return mmb_gatemix_mode() != 0; }
bool mmb_down16_flag() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_DOWN16"); return e ? atoi(e) : mmb_cfg_for_device(d).down16; }) != 0; }
bool mmb_glu() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_GLU"); return e ? atoi(e) : mmb_cfg_for_device(d).glu; }) != 0; }
// Path policy for the generic *quantized* dense tile GEMM (a plain MUL_MAT -- attention qkv/o and
// the dense MLP), as opposed to the routed MoE expert path and the qwen4exp HC paths (tall-M /
// tiny-M / gate-mix), which have their own knobs below.  Off by default on every arch: on RDNA4 the
// measurements in wip/mmb-general/gfx1201-s5s7-mmb-results.md put every RDNA4 win on a routed/HC
// shape and the dense big-M shapes on the losing side, so the two are separable and are kept
// separate here; on non-RDNA4 the pre-S10 generic BF16 dense tile served every quantized type and
// its Q5_0/Q6_K/IQ3_S GEMMs fail the 0.005 / 98.0 % prefill-logit limits on gfx1100 and gfx1151
// (0.015982 / 96.848 % on the 27B Q5_0 point, wip/rdna3-mmb-bf16-precision/), so it is opt-in
// there too.  GGML_CUDA_MMB_DENSE=1 forces it on (the faster pre-S10 gfx11 path), =0 forces it off.
bool mmb_dense_flag() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_MMB_DENSE"); return e ? atoi(e) : -1; }();
    if (v >= 0) return v != 0;
    return false;
}
// Tile-class threshold: experts with >= this many rows take the BN=128 tile, the rest the BN=32 one.
// The small tile re-dequantizes the same A panel once per jt tile (4x the weight dequant per output
// for a 128-row expert), so this is the knob that trades B-column padding against dequant volume.
// The routed MoE path (MUL_MAT_ID + its fused gate+up+GLU), the counterpart of mmb_dense_flag().
// OFF makes every routed op keep the delivery's `mul_mat_q_routed_compact` / `mul_mat_q` path and
// costs nothing (the graph's fusion stand-down goes through this predicate).  Measured on RDNA4:
// `35B-A3B UD-Q3_K_M` routed-ON -1.4 %, routed-OFF +-0.0 % (two interleaved rounds).
bool mmb_routed_flag() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_ROUTED"); return e ? atoi(e) : mmb_cfg_for_device(d).routed; }) != 0; }
int mmb_glu_thresh() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_GLU_THRESH"); return e ? atoi(e) : mmb_cfg_for_device(d).glu_thresh; }); }
int mmb_routed_thresh() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_ROUTED_THRESH"); return e ? atoi(e) : mmb_cfg_for_device(d).routed_thresh; }); }
// IQ3_XXS: implemented and correct.  Its MMB *routed* path (individual gate/up MUL_MAT_ID) is a
// win, but the MMB *fused GLU* path is a NET LOSS on the UD-Q3_K_M workload (the fused kernel's
// dequant/loop shape costs more than the bf16-WMMA gain): full-on 1921 vs routed-only 2121 t/s
// pp8192 (both vs 1942 off).  So the fused GLU arm is default-off; GGML_CUDA_MMB_IQ3XXS=1 enables it
// for re-measurement/tuning.
bool mmb_iq3xxs_glu() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_IQ3XXS"); return e ? atoi(e) : mmb_cfg_for_device(d).iq3xxs_glu; }) != 0; }

// ---------------------------------------------------------------------------------------------
// Weight-type policy.  MMB's per-type kernels do NOT transfer between arches: on RDNA4 (gfx12)
// the delivery's MMQ path is far better tuned than it was on gfx1151, and the measurement
// (wip/mmb-general/gfx1201-s5s7-mmb-results.md) is unambiguous about which side each type is on:
//   IQ family (IQ4_NL / IQ3_S / IQ4_XS / IQ3_XXS)  ->  MMB WINS   (+2.7 .. +11.8 %)
//   Q8_0, Q5_1, Q3_K, Q4_K, Q5_K, Q6_K             ->  MMB LOSES  (-4.5 .. -12.7 %)
// 2026-09-23 (gfx1201, wip/closing-the-gap): the S5-S7 Q4Q5 group is NOT uniform.  Q4_1 and Q5_0
// are large DENSE wins on RDNA4 -- interleaved r=3, pp8192/pp32768 (ub 4096), MMB vs the delivery
// MMQ: 27B Q4_1 +6.9 %/+6.1 %, 27B Q5_0 +14.1 %/+12.7 %; 9B +8.0 %/+7.1 % and +14.4 %/+12.8 %;
// 4B +5.1 %/+4.2 % and +10.4 %/+8.7 %.  Q4_0 is the odd one out and LOSES (4B -2.9 %/-1.9 %,
// 9B -0.6 %/-0.3 %, 27B -2.4 %/-1.6 %).
// r532: Q5_0 is REMOVED from the RDNA4 sets (wtype mask and dense mask): the BF16 dense tile read
// mean KLD 0.016190 / same-top-p 97.654 % vs MMQ on a 27B Q5_0 GDN model at T=2048 (limit 0.005 /
// 98 %) and is replaced by the exact per-32 Q8_1 x Q5_0 INT8-WMMA path (mmb_q50_i8); shapes it
// declines keep stock MMQ.  RDNA3/RDNA3_5 also keep the generic BF16 dense Q5_0 path as an opt-in
// (GGML_CUDA_MMB_DENSE=1): it is default-off there since the A8 precision fix because the same
// point read 0.015982 / 96.848 % vs MMQ on gfx1100 and gfx1151 (wip/rdna3-mmb-bf16-precision/).
// r533: IQ3_S is REMOVED from the RDNA4 dense set the same way: the BF16 dense tile read mean KLD
// 0.011106 vs MMQ on a 27B UD-IQ3_S GDN model at T=2048 (contributor: 0.031992 / 96.579 % on a pure
// IQ3_S requant; limit 0.005 / 98 %) and is replaced by the exact per-32 Q8_1 x IQ3_S INT8-WMMA
// path (mmb_iq3s_i8); shapes it declines keep stock MMQ.  RDNA3/RDNA3_5 are now opt-in for the
// generic BF16 dense path too (mmb_dense_flag() default false, A8).
// So RDNA4 accepts the IQ family (minus IQ3_S in the DENSE set; the routed IQ3_S path is exact and
// stays) plus Q4_1 and, with GGML_CUDA_MMB_NVFP4 on (default, r672), NVFP4 on the dense path
// (Q4_0/MXFP4 stay excluded; the Q4_1 result is the delivery's MMQ path being weak on it, not the
// MMB kernel being better in general).  See the 2026-09-23 record in
// wip/closing-the-gap/.
// So the accepted set is ARCH-SCOPED, and the five hardcoded copies of it (dense/routed/mm/mmid/glu)
// collapse into one mask here.  The graph's MMQ-fusion stand-down goes through these same
// predicates (ggml-cuda.cu), so a type this returns false for costs nothing -- it simply keeps the
// delivery's MMQ path and nothing is stood down for it.
//
// GGML_CUDA_MMB_TYPES=<csv of type names, e.g. iq4_xs,iq3_xxs,q8_0> overrides the set, so a future
// gfx1201 per-type re-tune is validated without a rebuild (and without re-cutting the patch).
// GGML_CUDA_MMB_NVFP4 (default 1): dense NVFP4 GEMMs take the MMB BF16 dense tile on RDNA4 as well
// (r672, contributor PR #673).  The routed MMB path is RDNA3-only, so NVFP4 experts stay on MMQ.
// With the register-table dequant + weight prefetch (rdna-boosts PR #379), dense 27B NVFP4 prefill
// beat the delivery MMQ path on 1x R9700 (+3.5..+9.6 % pp512/pp2048 here, +4.1..+10.5 % on the
// contributor's file); output changes at rounding level (BF16 activations instead of MMQ's q8_1;
// numeric exception row r672-rdna4-dense-nvfp4: 0.000960 KLD / 98.990 % same-top-p on
// Qwen3.8-27B-NVFP4-Q8_0, base PPL 5.4749).  This is the recorded cross-arch exception: RDNA3/RDNA3_5
// keep NVFP4 dense opt-in (GGML_CUDA_MMB_DENSE[_TYPES]).  0: NVFP4 stays on MMQ on RDNA4.
static bool mmb_nvfp4_rdna4() {
    static const bool v = getenv("GGML_CUDA_MMB_NVFP4") == nullptr || atoi(getenv("GGML_CUDA_MMB_NVFP4")) != 0;
    return v && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}
static uint64_t mmb_wtype_mask() {
    const uint64_t IQ_FAMILY = (1ull << GGML_TYPE_IQ4_NL) | (1ull << GGML_TYPE_IQ3_S) |
                               (1ull << GGML_TYPE_IQ4_XS) | (1ull << GGML_TYPE_IQ3_XXS);
    const uint64_t K_AND_Q8  = (1ull << GGML_TYPE_Q8_0) | (1ull << GGML_TYPE_Q5_1) |
                               (1ull << GGML_TYPE_Q3_K) | (1ull << GGML_TYPE_Q4_K) |
                               (1ull << GGML_TYPE_Q5_K) | (1ull << GGML_TYPE_Q6_K);
    const uint64_t Q4Q5      = (1ull << GGML_TYPE_Q4_0) | (1ull << GGML_TYPE_Q4_1) | (1ull << GGML_TYPE_Q5_0) | (1ull << GGML_TYPE_MXFP4) | (1ull << GGML_TYPE_NVFP4);
    const uint64_t IQ2       = (1ull << GGML_TYPE_IQ2_S) | (1ull << GGML_TYPE_IQ2_XS) | (1ull << GGML_TYPE_IQ2_XXS);
    // the override is read ONCE (this runs per matmul, issue #273's audit): a second getenv() of a name that never
    // changes is pure overhead, and getenv() is a linear scan of environ (slow on Windows in particular)
    static const char * e = getenv("GGML_CUDA_MMB_TYPES");
    if (e && *e) {
        static uint64_t mask = 0;
        static bool init = false;
        if (init) return mask;
        init = true;
        static const struct { const char * n; ggml_type t; } tab[] = {
            {"iq4_nl", GGML_TYPE_IQ4_NL}, {"iq3_s", GGML_TYPE_IQ3_S}, {"iq4_xs", GGML_TYPE_IQ4_XS}, {"iq3_xxs", GGML_TYPE_IQ3_XXS},
            {"q8_0", GGML_TYPE_Q8_0}, {"q5_1", GGML_TYPE_Q5_1}, {"q3_k", GGML_TYPE_Q3_K},
            {"q4_k", GGML_TYPE_Q4_K}, {"q5_k", GGML_TYPE_Q5_K}, {"q6_k", GGML_TYPE_Q6_K},
            {"q4_0", GGML_TYPE_Q4_0}, {"q4_1", GGML_TYPE_Q4_1}, {"q5_0", GGML_TYPE_Q5_0}, {"mxfp4", GGML_TYPE_MXFP4}, {"nvfp4", GGML_TYPE_NVFP4}, {"iq2_s", GGML_TYPE_IQ2_S}, {"iq2_xs", GGML_TYPE_IQ2_XS}, {"iq2_xxs", GGML_TYPE_IQ2_XXS},
        };
        for (const char * p = e; *p; ) {
            while (*p == ',' || *p == ' ') ++p;
            const char * q = p;
            while (*q && *q != ',' && *q != ' ') ++q;
            const size_t n = (size_t) (q - p);
            if (n) for (const auto & x : tab) if (strlen(x.n) == n && strncmp(x.n, p, n) == 0) mask |= 1ull << x.t;
            p = q;
        }
        int cnt = 0; for (uint64_t m = mask; m; m &= m - 1) ++cnt;
        fprintf(stderr, "MMB: GGML_CUDA_MMB_TYPES=%s -> %d weight type(s)\n", e, cnt);
        return mask;
    }
    const uint64_t RDNA4_SET = IQ_FAMILY | (1ull << GGML_TYPE_Q4_1) |
                               (mmb_nvfp4_rdna4() ? (1ull << GGML_TYPE_NVFP4) : 0ull);
    /* r121: per-device arch policy (was devices[0], frozen at the primary). */
    return GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) ? RDNA4_SET : (IQ_FAMILY | K_AND_Q8 | Q4Q5 | IQ2);
}
static bool mmb_wtype_ok(const ggml_type t) { return (uint64_t) t < 64 && ((mmb_wtype_mask() >> t) & 1ull) != 0; }

// Per-TYPE dense-path policy (S10, wip/mmb-general/gfx1201-s10-dense-geometry.md).  On RDNA4 the
// generic quantized dense tile GEMM is a *per-weight-type* question, not a per-arch one: measured
// on 27B UD-IQ3_S at the 256x128 geometry (pp4096, 1 GPU, kernel time from rocprofv3)
//
//   IQ3_S   mmb_dense 1.856 s  vs  delivery MMQ 1.944 s   -> MMB WINS  -4.5 %  (enabled)
//   IQ3_XXS, IQ4_NL                    break-even at the same geometry     (not enabled)
//   IQ4_XS  mmb_dense 0.919 s  vs  delivery MMQ 0.829 s   -> MMB LOSES +10.9 %  (not enabled)
//
// 2026-09-23 (gfx1201): Q4_1 (and Q5_0, until r532) were added to the RDNA4 dense set (the
// Q4_1/Q5_0 dense tile beat the delivery MMQ by +6..+14 % on 4B/9B/27B -- see the wtype-mask note
// above).  Q5_0 is removed at r532 for the precision reason recorded there; the exact Q8_1 x Q5_0
// path serves it instead.  IQ3_S is removed at r533 for the same reason; the exact Q8_1 x IQ3_S
// path serves it instead.  Q4_0/MXFP4/IQ2 stay out; NVFP4 is admitted on RDNA4 by mmb_nvfp4_rdna4() (r672).
//
// and the whole-model interleaved A/B agrees (27B UD-IQ3_S: IQ3_S-only +0.5..+1.0 % prefill, the
// whole IQ family +0.04 % -- IQ4_XS cancels the win).  So RDNA4 enables only the measured winner;
// every other type keeps the delivery's MMQ path and costs nothing (the graph's fusion stand-down
// goes through this same predicate).  GGML_CUDA_MMB_DENSE=1 forces the whole dense path on for A/B;
// GGML_CUDA_MMB_DENSE_TYPES=<csv> overrides the set for a future per-type re-tune.
static uint64_t mmb_dense_tmask() {
    static const char * e = getenv("GGML_CUDA_MMB_DENSE_TYPES");
    if (e && *e) {
        static uint64_t mask = 0;
        static bool init = false;
        if (init) return mask;
        init = true;
        static const struct { const char * n; ggml_type t; } tab[] = {
            {"iq4_nl", GGML_TYPE_IQ4_NL}, {"iq3_s", GGML_TYPE_IQ3_S}, {"iq4_xs", GGML_TYPE_IQ4_XS}, {"iq3_xxs", GGML_TYPE_IQ3_XXS},
            {"q8_0", GGML_TYPE_Q8_0}, {"q5_1", GGML_TYPE_Q5_1}, {"q3_k", GGML_TYPE_Q3_K},
            {"q4_k", GGML_TYPE_Q4_K}, {"q5_k", GGML_TYPE_Q5_K}, {"q6_k", GGML_TYPE_Q6_K},
            {"q4_0", GGML_TYPE_Q4_0}, {"q4_1", GGML_TYPE_Q4_1}, {"q5_0", GGML_TYPE_Q5_0}, {"mxfp4", GGML_TYPE_MXFP4}, {"nvfp4", GGML_TYPE_NVFP4}, {"iq2_s", GGML_TYPE_IQ2_S}, {"iq2_xs", GGML_TYPE_IQ2_XS}, {"iq2_xxs", GGML_TYPE_IQ2_XXS},
        };
        for (const char * p = e; *p; ) {
            while (*p == ',' || *p == ' ') ++p;
            const char * q = p;
            while (*q && *q != ',' && *q != ' ') ++q;
            const size_t n = (size_t) (q - p);
            if (n) for (const auto & x : tab) if (strlen(x.n) == n && strncmp(x.n, p, n) == 0) mask |= 1ull << x.t;
            p = q;
        }
        return mask;
    }
    /* r121: per-device arch policy (was devices[0], frozen at the primary). */
    if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return (1ull << GGML_TYPE_Q4_1) |
               (mmb_nvfp4_rdna4() ? (1ull << GGML_TYPE_NVFP4) : 0ull);
    }
    // Non-RDNA4: the pre-S10 generic BF16 dense tile is opt-in (GGML_CUDA_MMB_DENSE=1 restores the
    // whole path, GGML_CUDA_MMB_DENSE_TYPES=<csv> individual types).  Leaving ~0ull here would keep
    // every quantized type on the divergent tile even with mmb_dense_flag() off.
    return 0;
}
// On gfx11 the explicit generic-dense opt-in keeps its documented meaning: GGML_CUDA_MMB_DENSE=1
// (or GGML_CUDA_MMB_DENSE_TYPES selecting this type) restores the pre-S10 generic BF16 dense tile,
// so the new exact INT8-WMMA path yields for that type.  Default/unset and =0 leave it off and the
// exact path (or stock MMQ for types without one) runs.
static bool mmb_gfx11_generic_dense_optin(const ggml_type t) {
    if (mmb_dense_flag()) return true;
    return (uint64_t) t < 64 && ((mmb_dense_tmask() >> (int) t) & 1ull) != 0;
}
// The generic quantized dense tile GEMM may run for this weight type: arch policy (mmb_dense_flag)
// OR the per-type S10 winner.  The HC tall-M tile (mmb_tall_shape) is model-specific and separate.
static bool mmb_dense_type_ok(const ggml_type t) {
    if (t == GGML_TYPE_Q5_0 && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) return false;   // exact path or MMQ only on RDNA4 (r532)
    if (t == GGML_TYPE_IQ3_S && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) return false;  // exact path or MMQ only on RDNA4 (r533)
    if (mmb_dense_flag()) return true;
    return (uint64_t) t < 64 && ((mmb_dense_tmask() >> t) & 1ull) != 0;
}

// One dense-tile launch for the whole weight-type set, with the geometry as a template parameter so
// the per-arch tile (S10) can be selected without duplicating the type chain.
// The `default` arm is WTYPE 2 (a BF16 weight, or the BF16 *shadow* copy of an IQ4_NL/Q6_K weight).
template <int BM, int BN, int WTM, int WTN>
static void mmb_dense_launch_t(const ggml_type t, dim3 grid, cudaStream_t stream, const uint8_t * W,
        const uint16_t * xhp, float * D, uint16_t * Dh, const bool store_f32, const int M, const int K, const int T) {
    switch ((int) t) {
        case GGML_TYPE_IQ4_NL:  mmb_dense_kernel<BM,BN,WTM,WTN, 0><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_Q8_0:    mmb_dense_kernel<BM,BN,WTM,WTN, 1><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_Q4_K:    mmb_dense_kernel<BM,BN,WTM,WTN, 3><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_Q5_1:    mmb_dense_kernel<BM,BN,WTM,WTN, 4><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_IQ3_S:   mmb_dense_kernel<BM,BN,WTM,WTN, 5><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_Q5_K:    mmb_dense_kernel<BM,BN,WTM,WTN, 6><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_Q6_K:    mmb_dense_kernel<BM,BN,WTM,WTN, 7><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_IQ4_XS:  mmb_dense_kernel<BM,BN,WTM,WTN, 8><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_Q3_K:    mmb_dense_kernel<BM,BN,WTM,WTN, 9><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_IQ3_XXS: mmb_dense_kernel<BM,BN,WTM,WTN,10><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_Q4_0:    mmb_dense_kernel<BM,BN,WTM,WTN,11><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_Q4_1:    mmb_dense_kernel<BM,BN,WTM,WTN,12><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_Q5_0:    mmb_dense_kernel<BM,BN,WTM,WTN,13><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_MXFP4:   { if (mmb_fp4_perm()) mmb_dense_kernel<BM,BN,WTM,WTN,14><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); else mmb_dense_kernel<BM,BN,WTM,WTN,20><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); } break;
        case GGML_TYPE_NVFP4:   if (mmb_fp4_perm()) mmb_dense_kernel<BM,BN,WTM,WTN,15><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
                                else                mmb_dense_kernel<BM,BN,WTM,WTN,19><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_IQ2_S:   mmb_dense_kernel<BM,BN,WTM,WTN,16><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_IQ2_XS:  mmb_dense_kernel<BM,BN,WTM,WTN,17><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        case GGML_TYPE_IQ2_XXS: mmb_dense_kernel<BM,BN,WTM,WTN,18><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
        default:                mmb_dense_kernel<BM,BN,WTM,WTN, 2><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); break;
    }
}
// IQ3_XXS: its *routed* path is a win but its fused GLU / dense arm is a net loss on the UD-Q3_K_M
// workload (see the mmb_iq3xxs_glu note above), so those two callers additionally require the env.
static bool mmb_wtype_ok_glu(const ggml_type t) { return mmb_wtype_ok(t) && (t != GGML_TYPE_IQ3_XXS || mmb_iq3xxs_glu()); }

} // namespace

bool ggml_cuda_mmb_bf16_dense_exact_active() { return mmb_bf16_dense() && !mmb_bf16_legacy(); }

bool ggml_cuda_mmb_ffn_act_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const float scale,
        const float softcap, ggml_tensor * dst, const ggml_tensor * mm, const bool write_dst) {
#if defined(GGML_USE_HIP)
    return mmb_ffn_act_q8_1_impl(ctx, x, scale, softcap, dst, mm, write_dst);
#else
    GGML_UNUSED(ctx); GGML_UNUSED(x); GGML_UNUSED(scale); GGML_UNUSED(softcap); GGML_UNUSED(dst); GGML_UNUSED(mm); GGML_UNUSED(write_dst);
    return false;
#endif
}

// WIP STEP 6 bit 0: routed activation + cross-split Q8_1 cache producer (see mmb_ffn_act_q8_1_xsplit_impl).
bool ggml_cuda_mmb_ffn_act_q8_1_xsplit(ggml_backend_cuda_context & ctx, const ggml_tensor * x,
        const float scale, const float softcap, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    return mmb_ffn_act_q8_1_xsplit_impl(ctx, x, scale, softcap, dst);
#else
    GGML_UNUSED(ctx); GGML_UNUSED(x); GGML_UNUSED(scale); GGML_UNUSED(softcap); GGML_UNUSED(dst);
    return false;
#endif
}

const uint16_t * ggml_cuda_mmb_cache_lookup(const ggml_tensor * t) {
    const ggml_tensor * root = mmb_root(t);
    for (auto & e : mmb_state().slots) if (e.buf && e.root == root && e.data == t->data) return e.buf->get();
    for (auto & e : mmb_state().cache) if (e.root == root && e.data == t->data) return e.buf->get();
    return nullptr;
}
uint16_t * ggml_cuda_mmb_slot_reserve(ggml_backend_cuda_context & ctx, int slot, const ggml_tensor * t, size_t n) {
    mmb_cache_entry & e = mmb_state().slots[slot];
    size_t & cap = mmb_state().slot_cap[slot];
    // wip/slab-transient-absorption (step 2b-2): the slot buffer used to be kept for the life of the
    // context (only its key was reset per graph).  It is now released by `ggml_cuda_mmb_yield_caches` at the
    // end of every compute, i.e. it is a per-graph buffer like the cache -- so it may come from the wide band.
    if (e.buf && cap < n) { ctx.pool_stack_kill(e.buf); e.buf = nullptr; }
    if (!e.buf) {
        e.buf = new ggml_cuda_pool_alloc<uint16_t>(ctx.pool(), n);
        ctx.pool_stack_push(e.buf, (void *) e.buf->get(), mmb_buf_del, e.buf->actual_size, ggml_backend_cuda_context::POOL_STACK_MMB);
        cap = n;
    }
    e.root = mmb_root(t); e.data = t->data; e.n = n;
    return e.buf->get();
}
void ggml_cuda_mmb_set_active_ctx(const ggml_backend_cuda_context * ctx) { g_mmb_active_ctx = ctx; }
// returns true (and clears the marks) when the active context starts a new graph's optimize pass.
bool ggml_cuda_mmb_optimize_begin(const void * graph_key) {
    mmb_ctx_state & m = mmb_state();
    const bool clear = m.after_compute || m.first_split == nullptr || graph_key == m.first_split;
    if (clear) {
        m.bf16_only.clear(); m.bf16_copy.clear(); m.bf16_slot.clear();
        m.first_split = graph_key; m.after_compute = false;
    }
    return clear;
}
void ggml_cuda_mmb_compute_done() {
    mmb_state().after_compute = true;
}
void ggml_cuda_mmb_marks_clear() {
    mmb_ctx_state & m = mmb_state();
    m.bf16_only.clear(); m.bf16_copy.clear(); m.bf16_slot.clear();
}
size_t ggml_cuda_mmb_marks_count() { return mmb_state().bf16_only.size(); }
void ggml_cuda_mmb_mark_bf16_only(const ggml_tensor * t) {
    static const int lg = [] { const char * e = getenv("GGML_CUDA_MMB_MARK_LOG"); return e ? atoi(e) : 0; }();
    if (lg) fprintf(stderr, "MMB mark bf16_only: %-40s op=%s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu]\n", t->name, ggml_op_name(t->op),
        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
    mmb_state().bf16_only.insert(t);
}
bool ggml_cuda_mmb_is_bf16_only(const ggml_tensor * t) { return mmb_state().bf16_only.count(t) > 0; }
void ggml_cuda_mmb_mark_bf16_copy(const ggml_tensor * t) { mmb_state().bf16_copy.insert(t); }
bool ggml_cuda_mmb_wants_bf16_copy(const ggml_tensor * t) { return mmb_state().bf16_copy.count(t) > 0; }
void ggml_cuda_mmb_mark_bf16_slot(const ggml_tensor * t, int slot) { mmb_state().bf16_slot[t] = slot; }
int  ggml_cuda_mmb_bf16_slot(const ggml_tensor * t) { auto & m = mmb_state(); auto it = m.bf16_slot.find(t); return it == m.bf16_slot.end() ? -1 : it->second; }
// Producer-side reserve for a BF16 copy: honours the graph-assigned dedicated slot (xn) so the copy
// is not clobbered by the next generic producer, falling back to slot 0.
uint16_t * ggml_cuda_mmb_reserve_auto(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n) {
    const int slot = ggml_cuda_mmb_bf16_slot(t);
    return ggml_cuda_mmb_slot_reserve(ctx, slot >= 0 && slot < MMB_SLOT_COUNT ? slot : 0, t, n);
}

void ggml_cuda_mmb_begin_graph() {
    mmb_ctx_state & s = mmb_state();
    for (auto & e : s.cache) if (g_mmb_active_ctx) const_cast<ggml_backend_cuda_context *>(g_mmb_active_ctx)->pool_stack_kill(e.buf);
    s.cache.clear();
    for (auto & e : s.slots) { e.root = nullptr; e.data = nullptr; e.n = 0; }
    mmb_fp8_clear_ctx_act(g_mmb_active_ctx);
}
// wip/slab-transient-absorption (step 2b-2): end-of-compute yield for ONE context.  Frees the per-graph
// activation cache and the producer-slot buffers, keeping every key/mark map intact (the marks describe the
// graph being optimised and the drop is between graphs).  Scoped to `ctx` on purpose: under `-sm tensor` /
// `-sm layer` several backend contexts compute at once, and another context's live slots must not be freed
// from this one's thread -- so this does NOT go through `g_mmb_active_ctx`.
void ggml_cuda_mmb_yield_caches(const ggml_backend_cuda_context * ctx) {
    if (ctx == nullptr) {
        return;
    }
    mmb_fp8_clear_ctx_act(ctx);
    const auto it = g_mmb_state.find(ctx);
    if (it == g_mmb_state.end()) {
        return;
    }
    // the map is keyed by the context, so the kills go through the very context this state belongs to
    ggml_backend_cuda_context * ctx_mut = const_cast<ggml_backend_cuda_context *>(ctx);
    mmb_ctx_state & s = it->second;
    for (auto & e : s.cache) {
        ctx_mut->pool_stack_kill(e.buf);
    }
    s.cache.clear();
    for (int i = 0; i < MMB_SLOT_COUNT; ++i) {
        ctx_mut->pool_stack_kill(s.slots[i].buf);
        s.slots[i].buf = nullptr;
        s.slots[i].root = nullptr;
        s.slots[i].data = nullptr;
        s.slots[i].n = 0;
        s.slot_cap[i] = 0;
    }
}

void ggml_cuda_mmb_release_all() {
    ggml_cuda_mmb_begin_graph();
    mmb_fp8_release_all();
    // free every context's cache/slots, including any that is not the active one
    for (auto & kv : g_mmb_state) {
        mmb_ctx_state & s = kv.second;
        for (auto & e : s.cache) const_cast<ggml_backend_cuda_context *>(kv.first)->pool_stack_kill(e.buf);
        s.cache.clear();
        for (int i = 0; i < MMB_SLOT_COUNT; ++i) { const_cast<ggml_backend_cuda_context *>(kv.first)->pool_stack_kill(s.slots[i].buf); s.slots[i].buf = nullptr; s.slot_cap[i] = 0; }
    }
    g_mmb_state.clear();
    g_mmb_active_ctx = nullptr;
    // the shadow weights are raw cudaMalloc, keyed by data pointer and held for the life of the
    // process. A model has finitely many weights so this never mattered, but a long-lived process
    // that sees many distinct tensors (test-backend-ops) keeps every one of them.
    for (auto & e : g_mmb_shadow)      { if (e.second) { (void) cudaFree(e.second); } }
    for (auto & e : g_mmb_shadow_pair) { if (e.second) { (void) cudaFree(e.second); } }
    g_mmb_shadow.clear();
    g_mmb_shadow_pair.clear();
    g_mmb_shadow_bytes = 0;
}
uint16_t * ggml_cuda_mmb_cache_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n) {
    if (!mmb_enabled() || ggml_nrows(t) < mmb_min_t()) return nullptr;
    return ggml_cuda_mmb_slot_reserve(ctx, 0, t, n);
}

// The qwen4exp HC down/inject "tall-M" tile (IQ4_NL, small M, long K) -- a model-specific path, not
// the generic dense GEMM, so it survives mmb_dense_flag() (see the note at that flag).
static bool mmb_tall_shape(const ggml_type t, const int64_t K, const int64_t M, const int64_t T) {
    return mmb_tall() && t == GGML_TYPE_IQ4_NL && M <= 384 && K >= 4096 && T >= 2048;
}

bool ggml_cuda_mmb_hc16() { return mmb_hc16(); }

// Sequence parallelism (LLAMA_SEQPAR): a MUL_MAT on a token-split slice runs T/n tokens, while the
// full-token OFF graph it must match runs T.  The arithmetic-family floors (mmb_min_t / bf16_min_t /
// q80 min_t) key on the token count, so the graph marks the local GEMMs with the full token count
// (`ggml_mul_mat_set_full_tokens`) and the floors read THAT; the shape/grid checks keep the actual T.
static int64_t mmb_token_count(const ggml_tensor * dst, const int64_t T) {
    const int32_t full = dst != nullptr ? ggml_get_op_params_i32(dst, 2) : 0;
    return full > 0 ? (int64_t) full : T;
}

bool ggml_cuda_mmb_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device, bool capturing) {
    // Null-safe: the fusion matchers ask this predicate about arbitrary graph node pairs (TODO #115),
    // where a short op with no src[1] can sit in front of a MUL_MAT.
    if (!mmb_enabled_for_device(device) || !src0 || !src1 || !dst) return false;
    if (mmb_i8_supported_mm(src0, src1, dst, device, capturing)) return true;
    if (mmb_fp8_supported_mm(src0, src1, dst, device, capturing)) return true;
    if (mmb_q80_i8_supported_mm(src0, src1, dst, device, capturing)) return true;
    if (mmb_iq4nl_i8_supported_mm(src0, src1, dst, device, capturing)) return true;
    if (mmb_q50_i8_supported_mm(src0, src1, dst, device, capturing)) return true;
    if (mmb_iq3s_i8_supported_mm(src0, src1, dst, device, capturing)) return true;
    if (mmb_kquant_i8_supported_mm(src0, src1, dst, device, capturing)) return true;
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        (dst->type  != GGML_TYPE_F32 && dst->type  != GGML_TYPE_BF16)) return false;
    const bool bf16_io = src1->type == GGML_TYPE_BF16 || dst->type == GGML_TYPE_BF16;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    const int64_t T_sel = mmb_token_count(dst, T);
    // The quantized types go through the generic dense tile GEMM, which on RDNA4 is a per-type
    // decision (see mmb_dense_type_ok / the S10 note); the HC tall-M tile is model-specific and
    // keeps its path.
    const bool quant   = mmb_wtype_ok_glu(src0->type) && (mmb_dense_type_ok(src0->type) || mmb_tall_shape(src0->type, K, M, T_sel) || bf16_io);
    const bool bf16w   = src0->type == GGML_TYPE_BF16 && mmb_bf16w() && (mmb_dense_flag() || mmb_bf16_dense());
    const bool f32cand = src0->type == GGML_TYPE_F32;
    if (!quant && !bf16w && !f32cand) return false;
    // shape-aware F32 (mode 1, default): take only the shapes where MMB beat rocBLAS (see the
    // F32SPLIT comment above).  Mode 2 forces every F32 GEMM here; mode 0 never gets this far.
    // S13: the two F32 paths are INDEPENDENT policies.  `mmb_f32split_mode()` governs only the split
    // *tile* and `mmb_tiny_m_f32_ok()` only the tiny-M warp-per-token kernel -- they used to share
    // one predicate, so turning the split off silently killed the tiny-M kernel too (and S7 had
    // gated the split behind mmb_dense_flag(), which is off on RDNA4, so neither ran there).
    //
    // On RDNA4 the two carry different amounts and scale differently with depth (Flash-Next IQ4_XS,
    // 3-GPU tensor, interleaved r=3, vs the delivery):
    //     tiny-M kernel   +4.5 % pp8192 .. +5.2 % pp32768, flat to depth
    //     split tile      -0.3 % pp8192, +0.9 % pp32768, +1.00 % pp65536, +1.22 % pp98304
    // so BOTH stay on.  On gfx1151 it was the other way round (the M=512 router won 2.4x on the split
    // tile and the hc inject pair was worse on the tiny-M kernel -- see the F32SPLIT comment above);
    // that is why these are per-arch defaults now.
    const bool f32w = f32cand && (mmb_tiny_m_f32_ok(K, M) ||
                       (mmb_f32split() && (mmb_f32split_mode() >= 2 || (M >= mmb_f32split_min_m() && K >= mmb_f32split_min_k()))));
    if (f32cand && !f32w) return false;   // this F32 shape is better on rocBLAS -- no fusion stand-down either
    // BF16 activation/result support: the generic quantized dense tile (and the GLU path below)
    // reads a BF16 activation directly, and the F32-weight tiny-M / f32-split tiles read a BF16
    // activation (exact widened to F32) into an F32 result.  Other F32/BF16-weight paths keep their
    // F32 streams (the wrapper converts).
    if (bf16_io && !quant) {
        const bool f32_bf16_src1 = src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32;
        if (!f32_bf16_src1) return false;
        if (src1->data != nullptr && ((uintptr_t) src1->data & 7u) != 0u) return false;   // 4 x bf16 loads
    }
    if ((f32cand ? K % 32 : K % 64) != 0 || src1->ne[0] != K || dst->ne[0] != M) return false;
    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ2_XS || src0->type == GGML_TYPE_IQ2_XXS) && K % 256 != 0) return false;   // whole 256-value super-blocks
    // BF16 dense weights where mmb_bf16_dense() routes them have their own floor (mmb_bf16_min_t); every
    // other MMB GEMM keeps min_t.
    const bool bf16_path  = src0->type == GGML_TYPE_BF16 && mmb_bf16_dense();
    const bool bf16_exact = bf16_path && !mmb_bf16_legacy();
    if (bf16_exact) {
        // Pinned chain selection (measured sweep K=64..10240, M=1..140, N=33..4096):
        //   T <= 64                  -> a different pinned kernel; decline to stock rocBLAS.
        //   M > 64                   -> MT64x32x8_SE_AMAS2_GSU1 (exact-order GSU1 kernel), any K.
        //   M == 64 and T <= 127     -> GSU1 (pinned switches to GSU1 for N 64..127).
        //   M <= 64 otherwise, K>=768 -> MT128x32x16_SE_AMAS0_GSU3 + PostGSU3 (exact GSU3 kernel).
        //   M <= 64 otherwise, K<768  -> GSU1 (pinned uses MT64 GSU1 below K=768).
        if (T_sel <= 64) return false;
    }
    const int64_t t_min = bf16_path ? mmb_bf16_min_t() : mmb_min_t();
    if (T_sel < t_min || T_sel > INT32_MAX / 4) return false;
    // ggml_cuda_mul_mat keys its MMVF band on ne11 alone; a 3D/4D src1 must not leave it via T.
    if (bf16_path && src1->ne[1] <= MMVF_MAX_BATCH_SIZE_FLAT) return false;
    return ggml_nrows(dst) == T;
}

// True when this MMB GEMM reads its activation through the bf16 activation cache (i.e. the
// activation's F32 buffer is not required): every weight type except F32 does, and of the F32
// weights only the tiny-M warp-per-token kernel (the hc *_inject pair) does -- the WMMA f32-split
// tile reads the F32 tensor directly.  The graph optimizer uses this to decide whether an
// activation can be marked BF16-only (producer skips its F32 store).
bool ggml_cuda_mmb_reads_bf16_act(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_cuda_mmb_supported_mm(src0, src1, dst)) return false;
    if (mmb_i8_supported_mm(src0, src1, dst)) return false;
    if (mmb_fp8_supported_mm(src0, src1, dst)) return false;
    if (mmb_q80_i8_supported_mm(src0, src1, dst)) return false;
    if (mmb_iq4nl_i8_supported_mm(src0, src1, dst)) return false;
    if (mmb_q50_i8_supported_mm(src0, src1, dst)) return false;
    if (mmb_iq3s_i8_supported_mm(src0, src1, dst)) return false;
    if (mmb_kquant_i8_supported_mm(src0, src1, dst)) return false;
    if (src0->type != GGML_TYPE_F32) return true;
    return mmb_tiny_m_f32_ok(src0->ne[0], src0->ne[1]);
}

bool ggml_cuda_mmb_routed_weight_ok(int device, ggml_type wtype, int64_t K, int64_t E,
                                    const void * arena_ptr, size_t expert_stride) {
    if (!mmb_enabled() || !mmb_routed_flag() ||
        (!mmb_wtype_ok(wtype) && !(wtype == GGML_TYPE_Q2_0 && mmb_routed_q20_enabled()))) {
        return false;
    }
    const int dev = device >= 0 ? device : ggml_cuda_get_device();
    const int cc  = (dev >= 0 && dev < ggml_cuda_info().device_count) ? ggml_cuda_info().devices[dev].cc : 0;
    if (!GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }
    if (wtype != GGML_TYPE_IQ4_NL && wtype != GGML_TYPE_IQ4_XS && wtype != GGML_TYPE_MXFP4 &&
        wtype != GGML_TYPE_Q4_K && wtype != GGML_TYPE_Q5_K && wtype != GGML_TYPE_Q6_K &&
        !(wtype == GGML_TYPE_IQ3_S && mmb_routed_iq3s_enabled()) &&
        !(wtype == GGML_TYPE_IQ3_XXS && mmb_routed_iq3xxs_enabled()) &&
        !(wtype == GGML_TYPE_Q2_0 && mmb_routed_q20_enabled()) &&
        !(wtype == GGML_TYPE_IQ2_S && mmb_routed_iq2s_enabled()) &&
        !(wtype == GGML_TYPE_IQ2_XS && mmb_routed_iq2xs_enabled()) &&
        !(wtype == GGML_TYPE_IQ2_XXS && mmb_routed_iq2xxs_enabled())) {
        return false;
    }
    const bool wbyte = wtype == GGML_TYPE_MXFP4 || wtype == GGML_TYPE_IQ3_S || wtype == GGML_TYPE_IQ3_XXS ||
                       wtype == GGML_TYPE_Q2_0 || wtype == GGML_TYPE_IQ2_S || wtype == GGML_TYPE_IQ2_XS || wtype == GGML_TYPE_IQ2_XXS;
    const bool wk16 = wtype == GGML_TYPE_Q4_K || wtype == GGML_TYPE_Q5_K;
    const bool wk2  = wtype == GGML_TYPE_Q6_K;
    const uintptr_t amask = wk16 ? 15u : wk2 ? 1u : (wtype == GGML_TYPE_IQ4_XS) ? 7u : wbyte ? 1u : 3u;
    if (arena_ptr != nullptr && ((uintptr_t) arena_ptr & amask) != 0u) {
        return false;
    }
    if (wtype == GGML_TYPE_IQ4_XS && (expert_stride & 7u) != 0u) {
        return false;
    }
    if (wk16 && (expert_stride & 15u) != 0u) {
        return false;
    }
    if ((wk2 || wbyte) && (expert_stride & 1u) != 0u) {
        return false;
    }
    if (K <= 0 || K % 64 != 0 || E < 1 || E > 1024) {
        return false;
    }
    if ((wtype == GGML_TYPE_Q4_K || wtype == GGML_TYPE_Q5_K || wtype == GGML_TYPE_Q6_K || wtype == GGML_TYPE_Q3_K ||
         wtype == GGML_TYPE_IQ4_XS || wtype == GGML_TYPE_IQ3_S || wtype == GGML_TYPE_IQ3_XXS ||
         wtype == GGML_TYPE_IQ2_S || wtype == GGML_TYPE_IQ2_XS || wtype == GGML_TYPE_IQ2_XXS) && K % 256 != 0) {
        return false;
    }
    return true;
}

bool ggml_cuda_mmb_supported_mmid(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    if (!mmb_enabled() || !src0 || !src1 || !ids || !dst) return false;
    const int dev = ggml_cuda_get_device();
    const int cc = (dev >= 0 && dev < ggml_cuda_info().device_count) ? ggml_cuda_info().devices[dev].cc : 0;
    // WIP STEP 4: default-off RDNA4 MXFP4 grouped exact path.  It bypasses the RDNA3-only routed
    // predicate and the RDNA4 `mmb_routed_flag()=0` default, without changing any other type/arch.
    const bool nmx_rdna4 = (ggml_cuda_nemochonk_mxfp4_expert_mode() & 1) != 0 &&
        GGML_CUDA_CC_IS_RDNA4(cc) && src0->type == GGML_TYPE_MXFP4;
    if (!nmx_rdna4) {
        if (!mmb_routed_flag() ||
            (!mmb_wtype_ok(src0->type) && !(src0->type == GGML_TYPE_Q2_0 && mmb_routed_q20_enabled()))) return false;
        if (!GGML_CUDA_CC_IS_RDNA3(cc)) return false;
        // The routed MMB path serves ONLY the exact per-32 INT8-WMMA types (IQ4_NL / IQ4_XS / MXFP4) on
        // RDNA3/RDNA3_5.  Every other weight type keeps the stock routed MMQ path; the old divergent
        // BF16-dequantising routed tile was removed once the exact path replaced it (r604, TODO #474).
        if (src0->type != GGML_TYPE_IQ4_NL && src0->type != GGML_TYPE_IQ4_XS && src0->type != GGML_TYPE_MXFP4 &&
            src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K &&
            !(src0->type == GGML_TYPE_IQ3_S && mmb_routed_iq3s_enabled()) &&
            !(src0->type == GGML_TYPE_IQ3_XXS && mmb_routed_iq3xxs_enabled()) &&
            !(src0->type == GGML_TYPE_Q2_0 && mmb_routed_q20_enabled()) &&
            !(src0->type == GGML_TYPE_IQ2_S && mmb_routed_iq2s_enabled()) &&
            !(src0->type == GGML_TYPE_IQ2_XS && mmb_routed_iq2xs_enabled()) &&
            !(src0->type == GGML_TYPE_IQ2_XXS && mmb_routed_iq2xxs_enabled())) return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
    const bool sbyte = src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ3_XXS ||
                       src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ2_XS || src0->type == GGML_TYPE_IQ2_XXS;
    const bool sk16 = src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K;
    const bool sk2  = src0->type == GGML_TYPE_Q6_K;
    const uintptr_t amask = sk16 ? 15u : sk2 ? 1u : (src0->type == GGML_TYPE_IQ4_XS) ? 7u : sbyte ? 1u : 3u;
    if (src0->data != nullptr && ((uintptr_t) src0->data & amask) != 0u) return false;
    if (src0->type == GGML_TYPE_IQ4_XS && ((size_t) src0->nb[2] & 7u) != 0u) return false;
    if (sk16 && ((size_t) src0->nb[2] & 15u) != 0u) return false;
    if ((sk2 || sbyte) && ((size_t) src0->nb[2] & 1u) != 0u) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1], E = src0->ne[2];
    if (src0->ne[3] != 1 || K % 64 != 0 || E < 1 || E > 1024) return false;
    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ2_XS || src0->type == GGML_TYPE_IQ2_XXS) && K % 256 != 0) return false;
    const int64_t n_used = ids->ne[0], T = ids->ne[1];
    if (src1->ne[0] != K || src1->ne[3] != 1 || src1->ne[2] != T) return false;
    if (src1->ne[1] != 1 && src1->ne[1] != n_used) return false;
    if (dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != T || dst->ne[3] != 1) return false;
    if (ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
    const int64_t t_min = nmx_rdna4 ? 64 : mmb_min_t();
    if (T < t_min || n_used > 64 || (T * n_used) >> 16 >= 1024) return false;   // tile index must fit in 16 bits per expert
    // RDNA3_5 (gfx1151): the routed k-quant exact INT8-WMMA path's small-tile band (T=512, per-expert rows
    // < 64 so every expert takes the BM=64/BN=32 tile) reads 0.3-1.1 % behind stock routed-compact MMQ,
    // while T >= 1024 reads +0.4..+1.3 % ahead (clock-stabilised interleaved A/B, campaign R4b).  Keep the
    // stock MMQ route for the k-quants below T=1024 on RDNA3_5 only; gfx1100 keeps its T>=512 win.
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) && T < 1024 &&
        (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K)) return false;
    return true;
}

void ggml_cuda_mul_mat_mmb(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    mmb_fp8_invalidate_tensor(ctx, dst);
#if defined(GGML_USE_HIP)
    if (mmb_i8_supported_mm(src0, src1, dst, ctx.device)) {
        mmb_dense_i8_launch(ctx, src0, src1, dst);
        return;
    }
    if (mmb_fp8_supported_mm(src0, src1, dst, ctx.device)) {
        mmb_dense_fp8_launch(ctx, src0, src1, dst);
        return;
    }
    if (mmb_q80_i8_supported_mm(src0, src1, dst, ctx.device)) {
        mmb_dense_q80_i8_launch(ctx, src0, src1, dst);
        return;
    }
    if (mmb_iq4nl_i8_supported_mm(src0, src1, dst, ctx.device)) {
        mmb_dense_iq4nl_i8_launch(ctx, src0, src1, dst);
        return;
    }
    if (mmb_q50_i8_supported_mm(src0, src1, dst, ctx.device)) {
        mmb_dense_q50_i8_launch(ctx, src0, src1, dst);
        return;
    }
    if (mmb_iq3s_i8_supported_mm(src0, src1, dst, ctx.device)) {
        mmb_dense_iq3s_i8_launch(ctx, src0, src1, dst);
        return;
    }
    if (mmb_kquant_i8_supported_mm(src0, src1, dst, ctx.device)) {
        mmb_dense_kquant_i8_launch(ctx, src0, src1, dst);
        return;
    }
#endif
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    { static const int lg = [] { const char * e = getenv("GGML_CUDA_MMB_LOG"); return e ? atoi(e) : 0; }();
      if (lg) { static unsigned cnt = 0; if (cnt++ < 80) fprintf(stderr, "MMB_DENSE %s type=%s M=%d K=%d T=%d\n", src0->name, ggml_type_name(src0->type), M, K, T); } }
    if (src0->type == GGML_TYPE_F32) {
        // tiny-M (the hc *_inject pair, M=hc=4): a warp-per-token kernel beats both tiles by a
        // wide margin -- see the mmb_tiny_m_f32_kernel comment.  Wide-M F32 (the MoE router,
        // M=512) keeps the WMMA f16-split tile, which is 2.4x faster than rocBLAS there.
        if (mmb_tiny_m_f32_ok(K, M)) {
            // HC16: if the producer marked this activation BF16-only, the F32 tensor was never
            // written; read the bf16 copy out of the activation cache instead.  Walk the whole view
            // chain: the mark is on the fully-rooted producer output.
            const ggml_tensor * x_root = src1;
            while (x_root->view_src) x_root = x_root->view_src;
            const uint16_t * Xh = src1->type == GGML_TYPE_BF16 ? (const uint16_t *) src1->data
                                : ggml_cuda_mmb_is_bf16_only(x_root) ? ggml_cuda_mmb_cache_lookup(x_root) : nullptr;
            const float * Xf = Xh ? (const float *) Xh : (const float *) src1->data;
            mmb_tiny_m_launch<false>(src0->data, Xf, Xh != nullptr, (float *) dst->data, M, K, T, mmb_tiny_m_f32_tt(), stream);
            return;
        }
        static const bool two = [] { const char * e = getenv("LLAMA_MMB_F32SPLIT"); return e && atoi(e) >= 2; }();
        // On RDNA3/4 HIP, multiProcessorCount (nsm) reports WGPs (2 CUs each), so nsm*2 is the CU count (e.g. 32 WGPs = 64 CUs on R9700).
        const int nsm   = ggml_cuda_info().devices[ctx.device].nsm;
        const int gx128 = (M + 127) / 128;
        const int gy128 = (T + 127) / 128;
        const int wg128 = gx128 * gy128;
        const bool x_bf16 = src1->type == GGML_TYPE_BF16;
        if (wg128 < nsm) {
            // Small M*T (e.g. Qwen4-35B router M=256, T=512: 128x128 gives only 8 WGs on 64 CUs):
            // 64x32 tile (4x2 waves, TM=1, TN=1) launches 4x16 = 64 WGs, saturating all CUs with identical F32 math.
            dim3 grid((M + 63) / 64, (T + 31) / 32);
            if (two) mmb_f32split_kernel<64, 32, 16, 16, true ><<<grid, MMB_NT, 0, stream>>>((const float *) src0->data, (const void *) src1->data, (float *) dst->data, M, K, T, x_bf16);
            else     mmb_f32split_kernel<64, 32, 16, 16, false><<<grid, MMB_NT, 0, stream>>>((const float *) src0->data, (const void *) src1->data, (float *) dst->data, M, K, T, x_bf16);
        } else if (wg128 < nsm * 2) {
            // Medium M*T (e.g. M=256, T=2048: 128x128 gives 32 WGs on 64 CUs): 64x64 gives 128 WGs.
            dim3 grid((M + 63) / 64, (T + 63) / 64);
            if (two) mmb_f32split_kernel<64, 64, 16, 32, true ><<<grid, MMB_NT, 0, stream>>>((const float *) src0->data, (const void *) src1->data, (float *) dst->data, M, K, T, x_bf16);
            else     mmb_f32split_kernel<64, 64, 16, 32, false><<<grid, MMB_NT, 0, stream>>>((const float *) src0->data, (const void *) src1->data, (float *) dst->data, M, K, T, x_bf16);
        } else {
            dim3 grid(gx128, gy128);
            if (two) mmb_f32split_kernel<128, 128, 32, 64, true ><<<grid, MMB_NT, 0, stream>>>((const float *) src0->data, (const void *) src1->data, (float *) dst->data, M, K, T, x_bf16);
            else     mmb_f32split_kernel<128, 128, 32, 64, false><<<grid, MMB_NT, 0, stream>>>((const float *) src0->data, (const void *) src1->data, (float *) dst->data, M, K, T, x_bf16);
        }
        CUDA_CHECK(cudaGetLastError()); return;
    }
    if (src0->type == GGML_TYPE_BF16 && mmb_tiny_m_bf16_ok(K, M) && (!mmb_bf16_dense() || mmb_bf16_legacy())) {
        // tiny-M BF16 weight: the warp-per-token kernel instead of padding the dense tile.  It reads the
        // bf16 activation copy: the kernel is bandwidth-bound (84 MB F32 for the hc inject at T 2048), and
        // the copy is usually already in the MMB activation cache from the pair's other GEMM (inject [10240 -> 320],
        // router [2560 -> 512]), so this halves the read at no extra conversion -- and rounds the activation to bf16
        // exactly as the dense tile does.  GGML_CUDA_MMB_TINY_BF16_XH=0: the F32 activation.
        static const bool use_xh = [] { const char * e = getenv("GGML_CUDA_MMB_TINY_BF16_XH"); return e == nullptr || atoi(e) != 0; }();
        const ggml_tensor * x_root = src1;
        while (x_root->view_src) x_root = x_root->view_src;
        const uint16_t * Xh = ggml_cuda_mmb_is_bf16_only(x_root) ? ggml_cuda_mmb_cache_lookup(x_root)
                            : use_xh ? mmb_bf16_activation(ctx, src1, (size_t) T * K, stream, mmb_bf16_dense()) : nullptr;
        const float * Xf = Xh ? (const float *) Xh : (const float *) src1->data;
        mmb_tiny_m_launch<true>(src0->data, Xf, Xh != nullptr, (float *) dst->data, M, K, T, mmb_tiny_m_f32_tt(), stream);
        return;
    }
    const uint16_t * xhp = src1->type == GGML_TYPE_BF16 ? (const uint16_t *) src1->data
        : mmb_bf16_activation(ctx, src1, (size_t) T * K, stream, src0->type == GGML_TYPE_BF16 && mmb_bf16_dense());
    const uint8_t * W = (const uint8_t *) src0->data;
    float * D = dst->type == GGML_TYPE_F32 ? (float *) dst->data : nullptr;
    // The tall tile is a 384-row panel, so an M below this wastes most of it.  The model emits an M=4
    // (HC inject) GEMM that otherwise takes the tall tile for 4 of 384 rows; the reference routes it
    // outside the tall path and is faster for it.  Default 16 keeps every real tall-M shape (M=320
    // here) and sends the M=4 inject to the dense path.  Overridable for A/B (0 = old behaviour).
    static const int tall_min_m = []() { const char * e = getenv("GGML_CUDA_MMB_TALL_MIN_M"); return e ? atoi(e) : 16; }();
    if (mmb_tall() && src0->type == GGML_TYPE_IQ4_NL && M <= 384 && M >= tall_min_m && K >= 4096 && T >= 2048) {   // tall-M tile: HC down|inject [10240 -> 324], activations read once
        static const int wide = mmb_tall_mode() >= 2;
        const bool tall_f32 = dst->type == GGML_TYPE_F32;
        uint16_t * Dht = tall_f32 ? nullptr : (uint16_t *) dst->data;
        if (wide) { dim3 grid(1, (T + 63) / 64); mmb_dense_kernel<384, 64, 96, 32, 0><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dht, tall_f32, M, K, T); }
        else      { dim3 grid(1, (T + 31) / 32); mmb_dense_kernel<384, 32, 96, 16, 0><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dht, tall_f32, M, K, T); }
        CUDA_CHECK(cudaGetLastError());
        static unsigned hits = 0; if (mmb_dbg() && hits++ < 2) fprintf(stderr, "MMB_TALL%s dense M=%d K=%d T=%d\n", wide ? "(wide 384x64)" : "(384x32)", M, K, T);
        return;
    }
    const uint16_t * shadow_pre = ((src0->type == GGML_TYPE_IQ4_NL && mmb_shadow()) || src0->type == GGML_TYPE_Q6_K) ? mmb_shadow_lookup(src0) : nullptr;
    static const int tile_ov = [] { const char * e = getenv("GGML_CUDA_MMB_TILE"); return e ? atoi(e) : -1; }();
    const bool big_ok = !mmb_cfg().big_q4k_only || (!shadow_pre && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q4_K_STRIPS));
    const bool big = tile_ov >= 0 ? (tile_ov != 0) : big_ok && ((M >= 6144 && K >= 2560) || (shadow_pre && K >= 2560 && T >= 4096));
    // HC gate (K=320, M=10240).  "producer slots ... 1 = HC gate" -- when the graph marks this
    // output BF16-only, the gate is written ONCE into the pinned slot 1 and the dsv4_hc_pre
    // consumer reads that BF16 copy instead of round-tripping the F32 tensor.  The mark alone is
    // enough to allocate the slot; mmb_hc16() keeps the historical "always allocate" behaviour
    // for A/B (with an F32 store left in place because the mark is what suppresses it).
    uint16_t * Dh = dst->type == GGML_TYPE_BF16 ? (uint16_t *) dst->data
        : ((mmb_hc16() || ggml_cuda_mmb_is_bf16_only(dst)) && K == 320 && M == 10240) ? ggml_cuda_mmb_slot_reserve(ctx, 1, dst, (size_t) T * M) : nullptr;
    bool store_f32 = dst->type == GGML_TYPE_F32 && !(Dh && ggml_cuda_mmb_is_bf16_only(dst));
    if (dst->type == GGML_TYPE_F32 && ggml_cuda_mmb_blk16() && !Dh && ggml_cuda_mmb_is_bf16_only(dst) && (M & 7) == 0) {
        Dh = (uint16_t *) dst->data; store_f32 = false;
        static unsigned h = 0; if (mmb_dbg() && h++ < 2) fprintf(stderr, "MMB_BLK16 dense BF16 in place: M=%d K=%d T=%d\n", M, K, T);
    }
    if (src0->type == GGML_TYPE_BF16 && mmb_bf16_dense() && !mmb_bf16_legacy()) {
        static const int lg = [] { const char * e = getenv("GGML_CUDA_MMB_LOG"); return e ? atoi(e) : 0; }();
        const bool gsu3 = M <= 64 && !(M == 64 && T < 128) && K >= 768;
        if (gsu3) {
            // Exact-order GSU3 small-M kernel (pinned MT128x32x16_SE_AMAS0_GSU3 + PostGSU3).
            if (lg) { static unsigned cnt = 0; if (cnt++ < 80) fprintf(stderr, "MMB_BF16_EXACT %s M=%d K=%d T=%d order=gsu3\n", src0->name, M, K, T); }
            const dim3 gsu((M + 15) / 16, (T + 31) / 32);
            if (M <= 16)      mmb_bf16_exact_gsu3_kernel<16, 32, 64><<<gsu, 256, 0, stream>>>((const uint16_t *) W, xhp, D, Dh, store_f32, M, K, T);
            else if (M <= 32) mmb_bf16_exact_gsu3_kernel<32, 32, 64><<<gsu, 256, 0, stream>>>((const uint16_t *) W, xhp, D, Dh, store_f32, M, K, T);
            else              mmb_bf16_exact_gsu3_kernel<64, 32, 64><<<dim3((M + 63) / 64, (T + 31) / 32), 256, 0, stream>>>((const uint16_t *) W, xhp, D, Dh, store_f32, M, K, T);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        // Exact-order FP32-FMA BF16 dense GEMM (pinned-chain MT64x32x8_SE_AMAS2_GSU1 order).
        // 64x128 8x8 tiling when the grid fills enough workgroups (3*nsm; RDNA4 nsm=32 WGPs),
        // otherwise the 64x64 4x4 tiling (baseline) so short-token/small-M launches still fill the CUs.
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        const int grid_large = ((M + 63) / 64) * ((T + 127) / 128);
        const bool large_tile = grid_large >= 3 * (nsm > 0 ? nsm : 1);
        if (lg) { static unsigned cnt = 0; if (cnt++ < 80) fprintf(stderr, "MMB_BF16_EXACT %s M=%d K=%d T=%d order=gsu1 tile=%s\n", src0->name, M, K, T, large_tile ? "64x128" : "64x64"); }
        // WIP STEP 5 bit 2: direct store into the q|k|v concat destination when the graph matcher redirected this node
        float * D_exact = D;
        int64_t dld_exact = M;
        for (int k = 0; k < ctx.nmx_cat_n; ++k) {
            if (ctx.nmx_cat_node[k] == dst) {
                D_exact = ctx.nmx_cat_ptr[k];
                dld_exact = ctx.nmx_cat_ldc[k];
                break;
            }
        }
        if (large_tile) {
            const dim3 gex((M + 63) / 64, (T + 127) / 128);
            mmb_bf16_exact_kernel<8, 8, 32, 128><<<gex, 128, 0, stream>>>((const uint16_t *) W, xhp, D_exact, Dh, store_f32, M, K, T, dld_exact);
        } else {
            const dim3 gex((M + 63) / 64, (T + 63) / 64);
            mmb_bf16_exact_kernel<4, 4, 32, 256><<<gex, 256, 0, stream>>>((const uint16_t *) W, xhp, D_exact, Dh, store_f32, M, K, T, dld_exact);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    dim3 grid((M + 127) / 128, big ? (T + 255) / 256 : (T + 127) / 128);
    const uint16_t * shadow = shadow_pre;
    // S10 per-arch dense geometry.  On RDNA4 the gfx1151-tuned 128x256/128x128 split is replaced by
    // a single 256x128 tile (WTM=64, WTN=64, TM=TN=4, LDS 55296): the 256-row A panel lets all 256
    // threads take part in the weight dequant instead of 128, which is what makes the IQ3_S tile
    // beat the delivery's MMQ (1.856 s vs 1.944 s, pp4096/1 GPU) where the 128-row panel did not
    // (3.985 s vs 3.887 s, pp8192).  The geometry is numerics-neutral -- every valid geometry
    // reproduces the same same-seed text hash -- so this needs no purity re-validation.
    // (Validity rule, easy to get wrong: BN must equal (8/(BM/WTM))*WTN.  A NxM mismatch silently
    // computes only part of the output and *looks* fast; rocprofv3 grid + a same-seed hash catch it.)
    const ggml_type wtype = shadow ? GGML_TYPE_BF16 : src0->type;
    if (mmb_cfg().dense_geom == MMB_GEOM_R4_256x128) {
        dim3 grid4((M + 255) / 256, (T + 127) / 128);
        // small BF16 grids: the first of 128x64 / 64x32 whose grid reaches the threshold, else 64x32
        const int sg = (src0->type == GGML_TYPE_BF16 && !shadow) ? mmb_small_tile_grid() : 0;
        if (sg > 0 && (int) (grid4.x * grid4.y) < sg) {
            const dim3 g128((M + 127) / 128, (T + 63) / 64);
            if ((int) (g128.x * g128.y) >= sg) {
                mmb_dense_kernel<128, 64, 32, 32, 2><<<g128, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            } else {
                const dim3 g64((M + 63) / 64, (T + 31) / 32);
                mmb_dense_kernel<64, 32, 16, 16, 2><<<g64, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        mmb_dense_launch_t<256, 128, 64, 64>(wtype, grid4, stream, shadow ? (const uint8_t *) shadow : W, xhp, D, Dh, store_f32, M, K, T);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (shadow) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 2><<<grid, MMB_NT, 0, stream>>>((const uint8_t *) shadow, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 2><<<grid, MMB_NT, 0, stream>>>((const uint8_t *) shadow, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_IQ4_NL) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 0><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 0><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_Q8_0) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 1><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 1><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_Q4_K_STRIPS) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 21><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 21><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_Q4_K) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 3><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 3><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_Q5_1) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 4><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 4><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_IQ3_S) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 5><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 5><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_Q5_K) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 6><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 6><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_Q6_K) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 7><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 7><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_IQ4_XS) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 8><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 8><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_Q3_K) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 9><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 9><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_IQ3_XXS) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 10><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 10><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_Q4_0) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 11><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 11><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_Q4_1) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 12><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 12><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_Q5_0) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 13><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 13><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_MXFP4) {
        if (big) { if (mmb_fp4_perm()) mmb_dense_kernel<128, 256, 64, 64, 14><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); else mmb_dense_kernel<128, 256, 64, 64, 20><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); }
        else     { if (mmb_fp4_perm()) mmb_dense_kernel<128, 128, 32, 64, 14><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); else mmb_dense_kernel<128, 128, 32, 64, 20><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); }
    } else if (src0->type == GGML_TYPE_NVFP4) {
        if (big) { if (mmb_fp4_perm()) mmb_dense_kernel<128, 256, 64, 64, 15><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); else mmb_dense_kernel<128, 256, 64, 64, 19><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); }
        else     { if (mmb_fp4_perm()) mmb_dense_kernel<128, 128, 32, 64, 15><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); else mmb_dense_kernel<128, 128, 32, 64, 19><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T); }
    } else if (src0->type == GGML_TYPE_IQ2_S) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 16><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 16><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_IQ2_XS) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 17><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 17><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else if (src0->type == GGML_TYPE_IQ2_XXS) {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 18><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 18><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    } else {
        if (big) mmb_dense_kernel<128, 256, 64, 64, 2><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
        else     mmb_dense_kernel<128, 128, 32, 64, 2><<<grid, MMB_NT, 0, stream>>>(W, xhp, D, Dh, store_f32, M, K, T);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Per-TYPE dense-path policy (S10, wip/mmb-general/gfx1201-s10-dense-geometry.md) is defined above
// mmb_dense_launch_t, next to the weight-type mask.

bool ggml_cuda_mmb_gatemix() { return mmb_gatemix_flag(); }
// True while the MMB gate is on; used by the graph optimizer to stand its own IQ4_NL MoE MMQ
// fusions down so the ops reach the mmb dispatch in ggml_cuda_mul_mat / _mul_mat_id instead.
bool ggml_cuda_mmb_active() { return mmb_enabled(); }
// NOTE (TODO #115): there is deliberately no type-only "would MMB take this weight" predicate here.
// A fusion that stands down for MMB must ask ggml_cuda_mmb_supported_mm()/_supported_mmid(), the
// predicates the dispatch itself uses -- a weight-type-only answer stands down for shapes MMB does
// not claim (T < mmb_min_t(), n_used > 64, a K that is not a whole super-block count, ...) and,
// worse, disagrees with the graph optimizer's BF16-only activation marking, which may leave a
// preempted reader's F32 buffer unwritten.
bool ggml_cuda_mmb_down16() { return mmb_down16_flag(); }
bool ggml_cuda_mmb_blk16() { return mmb_policy<int>([](int d) { const char * e = getenv("LLAMA_HC_BLK16"); return e ? atoi(e) : mmb_cfg_for_device(d).blk16; }) != 0; }
bool ggml_cuda_mmb_res16() { return mmb_policy<int>([](int d) { const char * e = getenv("LLAMA_HC_RES16"); return e ? atoi(e) : mmb_cfg_for_device(d).res16; }) != 0; }
// Validated weight layouts for hc_gate_mix_kernel: 0=IQ4_NL, 1=Q8_0, 2=BF16.
// F16 is deliberately excluded (converting F16 -> BF16 loses 3 mantissa bits);
// Q5_K/Q5_0 are excluded (no real-model T >= 256 KLD validation; only seen on nextn layers).
static int mmb_hc_gatemix_wtype(const ggml_type t, const int K) {
    switch (t) {
        case GGML_TYPE_IQ4_NL: return (K % MMB_BK == 0) ? 0 : -1;
        case GGML_TYPE_Q8_0:   return (K % MMB_BK == 0) ? 1 : -1;
        case GGML_TYPE_BF16:   return (K % MMB_BK == 0) ? 2 : -1;
        default:               return -1;
    }
}
static size_t mmb_hc_gatemix_walign(const int wtype) {
    switch (wtype) {
        case 2: // BF16 (128 B/64K, uint4 loads)
            return 16u;
        case 0: // IQ4_NL (36 B/64K, uint32_t loads)
        case 1: // Q8_0 (68 B/64K, uint32_t loads)
            return 4u;
        default:
            return 16u;
    }
}

// BF16-activation-stream admission for hc_gate_mix (qwen4exp: gate MUL_MAT -> DSV4_HC_PRE).
// On by default on the exact INT8-WMMA IQ4_NL/Q8_0 path; LLAMA_HC_GATEMIX_BF16=0 restores the
// unfused BF16 gate MUL_MAT + dsv4_hc_pre chain for A/B.  F32 behavior is unaffected.
static bool hc_gatemix_bf16_enabled() {
    static const bool v = [] { const char * e = getenv("LLAMA_HC_GATEMIX_BF16"); return e == nullptr || atoi(e) != 0; }();
    return v;
}

bool ggml_cuda_hc_gate_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * lo, const ggml_tensor * xn, ggml_tensor * dst,
        const int hc, const float scale, const float bias, const bool use_fma) {
    static const int gdbg = [] { const char * e = getenv("LLAMA_HC_GATEMIX_DEBUG"); return e ? atoi(e) : 0; }();
    const int mode = mmb_gatemix_mode_for_device(ctx.device);
    const bool dst_bf16 = dst->type == GGML_TYPE_BF16;
    const bool lo_ok = (lo->type == GGML_TYPE_F32 && !dst_bf16) || (lo->type == GGML_TYPE_BF16 && dst_bf16);
    if (mode <= 0 || hc != 4 || !lo_ok || !ggml_is_contiguous(lo) || !ggml_is_contiguous(dst) || !ggml_is_contiguous(w)) {
        if (gdbg) fprintf(stderr, "HC_GATEMIX reject head: mode=%d hc=%d w=%s(%s) lotype=%s dsttype=%s\n", mode, hc, w->name, ggml_type_name(w->type), ggml_type_name(lo->type), ggml_type_name(dst->type));
        return false;
    }
    const int K = (int) w->ne[0], M = (int) w->ne[1], E = (int) dst->ne[0]; const int T = (int) ggml_nrows(dst);
    const int wtype = mmb_hc_gatemix_wtype(w->type, K);
    if (wtype < 0) {
        if (gdbg) fprintf(stderr, "HC_GATEMIX reject wtype: w=%s wtype=%d (%s)\n", w->name, wtype, ggml_type_name(w->type));
        return false;
    }
    if (((uintptr_t) w->data & (mmb_hc_gatemix_walign(wtype) - 1u)) != 0u) {
        if (gdbg) fprintf(stderr, "HC_GATEMIX reject align: w=%s %p wtype=%d\n", w->name, w->data, wtype);
        return false;
    }
    const bool xn_2d = (xn->ne[0] == M && ggml_nrows(xn) == T);
    const bool xn_3d = (xn->ne[0] == E && xn->ne[1] == hc && xn->ne[2] == T && xn->ne[3] == 1);
    const ggml_tensor * xn_root = xn;
    while (xn_root->view_src != nullptr) xn_root = xn_root->view_src;
    const bool xn_bf16_only = ggml_cuda_mmb_is_bf16_only(xn_root);
    const bool xn_f32_live  = !xn_bf16_only && xn->type == GGML_TYPE_F32 && ggml_is_contiguous(xn);
    const bool xn_bf16_live = dst_bf16 && xn->type == GGML_TYPE_BF16 && ggml_is_contiguous(xn);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool is_rdna4 = GGML_CUDA_CC_IS_RDNA4(cc);
    const bool is_rdna3 = GGML_CUDA_CC_IS_RDNA3(cc);
    // Generalized admission has three tiers:
    //  * LLAMA_HC_GATEMIX=2: explicit opt-in on every RDNA3/3.5/4 arch (all three weight types,
    //    live F32 xn, min_t lowered to 256 on RDNA4).
    //  * RDNA4 default (mode=1): the exact IQ4_NL/Q8_0 INT8-WMMA path when live F32 xn is available.
    //    It is bit-identical to the unfused exact dense GEMM + DSV4_HC_PRE chain (measured 0.000000
    //    mean KLD / 100 % same-top-p) and replaces the legacy BF16 gate epilogue on IQ4_NL.
    //  * RDNA3/3.5 default (mode=1): the SAME exact IQ4_NL/Q8_0 INT8-WMMA path (gfx11 fragment shim;
    //    r604), bit-identical to the unfused chain.  BF16 hc-gate weights stay opt-in (=2) on every
    //    arch (a BF16-WMMA numerics arm is never a default), and the floor stays mmb_min_t() so the
    //    stock MMQ/MMVQ band below it is untouched.
    static const bool gfx11_general_default = true;
    const bool gen_opt_in = (mode >= 2);
    const bool rdna4_exact = !gen_opt_in && is_rdna4 && !ctx.capturing && wtype <= 1 && xn_f32_live;
    const bool rdna3_exact = !gen_opt_in && gfx11_general_default && is_rdna3 && !ctx.capturing && wtype <= 1 && xn_f32_live;
    // BF16 stream: exact INT8-WMMA gate path only (IQ4_NL/Q8_0), chain-exact to the unfused BF16
    // MUL_MAT + dsv4_hc_pre chain.  BF16 hc-gate weights (wtype 2) keep their existing fallback.
    const bool bf16_exact = dst_bf16 && hc_gatemix_bf16_enabled() && !ctx.capturing && (is_rdna4 || is_rdna3) &&
                            wtype <= 1 && xn_bf16_live && ((uintptr_t) lo->data & 7u) == 0u;
    if (dst_bf16 && !bf16_exact) {
        if (gdbg) fprintf(stderr, "HC_GATEMIX reject bf16: w=%s wtype=%d lo=%s xn=%s sw=%d\n",
                w->name, wtype, ggml_type_name(lo->type), ggml_type_name(xn->type), (int) hc_gatemix_bf16_enabled());
        return false;
    }
    const bool gen_ok = gen_opt_in || rdna4_exact || rdna3_exact || bf16_exact;
    if (!gen_ok && (wtype != 0 || is_rdna3)) {
        if (gdbg) fprintf(stderr, "HC_GATEMIX reject wtype: w=%s wtype=%d (%s) gen_ok=%d\n", w->name, wtype, ggml_type_name(w->type), (int) gen_ok);
        return false;
    }
    // Legacy path (!gen_ok): exact r527 BF16 cache lookup on xn.
    // Generalized path: prefer live F32 xn over an incidental MMB cache entry (avoiding BF16 gate
    // truncation in XN_BF16=true), falling back to BF16 cache for bf16_only (HC16).
    const uint16_t * xn16 = nullptr;
    const uint16_t * xn16_live = bf16_exact ? (const uint16_t *) xn->data : nullptr;
    if (!bf16_exact) {
        if (!gen_ok) {
            xn16 = ggml_cuda_mmb_cache_lookup(xn);
        } else if (!xn_f32_live) {
            xn16 = ggml_cuda_mmb_cache_lookup(xn);
            if (xn16 == nullptr && xn_root != xn && xn_bf16_only) {
                xn16 = ggml_cuda_mmb_cache_lookup(xn_root);
            }
        }
        if (xn16 == nullptr && (!gen_ok || !xn_f32_live)) {
            if (gdbg) fprintf(stderr, "HC_GATEMIX reject xn: w=%s gen_ok=%d bf16_only=%d type=%s (%s)\n",
                    w->name, (int) gen_ok, (int) xn_bf16_only, ggml_type_name(xn->type), xn->name);
            return false;
        }
    }
    // Lower the prefill floor to 256 only on RDNA4, where the exact INT8 path (IQ4_NL/Q8_0) is
    // bit-identical to the dense chain; gfx11 keeps mmb_min_t() so its BF16 kernel never replaces
    // stock MMQ in the [256, 512) band.
    const int min_t = (gen_ok && is_rdna4) ? std::min(mmb_min_t(), 256) : mmb_min_t();
    if (M != hc * E || E % 32 != 0 || lo->ne[0] != K || ggml_nrows(lo) != T || !(xn_2d || (gen_ok && xn_3d)) || T < min_t) {
        if (gdbg) fprintf(stderr, "HC_GATEMIX reject shape: w=%s wtype=%d K=%d M=%d E=%d T=%d lo=[%lld,%lld] xn=[%lld,%lld,%lld] min_t=%d\n",
                w->name, wtype, K, M, E, T, (long long) lo->ne[0], (long long) ggml_nrows(lo), (long long) xn->ne[0], (long long) xn->ne[1], (long long) xn->ne[2], min_t);
        return false;
    }
    const bool use_i8 = gen_ok && !ctx.capturing && (is_rdna4 || is_rdna3) && xn16 == nullptr && (wtype == 0 || wtype == 1);
    if (gdbg) {
        static unsigned hits = 0;
        if (hits++ < 4) fprintf(stderr, "HC_GATEMIX FIRED xn=%s(%s) w=%s(%s) path=%s K=%d M=%d E=%d T=%d\n",
                xn->name, bf16_exact ? "bf16_stream" : (xn16 ? "bf16" : (xn_2d ? "f32_2d" : "f32_3d")), w->name, ggml_type_name(w->type),
                use_i8 ? "i8_exact" : "bf16", K, M, E, T);
    }
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        auto & cg = g_hc_gatemix_census[ctx.device];
        cg.wtype[wtype].fetch_add(1, std::memory_order_relaxed);
        if (bf16_exact)      cg.xn_bf16_live.fetch_add(1, std::memory_order_relaxed);
        else if (xn16 != nullptr) cg.xn_bf16.fetch_add(1, std::memory_order_relaxed);
        else if (xn_2d)      cg.xn_f32_2d.fetch_add(1, std::memory_order_relaxed);
        else                 cg.xn_f32_3d.fetch_add(1, std::memory_order_relaxed);
        if (use_i8)          cg.i8_exact.fetch_add(1, std::memory_order_relaxed);
    }
    const bool eff_fma = gen_ok && use_fma;
    mmb_fp8_invalidate_tensor(ctx, dst);
    cudaStream_t stream = ctx.stream();
    uint16_t * outh = nullptr;
    bool store_f32 = true;
    if (dst_bf16) {
        outh = (uint16_t *) dst->data;
        store_f32 = false;
    } else if (!gen_ok) {
        // Legacy IQ4_NL + xn16 path: always reserve MMB slot 3.
        outh = ggml_cuda_mmb_slot_reserve(ctx, 3, dst, (size_t) T * E);
        store_f32 = !(outh && ggml_cuda_mmb_is_bf16_only(dst));
    } else {
        if (ggml_cuda_mmb_is_bf16_only(dst)) {
            outh = ggml_cuda_mmb_slot_reserve(ctx, 3, dst, (size_t) T * E);
            store_f32 = (outh == nullptr);
        } else if (ggml_cuda_mmb_wants_bf16_copy(dst)) {
            outh = ggml_cuda_mmb_slot_reserve(ctx, 3, dst, (size_t) T * E);
        }
        // Mirror dsv4-hc.cu: populate bf16_src1_cache for downstream cuBLAS BF16 GEMMs when no MMB slot is held.
        if (outh == nullptr && store_f32 && ggml_cuda_bf16_producer_mode() != 0 && ggml_cuda_bf16_src1_cache_on() &&
                dst->view_src == nullptr && ggml_is_contiguous(dst) && T >= 64) {
            outh = (uint16_t *) ctx.bf16_src1_cache_put(dst, (size_t) T * E);
        }
    }
    const float * xnf32 = (xn16 || bf16_exact) ? nullptr : (const float *) xn->data;
    dim3 grid(E / 32, (T + 63) / 64);
    if (use_i8) {
        const size_t x_bytes = (size_t) T * (size_t) K;
        const size_t scale_off = (x_bytes + 255u) & ~(size_t) 255u;
        const size_t total_bytes = scale_off + (size_t)(K >> 6) * (size_t) T * sizeof(float2);
        ggml_cuda_pool_alloc<uint8_t> lo_q_buf(ctx.pool(), total_bytes);
        uint8_t * lo_q = lo_q_buf.get();
        float2  * lo_s = reinterpret_cast<float2 *>(lo_q + scale_off);
        if (bf16_exact) {
            mmb_q80_quant_act_bf16_kernel<<<dim3(K >> 6, (T + 15) >> 4), 256, 0, stream>>>((const uint16_t *) lo->data, lo_q, lo_s, T, K);
            if (wtype == 0) {
                hc_gate_mix_i8_kernel<4, 0, true><<<grid, MMB_NT, 0, stream>>>((const uint8_t *) w->data, lo_q, lo_s, nullptr, xn16_live, (float *) dst->data, outh, store_f32, E, K, T, scale, bias, eff_fma);
            } else {
                hc_gate_mix_i8_kernel<4, 1, true><<<grid, MMB_NT, 0, stream>>>((const uint8_t *) w->data, lo_q, lo_s, nullptr, xn16_live, (float *) dst->data, outh, store_f32, E, K, T, scale, bias, eff_fma);
            }
        } else {
            mmb_q80_quant_act_kernel<<<dim3(K >> 6, (T + 15) >> 4), 256, 0, stream>>>((const float *) lo->data, lo_q, lo_s, T, K);
            if (wtype == 0) {
                hc_gate_mix_i8_kernel<4, 0, false><<<grid, MMB_NT, 0, stream>>>((const uint8_t *) w->data, lo_q, lo_s, xnf32, nullptr, (float *) dst->data, outh, store_f32, E, K, T, scale, bias, eff_fma);
            } else {
                hc_gate_mix_i8_kernel<4, 1, false><<<grid, MMB_NT, 0, stream>>>((const uint8_t *) w->data, lo_q, lo_s, xnf32, nullptr, (float *) dst->data, outh, store_f32, E, K, T, scale, bias, eff_fma);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (dst_bf16) return false;
    const uint16_t * lo16 = mmb_bf16_activation(ctx, lo, (size_t) T * K, stream, /*producer_ok=*/gen_ok);
#define LAUNCH_GM(WT, XB) \
    hc_gate_mix_kernel<4, WT, XB><<<grid, MMB_NT, 0, stream>>>((const uint8_t *) w->data, lo16, xn16, xnf32, (float *) dst->data, outh, store_f32, E, K, T, scale, bias, eff_fma)
    if (xn16 != nullptr) {
        switch (wtype) {
            case 0: LAUNCH_GM(0, true); break;
            case 1: LAUNCH_GM(1, true); break;
            case 2: LAUNCH_GM(2, true); break;
            default: return false;
        }
    } else {
        switch (wtype) {
            case 0: LAUNCH_GM(0, false); break;
            case 1: LAUNCH_GM(1, false); break;
            case 2: LAUNCH_GM(2, false); break;
            default: return false;
        }
    }
#undef LAUNCH_GM
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_mul_mat_id_mmb(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const void * l1_arena, const int32_t * l1_prs, int l1_slots,
        ggml_tensor * act_dst, float act_scale, float act_softcap) {
    mmb_fp8_invalidate_tensor(ctx, dst);
    cudaStream_t stream = ctx.stream();
    const int K = (int) src0->ne[0], M = (int) src0->ne[1], E = (int) src0->ne[2];
    const int ne11 = (int) src1->ne[1], T = (int) src1->ne[2], n_used = (int) ids->ne[0];
    const int n_rows_x = ne11 * T, n_rows = n_used * T;
    constexpr int BN = 128;
    const int dev = ctx.device;
    const int cc = (dev >= 0 && dev < ggml_cuda_info().device_count) ? ggml_cuda_info().devices[dev].cc : 0;
    const bool exact_gfx11 = GGML_CUDA_CC_IS_RDNA3(cc) &&
        (src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_MXFP4 ||
         src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
         (src0->type == GGML_TYPE_IQ3_S && mmb_routed_iq3s_enabled()) ||
         (src0->type == GGML_TYPE_IQ3_XXS && mmb_routed_iq3xxs_enabled()) ||
         (src0->type == GGML_TYPE_Q2_0 && mmb_routed_q20_enabled()) ||
         (src0->type == GGML_TYPE_IQ2_S && mmb_routed_iq2s_enabled()) ||
         (src0->type == GGML_TYPE_IQ2_XS && mmb_routed_iq2xs_enabled()) ||
         (src0->type == GGML_TYPE_IQ2_XXS && mmb_routed_iq2xxs_enabled()));
    const bool nmx_rdna4 = (ggml_cuda_nemochonk_mxfp4_expert_mode() & 1) != 0 &&
        GGML_CUDA_CC_IS_RDNA4(cc) && src0->type == GGML_TYPE_MXFP4;
    const bool nmx_act = act_dst != nullptr;
    if (nmx_act && !nmx_rdna4) return;
    if (!exact_gfx11 && !nmx_rdna4) return;
    if (nmx_rdna4 && dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
        auto & cr = g_mmb_routed_exact_census[dev];
        cr.nmx_calls.fetch_add(1, std::memory_order_relaxed);
        cr.nmx_tokens.fetch_add((uint64_t) T, std::memory_order_relaxed);
        cr.nmx_slots.fetch_add((uint64_t) n_rows, std::memory_order_relaxed);
        cr.nmx_experts.fetch_add((uint64_t) E, std::memory_order_relaxed);
        if (nmx_act) cr.nmx_act_fused.fetch_add(1, std::memory_order_relaxed);
    }

    // WIP STEP 4b: compact-order activation gather for the down projection (ne11 == n_used, 1:1 source
    // rows).  The helper writes the inverse row map, the Q8_1 quantiser writes rows in expert-compact
    // order, and the GEMM reads contiguous compact rows instead of scattered ids_src rows.
    const bool compact_x = nmx_rdna4 && (ggml_cuda_nemochonk_mxfp4_expert_mode() & 32) != 0 &&
                           ne11 == n_used && ne11 > 1 && n_rows_x == n_rows;
    mmb_fp8_act_slot compact_slot {};
    const uint8_t * act_x = nullptr;
    const float2 * act_sx = nullptr;
    size_t compact_scale_off = 0;
    // The Q8_1 activation cache is a LONG-LIVED pool block (pushed on the pool stack and released
    // at graph yield): take it BEFORE any plain pool allocation in this scope, or the VMM pool's
    // LIFO accounting aborts when the plain temporaries are freed below it.
#if defined(GGML_USE_HIP)
    if (compact_x) {
        const ggml_tensor * root = mmb_fp8_act_root(src1);
        const size_t src1_bytes = (size_t) n_rows_x * (size_t) K * sizeof(float);
        const size_t x_bytes = (size_t) n_rows_x * (size_t) K;
        compact_scale_off = (x_bytes + 255u) & ~(size_t) 255u;
        const size_t n_pairs = (size_t) (K >> 6) * (size_t) n_rows_x;
        const size_t total_bytes = compact_scale_off + n_pairs * sizeof(float2);
        compact_slot = mmb_fp8_act_acquire(ctx, root, src1->data, src1_bytes, K, n_rows_x,
            MMB_ACT_Q8_1_PER32_COMPACT, compact_scale_off, total_bytes);
        act_x = compact_slot.base;
        act_sx = reinterpret_cast<const float2 *>(compact_slot.base + compact_scale_off);
    } else if (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) {
        const auto act = mmb_kquant_i8_activation<true>(ctx, src1, K, n_rows_x, stream);
        act_x = act.first;
        act_sx = reinterpret_cast<const float2 *>(act.second);
    } else if (src0->type == GGML_TYPE_Q6_K) {
        const auto act = mmb_kquant_i8_activation<false>(ctx, src1, K, n_rows_x, stream);
        act_x = act.first;
        act_sx = reinterpret_cast<const float2 *>(act.second);
    } else {
        const auto act = mmb_q80_i8_activation(ctx, src1, K, n_rows_x, stream);
        act_x = act.first;
        act_sx = act.second;
    }
#endif
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), E + 1);
    // the helper's primary output is the MMQ-style tile_spec; MMB consumes the per-expert bounds instead
    const int ntj = (n_rows + BN - 1) / BN + E;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);
    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int sis1 = (int) (src1->nb[2] / src1->nb[1]);
    // Pass the real destination: the helper zeroes the rows of skipped slots (id -1), which the routed
    // tile kernels never write (there is no expert bucket for them).  Leaving dst null left those rows
    // unwritten (a NaN on a skipped output row; test-backend-ops MUL_MAT_ID skip=1).
    ggml_tensor * out_t = nmx_act ? act_dst : dst;
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(), bounds.get(),
        E, T, n_used, ne11, BN, si1, sis1, /*write_inverse=*/compact_x,
        /*dst =*/ (float *) out_t->data, (int) out_t->ne[0],
        (int64_t) (out_t->nb[1] / sizeof(float)), (int64_t) (out_t->nb[2] / sizeof(float)), stream);
#if defined(GGML_USE_HIP)
    if (compact_x && !compact_slot.hit) {
        const dim3 qgrid(K >> 6, (n_rows_x + 15) / 16);
        mmb_q80_quant_act_kernel<<<qgrid, 256, 0, stream>>>((const float *) src1->data, compact_slot.base,
            reinterpret_cast<float2 *>(compact_slot.base + compact_scale_off), n_rows_x, K, ids_src1.get());
        CUDA_CHECK(cudaGetLastError());
        mmb_fp8_act_commit(ctx, mmb_fp8_act_root(src1), src1->data,
            (size_t) n_rows_x * (size_t) K * sizeof(float), K, n_rows_x,
            MMB_ACT_Q8_1_PER32_COMPACT, compact_slot);
    }
#endif
    const int BN_SMALL = 32;
    const int THRESH = mmb_routed_thresh();
    const int nbig_max   = n_rows / BN + E + 1;
    const int nsmall_max = E * ((THRESH + BN_SMALL - 1) / BN_SMALL) + 1;
    // WIP STEP 4b: flexible tail-aware tiling is the default for the bit-0 grouped path; bit 4 (16)
    // selects the old fixed BN=128/32 tiling as the A/B control.
    const bool tail_tiles = nmx_rdna4 && (ggml_cuda_nemochonk_mxfp4_expert_mode() & 16) == 0;
    const int nmid_max = E + 1;
    ggml_cuda_pool_alloc<uint32_t> desc_big(ctx.pool(), nbig_max);
    ggml_cuda_pool_alloc<uint32_t> desc_small(ctx.pool(), tail_tiles ? nmid_max : nsmall_max);
    ggml_cuda_pool_alloc<uint32_t> desc96(ctx.pool(), tail_tiles ? nmid_max : 1);
    ggml_cuda_pool_alloc<uint32_t> desc64(ctx.pool(), tail_tiles ? nmid_max : 1);
    if (tail_tiles) {
        mmb_build_desc_tail<<<1, 1024, 0, stream>>>(bounds.get(), desc_big.get(), desc96.get(), desc64.get(), desc_small.get(), E, nbig_max, nmid_max);
    } else {
        mmb_build_desc2<<<1, 1024, 0, stream>>>(bounds.get(), desc_big.get(), desc_small.get(), E, nbig_max, nsmall_max, BN, BN_SMALL, THRESH);
    }
    if (ggml_cuda_nemochonk_mxfp4_expert_debug()) {
        ggml_cuda_pool_alloc<unsigned long long> stats(ctx.pool(), 16);
        cudaMemsetAsync(stats.get(), 0, 16 * sizeof(unsigned long long), stream);
        mmb_nmx_row_stats<<<1, 32, 0, stream>>>(bounds.get(), E, stats.get());
        unsigned long long h[16];
        cudaMemcpyAsync(h, stats.get(), 16 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        fprintf(stderr, "NMX_ROWS M=%d K=%d T=%d n_rows=%d E=%d min=%llu max=%llu avg=%.2f "
                "buckets[<32,32-63,64-95,96-127,128-191,192-255,>=256]=%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
                M, K, T, n_rows, E, h[0], h[1], E ? (double) h[2] / (double) E : 0.0,
                h[3], h[4], h[5], h[6], h[7], h[8], h[9]);
    }

    const uint8_t * W = (const uint8_t *) src0->data; float * D = (float *) out_t->data; const size_t eb = (size_t) src0->nb[2];
    uint16_t * Dh = (!nmx_act && mmb_down16_flag() && ggml_cuda_mmb_is_bf16_only(dst)) ? (uint16_t *) dst->data : nullptr;
    const bool store_f32 = Dh == nullptr;
    if (Dh) { static unsigned hits = 0; if (mmb_dbg() && hits++ < 2) fprintf(stderr, "MMB_DOWN16 routed down BF16 in place: M=%d K=%d rows=%d\n", M, K, n_rows); }
#if defined(GGML_USE_HIP)
    if (l1_prs != nullptr && !moe_cache_get_prefill_l1(src0, dev, &l1_arena, &l1_prs, &l1_slots, nullptr, /*count_hit=*/false)) {
        l1_arena = nullptr; l1_prs = nullptr; l1_slots = 0;
    }
    mmb_routed_exact_gemm_launch(src0, stream, W, eb, act_x, act_sx, ids_src1.get(), ids_dst.get(), bounds.get(),
        desc_big.get(), desc_small.get(), D, Dh, store_f32, M, K, n_rows_x, nbig_max, nsmall_max, dev,
        (const uint8_t *) l1_arena, l1_prs, l1_slots, nmx_act, act_scale, act_softcap,
        desc96.get(), desc64.get(), desc_small.get(), tail_tiles, nmid_max, compact_x);
    CUDA_CHECK(cudaGetLastError());
#endif
}

bool ggml_cuda_mmb_supported_glu(const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * glu) {
    if (!mmb_enabled() || !mmb_routed_flag() || !mmb_glu() || !gw || !uw || !src1 || !ids || !glu) return false;
        if (gw->type != uw->type) return false;
    // the fused routed GLU kernel is instantiated for IQ4_NL / IQ4_XS / IQ3_S / IQ3_XXS / Q2_0 / IQ2_* / Q4_K / Q5_K / Q6_K (no MXFP4 arm)
    if (gw->type != GGML_TYPE_IQ4_NL && gw->type != GGML_TYPE_IQ4_XS &&
        gw->type != GGML_TYPE_Q4_K && gw->type != GGML_TYPE_Q5_K && gw->type != GGML_TYPE_Q6_K &&
        !(gw->type == GGML_TYPE_IQ3_S && mmb_routed_iq3s_enabled()) &&
        !(gw->type == GGML_TYPE_IQ3_XXS && mmb_routed_iq3xxs_enabled()) &&
        !(gw->type == GGML_TYPE_Q2_0 && mmb_routed_q20_enabled()) &&
        !(gw->type == GGML_TYPE_IQ2_S && mmb_routed_iq2s_enabled()) &&
        !(gw->type == GGML_TYPE_IQ2_XS && mmb_routed_iq2xs_enabled()) &&
        !(gw->type == GGML_TYPE_IQ2_XXS && mmb_routed_iq2xxs_enabled())) return false;
    const bool wtype = (gw->type == GGML_TYPE_IQ3_XXS) ? mmb_wtype_ok(gw->type)
                     : (gw->type == GGML_TYPE_Q2_0)    ? true
                                                       : mmb_wtype_ok_glu(gw->type);
    if (!wtype) return false;
    if (!ggml_are_same_shape(gw, uw) || gw->nb[1] != uw->nb[1] || gw->nb[2] != uw->nb[2]) return false;
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) return false;
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !glu->src[0] || !glu->src[1]) return false;
    if (glu->src[0]->op != GGML_OP_MUL_MAT_ID || glu->src[1]->op != GGML_OP_MUL_MAT_ID) return false;
    if (glu->src[0]->src[0] != gw || glu->src[1]->src[0] != uw || glu->src[0]->src[1] != src1 || glu->src[1]->src[1] != src1 || glu->src[0]->src[2] != ids || glu->src[1]->src[2] != ids) return false;
    if (ggml_nelements(glu) != ggml_nelements(glu->src[0]) || glu->ne[0] != gw->ne[1]) return false;
    return ggml_cuda_mmb_supported_mmid(gw, src1, ids, glu->src[0]) && ggml_cuda_mmb_supported_mmid(uw, src1, ids, glu->src[1]);
}

void ggml_cuda_mul_mat_id_mmb_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * glu,
        const void * l1_arena_g, const int32_t * l1_prs_g, int l1_slots_g,
        const void * l1_arena_u, const int32_t * l1_prs_u, int l1_slots_u) {
    mmb_fp8_invalidate_tensor(ctx, glu);
    cudaStream_t stream = ctx.stream();
    const int K = (int) gw->ne[0], M = (int) gw->ne[1], E = (int) gw->ne[2];
    const int ne11 = (int) src1->ne[1], T = (int) src1->ne[2], n_used = (int) ids->ne[0];
    const int n_rows_x = ne11 * T, n_rows = n_used * T;
    constexpr int BN = 128;
    const int dev = ctx.device;
    const int cc = (dev >= 0 && dev < ggml_cuda_info().device_count) ? ggml_cuda_info().devices[dev].cc : 0;
    const bool exact_gfx11 = GGML_CUDA_CC_IS_RDNA3(cc) &&
        (gw->type == GGML_TYPE_IQ4_NL || gw->type == GGML_TYPE_IQ4_XS ||
         gw->type == GGML_TYPE_Q4_K || gw->type == GGML_TYPE_Q5_K || gw->type == GGML_TYPE_Q6_K ||
         (gw->type == GGML_TYPE_IQ3_S && mmb_routed_iq3s_enabled()) ||
         (gw->type == GGML_TYPE_IQ3_XXS && mmb_routed_iq3xxs_enabled()) ||
         (gw->type == GGML_TYPE_Q2_0 && mmb_routed_q20_enabled()) ||
         (gw->type == GGML_TYPE_IQ2_S && mmb_routed_iq2s_enabled()) ||
         (gw->type == GGML_TYPE_IQ2_XS && mmb_routed_iq2xs_enabled()) ||
         (gw->type == GGML_TYPE_IQ2_XXS && mmb_routed_iq2xxs_enabled()));
    if (!exact_gfx11) return;
    // The slot buffer is a LONG-LIVED pool block: `ggml_cuda_mmb_slot_reserve` pushes it on the pool stack and
    // it is released by `ggml_cuda_mmb_yield_caches` after the graph, not at the end of this scope.  It must
    // therefore be taken BEFORE any plain pool allocation in this function: the pool asserts LIFO (the VMM
    // pool; the non-VMM one silently corrupts its accounting), and a plain temporary allocated *before* the
    // push is freed *below* it.  That is what aborted a Flash-Next run on gfx1151 -- the block being freed was
    // `desc_small` (2176 B) while the slot was still live (GGML_CUDA_POOL_TRACE stack, 2026-11-08).  Same rule
    // as the `hc_combine_norm` fix (R13); see `pool_stack` in common.cuh.
    uint16_t * Dh = ggml_cuda_mmb_slot_reserve(ctx, 2, glu, (size_t) n_rows * M);
    const bool store_f32 = !ggml_cuda_mmb_is_bf16_only(glu);
#if defined(GGML_USE_HIP)
    // Same pool LIFO rule as the slot above: the activation cache may push its long-lived activation
    // block on the pool stack (cache miss), so it must be acquired BEFORE the plain temporaries
    // below -- otherwise freeing `desc_small` while the activation block is live trips the VMM pool's
    // LIFO assert (measured on Flash-Next gfx1151 with the IQ/2 routed GLU, 2026-12-29).
    const uint8_t * act_x = nullptr;
    const float2 * act_sx = nullptr;
    if (gw->type == GGML_TYPE_Q4_K || gw->type == GGML_TYPE_Q5_K) {
        const auto act = mmb_kquant_i8_activation<true>(ctx, src1, K, n_rows_x, stream);
        act_x = act.first;
        act_sx = reinterpret_cast<const float2 *>(act.second);
    } else if (gw->type == GGML_TYPE_Q6_K) {
        const auto act = mmb_kquant_i8_activation<false>(ctx, src1, K, n_rows_x, stream);
        act_x = act.first;
        act_sx = reinterpret_cast<const float2 *>(act.second);
    } else {
        const auto act = mmb_q80_i8_activation(ctx, src1, K, n_rows_x, stream);
        act_x = act.first;
        act_sx = act.second;
    }
#endif
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), E + 1);
    // the helper's primary output is the MMQ-style tile_spec; MMB consumes the per-expert bounds instead
    const int ntj = (n_rows + BN - 1) / BN + E;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);
    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int sis1 = (int) (src1->nb[2] / src1->nb[1]);
    // Pass the real destination so the helper zeroes skipped-slot (id -1) rows for the fused GLU output
    // too, the same skipped-slot contract as the standalone routed path.
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(), bounds.get(),
        E, T, n_used, ne11, BN, si1, sis1, /*write_inverse=*/false,
        /*dst =*/ (float *) glu->data, (int) glu->ne[0],
        (int64_t) (glu->nb[1] / sizeof(float)), (int64_t) (glu->nb[2] / sizeof(float)), stream);
    const int BN_SMALL = 32;
    const int THRESH = mmb_glu_thresh();
    const int nbig_max   = n_rows / BN + E + 1;
    const int nsmall_max = E * ((THRESH + BN_SMALL - 1) / BN_SMALL) + 1;
    ggml_cuda_pool_alloc<uint32_t> desc_big(ctx.pool(), nbig_max);
    ggml_cuda_pool_alloc<uint32_t> desc_small(ctx.pool(), nsmall_max);
    mmb_build_desc2<<<1, 1024, 0, stream>>>(bounds.get(), desc_big.get(), desc_small.get(), E, nbig_max, nsmall_max, BN, BN_SMALL, THRESH);
    static unsigned hits = 0; if (mmb_dbg() && hits++ < 2) fprintf(stderr, "MMB_GLU fused gate/up+swiglu: M=%d K=%d rows=%d store_f32=%d\n", M, K, n_rows, (int) store_f32);
    const uint8_t * Wg = (const uint8_t *) gw->data, * Wu = (const uint8_t *) uw->data; float * D = (float *) glu->data; const size_t eb = (size_t) gw->nb[2];
#if defined(GGML_USE_HIP)
    if (l1_prs_g != nullptr && !moe_cache_get_prefill_l1(gw, dev, &l1_arena_g, &l1_prs_g, &l1_slots_g, nullptr, /*count_hit=*/false)) {
        l1_arena_g = nullptr; l1_prs_g = nullptr; l1_slots_g = 0;
    }
    if (l1_prs_u != nullptr && !moe_cache_get_prefill_l1(uw, dev, &l1_arena_u, &l1_prs_u, &l1_slots_u, nullptr, /*count_hit=*/false)) {
        l1_arena_u = nullptr; l1_prs_u = nullptr; l1_slots_u = 0;
    }
    mmb_routed_exact_glu_launch(gw, stream, Wg, Wu, eb, act_x, act_sx, ids_src1.get(), ids_dst.get(), bounds.get(),
        desc_big.get(), desc_small.get(), D, Dh, store_f32, M, K, n_rows_x, nbig_max, nsmall_max, dev,
        (const uint8_t *) l1_arena_g, l1_prs_g, l1_slots_g,
        (const uint8_t *) l1_arena_u, l1_prs_u, l1_slots_u);
    CUDA_CHECK(cudaGetLastError());
#endif
}

// Called from graph_optimize (outside stream capture): create the shadow for an eligible IQ4_NL dense weight.
void ggml_cuda_mmb_shadow_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!w) return;
    if (mmb_is_resident_q6k(w)) {
        if (!mmb_shadow_q6k() || g_mmb_shadow.count(w->data) > 0) return;
        const size_t n = (size_t) w->ne[0] * w->ne[1], bytes = n * 2;
        if (g_mmb_shadow_bytes + bytes > mmb_shadow_cap()) { fprintf(stderr, "MMB_SHADOW cap reached; %s stays Q6_K\n", w->name); return; }
        uint16_t * buf = nullptr;
        if (cudaMalloc((void **) &buf, bytes) != cudaSuccess) { fprintf(stderr, "MMB_SHADOW alloc failed (%zu bytes)\n", bytes); return; }
        mmb_dq_q6k_bf16_kernel<<<(unsigned) ((n / 256 + 255) / 256), 256, 0, ctx.stream()>>>((const uint8_t *) w->data, buf, n / 256);
        CUDA_CHECK(cudaGetLastError());
        g_mmb_shadow[w->data] = buf; g_mmb_shadow_bytes += bytes;
        static unsigned q6 = 0; if (q6++ < 3) fprintf(stderr, "MMB_SHADOW Q6_K %s [%lld x %lld] -> BF16 (%.1f MB total)\n", w->name, (long long) w->ne[0], (long long) w->ne[1], g_mmb_shadow_bytes / 1048576.0);
        return;
    }
    if (mmb_shadow_mode() != 1) return;               // mode 2: Q6_K only
    const bool concat = mmb_is_row_concat(w);
    if (!concat && !mmb_is_resident_iq4(w)) return;
    if (concat ? g_mmb_shadow_pair.count({w->src[0]->data, w->src[1]->data}) > 0 : g_mmb_shadow.count(w->data) > 0) return;
    const size_t n = (size_t) w->ne[0] * w->ne[1];
    const size_t bytes = n * 2;
    if (g_mmb_shadow_bytes + bytes > mmb_shadow_cap()) { static bool warned = false; if (!warned) { fprintf(stderr, "MMB_SHADOW cap reached at %.1f MB; further weights stay IQ4_NL\n", g_mmb_shadow_bytes / 1048576.0); warned = true; } return; }
    uint16_t * buf = nullptr;
    if (cudaMalloc((void **) &buf, bytes) != cudaSuccess) { fprintf(stderr, "MMB_SHADOW alloc failed (%zu bytes)\n", bytes); return; }
    if (concat) {
        const size_t n0 = (size_t) w->src[0]->ne[0] * w->src[0]->ne[1], n1 = (size_t) w->src[1]->ne[0] * w->src[1]->ne[1];
        mmb_dq_iq4nl_bf16_kernel<<<(unsigned) ((n0 / 32 + 255) / 256), 256, 0, ctx.stream()>>>((const uint8_t *) w->src[0]->data, buf, n0 / 32);
        mmb_dq_iq4nl_bf16_kernel<<<(unsigned) ((n1 / 32 + 255) / 256), 256, 0, ctx.stream()>>>((const uint8_t *) w->src[1]->data, buf + n0, n1 / 32);
        g_mmb_shadow_pair[{w->src[0]->data, w->src[1]->data}] = buf;
    } else {
        mmb_dq_iq4nl_bf16_kernel<<<(unsigned) ((n / 32 + 255) / 256), 256, 0, ctx.stream()>>>((const uint8_t *) w->data, buf, n / 32);
        g_mmb_shadow[w->data] = buf;
    }
    CUDA_CHECK(cudaGetLastError());
    g_mmb_shadow_bytes += bytes;
    static unsigned hits = 0; if (mmb_dbg() && (hits++ < 3 || (hits % 50) == 0)) fprintf(stderr, "MMB_SHADOW %s [%lld x %lld] -> BF16 (%.1f MB total)\n", w->name, (long long) w->ne[0], (long long) w->ne[1], g_mmb_shadow_bytes / 1048576.0);
}

bool ggml_cuda_mmb_supported_dense_glu(const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * glu, int device, bool capturing) {
#if defined(GGML_USE_HIP)
    if (capturing || !mmb_enabled_for_device(device) || !gw || !uw || !src1 || !glu) return false;
    const bool use_i8 = mmb_i8_enabled();
    const bool use_fp8 = !use_i8 && mmb_fp8_enabled();
    const bool use_q80_i8   = !use_i8 && !use_fp8 && gw->type == GGML_TYPE_Q8_0   && mmb_q80_i8_enabled();
    const bool use_iq4nl_i8 = !use_i8 && !use_fp8 && gw->type == GGML_TYPE_IQ4_NL && mmb_iq4nl_i8_enabled();
    const bool use_q50_i8 = !use_i8 && !use_fp8 && gw->type == GGML_TYPE_Q5_0 && mmb_q50_i8_enabled();
    const bool use_iq3s_i8 = !use_i8 && !use_fp8 && gw->type == GGML_TYPE_IQ3_S && mmb_iq3s_i8_enabled();
    if (use_i8) {
        if (!mmb_i8_glu_enabled()) return false;
    } else if (use_fp8) {
        if (!mmb_fp8_glu_enabled()) return false;
    } else if (use_q80_i8) {
        if (!mmb_q80_i8_glu_enabled()) return false;
    } else if (use_iq4nl_i8) {
        if (!mmb_iq4nl_i8_glu_enabled()) return false;
    } else if (use_q50_i8) {
        if (!mmb_q50_i8_glu_enabled()) return false;
    } else if (use_iq3s_i8) {
        if (!mmb_iq3s_i8_glu_enabled()) return false;
    } else {
        return false;
    }
    if (gw->type != uw->type) return false;
    if (!ggml_are_same_shape(gw, uw) || gw->nb[1] != uw->nb[1]) return false;
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) return false;
    if (ggml_get_op_params_f32(glu, 3) != 0.0f) return false;
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !glu->src[0] || !glu->src[1]) return false;
    if (glu->src[0]->op != GGML_OP_MUL_MAT || glu->src[1]->op != GGML_OP_MUL_MAT) return false;
    if (glu->src[0]->src[0] != gw || glu->src[1]->src[0] != uw || glu->src[0]->src[1] != src1 || glu->src[1]->src[1] != src1) return false;
    if (ggml_nelements(glu) != ggml_nelements(glu->src[0]) || glu->ne[0] != gw->ne[1]) return false;
    if (use_i8) {
        return mmb_i8_supported_mm(gw, src1, glu->src[0], device, capturing) &&
               mmb_i8_supported_mm(uw, src1, glu->src[1], device, capturing);
    }
    if (use_fp8) {
        return mmb_fp8_supported_mm(gw, src1, glu->src[0], device, capturing) &&
               mmb_fp8_supported_mm(uw, src1, glu->src[1], device, capturing);
    }
    if (use_iq4nl_i8) {
        if (glu->data != nullptr && ((uintptr_t) glu->data & 3u) != 0u) return false;
        return mmb_iq4nl_i8_supported_mm(gw, src1, glu->src[0], device, capturing) &&
               mmb_iq4nl_i8_supported_mm(uw, src1, glu->src[1], device, capturing);
    }
    if (use_q50_i8) {
        if (glu->data != nullptr && ((uintptr_t) glu->data & 3u) != 0u) return false;
        return mmb_q50_i8_supported_mm(gw, src1, glu->src[0], device, capturing) &&
               mmb_q50_i8_supported_mm(uw, src1, glu->src[1], device, capturing);
    }
    if (use_iq3s_i8) {
        if (glu->data != nullptr && ((uintptr_t) glu->data & 3u) != 0u) return false;
        return mmb_iq3s_i8_supported_mm(gw, src1, glu->src[0], device, capturing) &&
               mmb_iq3s_i8_supported_mm(uw, src1, glu->src[1], device, capturing);
    }
    return mmb_q80_i8_supported_mm(gw, src1, glu->src[0], device, capturing) &&
           mmb_q80_i8_supported_mm(uw, src1, glu->src[1], device, capturing);
#else
    GGML_UNUSED(gw); GGML_UNUSED(uw); GGML_UNUSED(src1); GGML_UNUSED(glu); GGML_UNUSED(device); GGML_UNUSED(capturing);
    return false;
#endif
}

void ggml_cuda_mul_mat_mmb_dense_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, ggml_tensor * glu) {
    mmb_fp8_invalidate_tensor(ctx, glu);
#if defined(GGML_USE_HIP)
    GGML_ASSERT(ctx.device >= 0 && ctx.device < ggml_cuda_info().device_count &&
                (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
                 GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)));
    cudaStream_t stream = ctx.stream();
    const int K = (int) gw->ne[0], M = (int) gw->ne[1];
    const int T = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const uint8_t * Wg = (const uint8_t *) gw->data;
    const uint8_t * Wu = (const uint8_t *) uw->data;
    float * D = (float *) glu->data;
    if (!mmb_i8_enabled() && !mmb_fp8_enabled() && mmb_q80_i8_enabled() && gw->type == GGML_TYPE_Q8_0) {
        const auto act = mmb_q80_i8_activation(ctx, src1, K, T, stream);
        const dim3 grid((M + 63) / 64, (T + 127) / 128);
        if (ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_q80_census[ctx.device].glu_q80.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_q80_exact_glu_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t *>(Wg), reinterpret_cast<const uint32_t *>(Wu),
            act.first, act.second, D, M, K, T, M);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (!mmb_i8_enabled() && !mmb_fp8_enabled() && mmb_iq4nl_i8_enabled() && gw->type == GGML_TYPE_IQ4_NL) {
        const auto act = mmb_q80_i8_activation(ctx, src1, K, T, stream);
        const dim3 grid((M + 63) / 64, (T + 127) / 128);
        if (ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_iq4nl_census[ctx.device].glu_iq4nl.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_iq4nl_exact_glu_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t *>(Wg), reinterpret_cast<const uint32_t *>(Wu),
            act.first, act.second, D, M, K, T, M);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (!mmb_i8_enabled() && !mmb_fp8_enabled() && mmb_q50_i8_enabled() && gw->type == GGML_TYPE_Q5_0) {
        const auto act = mmb_q80_i8_activation(ctx, src1, K, T, stream);
        const dim3 grid((M + 63) / 64, (T + 127) / 128);
        if (ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_q50_census[ctx.device].glu_q50.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_q50_exact_glu_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t *>(Wg), reinterpret_cast<const uint32_t *>(Wu),
            act.first, act.second, D, M, K, T, M);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (!mmb_i8_enabled() && !mmb_fp8_enabled() && mmb_iq3s_i8_enabled() && gw->type == GGML_TYPE_IQ3_S) {
        const auto act = mmb_q80_i8_activation(ctx, src1, K, T, stream);
        const dim3 grid((M + 63) / 64, (T + 127) / 128);
        if (ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_mmb_iq3s_census[ctx.device].glu_iq3s.fetch_add(1, std::memory_order_relaxed);
        }
        mmb_iq3s_exact_glu_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(Wg), reinterpret_cast<const uint8_t *>(Wu),
            act.first, act.second, D, M, K, T, M);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (mmb_i8_enabled()) {
        const auto act = mmb_i8_activation(ctx, src1, K, T, stream);
        const uint8_t * x_i8 = act.first;
        const float * inv_sx = act.second;
        constexpr int M_CHUNK = 32768;
        const int m_alloc = M < M_CHUNK ? M : M_CHUNK;
        const size_t w_i8_bytes = (size_t) m_alloc * (size_t) K;
        const size_t sw_off = (w_i8_bytes + 255u) & ~(size_t) 255u;
        const size_t one_bytes = sw_off + (size_t)(K >> 8) * (size_t) m_alloc * sizeof(float);
        const size_t one_aligned = (one_bytes + 255u) & ~(size_t) 255u;
        ggml_cuda_pool_alloc<uint8_t> w_buf(ctx.pool(), one_aligned * 2u);
        uint8_t * wg_i8 = w_buf.get();
        float * inv_swg = reinterpret_cast<float *>(wg_i8 + sw_off);
        uint8_t * wu_i8 = wg_i8 + one_aligned;
        float * inv_swu = reinterpret_cast<float *>(wu_i8 + sw_off);
        const size_t row_bytes = gw->nb[1];
        auto run_glu_i8 = [&](auto wtag) {
            constexpr int WT = decltype(wtag)::value;
            for (int m_off = 0; m_off < M; m_off += M_CHUNK) {
                const int m_cur = (M - m_off) < M_CHUNK ? (M - m_off) : M_CHUNK;
                const int blocks_sb = ((int)((size_t) m_cur * (size_t)(K >> 8)) + 7) / 8;
                const dim3 gsub((m_cur + 63) / 64, (T + 127) / 128);
                mmb_i8_cvt_w_fwht256_kernel<WT><<<blocks_sb, 256, 0, stream>>>(Wg + (size_t) m_off * row_bytes, wg_i8, inv_swg, m_cur, K);
                mmb_i8_cvt_w_fwht256_kernel<WT><<<blocks_sb, 256, 0, stream>>>(Wu + (size_t) m_off * row_bytes, wu_i8, inv_swu, m_cur, K);
                mmb_i8_blk256_glu_kernel<<<gsub, 256, 0, stream>>>(wg_i8, inv_swg, wu_i8, inv_swu, x_i8, inv_sx, D + m_off, m_cur, K, T, M);
            }
        };
        if (gw->type == GGML_TYPE_Q4_K) {
            if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_q4k.fetch_add(1, std::memory_order_relaxed);
            run_glu_i8(std::integral_constant<int, 0>{});
        } else if (gw->type == GGML_TYPE_Q6_K) {
            if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_q6k.fetch_add(1, std::memory_order_relaxed);
            run_glu_i8(std::integral_constant<int, 1>{});
        } else if (gw->type == GGML_TYPE_Q8_0) {
            if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_q80.fetch_add(1, std::memory_order_relaxed);
            run_glu_i8(std::integral_constant<int, 2>{});
        } else if (gw->type == GGML_TYPE_Q5_K) {
            if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_q5k.fetch_add(1, std::memory_order_relaxed);
            run_glu_i8(std::integral_constant<int, 3>{});
        } else if (gw->type == GGML_TYPE_IQ4_XS) {
            if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_iq4xs.fetch_add(1, std::memory_order_relaxed);
            run_glu_i8(std::integral_constant<int, 4>{});
        } else {
            if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_iq4nl.fetch_add(1, std::memory_order_relaxed);
            run_glu_i8(std::integral_constant<int, 5>{});
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto wsg = mmb_fp8_get_wscale(ctx, gw, stream);
    const auto wsu = mmb_fp8_get_wscale(ctx, uw, stream);
    const auto [x_fp8, inv_sx] = mmb_fp8_activation(ctx, src1, K, T, stream);
    const dim3 grid((M + 63) / 64, (T + 127) / 128);
    if (gw->type == GGML_TYPE_Q4_K) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_q4k.fetch_add(1, std::memory_order_relaxed);
        mmb_glu_fp8_kernel<0><<<grid, 128, 0, stream>>>(Wg, wsg.sw, wsg.inv_sw, Wu, wsu.sw, wsu.inv_sw, x_fp8, inv_sx, D, M, K, T);
    } else if (gw->type == GGML_TYPE_Q6_K) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_q6k.fetch_add(1, std::memory_order_relaxed);
        mmb_glu_fp8_kernel<1><<<grid, 128, 0, stream>>>(Wg, wsg.sw, wsg.inv_sw, Wu, wsu.sw, wsu.inv_sw, x_fp8, inv_sx, D, M, K, T);
    } else if (gw->type == GGML_TYPE_Q8_0) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_q80.fetch_add(1, std::memory_order_relaxed);
        mmb_glu_fp8_kernel<2><<<grid, 128, 0, stream>>>(Wg, wsg.sw, wsg.inv_sw, Wu, wsu.sw, wsu.inv_sw, x_fp8, inv_sx, D, M, K, T);
    } else if (gw->type == GGML_TYPE_Q5_K) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_q5k.fetch_add(1, std::memory_order_relaxed);
        mmb_glu_fp8_kernel<3><<<grid, 128, 0, stream>>>(Wg, wsg.sw, wsg.inv_sw, Wu, wsu.sw, wsu.inv_sw, x_fp8, inv_sx, D, M, K, T);
    } else if (gw->type == GGML_TYPE_IQ4_XS) {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_iq4xs.fetch_add(1, std::memory_order_relaxed);
        mmb_glu_fp8_kernel<4><<<grid, 128, 0, stream>>>(Wg, wsg.sw, wsg.inv_sw, Wu, wsu.sw, wsu.inv_sw, x_fp8, inv_sx, D, M, K, T);
    } else {
        if (ctx.device < GGML_CUDA_MAX_DEVICES) g_mmb_fp8_census[ctx.device].glu_iq4nl.fetch_add(1, std::memory_order_relaxed);
        mmb_glu_fp8_kernel<5><<<grid, 128, 0, stream>>>(Wg, wsg.sw, wsg.inv_sw, Wu, wsu.sw, wsu.inv_sw, x_fp8, inv_sx, D, M, K, T);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED(ctx); GGML_UNUSED(gw); GGML_UNUSED(uw); GGML_UNUSED(src1); GGML_UNUSED(glu);
    GGML_ABORT("mmb_dense_glu called on non-HIP build");
#endif
}

static void mmb_fp8_free_wscale_list(const std::vector<std::pair<int, float *>> & to_free) {
    if (to_free.empty()) return;
    int prev_dev = -1;
    (void) cudaGetDevice(&prev_dev);
    for (const auto & item : to_free) {
        if (item.second) {
            (void) cudaSetDevice(ggml_cuda_get_physical_device(item.first));
            (void) cudaFree(item.second);
        }
    }
    if (prev_dev >= 0) (void) cudaSetDevice(prev_dev);
}

void ggml_cuda_mmb_fp8_invalidate_buffer(ggml_backend_buffer_t buffer, int device, const void * base, size_t size) {
    const bool has_ws  = g_mmb_fp8_wscale_nonempty.load(std::memory_order_acquire);
    const bool has_act = g_mmb_fp8_act_nonempty.load(std::memory_order_acquire);
    if (!has_ws && !has_act) return;
    std::vector<std::pair<int, float *>> to_free;
    const uintptr_t lo = base ? reinterpret_cast<uintptr_t>(base) : 0;
    const uintptr_t hi = (base && size > 0) ? (size <= UINTPTR_MAX - lo ? lo + size : UINTPTR_MAX) : 0;
    {
        std::lock_guard<std::mutex> lk(g_mmb_fp8_mtx);
        if (has_ws) {
            for (auto it = g_mmb_fp8_wscale.begin(); it != g_mmb_fp8_wscale.end(); ) {
                const auto & k = it->first;
                bool hit = (buffer != nullptr && k.buffer == buffer);
                if (!hit && hi > lo && (device < 0 || k.device == device)) {
                    const uintptr_t klo = reinterpret_cast<uintptr_t>(k.data);
                    const uintptr_t khi = klo + k.data_bytes;
                    if (klo < hi && lo < khi) hit = true;
                }
                if (hit) {
                    if (it->second.sw) to_free.emplace_back(k.device, it->second.sw);
                    it = g_mmb_fp8_wscale.erase(it);
                } else {
                    ++it;
                }
            }
            if (g_mmb_fp8_wscale.empty()) {
                g_mmb_fp8_wscale_nonempty.store(false, std::memory_order_release);
            }
        }
        if (has_act && hi > lo) {
            // Mark overlapping activation entries stale without touching ctx->pool_stack (caller
            // may run on a buffer-management thread); ctx's own thread reclaims e.buf on reuse/clear.
            for (auto & kv : g_mmb_fp8_act) {
                if (device >= 0 && kv.first->device != device) continue;
                for (auto & skv : kv.second) {
                    for (auto & e : skv.second) {
                        if (e.data == nullptr) continue;
                        const uintptr_t elo = reinterpret_cast<uintptr_t>(e.data);
                        const uintptr_t ehi = (e.data_bytes <= UINTPTR_MAX - elo) ? (elo + e.data_bytes) : UINTPTR_MAX;
                        if ((e.data == base) || (e.data_bytes > 0 && elo < hi && lo < ehi)) {
                            e.root = nullptr;
                            e.data = nullptr;
                            e.data_bytes = 0;
                        }
                    }
                }
            }
        }
    }
    mmb_fp8_free_wscale_list(to_free);
}

void ggml_cuda_mmb_fp8_invalidate_range(int device, const void * base, size_t size) {
    if (!g_mmb_fp8_wscale_nonempty.load(std::memory_order_acquire) &&
        !g_mmb_fp8_act_nonempty.load(std::memory_order_acquire)) return;
    if (!base || size == 0) return;
    ggml_cuda_mmb_fp8_invalidate_buffer(nullptr, device, base, size);
}

void ggml_cuda_mmb_fp8_note_declined(int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const bool use_i8 = mmb_i8_enabled();
    const bool use_fp8 = !use_i8 && mmb_fp8_enabled();
    if (!use_i8 && !use_fp8) {
        if (!mmb_dbg() || !src0 || !src1 || !dst) return;
        if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return;
        if (src0->type == GGML_TYPE_IQ4_NL && mmb_iq4nl_i8_enabled() && src0->ne[2] == 1 && src0->ne[3] == 1 &&
            src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            src0->buffer != nullptr && ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const int64_t K = src0->ne[0], M = src0->ne[1];
            const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
            auto & ci = g_mmb_iq4nl_census[device];
            if (T < mmb_iq4nl_i8_min_t() || T > INT32_MAX / 4) {
                ci.fb_short_t.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (!mmb_enabled_for_device(device)) {
                ci.fb_mmb_off.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (device >= ggml_cuda_info().device_count || !(GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) || GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc))) {
                ci.fb_non_rdna4.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (K < 64 || (K % 64) != 0 || M < 16 ||
                src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T ||
                !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
                (src0->data != nullptr && ((uintptr_t) src0->data & 3u) != 0u) ||
                (src1->data != nullptr && ((uintptr_t) src1->data & 3u) != 0u) ||
                (dst->data  != nullptr && ((uintptr_t) dst->data  & 3u) != 0u)) {
                ci.fb_shape.fetch_add(1, std::memory_order_relaxed);
                if (M < 16) ci.fb_shape_m.fetch_add(1, std::memory_order_relaxed);
                if (K < 64 || (K % 64) != 0) ci.fb_shape_k.fetch_add(1, std::memory_order_relaxed);
                if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) ci.fb_shape_rows.fetch_add(1, std::memory_order_relaxed);
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) ci.fb_shape_contig.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        if (src0->type == GGML_TYPE_Q5_0 && mmb_q50_i8_enabled() && src0->ne[2] == 1 && src0->ne[3] == 1 &&
            src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            src0->buffer != nullptr && ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const int64_t K = src0->ne[0], M = src0->ne[1];
            const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
            auto & c5 = g_mmb_q50_census[device];
            if (T < mmb_q50_i8_min_t() || T > INT32_MAX / 4) {
                c5.fb_short_t.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (!mmb_enabled_for_device(device)) {
                c5.fb_mmb_off.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (device >= ggml_cuda_info().device_count || !(GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) || GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc))) {
                c5.fb_non_rdna4.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (K < 64 || (K % 64) != 0 || M < 16 ||
                src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T ||
                !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
                (src0->data != nullptr && ((uintptr_t) src0->data & 3u) != 0u) ||
                (src1->data != nullptr && ((uintptr_t) src1->data & 3u) != 0u) ||
                (dst->data  != nullptr && ((uintptr_t) dst->data  & 3u) != 0u)) {
                c5.fb_shape.fetch_add(1, std::memory_order_relaxed);
                if (M < 16) c5.fb_shape_m.fetch_add(1, std::memory_order_relaxed);
                if (K < 64 || (K % 64) != 0) c5.fb_shape_k.fetch_add(1, std::memory_order_relaxed);
                if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) c5.fb_shape_rows.fetch_add(1, std::memory_order_relaxed);
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) c5.fb_shape_contig.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        if (src0->type == GGML_TYPE_IQ3_S && mmb_iq3s_i8_enabled() && src0->ne[2] == 1 && src0->ne[3] == 1 &&
            src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            src0->buffer != nullptr && ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const int64_t K = src0->ne[0], M = src0->ne[1];
            const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
            auto & c3 = g_mmb_iq3s_census[device];
            if (T < mmb_iq3s_i8_min_t() || T > INT32_MAX / 4) {
                c3.fb_short_t.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (!mmb_enabled_for_device(device)) {
                c3.fb_mmb_off.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (device >= ggml_cuda_info().device_count || !(GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) || GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc))) {
                c3.fb_non_rdna4.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (K < 256 || (K % 256) != 0 || M < 16 ||
                src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T ||
                !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
                (src0->data != nullptr && ((uintptr_t) src0->data & 1u) != 0u) ||
                (src1->data != nullptr && ((uintptr_t) src1->data & 3u) != 0u) ||
                (dst->data  != nullptr && ((uintptr_t) dst->data  & 3u) != 0u)) {
                c3.fb_shape.fetch_add(1, std::memory_order_relaxed);
                if (M < 16) c3.fb_shape_m.fetch_add(1, std::memory_order_relaxed);
                if (K < 256 || (K % 256) != 0) c3.fb_shape_k.fetch_add(1, std::memory_order_relaxed);
                if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) c3.fb_shape_rows.fetch_add(1, std::memory_order_relaxed);
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) c3.fb_shape_contig.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        if (!mmb_q80_i8_enabled()) return;
        if (src0->type != GGML_TYPE_Q8_0 || src0->ne[2] != 1 || src0->ne[3] != 1) return;
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return;
        if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return;
        const int64_t K = src0->ne[0], M = src0->ne[1];
        const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
        auto & cq = g_mmb_q80_census[device];
        if (T < mmb_q80_i8_min_t() || T > INT32_MAX / 4) {
            cq.fb_short_t.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (!mmb_enabled_for_device(device)) {
            cq.fb_mmb_off.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (device >= ggml_cuda_info().device_count || !(GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) || GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc))) {
            cq.fb_non_rdna4.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (K < 64 || (K % 64) != 0 || M < 128 ||
            src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T ||
            !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
            (((uintptr_t) src0->data & 3u) != 0u)) {
            cq.fb_shape.fetch_add(1, std::memory_order_relaxed);
            if (M < 128) cq.fb_shape_m.fetch_add(1, std::memory_order_relaxed);
            if (K < 64 || (K % 64) != 0) cq.fb_shape_k.fetch_add(1, std::memory_order_relaxed);
            if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) cq.fb_shape_rows.fetch_add(1, std::memory_order_relaxed);
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) cq.fb_shape_contig.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    if (!mmb_dbg() || !src0 || !src1 || !dst) return;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return;
    if (!ggml_is_quantized(src0->type)) return;
    if (src0->buffer == nullptr || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return;
    const int64_t K = src0->ne[0], M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    auto & c = g_mmb_fp8_census[device];
    const int min_t = use_i8 ? mmb_i8_min_t() : mmb_fp8_min_t();
    if (T < min_t || T > INT32_MAX / 4) {
        c.fb_short_t.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!mmb_enabled_for_device(device)) {
        c.fb_mmb_off.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (device >= ggml_cuda_info().device_count || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc)) {
        c.fb_non_rdna4.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!mmb_fp8_wtype_ok(src0->type)) {
        c.fb_type.fetch_add(1, std::memory_order_relaxed);
        if ((int) src0->type >= 0 && (int) src0->type < 64) {
            c.fb_type_mask.fetch_or(1ull << (int) src0->type, std::memory_order_relaxed);
        }
        return;
    }
    const int64_t k_align = use_i8 ? 256 : mmb_fp8_k_align(src0->type);
    if (K < k_align || (K % k_align) != 0 || M < 128 ||
        src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        c.fb_shape.fetch_add(1, std::memory_order_relaxed);
        if (M < 128)                        c.fb_shape_m.fetch_add(1, std::memory_order_relaxed);
        if (K < k_align || (K % k_align) != 0) c.fb_shape_k.fetch_add(1, std::memory_order_relaxed);
        if (src1->ne[0] != K || dst->ne[0] != M || ggml_nrows(dst) != T) c.fb_shape_rows.fetch_add(1, std::memory_order_relaxed);
        if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) c.fb_shape_contig.fetch_add(1, std::memory_order_relaxed);
        return;
    }
#else
    GGML_UNUSED(device); GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst);
#endif
}

void ggml_cuda_mmb_fp8_log_census(int device) {
#if defined(GGML_USE_HIP)
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return;
    {
        auto & cg = g_hc_gatemix_census[device];
        uint64_t wt[3];
        for (int i = 0; i < 3; ++i) wt[i] = cg.wtype[i].exchange(0, std::memory_order_relaxed);
        const uint64_t xb  = cg.xn_bf16.exchange(0, std::memory_order_relaxed);
        const uint64_t xbl = cg.xn_bf16_live.exchange(0, std::memory_order_relaxed);
        const uint64_t xf2 = cg.xn_f32_2d.exchange(0, std::memory_order_relaxed);
        const uint64_t xf3 = cg.xn_f32_3d.exchange(0, std::memory_order_relaxed);
        const uint64_t i8e = cg.i8_exact.exchange(0, std::memory_order_relaxed);
        const uint64_t tot = wt[0] + wt[1] + wt[2];
        if (tot > 0) {
            GGML_LOG_INFO(
                "hc_gate_mix: dev=%d mode=%d calls=%llu (bf16_xn=%llu, bf16_stream=%llu, f32_xn_2d=%llu, f32_xn_3d=%llu, i8_exact=%llu) "
                "wtype=(iq4_nl=%llu, q8_0=%llu, bf16=%llu)\n",
                device, mmb_gatemix_mode_for_device(device),
                (unsigned long long) tot, (unsigned long long) xb, (unsigned long long) xbl, (unsigned long long) xf2, (unsigned long long) xf3,
                (unsigned long long) i8e, (unsigned long long) wt[0], (unsigned long long) wt[1], (unsigned long long) wt[2]);
        }
    }
    if (ggml_cuda_nemochonk_step6_census()) {
        const uint64_t sp = g_mmb_step6_producers[device].exchange(0, std::memory_order_relaxed);
        const uint64_t sc = g_mmb_step6_consumers[device].exchange(0, std::memory_order_relaxed);
        const uint64_t sb = g_mmb_step6_bytes[device].exchange(0, std::memory_order_relaxed);
        size_t pending = 0, buf_mib = 0;
        {
            std::lock_guard<std::mutex> lk(g_mmb_step6_mtx);
            for (const auto & e : g_mmb_step6_q8) {
                if (e.ctx != nullptr && e.ctx->device == device) pending++;
            }
            for (const auto & b : g_mmb_step6_bufs) {
                if (b.ctx != nullptr && b.ctx->device == device) buf_mib += b.cap;
            }
        }
        if (sp > 0 || sc > 0) {
            fprintf(stderr,
                    "NEMOCHONK_STEP6_CENSUS dev=%d mode=%d act_q8_xsplit=1 producers=%llu consumers=%llu "
                    "pending=%zu written=%.1f MiB buf=%.1f MiB (quantiser kernels skipped=%llu)\n",
                    device, ggml_cuda_nemochonk_step6_mode(), (unsigned long long) sp, (unsigned long long) sc,
                    pending, (double) sb / 1048576.0, (double) buf_mib / 1048576.0, (unsigned long long) sc);
        }
    }
    auto & c = g_mmb_fp8_census[device];
    const uint64_t dq4 = c.dense_q4k.exchange(0, std::memory_order_relaxed);
    const uint64_t dq5 = c.dense_q5k.exchange(0, std::memory_order_relaxed);
    const uint64_t dq6 = c.dense_q6k.exchange(0, std::memory_order_relaxed);
    const uint64_t dq8 = c.dense_q80.exchange(0, std::memory_order_relaxed);
    const uint64_t di4x = c.dense_iq4xs.exchange(0, std::memory_order_relaxed);
    const uint64_t di4n = c.dense_iq4nl.exchange(0, std::memory_order_relaxed);
    const uint64_t gq4 = c.glu_q4k.exchange(0, std::memory_order_relaxed);
    const uint64_t gq5 = c.glu_q5k.exchange(0, std::memory_order_relaxed);
    const uint64_t gq6 = c.glu_q6k.exchange(0, std::memory_order_relaxed);
    const uint64_t gq8 = c.glu_q80.exchange(0, std::memory_order_relaxed);
    const uint64_t gi4x = c.glu_iq4xs.exchange(0, std::memory_order_relaxed);
    const uint64_t gi4n = c.glu_iq4nl.exchange(0, std::memory_order_relaxed);
    const uint64_t ws  = c.wscale_built.exchange(0, std::memory_order_relaxed);
    const uint64_t ac  = c.act_cvt.exchange(0, std::memory_order_relaxed);
    const uint64_t ah  = c.act_hit.exchange(0, std::memory_order_relaxed);
    const uint64_t fm  = c.fb_mmb_off.exchange(0, std::memory_order_relaxed);
    const uint64_t fa  = c.fb_non_rdna4.exchange(0, std::memory_order_relaxed);
    const uint64_t ft  = c.fb_type.exchange(0, std::memory_order_relaxed);
    const uint64_t ftm = c.fb_type_mask.exchange(0, std::memory_order_relaxed);
    const uint64_t fs  = c.fb_shape.exchange(0, std::memory_order_relaxed);
    const uint64_t fsm = c.fb_shape_m.exchange(0, std::memory_order_relaxed);
    const uint64_t fsk = c.fb_shape_k.exchange(0, std::memory_order_relaxed);
    const uint64_t fsc = c.fb_shape_contig.exchange(0, std::memory_order_relaxed);
    const uint64_t fsr = c.fb_shape_rows.exchange(0, std::memory_order_relaxed);
    const uint64_t fst = c.fb_short_t.exchange(0, std::memory_order_relaxed);
    const bool use_i8 = mmb_i8_enabled();
    const bool use_fp8 = !use_i8 && mmb_fp8_enabled();
    {
        auto & cq = g_mmb_q80_census[device];
        const uint64_t qd = cq.dense_q80.exchange(0, std::memory_order_relaxed);
        const uint64_t qg = cq.glu_q80.exchange(0, std::memory_order_relaxed);
        const uint64_t qac = cq.act_cvt.exchange(0, std::memory_order_relaxed);
        const uint64_t qah = cq.act_hit.exchange(0, std::memory_order_relaxed);
        const uint64_t qfm = cq.fb_mmb_off.exchange(0, std::memory_order_relaxed);
        const uint64_t qfa = cq.fb_non_rdna4.exchange(0, std::memory_order_relaxed);
        const uint64_t qfs = cq.fb_shape.exchange(0, std::memory_order_relaxed);
        const uint64_t qfsm = cq.fb_shape_m.exchange(0, std::memory_order_relaxed);
        const uint64_t qfsk = cq.fb_shape_k.exchange(0, std::memory_order_relaxed);
        const uint64_t qfsc = cq.fb_shape_contig.exchange(0, std::memory_order_relaxed);
        const uint64_t qfsr = cq.fb_shape_rows.exchange(0, std::memory_order_relaxed);
        const uint64_t qfst = cq.fb_short_t.exchange(0, std::memory_order_relaxed);
        if (!use_i8 && !use_fp8 && mmb_q80_i8_enabled() && mmb_dbg()) {
            const uint64_t qgemms = qd + 2 * qg;
            const uint64_t qfb = qfm + qfa + qfs;
            if (qgemms > 0 || qfb > 0) {
                fprintf(stderr,
                        "MMB_Q80_CENSUS dev=%d mmb=%d glu=%d min_t=%d exact_per32=1 gemms=%llu "
                        "dense=%llu glu_pairs=%llu act_cvt=%llu act_hit=%llu "
                        "fallback=%llu(mmb_off=%llu,non_rdna4=%llu,shape=%llu(m_lt_128=%llu,k_not_mult=%llu,"
                        "noncontig=%llu,rows=%llu),short_t=%llu)\n",
                        device, (int) mmb_enabled_for_device(device), (int) mmb_q80_i8_glu_enabled(), mmb_q80_i8_min_t(),
                        (unsigned long long) qgemms, (unsigned long long) qd, (unsigned long long) qg,
                        (unsigned long long) qac, (unsigned long long) qah,
                        (unsigned long long) qfb, (unsigned long long) qfm, (unsigned long long) qfa,
                        (unsigned long long) qfs, (unsigned long long) qfsm, (unsigned long long) qfsk,
                        (unsigned long long) qfsc, (unsigned long long) qfsr, (unsigned long long) qfst);
            }
        }
    }
    {
        auto & cr = g_mmb_routed_exact_census[device];
        const uint64_t in_gb = cr.iq4nl_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t in_gs = cr.iq4nl_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t in_pb = cr.iq4nl_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t in_ps = cr.iq4nl_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t ix_gb = cr.iq4xs_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t ix_gs = cr.iq4xs_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t ix_pb = cr.iq4xs_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t ix_ps = cr.iq4xs_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t mx_gb = cr.mxfp4_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t mx_gs = cr.mxfp4_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t is_gb = cr.iq3s_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t is_gs = cr.iq3s_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t is_pb = cr.iq3s_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t is_ps = cr.iq3s_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t i2_gb = cr.iq3xxs_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t i2_gs = cr.iq3xxs_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t i2_pb = cr.iq3xxs_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t i2_ps = cr.iq3xxs_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t q2_gb = cr.q20_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t q2_gs = cr.q20_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t q2_pb = cr.q20_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t q2_ps = cr.q20_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t s2_gb = cr.iq2s_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t s2_gs = cr.iq2s_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t s2_pb = cr.iq2s_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t s2_ps = cr.iq2s_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t x2_gb = cr.iq2xs_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t x2_gs = cr.iq2xs_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t x2_pb = cr.iq2xs_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t x2_ps = cr.iq2xs_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t z2_gb = cr.iq2xxs_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t z2_gs = cr.iq2xxs_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t z2_pb = cr.iq2xxs_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t z2_ps = cr.iq2xxs_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t k4_gb = cr.q4k_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t k4_gs = cr.q4k_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t k4_pb = cr.q4k_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t k4_ps = cr.q4k_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t k5_gb = cr.q5k_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t k5_gs = cr.q5k_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t k5_pb = cr.q5k_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t k5_ps = cr.q5k_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t k6_gb = cr.q6k_gemm_big.exchange(0, std::memory_order_relaxed);
        const uint64_t k6_gs = cr.q6k_gemm_small.exchange(0, std::memory_order_relaxed);
        const uint64_t k6_pb = cr.q6k_glu_big.exchange(0, std::memory_order_relaxed);
        const uint64_t k6_ps = cr.q6k_glu_small.exchange(0, std::memory_order_relaxed);
        const uint64_t nmx_calls = cr.nmx_calls.exchange(0, std::memory_order_relaxed);
        const uint64_t nmx_tokens = cr.nmx_tokens.exchange(0, std::memory_order_relaxed);
        const uint64_t nmx_slots = cr.nmx_slots.exchange(0, std::memory_order_relaxed);
        const uint64_t nmx_experts = cr.nmx_experts.exchange(0, std::memory_order_relaxed);
        const uint64_t nmx_act_fused = cr.nmx_act_fused.exchange(0, std::memory_order_relaxed);
        const uint64_t rtot = in_gb + in_gs + in_pb + in_ps + ix_gb + ix_gs + ix_pb + ix_ps + mx_gb + mx_gs + is_gb + is_gs + is_pb + is_ps + i2_gb + i2_gs + i2_pb + i2_ps + q2_gb + q2_gs + q2_pb + q2_ps
                            + s2_gb + s2_gs + s2_pb + s2_ps + x2_gb + x2_gs + x2_pb + x2_ps + z2_gb + z2_gs + z2_pb + z2_ps
                            + k4_gb + k4_gs + k4_pb + k4_ps + k5_gb + k5_gs + k5_pb + k5_ps + k6_gb + k6_gs + k6_pb + k6_ps;
        if (nmx_calls > 0 && ggml_cuda_nemochonk_mxfp4_expert_census()) {
            fprintf(stderr,
                    "NEMOCHONK_MXFP4_EXPERT_CENSUS dev=%d mode=%d path=exact_int8_wmma "
                    "weights=mxfp4_packed_lds_int8 act=q8_1_per32 calls=%llu tokens=%llu slots=%llu "
                    "experts=%llu avg_rows_per_expert=%.2f big_launches=%llu small_launches=%llu "
                    "act_fused=%llu tiling=%s\n",
                    device, ggml_cuda_nemochonk_mxfp4_expert_mode(),
                    (unsigned long long) nmx_calls, (unsigned long long) nmx_tokens,
                    (unsigned long long) nmx_slots, (unsigned long long) nmx_experts,
                    nmx_experts ? (double) nmx_slots / (double) nmx_experts : 0.0,
                    (unsigned long long) mx_gb, (unsigned long long) mx_gs,
                    (unsigned long long) nmx_act_fused,
                    (ggml_cuda_nemochonk_mxfp4_expert_mode() & 16) ? "fixed_128_32" : "tail_32_64_96_128");
        }
        if (rtot > 0 && mmb_dbg()) {
            fprintf(stderr,
                    "MMB_ROUTED_EXACT_CENSUS dev=%d exact_per32=1 launches=%llu "
                    "iq4nl=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu) "
                    "iq4xs=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu) "
                    "mxfp4=(gemm_big=%llu,gemm_small=%llu) "
                    "iq3s=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu) "
                    "iq3xxs=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu) "
                    "q20=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu) "
                    "iq2s=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu) "
                    "iq2xs=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu) "
                    "iq2xxs=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu) "
                    "q4k=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu) "
                    "q5k=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu) "
                    "q6k=(gemm_big=%llu,gemm_small=%llu,glu_big=%llu,glu_small=%llu)\n",
                    device, (unsigned long long) rtot,
                    (unsigned long long) in_gb, (unsigned long long) in_gs,
                    (unsigned long long) in_pb, (unsigned long long) in_ps,
                    (unsigned long long) ix_gb, (unsigned long long) ix_gs,
                    (unsigned long long) ix_pb, (unsigned long long) ix_ps,
                    (unsigned long long) mx_gb, (unsigned long long) mx_gs,
                    (unsigned long long) is_gb, (unsigned long long) is_gs,
                    (unsigned long long) is_pb, (unsigned long long) is_ps,
                    (unsigned long long) i2_gb, (unsigned long long) i2_gs,
                    (unsigned long long) i2_pb, (unsigned long long) i2_ps,
                    (unsigned long long) q2_gb, (unsigned long long) q2_gs,
                    (unsigned long long) q2_pb, (unsigned long long) q2_ps,
                    (unsigned long long) s2_gb, (unsigned long long) s2_gs,
                    (unsigned long long) s2_pb, (unsigned long long) s2_ps,
                    (unsigned long long) x2_gb, (unsigned long long) x2_gs,
                    (unsigned long long) x2_pb, (unsigned long long) x2_ps,
                    (unsigned long long) z2_gb, (unsigned long long) z2_gs,
                    (unsigned long long) z2_pb, (unsigned long long) z2_ps,
                    (unsigned long long) k4_gb, (unsigned long long) k4_gs,
                    (unsigned long long) k4_pb, (unsigned long long) k4_ps,
                    (unsigned long long) k5_gb, (unsigned long long) k5_gs,
                    (unsigned long long) k5_pb, (unsigned long long) k5_ps,
                    (unsigned long long) k6_gb, (unsigned long long) k6_gs,
                    (unsigned long long) k6_pb, (unsigned long long) k6_ps);
        }
    }
    {
        auto & ci = g_mmb_iq4nl_census[device];
        const uint64_t d128 = ci.dense_128.exchange(0, std::memory_order_relaxed);
        const uint64_t d64  = ci.dense_64.exchange(0, std::memory_order_relaxed);
        const uint64_t ig   = ci.glu_iq4nl.exchange(0, std::memory_order_relaxed);
        const uint64_t ifm  = ci.fb_mmb_off.exchange(0, std::memory_order_relaxed);
        const uint64_t ifa  = ci.fb_non_rdna4.exchange(0, std::memory_order_relaxed);
        const uint64_t ifs  = ci.fb_shape.exchange(0, std::memory_order_relaxed);
        const uint64_t ifsm = ci.fb_shape_m.exchange(0, std::memory_order_relaxed);
        const uint64_t ifsk = ci.fb_shape_k.exchange(0, std::memory_order_relaxed);
        const uint64_t ifsc = ci.fb_shape_contig.exchange(0, std::memory_order_relaxed);
        const uint64_t ifsr = ci.fb_shape_rows.exchange(0, std::memory_order_relaxed);
        const uint64_t ifst = ci.fb_short_t.exchange(0, std::memory_order_relaxed);
        if (!use_i8 && !use_fp8 && mmb_iq4nl_i8_enabled() && mmb_dbg()) {
            const uint64_t igemms = d128 + d64 + 2 * ig;
            const uint64_t ifb = ifm + ifa + ifs;
            if (igemms > 0 || ifb > 0) {
                fprintf(stderr,
                        "MMB_IQ4NL_CENSUS dev=%d mmb=%d glu=%d min_t=%d exact_per32=1 gemms=%llu "
                        "dense_128=%llu dense_64=%llu glu_pairs=%llu "
                        "fallback=%llu(mmb_off=%llu,non_rdna4=%llu,shape=%llu(m_lt_16=%llu,k_not_mult=%llu,"
                        "noncontig=%llu,rows=%llu),short_t=%llu)\n",
                        device, (int) mmb_enabled_for_device(device), (int) mmb_iq4nl_i8_glu_enabled(), mmb_iq4nl_i8_min_t(),
                        (unsigned long long) igemms, (unsigned long long) d128, (unsigned long long) d64, (unsigned long long) ig,
                        (unsigned long long) ifb, (unsigned long long) ifm, (unsigned long long) ifa,
                        (unsigned long long) ifs, (unsigned long long) ifsm, (unsigned long long) ifsk,
                        (unsigned long long) ifsc, (unsigned long long) ifsr, (unsigned long long) ifst);
            }
        }
    }
    {
        auto & c5 = g_mmb_q50_census[device];
        const uint64_t d128 = c5.dense_128.exchange(0, std::memory_order_relaxed);
        const uint64_t d64  = c5.dense_64.exchange(0, std::memory_order_relaxed);
        const uint64_t qg   = c5.glu_q50.exchange(0, std::memory_order_relaxed);
        const uint64_t fm   = c5.fb_mmb_off.exchange(0, std::memory_order_relaxed);
        const uint64_t fa   = c5.fb_non_rdna4.exchange(0, std::memory_order_relaxed);
        const uint64_t fs   = c5.fb_shape.exchange(0, std::memory_order_relaxed);
        const uint64_t fsm  = c5.fb_shape_m.exchange(0, std::memory_order_relaxed);
        const uint64_t fsk  = c5.fb_shape_k.exchange(0, std::memory_order_relaxed);
        const uint64_t fsc  = c5.fb_shape_contig.exchange(0, std::memory_order_relaxed);
        const uint64_t fsr  = c5.fb_shape_rows.exchange(0, std::memory_order_relaxed);
        const uint64_t fst  = c5.fb_short_t.exchange(0, std::memory_order_relaxed);
        if (!use_i8 && !use_fp8 && mmb_q50_i8_enabled() && mmb_dbg()) {
            const uint64_t qgemms = d128 + d64 + 2 * qg;
            const uint64_t qfb = fm + fa + fs;
            if (qgemms > 0 || qfb > 0) {
                fprintf(stderr,
                        "MMB_Q50_CENSUS dev=%d mmb=%d glu=%d min_t=%d exact_per32=1 gemms=%llu "
                        "dense_128=%llu dense_64=%llu glu_pairs=%llu "
                        "fallback=%llu(mmb_off=%llu,non_rdna4=%llu,shape=%llu(m_lt_16=%llu,k_not_mult=%llu,"
                        "noncontig=%llu,rows=%llu),short_t=%llu)\n",
                        device, (int) mmb_enabled_for_device(device), (int) mmb_q50_i8_glu_enabled(), mmb_q50_i8_min_t(),
                        (unsigned long long) qgemms, (unsigned long long) d128, (unsigned long long) d64, (unsigned long long) qg,
                        (unsigned long long) qfb, (unsigned long long) fm, (unsigned long long) fa,
                        (unsigned long long) fs, (unsigned long long) fsm, (unsigned long long) fsk,
                        (unsigned long long) fsc, (unsigned long long) fsr, (unsigned long long) fst);
            }
        }
    }
    {
        auto & c3 = g_mmb_iq3s_census[device];
        const uint64_t d128 = c3.dense_128.exchange(0, std::memory_order_relaxed);
        const uint64_t d64  = c3.dense_64.exchange(0, std::memory_order_relaxed);
        const uint64_t ig   = c3.glu_iq3s.exchange(0, std::memory_order_relaxed);
        const uint64_t fm   = c3.fb_mmb_off.exchange(0, std::memory_order_relaxed);
        const uint64_t fa   = c3.fb_non_rdna4.exchange(0, std::memory_order_relaxed);
        const uint64_t fs   = c3.fb_shape.exchange(0, std::memory_order_relaxed);
        const uint64_t fsm  = c3.fb_shape_m.exchange(0, std::memory_order_relaxed);
        const uint64_t fsk  = c3.fb_shape_k.exchange(0, std::memory_order_relaxed);
        const uint64_t fsc  = c3.fb_shape_contig.exchange(0, std::memory_order_relaxed);
        const uint64_t fsr  = c3.fb_shape_rows.exchange(0, std::memory_order_relaxed);
        const uint64_t fst  = c3.fb_short_t.exchange(0, std::memory_order_relaxed);
        if (!use_i8 && !use_fp8 && mmb_iq3s_i8_enabled() && mmb_dbg()) {
            const uint64_t igemms = d128 + d64 + 2 * ig;
            const uint64_t ifb = fm + fa + fs;
            if (igemms > 0 || ifb > 0) {
                fprintf(stderr,
                        "MMB_IQ3S_CENSUS dev=%d mmb=%d glu=%d min_t=%d exact_per32=1 gemms=%llu "
                        "dense_128=%llu dense_64=%llu glu_pairs=%llu "
                        "fallback=%llu(mmb_off=%llu,non_rdna4=%llu,shape=%llu(m_lt_16=%llu,k_not_mult=%llu,"
                        "noncontig=%llu,rows=%llu),short_t=%llu)\n",
                        device, (int) mmb_enabled_for_device(device), (int) mmb_iq3s_i8_glu_enabled(), mmb_iq3s_i8_min_t(),
                        (unsigned long long) igemms, (unsigned long long) d128, (unsigned long long) d64, (unsigned long long) ig,
                        (unsigned long long) ifb, (unsigned long long) fm, (unsigned long long) fa,
                        (unsigned long long) fs, (unsigned long long) fsm, (unsigned long long) fsk,
                        (unsigned long long) fsc, (unsigned long long) fsr, (unsigned long long) fst);
            }
        }
    }
    if ((!use_i8 && !use_fp8) || !mmb_dbg()) return;
    const uint64_t dense_tot  = dq4 + dq5 + dq6 + dq8 + di4x + di4n;
    const uint64_t glu_tot    = gq4 + gq5 + gq6 + gq8 + gi4x + gi4n;
    const uint64_t gemms_tot  = dense_tot + 2 * glu_tot;
    const uint64_t fb_prefill = fm + fa + ft + fs;
    // Short prompts (< min_t) and pure decode runs produce no census line.
    if (gemms_tot == 0 && fb_prefill == 0) return;
    std::string fb_types;
    if (ftm != 0) {
        fb_types = "(";
        bool first = true;
        for (int t = 0; t < (int) GGML_TYPE_COUNT && t < 64; ++t) {
            if (ftm & (1ull << t)) {
                if (!first) fb_types += ',';
                fb_types += ggml_type_name((ggml_type) t);
                first = false;
            }
        }
        fb_types += ')';
    }
    if (use_i8) {
        fprintf(stderr,
                "MMB_I8_CENSUS dev=%d mmb=%d glu=%d min_t=%d fwht=256 blk=256 gemms=%llu "
                "dense=%llu(q4k=%llu,q5k=%llu,q6k=%llu,q80=%llu,iq4xs=%llu,iq4nl=%llu) "
                "glu_pairs=%llu(q4k=%llu,q5k=%llu,q6k=%llu,q80=%llu,iq4xs=%llu,iq4nl=%llu) "
                "act_cvt=%llu act_hit=%llu "
                "fallback=%llu(mmb_off=%llu,non_rdna4=%llu,type=%llu%s,shape=%llu(m_lt_128=%llu,k_not_mult=%llu,"
                "noncontig=%llu,rows=%llu),short_t=%llu)\n",
                device, (int) mmb_enabled_for_device(device), (int) mmb_i8_glu_enabled(), mmb_i8_min_t(),
                (unsigned long long) gemms_tot,
                (unsigned long long) dense_tot, (unsigned long long) dq4, (unsigned long long) dq5, (unsigned long long) dq6,
                (unsigned long long) dq8, (unsigned long long) di4x, (unsigned long long) di4n,
                (unsigned long long) glu_tot, (unsigned long long) gq4, (unsigned long long) gq5, (unsigned long long) gq6,
                (unsigned long long) gq8, (unsigned long long) gi4x, (unsigned long long) gi4n,
                (unsigned long long) ac, (unsigned long long) ah,
                (unsigned long long) fb_prefill, (unsigned long long) fm, (unsigned long long) fa,
                (unsigned long long) ft, fb_types.c_str(), (unsigned long long) fs,
                (unsigned long long) fsm, (unsigned long long) fsk, (unsigned long long) fsc, (unsigned long long) fsr,
                (unsigned long long) fst);
        return;
    }
    fprintf(stderr,
            "MMB_FP8_CENSUS dev=%d mmb=%d glu=%d min_t=%d gemms=%llu "
            "dense=%llu(q4k=%llu,q5k=%llu,q6k=%llu,q80=%llu,iq4xs=%llu,iq4nl=%llu) "
            "glu_pairs=%llu(q4k=%llu,q5k=%llu,q6k=%llu,q80=%llu,iq4xs=%llu,iq4nl=%llu) "
            "wscale=%llu act_cvt=%llu act_hit=%llu "
            "fallback=%llu(mmb_off=%llu,non_rdna4=%llu,type=%llu%s,shape=%llu(m_lt_128=%llu,k_not_mult=%llu,"
            "noncontig=%llu,rows=%llu),short_t=%llu)\n",
            device, (int) mmb_enabled_for_device(device), (int) mmb_fp8_glu_enabled(), mmb_fp8_min_t(),
            (unsigned long long) gemms_tot,
            (unsigned long long) dense_tot, (unsigned long long) dq4, (unsigned long long) dq5, (unsigned long long) dq6,
            (unsigned long long) dq8, (unsigned long long) di4x, (unsigned long long) di4n,
            (unsigned long long) glu_tot, (unsigned long long) gq4, (unsigned long long) gq5, (unsigned long long) gq6,
            (unsigned long long) gq8, (unsigned long long) gi4x, (unsigned long long) gi4n,
            (unsigned long long) ws, (unsigned long long) ac, (unsigned long long) ah,
            (unsigned long long) fb_prefill, (unsigned long long) fm, (unsigned long long) fa,
            (unsigned long long) ft, fb_types.c_str(), (unsigned long long) fs,
            (unsigned long long) fsm, (unsigned long long) fsk, (unsigned long long) fsc, (unsigned long long) fsr,
            (unsigned long long) fst);
#else
    GGML_UNUSED(device);
#endif
}

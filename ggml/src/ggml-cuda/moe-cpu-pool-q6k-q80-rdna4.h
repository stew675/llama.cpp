#pragma once

// Exact RDNA4 (gfx1200/gfx1201) wave32 Q6_K (VDR2) and Q8_0 (VDR4) x Q8_1 CPU vec-dot kernels
// (AVX2+FMA and portable scalar).
//
// Q6_K matches ggml-cuda vecdotq.cuh::vec_dot_q6_K_q8_1_vdr2 + mmvq-moe.cu (n_groups=2, 16 sublanes)
// + common-reduce.cuh (GGML_CUDA_DPP_XOR / __shfl_xor 16 -> 8 -> 4 -> 2 -> 1 butterfly) bit-for-bit:
//   - 16 sublanes per 256-element superblock (s = 0..15, iqs = 2*s)
//   - Per sublane, 4 iterations (i = 0..3) of 4-element exact int32 dot4 * sc accumulated into
//     sumf initialized to +0.0f via explicit FMA (preserving +0.0f when prod == 0 and d8 < 0)
//   - Outer K-block accumulation via explicit FMA: acc_g[kbx & 1][s] = fmaf(d, sumf, acc_g[kbx & 1][s])
//   - 16 -> 8 -> 4 -> 2 -> 1 butterfly reduction (Z_2 row-phase shift invariant)
//
// Q8_0 matches ggml-cuda vecdotq.cuh::vec_dot_q8_0_q8_1_moe (VDR=4) + mmvq-moe.cu (n_groups=16, 2 sublanes)
// + common-reduce.cuh (16 -> 8 -> 4 -> 2 -> 1 butterfly) bit-for-bit:
//   - 2 sublanes per 32-element block (s = 0..1, 16 int8 elements per sublane)
//   - Exact int32 dot product via sign-extended 16-bit madd (zero -128 * -128 sign-wrap overflow)
//   - Left-associative scale product d = d8_0 * d8_1, outer FMA acc_g[kbx & 15][s] = fmaf(d, (float)sumi, acc)
//   - 16 -> 8 -> 4 -> 2 -> 1 butterfly reduction (Z_16 row-phase shift invariant)
//
// Zero CUDA/HIP headers; zero OS-macro guards; compiles cleanly under GCC (-ffp-contract=off),
// Clang/ROCm host pass, and MSVC (/W4 /WX, both with /arch:AVX2 and portable scalar fallback).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if MOE_CPU_POOL_COMPILED_AVX2
#include <immintrin.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif

// Portable scalar 16 -> 8 -> 4 -> 2 -> 1 butterfly for Q6_K (acc_g[2][16], tid = 16*g + s).
static inline float moe_cpu_q6k_rdna4_butterfly_32_scalar(const float acc_g[2][16]) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float r16[16];
    for (int s = 0; s < 16; ++s) {
        r16[s] = acc_g[0][s] + acc_g[1][s];  // offset 16
    }
    float r8[8];
    for (int s = 0; s < 8; ++s) {
        r8[s] = r16[s] + r16[s + 8];         // offset 8
    }
    float r4[4];
    for (int s = 0; s < 4; ++s) {
        r4[s] = r8[s] + r8[s + 4];           // offset 4
    }
    const float r2_0 = r4[0] + r4[2];        // offset 2
    const float r2_1 = r4[1] + r4[3];
    return r2_0 + r2_1;                      // offset 1
}

// Portable scalar reference for RDNA4 VDR2 Q6_K x Q8_1 (0-ULP matched by AVX2+FMA and gfx1201 GPU).
static inline float moe_cpu_vec_dot_q6_K_q8_1_rdna4_vdr2_scalar(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    float acc_g[2][16] = {};

    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint8_t * xp = xb + (size_t) kbx * sizeof(moe_cpu_block_q6_K);
        const uint8_t * yp = yb + (size_t) kbx * 8u * sizeof(moe_cpu_block_q8_1);
        const uint8_t * ql = xp + 0;
        const uint8_t * qh = xp + 128;
        const int8_t  * sc = (const int8_t *) (xp + 192);
        const float     d  = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 208));
        float *         grp = acc_g[kbx & 1];

        for (int s = 0; s < 16; ++s) {
            const int iqs          = 2 * s;
            const int bq8_offset   = 4 * (iqs / 16) + (iqs % 16) / 8;
            const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
            const int vh_shift     = 2 * ((iqs % 16) / 8);
            const int vh_idx       = 8 * (iqs / 16) + (iqs % 8);
            const int i8           = iqs % 8;

            const uint8_t * y0 = yp + (size_t) (bq8_offset + 0) * sizeof(moe_cpu_block_q8_1);
            const uint8_t * y2 = yp + (size_t) (bq8_offset + 2) * sizeof(moe_cpu_block_q8_1);
            const float d8[2] = {
                moe_cpu_f16_to_f32(moe_cpu_ld16(y0)),
                moe_cpu_f16_to_f32(moe_cpu_ld16(y2)),
            };

            const uint32_t vl[2] = {
                moe_cpu_ld32(ql + 4 * iqs),
                moe_cpu_ld32(ql + 4 * (iqs + 1)),
            };
            const uint32_t vh[2] = {
                moe_cpu_ld32(qh + 4 * vh_idx)       >> vh_shift,
                moe_cpu_ld32(qh + 4 * (vh_idx + 1)) >> vh_shift,
            };

            const int8_t * u_ptr[4] = {
                (const int8_t *) (y0 + 4 + 4 * i8),
                (const int8_t *) (y2 + 4 + 4 * i8),
                (const int8_t *) (y0 + 4 + 4 * (i8 + 1)),
                (const int8_t *) (y2 + 4 + 4 * (i8 + 1)),
            };

            float sumf = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int      sh  = 4 * (i & 1);
                const uint32_t vil = (vl[i >> 1] >> sh) & 0x0F0F0F0Fu;
                const uint32_t vih = (vh[i >> 1] >> sh) & 0x03030303u;
                const int8_t * u   = u_ptr[i];

                int32_t dot4 = 0;
                for (int b = 0; b < 4; ++b) {
                    const uint32_t lo4 = (vil >> (8 * b)) & 0x0Fu;
                    const uint32_t hi2 = (vih >> (8 * b)) & 0x03u;
                    const int32_t  q6  = (int32_t) (lo4 | (hi2 << 4)) - 32;
                    dot4 += q6 * (int32_t) u[b];
                }
                const int32_t prod = dot4 * (int32_t) sc[scale_offset + 4 * (i & 1)];
                sumf = std::fmaf(d8[i & 1], (float) prod, sumf);
            }
            grp[s] = std::fmaf(d, sumf, grp[s]);
        }
    }

    return moe_cpu_q6k_rdna4_butterfly_32_scalar(acc_g);
}

// Portable scalar 16 -> 8 -> 4 -> 2 -> 1 butterfly for Q8_0 (acc_g[16][2], tid = 2*g + s).
static inline float moe_cpu_q80_rdna4_butterfly_32_scalar(const float acc_g[16][2]) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float r16[8][2];
    for (int g = 0; g < 8; ++g) {
        r16[g][0] = acc_g[g][0] + acc_g[g + 8][0];  // offset 16
        r16[g][1] = acc_g[g][1] + acc_g[g + 8][1];
    }
    float r8[4][2];
    for (int g = 0; g < 4; ++g) {
        r8[g][0] = r16[g][0] + r16[g + 4][0];       // offset 8
        r8[g][1] = r16[g][1] + r16[g + 4][1];
    }
    float r4[2][2];
    for (int g = 0; g < 2; ++g) {
        r4[g][0] = r8[g][0] + r8[g + 2][0];         // offset 4
        r4[g][1] = r8[g][1] + r8[g + 2][1];
    }
    const float r2_0 = r4[0][0] + r4[1][0];         // offset 2
    const float r2_1 = r4[0][1] + r4[1][1];
    return r2_0 + r2_1;                             // offset 1
}

// Portable scalar reference for RDNA4 VDR4 Q8_0 x Q8_1 (0-ULP matched by AVX2+FMA and gfx1201 GPU).
static inline float moe_cpu_vec_dot_q8_0_q8_1_rdna4_vdr4_scalar(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    float acc_g[16][2] = {};

    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint8_t * wblk = xb + (size_t) kbx * sizeof(moe_cpu_block_q8_0);
        const uint8_t * xblk = yb + (size_t) kbx * sizeof(moe_cpu_block_q8_1);

        const float dw = moe_cpu_f16_to_f32(moe_cpu_ld16(wblk));
        const float da = moe_cpu_f16_to_f32(moe_cpu_ld16(xblk));
        const float d  = dw * da;  // strict left-associative (d8_0 * d8_1)

        const int8_t * wq = (const int8_t *) (wblk + 2);
        const int8_t * xq = (const int8_t *) (xblk + 4);

        int32_t sumi0 = 0;
        int32_t sumi1 = 0;
        for (int j = 0; j < 16; ++j) {
            sumi0 += (int32_t) wq[j]      * (int32_t) xq[j];
            sumi1 += (int32_t) wq[j + 16] * (int32_t) xq[j + 16];
        }
        const int g = kbx & 15;
        acc_g[g][0] = std::fmaf(d, (float) sumi0, acc_g[g][0]);
        acc_g[g][1] = std::fmaf(d, (float) sumi1, acc_g[g][1]);
    }

    return moe_cpu_q80_rdna4_butterfly_32_scalar(acc_g);
}

#if MOE_CPU_POOL_COMPILED_AVX2

// High-throughput 8-wide AVX2+FMA RDNA4 VDR2 Q6_K x Q8_1 kernel.
// Uses unsigned [0..63] maddubs_epi16 minus 32*y (zero int16 saturation, exact for y == -128)
// and executes the exact i = 0..3 FMA chain + outer FMA + 16->8->4->2->1 butterfly.
MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_vec_dot_q6_K_q8_1_rdna4_vdr2_avx2(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;

    const __m256i v0F    = _mm256_set1_epi8(0x0F);
    const __m256i v03    = _mm256_set1_epi8(0x03);
    const __m256i v30    = _mm256_set1_epi8(0x30);
    const __m256i v32    = _mm256_set1_epi8(32);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 acc_g[2][2] = {
        { _mm256_setzero_ps(), _mm256_setzero_ps() },
        { _mm256_setzero_ps(), _mm256_setzero_ps() },
    };

    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint8_t * xp = xb + (size_t) kbx * sizeof(moe_cpu_block_q6_K);
        const uint8_t * yp = yb + (size_t) kbx * 8u * sizeof(moe_cpu_block_q8_1);
        if (kbx + 2 < nb) {
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_q6_K)),       _MM_HINT_T0);
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_q6_K) + 64),  _MM_HINT_T0);
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_q6_K) + 128), _MM_HINT_T0);
        }

        const uint8_t * ql = xp + 0;
        const uint8_t * qh = xp + 128;
        const int8_t  * sc = (const int8_t *) (xp + 192);
        const __m256    vd = _mm256_set1_ps(moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 208)));
        const int       g  = kbx & 1;

        for (int half = 0; half < 2; ++half) {
            const uint8_t * ql_h = ql + 64 * half;
            const uint8_t * qh_h = qh + 32 * half;
            const int8_t  * sc_h = sc + 8 * half;
            const uint8_t * yp_h = yp + (size_t) (4 * half) * sizeof(moe_cpu_block_q8_1);

            const __m256i qh32 = _mm256_loadu_si256((const __m256i *) qh_h);
            __m256i dot4_lo[2];
            __m256i dot4_hi[2];
            float d8_lo_f[2];
            float d8_hi_f[2];

            for (int q = 0; q < 2; ++q) {
                const __m256i ql32 = _mm256_loadu_si256((const __m256i *) (ql_h + 32 * q));
                const __m256i qh_s = (q == 0) ? qh32 : _mm256_srli_epi16(qh32, 2);

                const __m256i q6_lo = _mm256_or_si256(
                        _mm256_and_si256(ql32, v0F),
                        _mm256_slli_epi16(_mm256_and_si256(qh_s, v03), 4));
                const __m256i q6_hi = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql32, 4), v0F),
                        _mm256_and_si256(qh_s, v30));

                const uint8_t * y_lo = yp_h + (size_t) (q + 0) * sizeof(moe_cpu_block_q8_1);
                const uint8_t * y_hi = yp_h + (size_t) (q + 2) * sizeof(moe_cpu_block_q8_1);
                d8_lo_f[q] = moe_cpu_f16_to_f32(moe_cpu_ld16(y_lo));
                d8_hi_f[q] = moe_cpu_f16_to_f32(moe_cpu_ld16(y_hi));

                const __m256i y_lo_v = _mm256_loadu_si256((const __m256i *) (y_lo + 4));
                const __m256i y_hi_v = _mm256_loadu_si256((const __m256i *) (y_hi + 4));

                const __m256i u_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q6_lo, y_lo_v), ones16);
                const __m256i b_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(v32,   y_lo_v), ones16);
                dot4_lo[q] = _mm256_sub_epi32(u_lo, b_lo);

                const __m256i u_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q6_hi, y_hi_v), ones16);
                const __m256i b_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(v32,   y_hi_v), ones16);
                dot4_hi[q] = _mm256_sub_epi32(u_hi, b_hi);
            }

            // Deinterleave [sl0_i0, sl0_i2, ...] & [sl4_i0, sl4_i2, ...] -> [sl0..sl7] for i = 0,1,2,3.
            const __m256i ev_lo = _mm256_castps_si256(_mm256_shuffle_ps(
                    _mm256_castsi256_ps(dot4_lo[0]), _mm256_castsi256_ps(dot4_lo[1]), _MM_SHUFFLE(2, 0, 2, 0)));
            const __m256i od_lo = _mm256_castps_si256(_mm256_shuffle_ps(
                    _mm256_castsi256_ps(dot4_lo[0]), _mm256_castsi256_ps(dot4_lo[1]), _MM_SHUFFLE(3, 1, 3, 1)));
            const __m256i ev_hi = _mm256_castps_si256(_mm256_shuffle_ps(
                    _mm256_castsi256_ps(dot4_hi[0]), _mm256_castsi256_ps(dot4_hi[1]), _MM_SHUFFLE(2, 0, 2, 0)));
            const __m256i od_hi = _mm256_castps_si256(_mm256_shuffle_ps(
                    _mm256_castsi256_ps(dot4_hi[0]), _mm256_castsi256_ps(dot4_hi[1]), _MM_SHUFFLE(3, 1, 3, 1)));

            const __m256i dot_i0 = _mm256_permute4x64_epi64(ev_lo, _MM_SHUFFLE(3, 1, 2, 0));
            const __m256i dot_i2 = _mm256_permute4x64_epi64(od_lo, _MM_SHUFFLE(3, 1, 2, 0));
            const __m256i dot_i1 = _mm256_permute4x64_epi64(ev_hi, _MM_SHUFFLE(3, 1, 2, 0));
            const __m256i dot_i3 = _mm256_permute4x64_epi64(od_hi, _MM_SHUFFLE(3, 1, 2, 0));

            const __m256i sc_lo_8 = _mm256_setr_epi32(
                    (int) sc_h[0], (int) sc_h[0], (int) sc_h[1], (int) sc_h[1],
                    (int) sc_h[2], (int) sc_h[2], (int) sc_h[3], (int) sc_h[3]);
            const __m256i sc_hi_8 = _mm256_setr_epi32(
                    (int) sc_h[4], (int) sc_h[4], (int) sc_h[5], (int) sc_h[5],
                    (int) sc_h[6], (int) sc_h[6], (int) sc_h[7], (int) sc_h[7]);
            const __m256 d8_lo_8 = _mm256_setr_ps(
                    d8_lo_f[0], d8_lo_f[0], d8_lo_f[0], d8_lo_f[0],
                    d8_lo_f[1], d8_lo_f[1], d8_lo_f[1], d8_lo_f[1]);
            const __m256 d8_hi_8 = _mm256_setr_ps(
                    d8_hi_f[0], d8_hi_f[0], d8_hi_f[0], d8_hi_f[0],
                    d8_hi_f[1], d8_hi_f[1], d8_hi_f[1], d8_hi_f[1]);

            __m256 sumf = _mm256_setzero_ps();
            sumf = _mm256_fmadd_ps(d8_lo_8, _mm256_cvtepi32_ps(_mm256_mullo_epi32(dot_i0, sc_lo_8)), sumf);
            sumf = _mm256_fmadd_ps(d8_hi_8, _mm256_cvtepi32_ps(_mm256_mullo_epi32(dot_i1, sc_hi_8)), sumf);
            sumf = _mm256_fmadd_ps(d8_lo_8, _mm256_cvtepi32_ps(_mm256_mullo_epi32(dot_i2, sc_lo_8)), sumf);
            sumf = _mm256_fmadd_ps(d8_hi_8, _mm256_cvtepi32_ps(_mm256_mullo_epi32(dot_i3, sc_hi_8)), sumf);

            acc_g[g][half] = _mm256_fmadd_ps(vd, sumf, acc_g[g][half]);
        }
    }

    // Butterfly reduction: 16 -> 8 -> 4 -> 2 -> 1.
    const __m256 r16_lo = _mm256_add_ps(acc_g[0][0], acc_g[1][0]);  // offset 16 (s=0..7)
    const __m256 r16_hi = _mm256_add_ps(acc_g[0][1], acc_g[1][1]);  // offset 16 (s=8..15)
    const __m256 r8     = _mm256_add_ps(r16_lo, r16_hi);            // offset 8
    const __m128 r4     = _mm_add_ps(_mm256_castps256_ps128(r8),
                                     _mm256_extractf128_ps(r8, 1)); // offset 4
    const __m128 r2     = _mm_add_ps(r4, _mm_movehl_ps(r4, r4));    // offset 2
    const __m128 r1     = _mm_add_ss(r2, _mm_shuffle_ps(r2, r2, 1));// offset 1
    return _mm_cvtss_f32(r1);
}

// High-throughput AVX2+FMA RDNA4 VDR4 Q8_0 x Q8_1 kernel.
// Uses _mm256_cvtepi8_epi16 + _mm256_madd_epi16 (zero -128 * -128 sign-wrap overflow)
// and accumulates 4 blocks (8 sublanes) per FMA into 16-group x 2-sublane butterfly lanes.
MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_vec_dot_q8_0_q8_1_rdna4_vdr4_avx2(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;

    __m256 acc_v[4] = {
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    };

    int kbx = 0;
    for (; kbx + 4 <= nb; kbx += 4) {
        if (kbx + 8 < nb) {
            _mm_prefetch((const char *) (xb + (size_t) (kbx + 8) * sizeof(moe_cpu_block_q8_0)),       _MM_HINT_T0);
            if (kbx + 10 <= nb) {
                _mm_prefetch((const char *) (xb + (size_t) (kbx + 8) * sizeof(moe_cpu_block_q8_0) + 64),  _MM_HINT_T0);
            }
        }

        __m256i p[8];
        float   d_arr[4];
        for (int b = 0; b < 4; ++b) {
            const uint8_t * wblk = xb + (size_t) (kbx + b) * sizeof(moe_cpu_block_q8_0);
            const uint8_t * xblk = yb + (size_t) (kbx + b) * sizeof(moe_cpu_block_q8_1);

            const float dw = moe_cpu_f16_to_f32(moe_cpu_ld16(wblk));
            const float da = moe_cpu_f16_to_f32(moe_cpu_ld16(xblk));
            d_arr[b] = dw * da;  // strict left-associative (d8_0 * d8_1)

            const __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (wblk + 2)));
            const __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (xblk + 4)));
            p[2 * b + 0] = _mm256_madd_epi16(w0, x0);

            const __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (wblk + 18)));
            const __m256i x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (xblk + 20)));
            p[2 * b + 1] = _mm256_madd_epi16(w1, x1);
        }

        const __m256i h01 = _mm256_hadd_epi32(p[0], p[1]);
        const __m256i h23 = _mm256_hadd_epi32(p[2], p[3]);
        const __m256i h45 = _mm256_hadd_epi32(p[4], p[5]);
        const __m256i h67 = _mm256_hadd_epi32(p[6], p[7]);

        const __m256i q0 = _mm256_hadd_epi32(h01, h23);
        const __m256i q1 = _mm256_hadd_epi32(h45, h67);

        const __m128i sumi_lo128 = _mm_add_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        const __m128i sumi_hi128 = _mm_add_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        const __m256i sumi_8     = _mm256_inserti128_si256(_mm256_castsi128_si256(sumi_lo128), sumi_hi128, 1);

        const __m256 d_8 = _mm256_setr_ps(
                d_arr[0], d_arr[0], d_arr[1], d_arr[1],
                d_arr[2], d_arr[2], d_arr[3], d_arr[3]);

        const int slot = (kbx >> 2) & 3;
        acc_v[slot] = _mm256_fmadd_ps(d_8, _mm256_cvtepi32_ps(sumi_8), acc_v[slot]);
    }

    if (kbx < nb) {
        alignas(32) float acc_g[16][2];
        _mm256_store_ps(&acc_g[0][0],  acc_v[0]);
        _mm256_store_ps(&acc_g[4][0],  acc_v[1]);
        _mm256_store_ps(&acc_g[8][0],  acc_v[2]);
        _mm256_store_ps(&acc_g[12][0], acc_v[3]);

        for (; kbx < nb; ++kbx) {
            const uint8_t * wblk = xb + (size_t) kbx * sizeof(moe_cpu_block_q8_0);
            const uint8_t * xblk = yb + (size_t) kbx * sizeof(moe_cpu_block_q8_1);

            const float dw = moe_cpu_f16_to_f32(moe_cpu_ld16(wblk));
            const float da = moe_cpu_f16_to_f32(moe_cpu_ld16(xblk));
            const float d  = dw * da;

            const int8_t * wq = (const int8_t *) (wblk + 2);
            const int8_t * xq = (const int8_t *) (xblk + 4);

            int32_t sumi0 = 0;
            int32_t sumi1 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi0 += (int32_t) wq[j]      * (int32_t) xq[j];
                sumi1 += (int32_t) wq[j + 16] * (int32_t) xq[j + 16];
            }
            const int g = kbx & 15;
            acc_g[g][0] = std::fmaf(d, (float) sumi0, acc_g[g][0]);
            acc_g[g][1] = std::fmaf(d, (float) sumi1, acc_g[g][1]);
        }

        return moe_cpu_q80_rdna4_butterfly_32_scalar(acc_g);
    }

    // Pure AVX2 butterfly reduction: 16 -> 8 -> 4 -> 2 -> 1.
    const __m256 r16_0 = _mm256_add_ps(acc_v[0], acc_v[2]);         // offset 16 (g0..3 + g8..11)
    const __m256 r16_1 = _mm256_add_ps(acc_v[1], acc_v[3]);         // offset 16 (g4..7 + g12..15)
    const __m256 r8    = _mm256_add_ps(r16_0, r16_1);               // offset 8
    const __m128 r4    = _mm_add_ps(_mm256_castps256_ps128(r8),
                                    _mm256_extractf128_ps(r8, 1));  // offset 4
    const __m128 r2    = _mm_add_ps(r4, _mm_movehl_ps(r4, r4));     // offset 2
    const __m128 r1    = _mm_add_ss(r2, _mm_shuffle_ps(r2, r2, 1)); // offset 1
    return _mm_cvtss_f32(r1);
}

#endif  // MOE_CPU_POOL_COMPILED_AVX2

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

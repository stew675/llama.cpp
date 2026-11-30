#pragma once

// Exact RDNA4 (gfx1201) VDR2 IQ3_S / IQ2_S x Q8_1 CPU vec-dot kernels (AVX2+FMA and portable scalar).
//
// Matches ggml-cuda vecdotq.cuh::vec_dot_iq3_s_q8_1 & vec_dot_iq2_s_q8_1 (VDR=2, QI=16, 8 sublanes) +
// mmvq-moe.cu (n_groups=4 item-split with v_fmac_f32_e32 contraction) + common-reduce.cuh
// (GGML_CUDA_DPP_XOR / __shfl_xor 16 -> 8 -> 4 -> 2 -> 1 butterfly reduction) bit-for-bit (0 ULP):
//   - 8 sublanes per 256-element superblock (s = 0..7)
//   - Exact int32 sublane dot product:
//       * IQ3_S: sumi * ls, ls = 1 + 2 * nibble(scales)
//       * IQ2_S: (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4
//   - Per-sublane scale product: d = dw * d8 (IEEE-754 mul, no contraction with outer ops)
//   - Per-lane K-block accumulation via explicit FMA: acc[kbx & 3][s] = fmaf(d, (float)val, acc[kbx & 3][s])
//   - 16 -> 8 -> 4 -> 2 -> 1 butterfly sum across the 4 groups and 8 sublanes.
//     Note: in Z_4, any row-phase cyclic shift (i * nb) mod 4 maps {0,2} to {0,2} or {1,3}; since
//     IEEE-754 float addition is strictly commutative, ((G0 + G2) + (G1 + G3)) is bit-identical
//     for every row_in_block and every nb (even or odd).
//
// Scope guard: selected ONLY when the runtime HIP device is RDNA4 wave32 and build flags match
// default 16->8->4->2->1 butterfly reduction (not GGML_HIP_WARP_REDUCE_UPSTREAM without NO_DPP_XOR).
// Other quant types and other GPU architectures keep the original CPU kernels unchanged.
//
// Zero CUDA/HIP headers; compiles cleanly under GCC (-ffp-contract=off), Clang/ROCm host pass,
// and MSVC (both with /arch:AVX2 and portable scalar fallback).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif

static inline float moe_cpu_iq_rdna4_butterfly_32_scalar(const float acc_g[4][8]) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float b[8];
    for (int s = 0; s < 8; ++s) {
        const float a0 = acc_g[0][s] + acc_g[2][s];  // offset 16
        const float a1 = acc_g[1][s] + acc_g[3][s];  // offset 16
        b[s] = a0 + a1;                              // offset 8
    }
    const float c0 = b[0] + b[4];  // offset 4
    const float c1 = b[1] + b[5];
    const float c2 = b[2] + b[6];
    const float c3 = b[3] + b[7];
    const float d0 = c0 + c2;      // offset 2
    const float d1 = c1 + c3;
    return d0 + d1;                // offset 1
}

// Portable scalar reference for RDNA4 VDR2 IQ3_S x Q8_1 (0-ULP matched by AVX2+FMA and gfx1201 GPU).
static inline float moe_cpu_vec_dot_iq3_s_q8_1_rdna4_vdr2_scalar(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    float acc_g[4][8] = {};

    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint8_t * xp     = xb + (size_t) kbx * sizeof(moe_cpu_block_iq3_s);
        const uint8_t * yp     = yb + (size_t) kbx * 8u * sizeof(moe_cpu_block_q8_1);
        const float     dw     = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const uint8_t * qs     = xp + 2;
        const uint8_t * qh     = xp + 66;
        const uint8_t * signs  = xp + 74;
        const uint8_t * scales = xp + 106;
        float *         grp    = acc_g[kbx & 3];

        for (int s = 0; s < 8; ++s) {
            const uint8_t * qsg = qs + 8 * s;
            const uint32_t  qhg = (uint32_t) qh[s];
            const uint8_t * sg  = signs + 4 * s;
            const uint8_t * ypg = yp + (size_t) s * sizeof(moe_cpu_block_q8_1);
            const float     d8  = moe_cpu_f16_to_f32(moe_cpu_ld16(ypg));
            const int8_t  * yq  = (const int8_t *) (ypg + 4);

            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t g0 = moe_cpu_iq3s_grid[(uint32_t) qsg[2 * l + 0] | ((qhg << (8 - 2 * l)) & 0x100u)];
                const uint32_t g1 = moe_cpu_iq3s_grid[(uint32_t) qsg[2 * l + 1] | ((qhg << (7 - 2 * l)) & 0x100u)];
                const uint8_t  sb = sg[l];
                for (int b = 0; b < 4; ++b) {
                    const int32_t v0 = (int32_t) ((g0 >> (8 * b)) & 0xFFu);
                    const int32_t v1 = (int32_t) ((g1 >> (8 * b)) & 0xFFu);
                    const int32_t w0 = ((sb >> b) & 1u) ? -v0 : v0;
                    const int32_t w1 = ((sb >> (b + 4)) & 1u) ? -v1 : v1;
                    sumi += w0 * (int32_t) yq[8 * l + b];
                    sumi += w1 * (int32_t) yq[8 * l + 4 + b];
                }
            }
            const int32_t ls  = 1 + 2 * (int32_t) ((scales[s >> 1] >> ((s & 1) * 4)) & 0x0Fu);
            const int32_t val = sumi * ls;
            const float   d   = dw * d8;
            grp[s] = std::fmaf(d, (float) val, grp[s]);
        }
    }

    return moe_cpu_iq_rdna4_butterfly_32_scalar(acc_g);
}

// Portable scalar reference for RDNA4 VDR2 IQ2_S x Q8_1 (0-ULP matched by AVX2+FMA and gfx1201 GPU).
static inline float moe_cpu_vec_dot_iq2_s_q8_1_rdna4_vdr2_scalar(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    float acc_g[4][8] = {};

    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint8_t * xp     = xb + (size_t) kbx * sizeof(moe_cpu_block_iq2_s);
        const uint8_t * yp     = yb + (size_t) kbx * 8u * sizeof(moe_cpu_block_q8_1);
        const float     dw     = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const uint8_t * qs     = xp + 2;
        const uint8_t * signs  = xp + 34;
        const uint8_t * qh     = xp + 66;
        const uint8_t * scales = xp + 74;
        float *         grp    = acc_g[kbx & 3];

        for (int s = 0; s < 8; ++s) {
            const uint8_t * qsg = qs + 4 * s;
            const uint32_t  qhg = (uint32_t) qh[s];
            const uint8_t * sg  = signs + 4 * s;
            const uint8_t * ypg = yp + (size_t) s * sizeof(moe_cpu_block_q8_1);
            const float     d8  = moe_cpu_f16_to_f32(moe_cpu_ld16(ypg));
            const int8_t  * yq  = (const int8_t *) (ypg + 4);

            int32_t sumi0 = 0;
            int32_t sumi1 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint64_t g64 = moe_cpu_iq2s_grid[(uint32_t) qsg[l] | ((qhg << (8 - 2 * l)) & 0x300u)];
                const uint8_t  sb  = sg[l];
                int32_t part = 0;
                for (int b = 0; b < 8; ++b) {
                    const int32_t v = (int32_t) ((g64 >> (8 * b)) & 0xFFu);
                    const int32_t w = ((sb >> b) & 1u) ? -v : v;
                    part += w * (int32_t) yq[8 * l + b];
                }
                if (l < 2) {
                    sumi0 += part;
                } else {
                    sumi1 += part;
                }
            }
            const int32_t ls0  = (int32_t) (scales[s] & 0x0Fu);
            const int32_t ls1  = (int32_t) (scales[s] >> 4);
            const int32_t sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            const float   d    = dw * d8;
            grp[s] = std::fmaf(d, (float) sumi, grp[s]);
        }
    }

    return moe_cpu_iq_rdna4_butterfly_32_scalar(acc_g);
}

#if MOE_CPU_POOL_COMPILED_AVX2

MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_iq_rdna4_butterfly_32_avx2(const __m256 acc_g[4]) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const __m256 v02   = _mm256_add_ps(acc_g[0], acc_g[2]); // offset 16
    const __m256 v13   = _mm256_add_ps(acc_g[1], acc_g[3]); // offset 16
    const __m256 v_all = _mm256_add_ps(v02, v13);           // offset 8
    const __m128 c     = _mm_add_ps(_mm256_castps256_ps128(v_all),
                                    _mm256_extractf128_ps(v_all, 1)); // offset 4
    const __m128 d     = _mm_add_ps(c, _mm_shuffle_ps(c, c, _MM_SHUFFLE(1, 0, 3, 2))); // offset 2
    const __m128 e     = _mm_add_ps(d, _mm_shuffle_ps(d, d, _MM_SHUFFLE(2, 3, 0, 1))); // offset 1
    return _mm_cvtss_f32(e);
}

// High-throughput AVX2+FMA RDNA4 VDR2 IQ3_S x Q8_1 kernel.
// 0-ULP bitwise identical to moe_cpu_vec_dot_iq3_s_q8_1_rdna4_vdr2_scalar and gfx1201 GPU.
MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_vec_dot_iq3_s_q8_1_rdna4_vdr2_avx2(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    const __m256i sign_shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask  = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i ones16    = _mm256_set1_epi16(1);

    __m256 acc_g[4] = {
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    };

    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint8_t * xp = xb + (size_t) kbx * sizeof(moe_cpu_block_iq3_s);
        const uint8_t * yp = yb + (size_t) kbx * 8u * sizeof(moe_cpu_block_q8_1);
        if (kbx + 2 < nb) {
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_iq3_s)), _MM_HINT_T0);
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_iq3_s) + 64), _MM_HINT_T0);
        }
        const float     dw     = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const uint8_t * qs     = xp + 2;
        const uint8_t * qh     = xp + 66;
        const uint8_t * signs  = xp + 74;
        const uint8_t * scales = xp + 106;

        alignas(32) float   d8s[8];
        alignas(32) int32_t vals[8];
        for (int s = 0; s < 8; ++s) {
            const uint8_t * qsg = qs + 8 * s;
            const uint32_t  qhg = (uint32_t) qh[s];
            const uint32_t  g0  = moe_cpu_iq3s_grid[(uint32_t) qsg[0] | ((qhg << 8) & 0x100u)];
            const uint32_t  g1  = moe_cpu_iq3s_grid[(uint32_t) qsg[1] | ((qhg << 7) & 0x100u)];
            const uint32_t  g2  = moe_cpu_iq3s_grid[(uint32_t) qsg[2] | ((qhg << 6) & 0x100u)];
            const uint32_t  g3  = moe_cpu_iq3s_grid[(uint32_t) qsg[3] | ((qhg << 5) & 0x100u)];
            const uint32_t  g4  = moe_cpu_iq3s_grid[(uint32_t) qsg[4] | ((qhg << 4) & 0x100u)];
            const uint32_t  g5  = moe_cpu_iq3s_grid[(uint32_t) qsg[5] | ((qhg << 3) & 0x100u)];
            const uint32_t  g6  = moe_cpu_iq3s_grid[(uint32_t) qsg[6] | ((qhg << 2) & 0x100u)];
            const uint32_t  g7  = moe_cpu_iq3s_grid[(uint32_t) qsg[7] | ((qhg << 1) & 0x100u)];
            const __m256i   gv  = _mm256_setr_epi32((int) g0, (int) g1, (int) g2, (int) g3,
                                                    (int) g4, (int) g5, (int) g6, (int) g7);

            const uint32_t s32      = moe_cpu_ld32(signs + 4 * s);
            const __m256i  sb       = _mm256_shuffle_epi8(_mm256_set1_epi32((int) s32), sign_shuf);
            const __m256i  neg_mask = _mm256_cmpeq_epi8(_mm256_and_si256(sb, bit_mask), bit_mask);
            const __m256i  g_pos    = _mm256_andnot_si256(neg_mask, gv);
            const __m256i  g_neg    = _mm256_and_si256(neg_mask, gv);

            const uint8_t * ypg = yp + (size_t) s * sizeof(moe_cpu_block_q8_1);
            d8s[s]              = moe_cpu_f16_to_f32(moe_cpu_ld16(ypg));
            const __m256i   yv  = _mm256_loadu_si256((const __m256i *) (ypg + 4));

            const __m256i p16  = _mm256_sub_epi16(_mm256_maddubs_epi16(g_pos, yv),
                                                  _mm256_maddubs_epi16(g_neg, yv));
            const int32_t sumi = moe_cpu_hsum_epi32_256(_mm256_madd_epi16(p16, ones16));
            const int32_t ls   = 1 + 2 * (int32_t) ((scales[s >> 1] >> ((s & 1) * 4)) & 0x0Fu);
            vals[s]            = sumi * ls;
        }

        const __m256 v_d   = _mm256_mul_ps(_mm256_set1_ps(dw), _mm256_load_ps(d8s));
        const __m256 v_val = _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *) vals));
        acc_g[kbx & 3]     = _mm256_fmadd_ps(v_d, v_val, acc_g[kbx & 3]);
    }

    return moe_cpu_iq_rdna4_butterfly_32_avx2(acc_g);
}

// High-throughput AVX2+FMA RDNA4 VDR2 IQ2_S x Q8_1 kernel.
// 0-ULP bitwise identical to moe_cpu_vec_dot_iq2_s_q8_1_rdna4_vdr2_scalar and gfx1201 GPU.
MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_vec_dot_iq2_s_q8_1_rdna4_vdr2_avx2(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    const __m256i sign_shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask  = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i ones16    = _mm256_set1_epi16(1);

    __m256 acc_g[4] = {
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    };

    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint8_t * xp = xb + (size_t) kbx * sizeof(moe_cpu_block_iq2_s);
        const uint8_t * yp = yb + (size_t) kbx * 8u * sizeof(moe_cpu_block_q8_1);
        if (kbx + 2 < nb) {
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_iq2_s)), _MM_HINT_T0);
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_iq2_s) + 64), _MM_HINT_T0);
        }
        const float     dw     = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const uint8_t * qs     = xp + 2;
        const uint8_t * signs  = xp + 34;
        const uint8_t * qh     = xp + 66;
        const uint8_t * scales = xp + 74;

        alignas(32) float   d8s[8];
        alignas(32) int32_t vals[8];
        for (int s = 0; s < 8; ++s) {
            const uint8_t * qsg = qs + 4 * s;
            const uint32_t  qhg = (uint32_t) qh[s];
            const uint64_t  g0  = moe_cpu_iq2s_grid[(uint32_t) qsg[0] | ((qhg << 8) & 0x300u)];
            const uint64_t  g1  = moe_cpu_iq2s_grid[(uint32_t) qsg[1] | ((qhg << 6) & 0x300u)];
            const uint64_t  g2  = moe_cpu_iq2s_grid[(uint32_t) qsg[2] | ((qhg << 4) & 0x300u)];
            const uint64_t  g3  = moe_cpu_iq2s_grid[(uint32_t) qsg[3] | ((qhg << 2) & 0x300u)];
            const __m256i   gv  = _mm256_set_epi64x((long long) g3, (long long) g2,
                                                    (long long) g1, (long long) g0);

            const uint32_t s32      = moe_cpu_ld32(signs + 4 * s);
            const __m256i  sb       = _mm256_shuffle_epi8(_mm256_set1_epi32((int) s32), sign_shuf);
            const __m256i  neg_mask = _mm256_cmpeq_epi8(_mm256_and_si256(sb, bit_mask), bit_mask);
            const __m256i  g_pos    = _mm256_andnot_si256(neg_mask, gv);
            const __m256i  g_neg    = _mm256_and_si256(neg_mask, gv);

            const uint8_t * ypg = yp + (size_t) s * sizeof(moe_cpu_block_q8_1);
            d8s[s]              = moe_cpu_f16_to_f32(moe_cpu_ld16(ypg));
            const __m256i   yv  = _mm256_loadu_si256((const __m256i *) (ypg + 4));

            const __m256i p16   = _mm256_sub_epi16(_mm256_maddubs_epi16(g_pos, yv),
                                                   _mm256_maddubs_epi16(g_neg, yv));
            const __m256i p32   = _mm256_madd_epi16(p16, ones16);
            const int32_t sumi0 = moe_cpu_hsum_epi32_128(_mm256_castsi256_si128(p32));
            const int32_t sumi1 = moe_cpu_hsum_epi32_128(_mm256_extracti128_si256(p32, 1));
            const int32_t ls0   = (int32_t) (scales[s] & 0x0Fu);
            const int32_t ls1   = (int32_t) (scales[s] >> 4);
            vals[s]             = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
        }

        const __m256 v_d   = _mm256_mul_ps(_mm256_set1_ps(dw), _mm256_load_ps(d8s));
        const __m256 v_val = _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *) vals));
        acc_g[kbx & 3]     = _mm256_fmadd_ps(v_d, v_val, acc_g[kbx & 3]);
    }

    return moe_cpu_iq_rdna4_butterfly_32_avx2(acc_g);
}

#endif  // MOE_CPU_POOL_COMPILED_AVX2

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

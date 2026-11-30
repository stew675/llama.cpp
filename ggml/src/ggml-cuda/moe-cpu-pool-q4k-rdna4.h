#pragma once

// Exact RDNA4 (gfx1201) VDR4 Q4_K x Q8_1 CPU vec-dot kernels (AVX2+FMA and portable scalar).
//
// Matches ggml-cuda vecdotq.cuh::vec_dot_q4_K_q8_1_vdr4 + vec_dot_q4_K_q8_1_impl_vmmq4 +
// mmvq-moe.cu (n_groups=4 item-split) + common-reduce.cuh (GGML_CUDA_DPP_XOR / __shfl_xor
// 16 -> 8 -> 4 -> 2 -> 1 butterfly reduction) bit-for-bit (0 ULP):
//   - 8 sublanes per 256-element superblock (s = 0..7; g = s/2, h = s&1)
//   - Per sublane, 4 iterations of 8-element exact int32 dot1/dot2 scaled by 6-bit sc/m,
//     accumulated via two explicit FMAs into sumf_d / sumf_m
//   - Per-sublane final scaling: fmaf(dw, sumf_d, -(dminw * sumf_m))
//   - 4-group K-block accumulation (kbx mod 4) without FP contraction
//   - 16 -> 8 -> 4 -> 2 -> 1 butterfly sum across groups and sublanes
//
// Scope guard: selected ONLY when the runtime HIP device is RDNA4 wave32 and build flags match
// default VDR4 + 16->8->4->2->1 reduction (neither GGML_HIP_RDNA4_Q4K_MOE_VDR4 nor
// GGML_CUDA_WARP_REDUCE_UPSTREAM). Other quant types and other GPU architectures keep the
// original CPU kernels unchanged.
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

// Portable scalar reference for RDNA4 VDR4 Q4_K x Q8_1 (0-ULP matched by AVX2+FMA below).
// Relies on moe_cpu_block_q4_K, moe_cpu_block_q8_1, moe_cpu_f16_to_f32, moe_cpu_ld16, moe_cpu_ld32
// being declared prior to including this header (as in moe-cpu-pool-kernels.h).
static inline int32_t moe_cpu_q4k_rdna4_dot4_u8s8(uint32_t a, uint32_t b, int32_t c) noexcept {
    int32_t s = c;
    for (int j = 0; j < 4; ++j) {
        const int32_t ai = (int32_t) ((a >> (8 * j)) & 0xFFu);
        const int8_t  bi = (int8_t)  ((b >> (8 * j)) & 0xFFu);
        s += ai * (int32_t) bi;
    }
    return s;
}

static inline float moe_cpu_vec_dot_q4_K_q8_1_rdna4_vdr4_scalar(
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
        const uint8_t * xp     = xb + (size_t) kbx * sizeof(moe_cpu_block_q4_K);
        const uint8_t * yp     = yb + (size_t) kbx * 8u * sizeof(moe_cpu_block_q8_1);
        const float     dw     = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const float     dminw  = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 2));
        const uint8_t * sc_raw = xp + 4;
        const uint8_t * qs     = xp + 16;

        uint8_t sc[8];
        uint8_t m[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = sc_raw[j] & 63u;
            m[j]      = sc_raw[j + 4] & 63u;
            sc[j + 4] = (uint8_t) ((sc_raw[j + 8] & 0x0Fu) | ((sc_raw[j] >> 6) << 4));
            m[j + 4]  = (uint8_t) ((sc_raw[j + 8] >> 4) | ((sc_raw[j + 4] >> 6) << 4));
        }

        float * grp = acc_g[kbx & 3];
        for (int g = 0; g < 4; ++g) {
            const uint8_t * yp0  = yp + (size_t) (2 * g + 0) * sizeof(moe_cpu_block_q8_1);
            const uint8_t * yp1  = yp + (size_t) (2 * g + 1) * sizeof(moe_cpu_block_q8_1);
            const float     d8_0 = moe_cpu_f16_to_f32(moe_cpu_ld16(yp0));
            const float     d8_1 = moe_cpu_f16_to_f32(moe_cpu_ld16(yp1));
            const uint8_t * y0   = yp0 + 4;
            const uint8_t * y1   = yp1 + 4;
            const int32_t   sc0  = (int32_t) sc[2 * g + 0];
            const int32_t   sc1  = (int32_t) sc[2 * g + 1];
            const int32_t   m0   = (int32_t) m[2 * g + 0];
            const int32_t   m1   = (int32_t) m[2 * g + 1];

            for (int h = 0; h < 2; ++h) {
                const uint8_t * q4p = qs + 32 * g + 8 * h;
                const uint32_t  v0  = moe_cpu_ld32(q4p + 0);
                const uint32_t  v1  = moe_cpu_ld32(q4p + 16);
                const uint32_t  v2  = moe_cpu_ld32(q4p + 4);
                const uint32_t  v3  = moe_cpu_ld32(q4p + 20);

                const uint32_t u0 = moe_cpu_ld32(y0 + 8 * h + 0);
                const uint32_t u1 = moe_cpu_ld32(y0 + 8 * h + 16);
                const uint32_t u2 = moe_cpu_ld32(y1 + 8 * h + 0);
                const uint32_t u3 = moe_cpu_ld32(y1 + 8 * h + 16);
                const uint32_t u4 = moe_cpu_ld32(y0 + 8 * h + 4);
                const uint32_t u5 = moe_cpu_ld32(y0 + 8 * h + 20);
                const uint32_t u6 = moe_cpu_ld32(y1 + 8 * h + 4);
                const uint32_t u7 = moe_cpu_ld32(y1 + 8 * h + 20);

                float sumf_d = 0.0f;
                float sumf_m = 0.0f;

                // i = 0
                {
                    const int32_t dot1 = moe_cpu_q4k_rdna4_dot4_u8s8(v1 & 0x0F0F0F0Fu, u1,
                                         moe_cpu_q4k_rdna4_dot4_u8s8(v0 & 0x0F0F0F0Fu, u0, 0));
                    const int32_t dot2 = moe_cpu_q4k_rdna4_dot4_u8s8(0x01010101u, u1,
                                         moe_cpu_q4k_rdna4_dot4_u8s8(0x01010101u, u0, 0));
                    sumf_d = std::fmaf(d8_0, (float) (dot1 * sc0), sumf_d);
                    sumf_m = std::fmaf(d8_0, (float) (dot2 * m0),  sumf_m);
                }
                // i = 1
                {
                    const int32_t dot1 = moe_cpu_q4k_rdna4_dot4_u8s8((v1 >> 4) & 0x0F0F0F0Fu, u3,
                                         moe_cpu_q4k_rdna4_dot4_u8s8((v0 >> 4) & 0x0F0F0F0Fu, u2, 0));
                    const int32_t dot2 = moe_cpu_q4k_rdna4_dot4_u8s8(0x01010101u, u3,
                                         moe_cpu_q4k_rdna4_dot4_u8s8(0x01010101u, u2, 0));
                    sumf_d = std::fmaf(d8_1, (float) (dot1 * sc1), sumf_d);
                    sumf_m = std::fmaf(d8_1, (float) (dot2 * m1),  sumf_m);
                }
                // i = 2
                {
                    const int32_t dot1 = moe_cpu_q4k_rdna4_dot4_u8s8(v3 & 0x0F0F0F0Fu, u5,
                                         moe_cpu_q4k_rdna4_dot4_u8s8(v2 & 0x0F0F0F0Fu, u4, 0));
                    const int32_t dot2 = moe_cpu_q4k_rdna4_dot4_u8s8(0x01010101u, u5,
                                         moe_cpu_q4k_rdna4_dot4_u8s8(0x01010101u, u4, 0));
                    sumf_d = std::fmaf(d8_0, (float) (dot1 * sc0), sumf_d);
                    sumf_m = std::fmaf(d8_0, (float) (dot2 * m0),  sumf_m);
                }
                // i = 3
                {
                    const int32_t dot1 = moe_cpu_q4k_rdna4_dot4_u8s8((v3 >> 4) & 0x0F0F0F0Fu, u7,
                                         moe_cpu_q4k_rdna4_dot4_u8s8((v2 >> 4) & 0x0F0F0F0Fu, u6, 0));
                    const int32_t dot2 = moe_cpu_q4k_rdna4_dot4_u8s8(0x01010101u, u7,
                                         moe_cpu_q4k_rdna4_dot4_u8s8(0x01010101u, u6, 0));
                    sumf_d = std::fmaf(d8_1, (float) (dot1 * sc1), sumf_d);
                    sumf_m = std::fmaf(d8_1, (float) (dot2 * m1),  sumf_m);
                }

                const float sub = std::fmaf(dw, sumf_d, -(dminw * sumf_m));
                grp[2 * g + h] = grp[2 * g + h] + sub;
            }
        }
    }

    // Butterfly reduction: 16 -> 8 -> 4 -> 2 -> 1 (matches GGML_CUDA_DPP_XOR / __shfl_xor).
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

#if MOE_CPU_POOL_COMPILED_AVX2

// High-throughput 8-wide AVX2+FMA RDNA4 VDR4 Q4_K x Q8_1 kernel.
// Eliminates all 16 scalar horizontal reductions per superblock by folding the 256-bit
// int32 dot vector into a 128-bit vector [s0_i0, s0_i2, s1_i0, s1_i2] directly matching the
// two VDR4 sublanes per 64-element pair, then running 4-wide FMA and 8-wide final fmsub/add.
// 0-ULP bitwise identical to moe_cpu_vec_dot_q4_K_q8_1_rdna4_vdr4_scalar and gfx1201 GPU.
MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_vec_dot_q4_K_q8_1_rdna4_vdr4_avx2(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    const __m256i lowmask = _mm256_set1_epi8(0x0F);
    const __m256i ones8   = _mm256_set1_epi8(1);
    const __m256i ones16  = _mm256_set1_epi16(1);

    __m256 acc_g[4] = {
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    };

    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint8_t * xp = xb + (size_t) kbx * sizeof(moe_cpu_block_q4_K);
        const uint8_t * yp = yb + (size_t) kbx * 8u * sizeof(moe_cpu_block_q8_1);
        if (kbx + 2 < nb) {
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_q4_K)), _MM_HINT_T0);
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_q4_K) + 64), _MM_HINT_T0);
        }

        const float     dw     = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const float     dminw  = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 2));
        const uint8_t * sc_raw = xp + 4;
        const uint8_t * qs     = xp + 16;

        uint8_t sc[8];
        uint8_t m[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = sc_raw[j] & 63u;
            m[j]      = sc_raw[j + 4] & 63u;
            sc[j + 4] = (uint8_t) ((sc_raw[j + 8] & 0x0Fu) | ((sc_raw[j] >> 6) << 4));
            m[j + 4]  = (uint8_t) ((sc_raw[j + 8] >> 4) | ((sc_raw[j + 4] >> 6) << 4));
        }

        // For each pair g in 0..3, acc_dm[g] holds:
        //   [sumf_d(sublane 2g), sumf_d(sublane 2g+1), sumf_m(sublane 2g), sumf_m(sublane 2g+1)]
        __m128 acc_dm[4];
        for (int g = 0; g < 4; ++g) {
            const __m256i q  = _mm256_loadu_si256((const __m256i *) (qs + 32 * g));
            const __m256i w0 = _mm256_and_si256(q, lowmask);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);

            const uint8_t * yp0  = yp + (size_t) (2 * g + 0) * sizeof(moe_cpu_block_q8_1);
            const uint8_t * yp1  = yp + (size_t) (2 * g + 1) * sizeof(moe_cpu_block_q8_1);
            const __m128    d8_0 = _mm_set1_ps(moe_cpu_f16_to_f32(moe_cpu_ld16(yp0)));
            const __m128    d8_1 = _mm_set1_ps(moe_cpu_f16_to_f32(moe_cpu_ld16(yp1)));

            const __m256i y0 = _mm256_loadu_si256((const __m256i *) (yp0 + 4));
            const __m256i y1 = _mm256_loadu_si256((const __m256i *) (yp1 + 4));

            // Each 256-bit madd_epi16 produces 8 int32s: [d0, d1, d2, d3, d4, d5, d6, d7].
            // Folding lo128 + hi128 yields [d0+d4, d1+d5, d2+d6, d3+d7] = [h0_i0, h0_i2, h1_i0, h1_i2].
            const __m256i p1_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0,    y0), ones16);
            const __m256i p2_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y0), ones16);
            const __m256i p1_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1,    y1), ones16);
            const __m256i p2_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y1), ones16);

            const __m128i s1_0 = _mm_add_epi32(_mm256_castsi256_si128(p1_0), _mm256_extracti128_si256(p1_0, 1));
            const __m128i s2_0 = _mm_add_epi32(_mm256_castsi256_si128(p2_0), _mm256_extracti128_si256(p2_0, 1));
            const __m128i s1_1 = _mm_add_epi32(_mm256_castsi256_si128(p1_1), _mm256_extracti128_si256(p1_1, 1));
            const __m128i s2_1 = _mm_add_epi32(_mm256_castsi256_si128(p2_1), _mm256_extracti128_si256(p2_1, 1));

            // Pack [dot1(h0), dot1(h1), dot2(h0), dot2(h1)] for i=0,1,2,3 using 1 shuffle each.
            const __m128i v_i0 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(s1_0), _mm_castsi128_ps(s2_0), _MM_SHUFFLE(2, 0, 2, 0)));
            const __m128i v_i2 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(s1_0), _mm_castsi128_ps(s2_0), _MM_SHUFFLE(3, 1, 3, 1)));
            const __m128i v_i1 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(s1_1), _mm_castsi128_ps(s2_1), _MM_SHUFFLE(2, 0, 2, 0)));
            const __m128i v_i3 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(s1_1), _mm_castsi128_ps(s2_1), _MM_SHUFFLE(3, 1, 3, 1)));

            const int32_t sc0 = (int32_t) sc[2 * g + 0];
            const int32_t sc1 = (int32_t) sc[2 * g + 1];
            const int32_t m0  = (int32_t) m[2 * g + 0];
            const int32_t m1  = (int32_t) m[2 * g + 1];
            const __m128i scm0 = _mm_setr_epi32(sc0, sc0, m0, m0);
            const __m128i scm1 = _mm_setr_epi32(sc1, sc1, m1, m1);

            __m128 dm = _mm_setzero_ps();
            dm = _mm_fmadd_ps(d8_0, _mm_cvtepi32_ps(_mm_mullo_epi32(v_i0, scm0)), dm);
            dm = _mm_fmadd_ps(d8_1, _mm_cvtepi32_ps(_mm_mullo_epi32(v_i1, scm1)), dm);
            dm = _mm_fmadd_ps(d8_0, _mm_cvtepi32_ps(_mm_mullo_epi32(v_i2, scm0)), dm);
            dm = _mm_fmadd_ps(d8_1, _mm_cvtepi32_ps(_mm_mullo_epi32(v_i3, scm1)), dm);
            acc_dm[g] = dm;
        }

        // Assemble 8-wide sumf_d[0..7] and sumf_m[0..7].
        const __m128 sd_lo = _mm_movelh_ps(acc_dm[0], acc_dm[1]);
        const __m128 sd_hi = _mm_movelh_ps(acc_dm[2], acc_dm[3]);
        const __m128 sm_lo = _mm_movehl_ps(acc_dm[1], acc_dm[0]);
        const __m128 sm_hi = _mm_movehl_ps(acc_dm[3], acc_dm[2]);

        const __m256 sumf_d_8 = _mm256_insertf128_ps(_mm256_castps128_ps256(sd_lo), sd_hi, 1);
        const __m256 sumf_m_8 = _mm256_insertf128_ps(_mm256_castps128_ps256(sm_lo), sm_hi, 1);

        // Per-sublane final scaling: fmaf(dw, sumf_d, -(dminw * sumf_m)) == fmsub(dw, sumf_d, dminw * sumf_m).
        const __m256 dmin_m = _mm256_mul_ps(_mm256_set1_ps(dminw), sumf_m_8);
        const __m256 v_kbx  = _mm256_fmsub_ps(_mm256_set1_ps(dw), sumf_d_8, dmin_m);

        acc_g[kbx & 3] = _mm256_add_ps(acc_g[kbx & 3], v_kbx);
    }

    // Butterfly reduction: 16 -> 8 -> 4 -> 2 -> 1.
    const __m256 v02   = _mm256_add_ps(acc_g[0], acc_g[2]); // offset 16
    const __m256 v13   = _mm256_add_ps(acc_g[1], acc_g[3]); // offset 16
    const __m256 v_all = _mm256_add_ps(v02, v13);           // offset 8
    const __m128 c     = _mm_add_ps(_mm256_castps256_ps128(v_all),
                                    _mm256_extractf128_ps(v_all, 1)); // offset 4
    const __m128 d     = _mm_add_ps(c, _mm_shuffle_ps(c, c, _MM_SHUFFLE(1, 0, 3, 2))); // offset 2
    const __m128 e     = _mm_add_ps(d, _mm_shuffle_ps(d, d, _MM_SHUFFLE(2, 3, 0, 1))); // offset 1
    return _mm_cvtss_f32(e);
}

#endif  // MOE_CPU_POOL_COMPILED_AVX2

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

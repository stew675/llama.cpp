// Model-free Release-active unit, exactness, and concurrency test suite for
// Phase 1 Pageable-RAM AVX2/AVX-512 CPU-Miss Expert Pool:
//   - ggml/src/ggml-cuda/moe-cpu-pool-plan.h
//   - ggml/src/ggml-cuda/moe-cpu-pool-kernels.h
//
// Zero GPU/HIP runtime required. Uses Release-active CHECK() macros (never plain assert())
// and includes an explicit negative falsification mode (--falsify or TEST_MOE_CPU_POOL_FALSIFY=1)
// that must exit non-zero (RC=1) under -DNDEBUG.

// Simulate ROCm vendors/hip.h host pass (__CUDA_ARCH__ 1300 + __HIP_PLATFORM_AMD__ without
// __HIP_DEVICE_COMPILE__ or GGML_IS_DEVICE_COMPILE) so the AVX2 host-pass guard is tested live.
#ifndef __CUDA_ARCH__
#  define __CUDA_ARCH__ 1300
#  define TEST_MOE_CPU_POOL_UNDEF_CUDA_ARCH 1
#endif
#ifndef __HIP_PLATFORM_AMD__
#  define __HIP_PLATFORM_AMD__ 1
#  define TEST_MOE_CPU_POOL_UNDEF_HIP_AMD 1
#endif
#include "../ggml/src/ggml-cuda/moe-cpu-pool-plan.h"
#include "../ggml/src/ggml-cuda/moe-cpu-pool-kernels.h"
#ifdef TEST_MOE_CPU_POOL_UNDEF_CUDA_ARCH
#  undef __CUDA_ARCH__
#  undef TEST_MOE_CPU_POOL_UNDEF_CUDA_ARCH
#endif
#ifdef TEST_MOE_CPU_POOL_UNDEF_HIP_AMD
#  undef __HIP_PLATFORM_AMD__
#  undef TEST_MOE_CPU_POOL_UNDEF_HIP_AMD
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(MOE_CPU_POOL_FORCE_SCALAR) && \
    (defined(__clang__) || defined(__GNUC__) || defined(__AVX2__))
static_assert(MOE_CPU_POOL_COMPILED_AVX2 == 1,
              "HIP host-pass simulation (__CUDA_ARCH__=1300 + __HIP_PLATFORM_AMD__=1) must compile AVX2+FMA");
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

static bool read_env_flag(const char * name) {
#if defined(_MSC_VER)
    char * buf = nullptr;
    size_t len = 0;
    bool on = false;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        on = (std::atoi(buf) != 0);
        std::free(buf);
    }
    return on;
#else
    const char * v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
#endif
}

// Release-active assertion macro (compiles and executes identically under -DNDEBUG).
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static uint32_t float_to_u32(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static uint32_t float_ulp_diff(float a, float b) noexcept {
    if (a == b) {
        return 0u;
    }
    if (std::isnan(a) || std::isnan(b)) {
        return 0xFFFFFFFFu;
    }
    int32_t ia = (int32_t) float_to_u32(a);
    int32_t ib = (int32_t) float_to_u32(b);
    if (ia < 0) {
        ia = (int32_t) (0x80000000u - (uint32_t) ia);
    }
    if (ib < 0) {
        ib = (int32_t) (0x80000000u - (uint32_t) ib);
    }
    const int64_t d = (int64_t) ia - (int64_t) ib;
    return (uint32_t) (d < 0 ? -d : d);
}

// IEEE-754 binary32 -> binary16 encoder (round-to-nearest-even) for generating test blocks.
static uint16_t f32_to_f16(float f) noexcept {
    const uint32_t bits = float_to_u32(f);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = (int32_t) ((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 128) {
        return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return (uint16_t) (sign | 0x7C00u);
    }
    if (exp >= -14) {
        const uint32_t he = (uint32_t) (exp + 15);
        const uint32_t hm = mant >> 13;
        const uint32_t r  = mant & 0x1FFFu;
        uint32_t out = sign | (he << 10) | hm;
        if (r > 0x1000u || (r == 0x1000u && (hm & 1u))) {
            ++out;
        }
        return (uint16_t) out;
    }
    if (exp >= -24) {
        const uint32_t shift = (uint32_t) (-14 - exp);
        const uint32_t m     = (0x00800000u | mant) >> (shift + 13);
        return (uint16_t) (sign | m);
    }
    return (uint16_t) sign;
}

// =================================================================================================
// Standalone Exact GPU vecdotq.cuh Reference Mirror (RDNA4 gfx1201 mul_mat_vec_q_moe)
// =================================================================================================

static int32_t ref_dp4a_s8(uint32_t a, uint32_t b, int32_t c) noexcept {
    int32_t acc = c;
    for (int k = 0; k < 4; ++k) {
        const int8_t va = (int8_t) ((a >> (8 * k)) & 0xFFu);
        const int8_t vb = (int8_t) ((b >> (8 * k)) & 0xFFu);
        acc += (int32_t) va * (int32_t) vb;
    }
    return acc;
}

static uint32_t ref_ld32(const void * p, int word_idx) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, (const uint8_t *) p + (size_t) word_idx * 4u, 4u);
    return v;
}

static float ref_warp_reduce_sum_32(float lanes[32]) noexcept {
    float cur[32];
    for (int i = 0; i < 32; ++i) {
        cur[i] = lanes[i];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float next[32];
        for (int i = 0; i < 32; ++i) {
            next[i] = cur[i] + cur[i ^ offset];
        }
        for (int i = 0; i < 32; ++i) {
            cur[i] = next[i];
        }
    }
    return cur[0];
}

// Exact mirror of vecdotq.cuh vec_dot_q8_0_q8_1_moe (VDR=4, QI=8, qi/vdr=2, n_groups=16) + warp_reduce_sum.
static float gpu_ref_q8_0_q8_1(const moe_cpu_block_q8_0 * bx, const moe_cpu_block_q8_1 * by, int nb) noexcept {
    float lane_tmp[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int kqs = 4 * (lane % 2);
        const int grp = lane / 2;
        float acc = 0.0f;
        for (int kbx = grp; kbx < nb; kbx += 16) {
            int32_t sumi = 0;
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = ref_ld32(bx[kbx].qs, kqs + i);
                const uint32_t u = ref_ld32(by[kbx].qs, kqs + i);
                sumi = ref_dp4a_s8(v, u, sumi);
            }
            const float d0 = moe_cpu_f16_to_f32(bx[kbx].d);
            const float d1 = moe_cpu_f16_to_f32(by[kbx].d);
            acc += (d0 * d1) * (float) sumi;
        }
        lane_tmp[lane] = acc;
    }
    return ref_warp_reduce_sum_32(lane_tmp);
}

// Exact mirror of vecdotq.cuh vec_dot_q4_K_q8_1_vdr4 (VDR=4, QI=32, qi/vdr=8, n_groups=4) + warp_reduce_sum.
static float gpu_ref_q4_K_q8_1(const moe_cpu_block_q4_K * bx, const moe_cpu_block_q8_1 * by, int nb) noexcept {
    float lane_tmp[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int iqs = 4 * (lane % 8);
        const int grp = lane / 8;
        float acc = 0.0f;
        for (int kbx = grp; kbx < nb; kbx += 4) {
            const moe_cpu_block_q4_K * bq4 = bx + kbx;
            const moe_cpu_block_q8_1 * bq8 = by + kbx * 8;
            const int bq8_offset = 2 * ((iqs / 2) / 4);
            const int i8         = (iqs / 2) % 4;
            const uint8_t * q4p  = bq4->qs + 16 * bq8_offset + 4 * i8;
            const uint32_t v[4]  = { ref_ld32(q4p, 0), ref_ld32(q4p, 4), ref_ld32(q4p, 1), ref_ld32(q4p, 5) };

            uint16_t scales16[6];
            std::memcpy(scales16, bq4->scales, 12);
            uint16_t aux[2];
            const int j = bq8_offset / 2;
            if (j < 2) {
                aux[0] = (uint16_t) (scales16[j + 0] & 0x3F3Fu);
                aux[1] = (uint16_t) (scales16[j + 2] & 0x3F3Fu);
            } else {
                aux[0] = (uint16_t) (((scales16[j + 2] >> 0) & 0x0F0Fu) | ((scales16[j - 2] & 0xC0C0u) >> 2));
                aux[1] = (uint16_t) (((scales16[j + 2] >> 4) & 0x0F0Fu) | ((scales16[j - 0] & 0xC0C0u) >> 2));
            }
            const uint8_t sc[2] = { (uint8_t) (aux[0] & 0xFFu), (uint8_t) (aux[0] >> 8) };
            const uint8_t m[2]  = { (uint8_t) (aux[1] & 0xFFu), (uint8_t) (aux[1] >> 8) };
            const float d8[2]   = { moe_cpu_f16_to_f32(bq8[bq8_offset + 0].d),
                                    moe_cpu_f16_to_f32(bq8[bq8_offset + 1].d) };

            uint32_t u[8];
            for (int i = 0; i < 4; ++i) {
                const moe_cpu_block_q8_1 * bq8i = bq8 + bq8_offset + (i & 1);
                u[2 * i + 0] = ref_ld32(bq8i->qs, i8 + (i >> 1) + 0);
                u[2 * i + 1] = ref_ld32(bq8i->qs, i8 + (i >> 1) + 4);
            }
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0i  = (v[2 * (i >> 1)]     >> (4 * (i & 1))) & 0x0F0F0F0Fu;
                const uint32_t v1i  = (v[2 * (i >> 1) + 1] >> (4 * (i & 1))) & 0x0F0F0F0Fu;
                const int32_t  dot1 = ref_dp4a_s8(v1i, u[2 * i + 1], ref_dp4a_s8(v0i, u[2 * i + 0], 0));
                const int32_t  dot2 = ref_dp4a_s8(0x01010101u, u[2 * i + 1], ref_dp4a_s8(0x01010101u, u[2 * i + 0], 0));
                sumf_d = std::fmaf(d8[i & 1], (float) (dot1 * (int32_t) sc[i & 1]), sumf_d);
                sumf_m = std::fmaf(d8[i & 1], (float) (dot2 * (int32_t) m[i & 1]),  sumf_m);
            }
            const float dm_d = moe_cpu_f16_to_f32(bq4->d);
            const float dm_m = moe_cpu_f16_to_f32(bq4->dmin);
            acc += std::fmaf(dm_d, sumf_d, -(dm_m * sumf_m));
        }
        lane_tmp[lane] = acc;
    }
    return ref_warp_reduce_sum_32(lane_tmp);
}

// Exact mirror of vecdotq.cuh vec_dot_q6_K_q8_1_vdr2 (VDR=2, QI=32, qi/vdr=16, n_groups=2) + warp_reduce_sum.
static float gpu_ref_q6_K_q8_1(const moe_cpu_block_q6_K * bx, const moe_cpu_block_q8_1 * by, int nb) noexcept {
    float lane_tmp[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int iqs = 2 * (lane % 16);
        const int grp = lane / 16;
        float acc = 0.0f;
        for (int kbx = grp; kbx < nb; kbx += 2) {
            const moe_cpu_block_q6_K * bq6 = bx + kbx;
            const moe_cpu_block_q8_1 * bq8 = by + kbx * 8;
            const int bq8_offset   = 4 * (iqs / 16) + (iqs % 16) / 8;
            const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
            const int vh_shift     = 2 * ((iqs % 16) / 8);
            const int vh_idx       = 8 * (iqs / 16) + (iqs % 8);
            const int i8           = iqs % 8;

            const uint32_t vl0 = ref_ld32(bq6->ql, iqs);
            const uint32_t vl1 = ref_ld32(bq6->ql, iqs + 1);
            const uint32_t vh0 = ref_ld32(bq6->qh, vh_idx)     >> vh_shift;
            const uint32_t vh1 = ref_ld32(bq6->qh, vh_idx + 1) >> vh_shift;

            const int8_t * scales = bq6->scales + scale_offset;
            const uint32_t u[4] = {
                ref_ld32(bq8[bq8_offset + 0].qs, i8),
                ref_ld32(bq8[bq8_offset + 2].qs, i8),
                ref_ld32(bq8[bq8_offset + 0].qs, i8 + 1),
                ref_ld32(bq8[bq8_offset + 2].qs, i8 + 1),
            };
            const float d8[2] = {
                moe_cpu_f16_to_f32(bq8[bq8_offset + 0].d),
                moe_cpu_f16_to_f32(bq8[bq8_offset + 2].d),
            };

            float sumf = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int32_t  sc  = (int32_t) scales[4 * (i & 1)];
                const uint32_t vl  = (i < 2) ? vl0 : vl1;
                const uint32_t vh  = (i < 2) ? vh0 : vh1;
                const uint32_t vil = (vl >> (4 * (i & 1))) & 0x0F0F0F0Fu;
                const uint32_t vih = ((vh >> (4 * (i & 1))) << 4) & 0x30303030u;
                uint32_t vi = 0;
                for (int b = 0; b < 4; ++b) {
                    const uint8_t raw = (uint8_t) (((vil | vih) >> (8 * b)) & 0xFFu);
                    const int8_t  sv  = (int8_t) ((int) raw - 32);
                    vi |= ((uint32_t) (uint8_t) sv) << (8 * b);
                }
                const int32_t dp = ref_dp4a_s8(vi, u[i], 0);
                sumf = std::fmaf(d8[i & 1], (float) (dp * sc), sumf);
            }
            acc += moe_cpu_f16_to_f32(bq6->d) * sumf;
        }
        lane_tmp[lane] = acc;
    }
    return ref_warp_reduce_sum_32(lane_tmp);
}

static uint32_t ref_apply_ksigns(uint32_t grid4, uint8_t signs4) noexcept {
    uint32_t out = 0;
    for (int b = 0; b < 4; ++b) {
        const int8_t raw = (int8_t) ((grid4 >> (8 * b)) & 0xFFu);
        const int8_t sv  = ((signs4 >> b) & 1u) ? (int8_t) (-raw) : raw;
        out |= ((uint32_t) (uint8_t) sv) << (8 * b);
    }
    return out;
}

// Exact mirror of vecdotq.cuh vec_dot_iq3_s_q8_1 (VDR=2, QI=16, qi/vdr=8, n_groups=4) + warp_reduce_sum.
static float gpu_ref_iq3_s_q8_1(const moe_cpu_block_iq3_s * bx, const moe_cpu_block_q8_1 * by, int nb) noexcept {
    float lane_tmp[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g   = lane % 8;
        const int grp = lane / 8;
        float acc = 0.0f;
        for (int kbx = grp; kbx < nb; kbx += 4) {
            const moe_cpu_block_iq3_s * bq3 = bx + kbx;
            const moe_cpu_block_q8_1  * bq8 = by + kbx * 8 + g;
            const uint32_t  qh    = bq3->qh[g];
            const uint8_t * qsp   = bq3->qs + 8 * g;
            const uint8_t * sgp   = bq3->signs + 4 * g;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx0 = (uint32_t) qsp[2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100u);
                const uint32_t idx1 = (uint32_t) qsp[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100u);
                const uint32_t g0   = moe_cpu_iq3s_grid[idx0];
                const uint32_t g1   = moe_cpu_iq3s_grid[idx1];
                const uint8_t  sg   = sgp[l];
                const uint32_t v0   = ref_apply_ksigns(g0, (uint8_t) (sg & 0x0Fu));
                const uint32_t v1   = ref_apply_ksigns(g1, (uint8_t) (sg >> 4));
                sumi = ref_dp4a_s8(v0, ref_ld32(bq8->qs, 2 * l + 0), sumi);
                sumi = ref_dp4a_s8(v1, ref_ld32(bq8->qs, 2 * l + 1), sumi);
            }
            const int32_t ls = 1 + 2 * (int32_t) ((bq3->scales[g >> 1] >> ((g & 1) * 4)) & 0x0Fu);
            acc += moe_cpu_f16_to_f32(bq3->d) * moe_cpu_f16_to_f32(bq8->d) * (float) (sumi * ls);
        }
        lane_tmp[lane] = acc;
    }
    return ref_warp_reduce_sum_32(lane_tmp);
}

// Exact mirror of vecdotq.cuh vec_dot_iq2_s_q8_1 (VDR=2, QI=16, qi/vdr=8, n_groups=4) + warp_reduce_sum.
static float gpu_ref_iq2_s_q8_1(const moe_cpu_block_iq2_s * bx, const moe_cpu_block_q8_1 * by, int nb) noexcept {
    float lane_tmp[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int g   = lane % 8;
        const int grp = lane / 8;
        float acc = 0.0f;
        for (int kbx = grp; kbx < nb; kbx += 4) {
            const moe_cpu_block_iq2_s * bq2 = bx + kbx;
            const moe_cpu_block_q8_1  * bq8 = by + kbx * 8 + g;
            const uint32_t  qh  = bq2->qh[g];
            const uint8_t * qsp = bq2->qs + 4 * g;
            const uint8_t * sgp = bq2->qs + 32 + 4 * g;
            int32_t sumi0 = 0;
            int32_t sumi1 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = (uint32_t) qsp[l] | ((qh << (8 - 2 * l)) & 0x300u);
                const uint64_t g64 = moe_cpu_iq2s_grid[idx];
                const uint32_t g0  = (uint32_t) (g64 & 0xFFFFFFFFull);
                const uint32_t g1  = (uint32_t) (g64 >> 32);
                const uint8_t  sg  = sgp[l];
                const uint32_t v0  = ref_apply_ksigns(g0, (uint8_t) (sg & 0x0Fu));
                const uint32_t v1  = ref_apply_ksigns(g1, (uint8_t) (sg >> 4));
                int32_t dp = ref_dp4a_s8(v0, ref_ld32(bq8->qs, 2 * l + 0), 0);
                dp         = ref_dp4a_s8(v1, ref_ld32(bq8->qs, 2 * l + 1), dp);
                if (l < 2) {
                    sumi0 += dp;
                } else {
                    sumi1 += dp;
                }
            }
            const int32_t ls0  = (int32_t) (bq2->scales[g] & 0x0Fu);
            const int32_t ls1  = (int32_t) (bq2->scales[g] >> 4);
            const int32_t sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            acc += moe_cpu_f16_to_f32(bq2->d) * moe_cpu_f16_to_f32(bq8->d) * (float) sumi;
        }
        lane_tmp[lane] = acc;
    }
    return ref_warp_reduce_sum_32(lane_tmp);
}

// =================================================================================================
// Test 1: Planner, Kill Switch, Dormancy, Commit Floor, Threads, Calibrator, Partitioner & #629 GLU
// =================================================================================================

static void test_planner_and_calibrator() {
    // Default cores-1 policy capped at max_auto=12 (explicit env still overrides up to 256).
    CHECK(moe_cpu_pool_default_threads(1)  == 1);
    CHECK(moe_cpu_pool_default_threads(2)  == 1);
    CHECK(moe_cpu_pool_default_threads(8)  == 7);
    CHECK(moe_cpu_pool_default_threads(12) == 11);
    CHECK(moe_cpu_pool_default_threads(13) == 12);
    CHECK(moe_cpu_pool_default_threads(16) == 12);
    CHECK(moe_cpu_pool_default_threads(20) == 12);
    CHECK(moe_cpu_pool_default_threads(32) == 12);

    // Env parser: kill switch, auto, force, threads, pcie_frac, min_commit.
    {
        const moe_cpu_pool_config c0 = moe_cpu_pool_parse_config("0", nullptr, nullptr, nullptr, 16);
        CHECK(c0.mode == MOE_CPU_POOL_OFF);
        CHECK(c0.threads == 12);
        CHECK(!c0.pcie_frac_explicit);

        const moe_cpu_pool_config coff = moe_cpu_pool_parse_config("off", "0.35", "16", "4096", 20);
        CHECK(coff.mode == MOE_CPU_POOL_OFF);
        CHECK(coff.threads == 16 && coff.threads_explicit);
        CHECK(coff.pcie_frac_explicit && std::fabs(coff.explicit_pcie_frac - 0.35) < 1e-9);
        CHECK(coff.min_commit_mib == 4096);

        // Default is OFF (opt-in feature); an explicit `auto`/`default` selects AUTO.
        const moe_cpu_pool_config cdef = moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16);
        CHECK(cdef.mode == MOE_CPU_POOL_OFF);
        CHECK(cdef.threads == 12);
        const moe_cpu_pool_config cauto = moe_cpu_pool_parse_config("auto", nullptr, nullptr, nullptr, 16);
        CHECK(cauto.mode == MOE_CPU_POOL_AUTO);
        CHECK(cauto.threads == 12);

        const moe_cpu_pool_config cforce = moe_cpu_pool_parse_config("1", "0.20", "8", nullptr, 16);
        CHECK(cforce.mode == MOE_CPU_POOL_FORCE);
        CHECK(cforce.threads == 8);
        CHECK(cforce.pcie_frac_explicit && std::fabs(cforce.explicit_pcie_frac - 0.20) < 1e-9);

        const moe_cpu_pool_config ccap = moe_cpu_pool_parse_config("1", nullptr, "300", nullptr, 20);
        CHECK(ccap.threads == 256 && ccap.threads_explicit);
    }

    // Activation: dormant at 100%-VRAM / hit_rate >= 99% / kill switch / low commit / unsupported IQ3_S.
    {
        moe_cpu_pool_activation_input in{};
        in.cfg                   = moe_cpu_pool_parse_config("auto", nullptr, nullptr, nullptr, 16);
        in.n_overflow_tables     = 0;
        in.vram_residency_frac   = 1.0;
        in.link_gbs              = 28.3;
        in.commit_headroom_bytes = (int64_t) 16 << 30;
        in.qtype                 = MOE_CPU_QTYPE_Q4_K;
        const auto p100 = moe_cpu_pool_plan_activation(in);
        CHECK(p100.dormant && !p100.enabled && p100.worker_threads == 0);

        // 99.1% VRAM residency -> dormant.
        in.n_overflow_tables   = 4;
        in.vram_residency_frac = 0.991;
        const auto p99 = moe_cpu_pool_plan_activation(in);
        CHECK(p99.dormant && !p99.enabled && p99.worker_threads == 0);

        // Overflow (55% VRAM) but runtime hit_rate >= 99% with >= 1000 samples -> dormant in AUTO.
        in.vram_residency_frac = 0.55;
        in.runtime_hit_rate    = 0.992;
        in.runtime_accesses    = 5000;
        const auto phit = moe_cpu_pool_plan_activation(in);
        CHECK(phit.dormant && !phit.enabled);

        // Same overflow with hit_rate 88% -> ACTIVE!
        in.runtime_hit_rate = 0.88;
        const auto pact = moe_cpu_pool_plan_activation(in);
        CHECK(!pact.dormant && pact.enabled && pact.self_calibrate);
        CHECK(pact.worker_threads == 12);
        CHECK(pact.initial_pcie_frac >= 0.10 && pact.initial_pcie_frac <= 0.95);

        // Exact legacy kill switch: MOE_CPU_MISS_POOL=0 -> dormant even on heavy overflow.
        in.cfg.mode = MOE_CPU_POOL_OFF;
        const auto poff = moe_cpu_pool_plan_activation(in);
        CHECK(poff.dormant && !poff.enabled && poff.worker_threads == 0);
        in.cfg.mode = MOE_CPU_POOL_AUTO;

        // Low pageable-RAM commit headroom (< 2 GiB) -> dormant (no Windows pagefile thrash).
        in.commit_headroom_bytes = (int64_t) 512 << 20;
        const auto pmem = moe_cpu_pool_plan_activation(in);
        CHECK(pmem.dormant && !pmem.enabled);
        in.commit_headroom_bytes = (int64_t) 16 << 30;

        // Phase 2: IQ3_S and IQ2_S are supported and activate cleanly.
        CHECK(moe_cpu_pool_qtype_supported(MOE_CPU_QTYPE_IQ3_S));
        CHECK(moe_cpu_pool_qtype_supported(MOE_CPU_QTYPE_IQ2_S));
        CHECK(moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_IQ3_S, 256) == 110u);
        CHECK(moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_IQ2_S, 256) == 82u);
        in.qtype = MOE_CPU_QTYPE_IQ3_S;
        const auto piq3 = moe_cpu_pool_plan_activation(in);
        CHECK(!piq3.dormant && piq3.enabled);
        in.qtype = MOE_CPU_QTYPE_IQ2_S;
        const auto piq2 = moe_cpu_pool_plan_activation(in);
        CHECK(!piq2.dormant && piq2.enabled);

        // Unsupported quant -> dormant.
        in.qtype = MOE_CPU_QTYPE_UNSUPPORTED;
        const auto piq = moe_cpu_pool_plan_activation(in);
        CHECK(piq.dormant && !piq.enabled);
    }

    // Dynamic pcie_frac calibrator (multi-GPU per-device isolation).
    {
        moe_cpu_pool_calibrator cal_dev0;
        moe_cpu_pool_calibrator cal_dev1;

        moe_cpu_pool_activation_input in{};
        in.cfg                 = moe_cpu_pool_parse_config("auto", nullptr, nullptr, nullptr, 16);
        in.n_overflow_tables   = 72;
        in.vram_residency_frac = 0.55;
        in.runtime_hit_rate    = 0.88;
        in.link_gbs            = 28.3;
        in.qtype               = MOE_CPU_QTYPE_Q4_K;
        const auto plan = moe_cpu_pool_plan_activation(in);

        cal_dev0.configure(plan, 28.3, /*force_cpu_on=*/false);
        cal_dev1.configure(plan, 28.3, /*force_cpu_on=*/false);

        // Dev 0: fast CPU pool (~50 GB/s: 2 MB blob in 40 us -> 4 blobs = 8 MB in 160 us) -> hybrid share ~0.25!
        double updated0 = -1.0;
        for (int w = 0; w < 12; ++w) {
            const double u = cal_dev0.observe(/*elapsed_us=*/160.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
            if (u >= 0.0) {
                updated0 = u;
            }
        }
        CHECK(!cal_dev0.dma_won());
        CHECK(cal_dev0.enabled());
        CHECK(cal_dev0.current_pcie_frac() >= 0.15 && cal_dev0.current_pcie_frac() <= 0.35);
        CHECK(cal_dev0.last_cpu_gbs() > 45.0 && cal_dev0.last_cpu_gbs() < 55.0);
        (void) updated0;

        // Dev 1: slow CPU pool (~10 GB/s: 8 MB in 800 us) vs 28.3 GB/s PCIe on narrow batch -> DMA wins (1.0)!
        double updated1 = -1.0;
        for (int w = 0; w < 12; ++w) {
            const double u = cal_dev1.observe(/*elapsed_us=*/800.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
            if (u >= 0.0) {
                updated1 = u;
            }
        }
        CHECK(updated1 == 1.0);
        CHECK(cal_dev1.dma_won());
        CHECK(!cal_dev1.enabled());
        // Dev 0 unaffected by Dev 1 (multi-GPU isolation).
        CHECK(cal_dev0.enabled() && !cal_dev0.dma_won());

        // Reset restores clean dormant state (moe_cache_forget_all parity).
        cal_dev0.reset();
        CHECK(cal_dev0.dormant() && !cal_dev0.enabled() && cal_dev0.updates() == 0);
    }

    // Partitioner, negative-id masking, unsupported quant fallback, and #629 mmvq_glu pair reconciliation.
    {
        const int32_t raw[10]  = {  5, 12, -1, 33, 44, 55, 66, 77, 88, 99 };
        const int32_t vram[10] = {  0, -1, -1,  3, -1, -1, -1,  7, -1, -1 };
        const int32_t cold[10] = { -1, 512, -1, -1, -1, 555, 566, -1, -1, 599 };
        int32_t gpu_rm[10];
        int32_t cpu_id[10];

        // Unsupported quant (IQ3_S) -> 0 CPU misses!
        const auto ru = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_UNSUPPORTED, 0.25, 6, gpu_rm, cpu_id);
        CHECK(ru.n_cpu_misses == 0);
        CHECK(ru.n_vram_hits == 3);
        CHECK(ru.n_neg_ids == 1);
        for (int i = 0; i < 10; ++i) {
            CHECK(cpu_id[i] == -1);
        }

        // Q4_K active with pcie_frac=0.25, max_cpu_jobs=4:
        // Total misses = 6 (indices 1,4,5,6,8,9); 2 have no cold_id (4,8 -> prioritized to CPU!).
        const auto rq = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_Q4_K, 0.25, 4, gpu_rm, cpu_id);
        CHECK(rq.n_vram_hits == 3);
        CHECK(rq.n_neg_ids == 1);
        CHECK(rq.n_cpu_misses == 4);
        CHECK(rq.n_pcie_misses == 2);
        CHECK(!rq.need_gpu_fill);
        CHECK(gpu_rm[2] == -1 && cpu_id[2] == -1);  // negative router id untouched
        CHECK(cpu_id[4] == 44 && gpu_rm[4] == -1);  // non-cold miss prioritized to CPU
        CHECK(cpu_id[8] == 88 && gpu_rm[8] == -1);  // non-cold miss prioritized to CPU
        for (int i = 0; i < 10; ++i) {
            CHECK(!(gpu_rm[i] >= 0 && cpu_id[i] >= 0));  // never double-computed!
        }

        // #629 fused mmvq_glu pair reconciliation: up misses at {4, 8}, gate misses at {1, 8} -> union {1, 4, 8} = 3!
        int32_t up_gpu[10]   = { 0, 11, -1, 3, -1, 555, 566, 7, -1, 599 };
        int32_t up_cpu[10]   = { -1, -1, -1, -1, 44, -1, -1, -1, 88, -1 };
        int32_t gate_gpu[10] = { 0, -1, -1, 3, 24, 555, 566, 7, -1, 599 };
        int32_t gate_cpu[10] = { -1, 12, -1, -1, -1, -1, -1, -1, 88, -1 };
        int32_t pair_cpu[10];
        const int n_pair = moe_cpu_pool_glu_pair_reconcile(up_cpu, gate_cpu, up_gpu, gate_gpu, pair_cpu, 10, 6);
        CHECK(n_pair == 3);
        CHECK(up_gpu[1] == -1 && gate_gpu[1] == -1 && pair_cpu[1] == 12);
        CHECK(up_gpu[4] == -1 && gate_gpu[4] == -1 && pair_cpu[4] == 44);
        CHECK(up_gpu[8] == -1 && gate_gpu[8] == -1 && pair_cpu[8] == 88);
        CHECK(up_gpu[2] == -1 && gate_gpu[2] == -1 && pair_cpu[2] == -1);
        CHECK(up_gpu[0] == 0  && gate_gpu[0] == 0  && pair_cpu[0] == -1);

        // Page capacity guarantee for gate+up pair vs down.
        const int cap_gu_640  = moe_cpu_pool_max_jobs_for_shape(2560, 640, 4, true, true);
        const int cap_tot_640 = moe_cpu_pool_max_jobs_for_shape(2560, 640, 4, true, false);
        CHECK(cap_gu_640 > 0 && cap_gu_640 * 2 <= cap_tot_640);
        const int cap_dn_2560 = moe_cpu_pool_max_jobs_for_shape(512, 2560, 4, false, false);
        CHECK(cap_dn_2560 == 3);  // 3 * 2560 = 7680 <= 8192 floats
        CHECK(moe_cpu_pool_max_jobs_for_shape(512, 16384, 1, false, false) == 0);  // > 32 KiB safely declined

        // P1-4: Broadcast MUL_MAT_ID (nchannels_y > 1) planner vs publisher cap invariant.
        // Conservative planner uses shared_x_across_slots=false (since nchannels_y is unknown at
        // partition time), so for ncols_x=4096, nrows_x=256, n_tok=1, n_used=8, nchannels_y=4:
        // x_row_bytes = (4096/32)*36 = 4608 B -> max unique X rows in 24576 B = 5.
        // Planner cap (conservative, per-lane GLU) = 2 (union <= 4) <= publisher cap (5)!
        const int planner_bcast_gu = moe_cpu_pool_max_jobs_for_shape(4096, 256, 1, /*shared_x=*/false, /*for_glu_pair_lane=*/true);
        const int planner_bcast_dn = moe_cpu_pool_max_jobs_for_shape(4096, 256, 1, /*shared_x=*/false, /*for_glu_pair_lane=*/false);
        const int pub_bcast_cap    = moe_cpu_pool_max_jobs_for_shape(4096, 256, 1, /*shared_x=*/(4 <= 1), /*for_glu_pair_lane=*/false);
        CHECK(pub_bcast_cap == 5);
        CHECK(planner_bcast_dn == 5 && planner_bcast_dn <= pub_bcast_cap);
        CHECK(planner_bcast_gu == 2 && planner_bcast_gu * 2 <= pub_bcast_cap);

        // P2-1: glu_pair_reconcile rejects mismatched raw ids (ue != ge) and overflow (> max_pair_jobs).
        int32_t bad_up_cpu[4]   = { 10, -1, -1, -1 };
        int32_t bad_gate_cpu[4] = { 11, -1, -1, -1 };
        int32_t bad_up_gpu[4]   = { -1, 1, 2, 3 };
        int32_t bad_gate_gpu[4] = { -1, 1, 2, 3 };
        int32_t bad_pair[4]     = {};
        CHECK(moe_cpu_pool_glu_pair_reconcile(bad_up_cpu, bad_gate_cpu, bad_up_gpu, bad_gate_gpu, bad_pair, 4, 4) == -1);
    }

    // P3-1: Env parser trailing whitespace trimming & malformed suffix rejection.
    {
        const moe_cpu_pool_config c_off1 = moe_cpu_pool_parse_config("off ", "auto\t", " 12 \n", " 4096 \t", 16);
        CHECK(c_off1.mode == MOE_CPU_POOL_OFF);
        CHECK(!c_off1.pcie_frac_explicit);
        CHECK(c_off1.threads == 12 && c_off1.threads_explicit);
        CHECK(c_off1.min_commit_mib == 4096);

        const moe_cpu_pool_config c_off2 = moe_cpu_pool_parse_config("0\t", " 0.35 \r\n", "8  ", " 0 ", 16);
        CHECK(c_off2.mode == MOE_CPU_POOL_OFF);
        CHECK(c_off2.pcie_frac_explicit && std::fabs(c_off2.explicit_pcie_frac - 0.35) < 1e-9);
        CHECK(c_off2.threads == 8 && c_off2.threads_explicit);
        CHECK(c_off2.min_commit_mib == 0);

        const moe_cpu_pool_config c_on = moe_cpu_pool_parse_config("  1 \r\n", "  auto  ", "4abc", "1024x", 16);
        CHECK(c_on.mode == MOE_CPU_POOL_FORCE);
        CHECK(!c_on.pcie_frac_explicit);
        CHECK(!c_on.threads_explicit && c_on.threads == 12);
        CHECK(c_on.min_commit_mib == 2048);

        const moe_cpu_pool_config c_auto = moe_cpu_pool_parse_config(" AUTO\t\n", nullptr, nullptr, nullptr, 16);
        CHECK(c_auto.mode == MOE_CPU_POOL_AUTO);
    }

    // P2-4: Commit headroom boundary check (below / exact / above min_commit_mib).
    {
        moe_cpu_pool_activation_input in{};
        in.cfg                 = moe_cpu_pool_parse_config("auto", nullptr, nullptr, "2048", 16);
        in.n_overflow_tables   = 24;
        in.vram_residency_frac = 0.50;
        in.link_gbs            = 25.0;
        in.discrete_gpu        = true;
        in.qtype               = MOE_CPU_QTYPE_Q4_K;

        in.commit_headroom_bytes = (int64_t) (2048LL << 20) - 1;
        CHECK(moe_cpu_pool_plan_activation(in).dormant);

        in.commit_headroom_bytes = (int64_t) (2048LL << 20);
        CHECK(!moe_cpu_pool_plan_activation(in).dormant);
        CHECK(moe_cpu_pool_plan_activation(in).enabled);
    }

    // P3-3: Wide-batch calibrator guard (active_rows > batch_dma_max_rows never drops CPU to DMA-only).
    {
        moe_cpu_pool_activation_plan plan{};
        plan.dormant           = false;
        plan.enabled           = true;
        plan.self_calibrate    = true;
        plan.initial_pcie_frac = 0.25;
        plan.worker_threads    = 15;

        const moe_cpu_pool_thresholds thr_local{};
        moe_cpu_pool_calibrator cal_wide;
        cal_wide.configure(plan, /*link_gbs=*/30.0, /*force_cpu_on=*/false, thr_local);
        for (int w = 0; w < 12; ++w) {
            // Slow CPU (10 GB/s) vs fast link (30 GB/s), but active_rows=8 > batch_dma_max_rows(4):
            // must stay hybrid (NOT jump to DMA-only)!
            (void) cal_wide.observe(/*elapsed_us=*/1000.0, /*expert_bytes=*/10.0e6, /*jobs=*/4, /*active_rows=*/8);
        }
        CHECK(!cal_wide.dma_won());
        CHECK(cal_wide.enabled());
        CHECK(cal_wide.current_pcie_frac() < 1.0);

        moe_cpu_pool_calibrator cal_narrow;
        cal_narrow.configure(plan, /*link_gbs=*/30.0, /*force_cpu_on=*/false);
        for (int w = 0; w < 12; ++w) {
            // Same speed, but narrow decode active_rows=1 <= batch_dma_max_rows(4): DMA wins!
            (void) cal_narrow.observe(/*elapsed_us=*/1000.0, /*expert_bytes=*/10.0e6, /*jobs=*/4, /*active_rows=*/1);
        }
        CHECK(cal_narrow.dma_won());
        CHECK(!cal_narrow.enabled());
        CHECK(cal_narrow.current_pcie_frac() == 1.0);
    }

    // R3 P1-1 & P2-1: Runtime dormancy threshold-crossing pass with pr.n_cpu_misses > 0 AND
    // GPU-side doorbell fault must NOT commit -1 GPU masks!
    {
        const moe_cpu_pool_thresholds thr{};
        // Just below min_hit_samples (999/999) -> still active, partition commits.
        CHECK(!moe_cpu_pool_should_enter_runtime_dormancy(MOE_CPU_POOL_AUTO, 999, 999, thr));

        // Threshold-crossing pass: 993 hits before + (7 hits + 1 CPU miss) = 1000 hits / 1001 acc (99.9% >= 99%).
        // Partition produced pr.n_cpu_misses == 1, dormancy flips -> still_active == false -> MUST NOT commit!
        const bool enters_dormant = moe_cpu_pool_should_enter_runtime_dormancy(MOE_CPU_POOL_AUTO, 1000, 1001, thr);
        CHECK(enters_dormant);
        const bool still_active_after_flip = !enters_dormant;
        CHECK(!moe_cpu_pool_should_commit_partition_plan(still_active_after_flip, /*device_faulted=*/false, /*n_cpu_misses=*/1));

        // FORCE mode ignores runtime hit-rate dormancy and keeps committing.
        CHECK(!moe_cpu_pool_should_enter_runtime_dormancy(MOE_CPU_POOL_FORCE, 1000, 1001, thr));
        CHECK(moe_cpu_pool_should_commit_partition_plan(/*still_active=*/true, /*device_faulted=*/false, /*n_cpu_misses=*/1));

        // P2-1: Visible GPU-side doorbell fault (failed_flag == 1) prevents committing any next-pass mask.
        CHECK(!moe_cpu_pool_should_commit_partition_plan(/*still_active=*/true, /*device_faulted=*/true, /*n_cpu_misses=*/2));
        // Zero CPU misses also never commits.
        CHECK(!moe_cpu_pool_should_commit_partition_plan(/*still_active=*/true, /*device_faulted=*/false, /*n_cpu_misses=*/0));
    }

    // R4 Bug #1: Verify HIP host-pass (__CUDA_ARCH__=1300 + __HIP_PLATFORM_AMD__=1) compiled AVX2+FMA.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(MOE_CPU_POOL_FORCE_SCALAR) && \
    (defined(__clang__) || defined(__GNUC__) || defined(__AVX2__))
    const volatile int compiled_avx2 = MOE_CPU_POOL_COMPILED_AVX2;
    CHECK(compiled_avx2 == 1);
#endif

    // R4 Bug #2: Calibrator with initial link_gbs == 0.0 must not burn updates_ or stop calibrating,
    // and must calibrate cleanly once set_link_gbs(16.9) is called.
    {
        moe_cpu_pool_activation_plan plan{};
        plan.dormant           = false;
        plan.enabled           = true;
        plan.self_calibrate    = true;
        plan.initial_pcie_frac = 0.25;
        plan.worker_threads    = 15;

        // Case A: slow CPU (9.5 GB/s < 16.9 GB/s link) -> dma_won() == true, pcie_frac == 1.0.
        moe_cpu_pool_calibrator cal_slow;
        cal_slow.configure(plan, /*link_gbs=*/0.0, /*force_cpu_on=*/false);
        CHECK(cal_slow.link_gbs() == 0.0);
        for (int w = 0; w < 72; ++w) {
            const double u = cal_slow.observe(/*elapsed_us=*/1000.0, /*expert_bytes=*/9.5e6, /*jobs=*/4, /*active_rows=*/1);
            CHECK(u < 0.0);
        }
        CHECK(cal_slow.updates() == 0);
        CHECK(cal_slow.calibrating());
        CHECK(!cal_slow.dma_won());
        CHECK(cal_slow.enabled());
        CHECK(std::fabs(cal_slow.current_pcie_frac() - 0.25) < 1e-9);

        cal_slow.set_link_gbs(16.9);
        CHECK(std::fabs(cal_slow.link_gbs() - 16.9) < 1e-9);
        double u_slow = -1.0;
        for (int w = 0; w < 12; ++w) {
            const double u = cal_slow.observe(/*elapsed_us=*/1000.0, /*expert_bytes=*/9.5e6, /*jobs=*/4, /*active_rows=*/1);
            if (u >= 0.0) {
                u_slow = u;
            }
        }
        CHECK(u_slow == 1.0);
        CHECK(cal_slow.updates() == 1);
        CHECK(cal_slow.dma_won());
        CHECK(!cal_slow.enabled());
        CHECK(!cal_slow.calibrating());
        CHECK(cal_slow.current_pcie_frac() == 1.0);

        // Case B: fast CPU (50.0 GB/s > 16.9 GB/s link) -> dma_won() == false, pcie_frac < 0.35.
        moe_cpu_pool_calibrator cal_fast;
        cal_fast.configure(plan, /*link_gbs=*/0.0, /*force_cpu_on=*/false);
        for (int w = 0; w < 60; ++w) {
            const double u = cal_fast.observe(/*elapsed_us=*/160.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
            CHECK(u < 0.0);
        }
        CHECK(cal_fast.updates() == 0);
        CHECK(cal_fast.calibrating());

        cal_fast.set_link_gbs(16.9);
        for (int w = 0; w < 12; ++w) {
            (void) cal_fast.observe(/*elapsed_us=*/160.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
        }
        CHECK(cal_fast.updates() == 1);
        CHECK(!cal_fast.dma_won());
        CHECK(cal_fast.enabled());
        CHECK(cal_fast.calibrating());
        CHECK(cal_fast.current_pcie_frac() < 0.35);
    }

    // Phase 2b: Packed 31-bit cpu_ids encode/decode round-trips, overflow fallback, and negative preservation.
    {
        CHECK(!moe_cpu_id_has_pool(-1));
        CHECK(moe_cpu_id_raw_expert(-1) == -1);
        CHECK(moe_cpu_id_pool_slot(-1) == -1);
        CHECK(moe_cpu_id_encode_pool(-1, 5) == -1);
        CHECK(moe_cpu_id_encode_pool(7, -1) == 7);
        CHECK(!moe_cpu_id_has_pool(7));
        CHECK(moe_cpu_id_raw_expert(7) == 7);
        CHECK(moe_cpu_id_pool_slot(7) == -1);

        const int32_t sample_ids[]   = { 0, 1, 42, 1023, 16384, 32767 };
        const int32_t sample_slots[] = { 0, 1, 99, 4096, 16384, 32767 };
        for (int32_t raw_e : sample_ids) {
            for (int32_t ps : sample_slots) {
                const int32_t enc = moe_cpu_id_encode_pool(raw_e, ps);
                CHECK(enc >= 0);
                CHECK(moe_cpu_id_has_pool(enc));
                CHECK(moe_cpu_id_raw_expert(enc) == raw_e);
                CHECK(moe_cpu_id_pool_slot(enc) == ps);
            }
        }

        // Overflow >= 32768 falls back cleanly to plain raw expert id without pool bit.
        const int32_t ov_raw = moe_cpu_id_encode_pool(32768, 10);
        CHECK(ov_raw == 32768 && !moe_cpu_id_has_pool(ov_raw) && moe_cpu_id_raw_expert(ov_raw) == 32768 && moe_cpu_id_pool_slot(ov_raw) == -1);
        const int32_t ov_slot = moe_cpu_id_encode_pool(42, 32768);
        CHECK(ov_slot == 42 && !moe_cpu_id_has_pool(ov_slot) && moe_cpu_id_raw_expert(ov_slot) == 42 && moe_cpu_id_pool_slot(ov_slot) == -1);
    }

    // Phase 2b: MOE_CPU_MISS_POOL_L2_ONLY env parsing.
    {
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16).l2_only == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr).l2_only == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "0").l2_only == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, " off ").l2_only == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "FALSE").l2_only == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "no").l2_only == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "1").l2_only == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "on").l2_only == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, "true").l2_only == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, " yes ").l2_only == true);
    }

    // Phase 2b: moe_cpu_pool_partition_misses with ram_only=true vs false.
    {
        // 10 slots: 2 VRAM hits (0,3), 1 neg (2), 3 disk-only misses (1,4,8), 4 L2-resident misses (5,6,7,9).
        const int32_t raw[10]  = { 10, 11, -1, 13, 14, 15, 16, 17, 18, 19 };
        const int32_t vram[10] = {  0, -1, -1,  3, -1, -1, -1, -1, -1, -1 };
        const int32_t cold[10] = { -1, -1, -1, -1, -1, 50, 51, 52, -1, 53 };
        int32_t gpu_rm[10];
        int32_t cpu_id[10];

        // ram_only=true, pcie_frac=0.0: ALL 4 L2 misses -> CPU, ALL 3 disk-only misses -> GPU (need_gpu_fill=true).
        const auto r0 = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_Q4_K, 0.0, 8, gpu_rm, cpu_id, /*ram_only=*/true);
        CHECK(r0.n_vram_hits == 2);
        CHECK(r0.n_neg_ids == 1);
        CHECK(r0.n_cpu_misses == 4);
        CHECK(r0.n_pcie_misses == 0);
        CHECK(r0.need_gpu_fill);
        CHECK(cpu_id[1] == -1 && gpu_rm[1] == -1);  // disk-only stays on GPU
        CHECK(cpu_id[4] == -1 && gpu_rm[4] == -1);  // disk-only stays on GPU
        CHECK(cpu_id[8] == -1 && gpu_rm[8] == -1);  // disk-only stays on GPU
        CHECK(cpu_id[5] == 15 && gpu_rm[5] == -1);
        CHECK(cpu_id[6] == 16 && gpu_rm[6] == -1);
        CHECK(cpu_id[7] == 17 && gpu_rm[7] == -1);
        CHECK(cpu_id[9] == 19 && gpu_rm[9] == -1);

        // ram_only=true, pcie_frac=0.5: 4 L2 misses split 50/50 -> 2 CPU + 2 GPU PCIe, 3 disk-only -> GPU.
        const auto r5 = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_Q4_K, 0.5, 8, gpu_rm, cpu_id, /*ram_only=*/true);
        CHECK(r5.n_cpu_misses == 2);
        CHECK(r5.n_pcie_misses == 2);
        CHECK(r5.need_gpu_fill);
        CHECK(cpu_id[1] == -1 && cpu_id[4] == -1 && cpu_id[8] == -1);
        for (int i = 0; i < 10; ++i) {
            CHECK(!(gpu_rm[i] >= 0 && cpu_id[i] >= 0));
        }

        // ram_only=true, pcie_frac=1.0: 0 CPU, 4 GPU PCIe, 3 disk-only -> GPU.
        const auto r1 = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_Q4_K, 1.0, 8, gpu_rm, cpu_id, /*ram_only=*/true);
        CHECK(r1.n_cpu_misses == 0);
        CHECK(r1.n_pcie_misses == 4);
        CHECK(r1.need_gpu_fill);

        // ram_only=false, pcie_frac=0.0: disk-only misses ARE delegated to CPU.
        const auto rf = moe_cpu_pool_partition_misses(
                raw, vram, cold, 10, true, MOE_CPU_QTYPE_Q4_K, 0.0, 8, gpu_rm, cpu_id, /*ram_only=*/false);
        CHECK(rf.n_cpu_misses == 7);
        CHECK(rf.n_pcie_misses == 0);
        CHECK(!rf.need_gpu_fill);
        CHECK(cpu_id[1] == 11 && cpu_id[4] == 14 && cpu_id[8] == 18);
    }

    // Phase 2b: Fused GLU independent L2 slot resolution (asymmetric slots, one-sided fallback, mismatch fail-closed).
    {
        int32_t out_up = -1, out_gt = -1;
        const int32_t up_p = moe_cpu_id_encode_pool(25, 111);
        const int32_t gt_p = moe_cpu_id_encode_pool(25, 222);
        CHECK(moe_cpu_id_resolve_glu_job(up_p, gt_p, true, &out_up, &out_gt));
        CHECK(out_up == up_p && moe_cpu_id_raw_expert(out_up) == 25 && moe_cpu_id_pool_slot(out_up) == 111);
        CHECK(out_gt == gt_p && moe_cpu_id_raw_expert(out_gt) == 25 && moe_cpu_id_pool_slot(out_gt) == 222);

        // Only up delegated (ge < 0): up keeps its L2 slot 111, gate falls back to plain raw 25 (NO pool bit!).
        CHECK(moe_cpu_id_resolve_glu_job(up_p, -1, true, &out_up, &out_gt));
        CHECK(out_up == up_p && moe_cpu_id_pool_slot(out_up) == 111);
        CHECK(out_gt == 25 && !moe_cpu_id_has_pool(out_gt) && moe_cpu_id_pool_slot(out_gt) == -1);

        // Only gate delegated (ue < 0): gate keeps its L2 slot 222, up falls back to plain raw 25 (NO pool bit!).
        CHECK(moe_cpu_id_resolve_glu_job(-1, gt_p, true, &out_up, &out_gt));
        CHECK(out_up == 25 && !moe_cpu_id_has_pool(out_up) && moe_cpu_id_pool_slot(out_up) == -1);
        CHECK(out_gt == gt_p && moe_cpu_id_pool_slot(out_gt) == 222);

        // Mismatched logical expert IDs (25 vs 26) fail closed.
        const int32_t bad_gt = moe_cpu_id_encode_pool(26, 222);
        CHECK(!moe_cpu_id_resolve_glu_job(up_p, bad_gt, true, &out_up, &out_gt));

        // Packed IDs also reconcile cleanly in moe_cpu_pool_glu_pair_reconcile.
        int32_t up_cpu[2]   = { up_p, -1 };
        int32_t gate_cpu[2] = { gt_p, gt_p };
        int32_t up_gpu[2]   = { -1, 4 };
        int32_t gate_gpu[2] = { -1, -1 };
        int32_t pair_out[2] = { -1, -1 };
        CHECK(moe_cpu_pool_glu_pair_reconcile(up_cpu, gate_cpu, up_gpu, gate_gpu, pair_out, 2, 4) == 2);
        CHECK(pair_out[0] == 25 && pair_out[1] == 25 && up_gpu[1] == -1 && gate_gpu[1] == -1);
    }

    // Phase 3: MOE_CPU_MISS_POOL_DEVREMAP env parsing.
    {
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16).devremap == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, nullptr).devremap == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "0").devremap == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, " off ").devremap == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "FALSE").devremap == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "no").devremap == false);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "1").devremap == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "on").devremap == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, "true").devremap == true);
        CHECK(moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 16, nullptr, " yes ").devremap == true);
    }

    // Phase 3: moe_cpu_pool_target_cpu_from_q16 exact boundary & rounding parity with partition_misses(ram_only=true).
    {
        const uint32_t q16_vals[]  = { 0u, 16384u, 32768u, 49152u, 65536u };
        const double   frac_vals[] = { 0.0, 0.25, 0.5, 0.75, 1.0 };
        for (int qi = 0; qi < 5; ++qi) {
            CHECK(moe_cpu_pool_pcie_frac_to_q16(frac_vals[qi]) == q16_vals[qi]);
            for (int n_cold = 0; n_cold <= 16; ++n_cold) {
                for (int max_cpu = 0; max_cpu <= 16; ++max_cpu) {
                    const int got = moe_cpu_pool_target_cpu_from_q16(n_cold, max_cpu, q16_vals[qi]);
                    int32_t raw[16], vram[16], cold[16], gpu_rm[16], cpu_id[16];
                    for (int i = 0; i < n_cold; ++i) {
                        raw[i]  = i;
                        vram[i] = -1;
                        cold[i] = 100 + i;
                    }
                    const auto pr = moe_cpu_pool_partition_misses(
                            raw, vram, cold, n_cold, true, MOE_CPU_QTYPE_Q4_K,
                            frac_vals[qi], max_cpu, gpu_rm, cpu_id, /*ram_only=*/true);
                    CHECK(got == pr.n_cpu_misses);
                    CHECK(got >= 0 && got <= std::min(n_cold, max_cpu));
                }
            }
        }
    }

    // Phase 3: Simulated GPU devremap_kernel deterministic partition parity between gate and up sibling tables.
    {
        constexpr int kN         = 8;
        constexpr int kVramSlots = 64;
        const int32_t raw_ids[kN] = { 3, 12, 19, 27, 31, 45, 58, 72 };
        // Experts {3, 19, 45} in VRAM (< 64); experts {12, 27, 31, 58, 72} in L2 pool (>= 64) with independent pool slots.
        const int32_t up_map_slots[kN]   = {  5, kVramSlots + 101, 17, kVramSlots + 102, kVramSlots + 103, 42, kVramSlots + 104, kVramSlots + 105 };
        const int32_t gate_map_slots[kN] = {  9, kVramSlots + 211, 21, kVramSlots + 222, kVramSlots + 233, 51, kVramSlots + 244, kVramSlots + 255 };

        auto sim_devremap = [&](const int32_t * map_slots, int max_cpu, uint32_t pcie_q16,
                                int32_t * out_remap, int32_t * out_cpu) {
            int n_cold = 0;
            for (int k = 0; k < kN; ++k) {
                if (map_slots[k] >= kVramSlots) {
                    ++n_cold;
                }
            }
            const int target_cpu = moe_cpu_pool_target_cpu_from_q16(n_cold, max_cpu, pcie_q16);
            int taken = 0;
            for (int k = 0; k < kN; ++k) {
                const int32_t orig_slot = map_slots[k];
                if (orig_slot >= kVramSlots && taken < target_cpu) {
                    out_remap[k] = -1;
                    out_cpu[k]   = moe_cpu_id_encode_pool(raw_ids[k], orig_slot - kVramSlots);
                    ++taken;
                } else {
                    out_remap[k] = orig_slot;
                    out_cpu[k]   = -1;
                }
            }
            return taken;
        };

        int32_t up_remap[kN], up_cpu[kN], gt_remap[kN], gt_cpu[kN];
        const int n_up = sim_devremap(up_map_slots,   /*max_cpu=*/4, /*pcie_q16=*/32768u, up_remap, up_cpu);
        const int n_gt = sim_devremap(gate_map_slots, /*max_cpu=*/4, /*pcie_q16=*/32768u, gt_remap, gt_cpu);
        // 5 cold misses at pcie_frac=0.5 -> target_cpu = 3 (indices 1, 3, 4).
        CHECK(n_up == 3 && n_gt == 3);
        for (int k = 0; k < kN; ++k) {
            CHECK((up_remap[k] < 0) == (gt_remap[k] < 0));
            CHECK((up_cpu[k] >= 0) == (gt_cpu[k] >= 0));
            CHECK(!(up_remap[k] >= 0 && up_cpu[k] >= 0));
            CHECK(!(gt_remap[k] >= 0 && gt_cpu[k] >= 0));
            if (up_cpu[k] >= 0) {
                int32_t r_up = -1, r_gt = -1;
                CHECK(moe_cpu_id_resolve_glu_job(up_cpu[k], gt_cpu[k], true, &r_up, &r_gt));
                CHECK(moe_cpu_id_raw_expert(r_up) == raw_ids[k]);
                CHECK(moe_cpu_id_raw_expert(r_gt) == raw_ids[k]);
                CHECK(moe_cpu_id_pool_slot(r_up) == up_map_slots[k] - kVramSlots);
                CHECK(moe_cpu_id_pool_slot(r_gt) == gate_map_slots[k] - kVramSlots);
                CHECK(moe_cpu_id_pool_slot(r_up) != moe_cpu_id_pool_slot(r_gt));
            }
        }
    }
    std::printf("[PASS] test_planner_and_calibrator\n");
}

// =================================================================================================
// Test 2: Exactness (Q8_0, Q4_K, Q6_K, IQ3_S, IQ2_S x Q8_1) - AVX2+FMA vs Scalar vs GPU vecdotq.cuh
// =================================================================================================

static void test_quant_exactness(bool falsify) {
    std::mt19937 rng(0xC0FFEE42u);
    std::uniform_int_distribution<int> dist_i8(-128, 127);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_real_distribution<float> dist_sc(-1.75f, 1.75f);

    const bool can_avx2 = moe_cpu_host_has_avx2_fma();
    uint32_t max_ulp_avx2_q8   = 0, max_ulp_avx2_q4k = 0, max_ulp_avx2_q6k = 0;
    uint32_t max_ulp_avx2_iq3s = 0, max_ulp_avx2_iq2s = 0;
    uint32_t max_ulp_gpu_q8_1  = 0;
    double   max_rel_gpu_q8    = 0.0, max_rel_gpu_q4k = 0.0, max_rel_gpu_q6k = 0.0;
    double   max_rel_gpu_iq3s  = 0.0, max_rel_gpu_iq2s = 0.0;

    // 2A. Q8_0 x Q8_1 (randomized + edge cases: zero, all -128 * -128 sign-wrap torture, subnormal, large scales)
    {
        const int dims[] = { 1, 2, 3, 5, 16, 17, 80 };
        for (int nb : dims) {
            for (int mode = 0; mode < 5; ++mode) {
                std::vector<moe_cpu_block_q8_0> bx((size_t) nb);
                std::vector<moe_cpu_block_q8_1> by((size_t) nb);
                for (int b = 0; b < nb; ++b) {
                    if (mode == 0) {  // all zeros
                        bx[(size_t) b].d = f32_to_f16(0.0f);
                        by[(size_t) b].d = f32_to_f16(0.0f);
                        by[(size_t) b].s = f32_to_f16(0.0f);
                        std::memset(bx[(size_t) b].qs, 0, 32);
                        std::memset(by[(size_t) b].qs, 0, 32);
                    } else if (mode == 1) {  // -128 * -128 sign-wrap torture test!
                        bx[(size_t) b].d = f32_to_f16(0.25f);
                        by[(size_t) b].d = f32_to_f16(-0.5f);
                        by[(size_t) b].s = f32_to_f16(0.0f);
                        for (int k = 0; k < 32; ++k) {
                            bx[(size_t) b].qs[k] = (int8_t) -128;
                            by[(size_t) b].qs[k] = (int8_t) -128;
                        }
                    } else if (mode == 2) {  // subnormal scales
                        bx[(size_t) b].d = 0x0007u;  // positive subnormal f16
                        by[(size_t) b].d = 0x800Du;  // negative subnormal f16
                        by[(size_t) b].s = 0u;
                        for (int k = 0; k < 32; ++k) {
                            bx[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                            by[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                        }
                    } else if (mode == 3) {  // large scales
                        bx[(size_t) b].d = f32_to_f16(128.0f);
                        by[(size_t) b].d = f32_to_f16(64.0f);
                        by[(size_t) b].s = 0u;
                        for (int k = 0; k < 32; ++k) {
                            bx[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                            by[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                        }
                    } else {  // general randomized
                        bx[(size_t) b].d = f32_to_f16(dist_sc(rng));
                        by[(size_t) b].d = f32_to_f16(dist_sc(rng));
                        by[(size_t) b].s = 0u;
                        for (int k = 0; k < 32; ++k) {
                            bx[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                            by[(size_t) b].qs[k] = (int8_t) dist_i8(rng);
                        }
                    }
                }
                const float r_sc  = moe_cpu_vec_dot_q8_0_q8_1_scalar(bx.data(), by.data(), nb);
                const float r_gpu = gpu_ref_q8_0_q8_1(bx.data(), by.data(), nb);
                if (can_avx2) {
                    const float r_avx = moe_cpu_vec_dot_dispatch(
                            MOE_CPU_QTYPE_Q8_0, bx.data(), by.data(), nb * 32, true);
                    const uint32_t ulp = float_ulp_diff(r_sc, r_avx);
                    if (ulp > max_ulp_avx2_q8) { max_ulp_avx2_q8 = ulp; }
                    CHECK(ulp == 0u);  // strict 0-ULP bitwise identity AVX2 vs scalar
                }
                if (nb == 1) {
                    const uint32_t ulp1 = float_ulp_diff(r_sc, r_gpu);
                    if (ulp1 > max_ulp_gpu_q8_1) { max_ulp_gpu_q8_1 = ulp1; }
                    CHECK(ulp1 == 0u);  // strict 0-ULP single-block match vs GPU vec_dot_q8_0_q8_1_moe!
                } else {
                    const double denom = std::max<double>(1.0, std::max(std::fabs((double) r_sc), std::fabs((double) r_gpu)));
                    const double rel   = std::fabs((double) r_sc - (double) r_gpu) / denom;
                    if (rel > max_rel_gpu_q8) { max_rel_gpu_q8 = rel; }
                    CHECK(rel <= 1e-6);
                }
            }
        }
    }

    // 2B. Q4_K x Q8_1
    {
        const int dims[] = { 1, 2, 3, 5, 10 };
        for (int nb : dims) {
            for (int trial = 0; trial < 8; ++trial) {
                std::vector<moe_cpu_block_q4_K> bx((size_t) nb);
                std::vector<moe_cpu_block_q8_1> by((size_t) nb * 8u);
                for (int b = 0; b < nb; ++b) {
                    if (trial == 0) {
                        std::memset(&bx[(size_t) b], 0, sizeof(moe_cpu_block_q4_K));
                    } else if (trial == 1) {
                        bx[(size_t) b].d    = 0x0015u;  // subnormal
                        bx[(size_t) b].dmin = 0x800Au;  // neg subnormal
                        for (int k = 0; k < 12; ++k)  { bx[(size_t) b].scales[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 128; ++k) { bx[(size_t) b].qs[k]     = 0xFFu; }
                    } else if (trial == 2) {
                        bx[(size_t) b].d    = f32_to_f16(12.5f);
                        bx[(size_t) b].dmin = f32_to_f16(-7.25f);
                        for (int k = 0; k < 12; ++k)  { bx[(size_t) b].scales[k] = 0xFFu; }
                        for (int k = 0; k < 128; ++k) { bx[(size_t) b].qs[k]     = (uint8_t) dist_u8(rng); }
                    } else {
                        bx[(size_t) b].d    = f32_to_f16(dist_sc(rng));
                        bx[(size_t) b].dmin = f32_to_f16(dist_sc(rng));
                        for (int k = 0; k < 12; ++k)  { bx[(size_t) b].scales[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 128; ++k) { bx[(size_t) b].qs[k]     = (uint8_t) dist_u8(rng); }
                    }
                    for (int s = 0; s < 8; ++s) {
                        auto & y = by[(size_t) (b * 8 + s)];
                        y.d = (trial == 0) ? 0u : f32_to_f16(dist_sc(rng));
                        y.s = 0x7FFFu;  // poisoned ds.y to prove kernel does NOT rely on fp16 ds.y!
                        for (int k = 0; k < 32; ++k) {
                            y.qs[k] = (trial == 1) ? (int8_t) -128 : (int8_t) dist_i8(rng);
                        }
                    }
                }
                const float r_sc  = moe_cpu_vec_dot_q4_K_q8_1_scalar(bx.data(), by.data(), nb);
                const float r_gpu = gpu_ref_q4_K_q8_1(bx.data(), by.data(), nb);
                if (can_avx2) {
                    const float r_avx = moe_cpu_vec_dot_dispatch(
                            MOE_CPU_QTYPE_Q4_K, bx.data(), by.data(), nb * 256, true);
                    const uint32_t ulp = float_ulp_diff(r_sc, r_avx);
                    if (ulp > max_ulp_avx2_q4k) { max_ulp_avx2_q4k = ulp; }
                    CHECK(ulp == 0u);  // strict 0-ULP bitwise identity AVX2 vs scalar
                }
                const double denom = std::max<double>(1.0, std::max(std::fabs((double) r_sc), std::fabs((double) r_gpu)));
                const double rel   = std::fabs((double) r_sc - (double) r_gpu) / denom;
                if (rel > max_rel_gpu_q4k) { max_rel_gpu_q4k = rel; }
                CHECK(rel <= 5e-6);
            }
        }
    }

    // 2C. Q6_K x Q8_1
    {
        const int dims[] = { 1, 2, 3, 5, 10 };
        for (int nb : dims) {
            for (int trial = 0; trial < 8; ++trial) {
                std::vector<moe_cpu_block_q6_K> bx((size_t) nb);
                std::vector<moe_cpu_block_q8_1> by((size_t) nb * 8u);
                for (int b = 0; b < nb; ++b) {
                    if (trial == 0) {
                        std::memset(&bx[(size_t) b], 0, sizeof(moe_cpu_block_q6_K));
                    } else if (trial == 1) {  // worst-case -32 * -128 * -128
                        bx[(size_t) b].d = f32_to_f16(0.5f);
                        std::memset(bx[(size_t) b].ql, 0, 128);
                        std::memset(bx[(size_t) b].qh, 0, 64);
                        for (int k = 0; k < 16; ++k) { bx[(size_t) b].scales[k] = (int8_t) -128; }
                    } else if (trial == 2) {  // worst-case +31 * -128 * +127
                        bx[(size_t) b].d = f32_to_f16(-4.0f);
                        std::memset(bx[(size_t) b].ql, 0xFF, 128);
                        std::memset(bx[(size_t) b].qh, 0xFF, 64);
                        for (int k = 0; k < 16; ++k) { bx[(size_t) b].scales[k] = (int8_t) 127; }
                    } else {
                        bx[(size_t) b].d = f32_to_f16(dist_sc(rng));
                        for (int k = 0; k < 128; ++k) { bx[(size_t) b].ql[k]     = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 64;  ++k) { bx[(size_t) b].qh[k]     = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 16;  ++k) { bx[(size_t) b].scales[k] = (int8_t)  dist_i8(rng); }
                    }
                    for (int s = 0; s < 8; ++s) {
                        auto & y = by[(size_t) (b * 8 + s)];
                        y.d = (trial == 0) ? 0u : f32_to_f16(dist_sc(rng));
                        y.s = 0u;
                        for (int k = 0; k < 32; ++k) {
                            y.qs[k] = (trial == 1 || trial == 2) ? (int8_t) -128 : (int8_t) dist_i8(rng);
                        }
                    }
                }
                const float r_sc  = moe_cpu_vec_dot_q6_K_q8_1_scalar(bx.data(), by.data(), nb);
                const float r_gpu = gpu_ref_q6_K_q8_1(bx.data(), by.data(), nb);
                if (can_avx2) {
                    const float r_avx = moe_cpu_vec_dot_dispatch(
                            MOE_CPU_QTYPE_Q6_K, bx.data(), by.data(), nb * 256, true);
                    const uint32_t ulp = float_ulp_diff(r_sc, r_avx);
                    if (ulp > max_ulp_avx2_q6k) { max_ulp_avx2_q6k = ulp; }
                    CHECK(ulp == 0u);  // strict 0-ULP bitwise identity AVX2 vs scalar
                }
                // Compute L1 norm of sub-block contributions so catastrophic cancellation of random
                // alternating-sign terms is measured accurately against FP32 machine epsilon.
                double l1_norm = 0.0;
                double f64_ref = 0.0;
                for (int b = 0; b < nb; ++b) {
                    const double dw = (double) moe_cpu_f16_to_f32(bx[(size_t) b].d);
                    for (int h = 0; h < 2; ++h) {
                        const uint8_t * ql_h = bx[(size_t) b].ql + 64 * h;
                        const uint8_t * qh_h = bx[(size_t) b].qh + 32 * h;
                        const int8_t  * sc_h = bx[(size_t) b].scales + 8 * h;
                        for (int q = 0; q < 4; ++q) {
                            const auto & yb = by[(size_t) (b * 8 + 4 * h + q)];
                            const double d8 = (double) moe_cpu_f16_to_f32(yb.d);
                            const uint8_t * qlp = ql_h + ((q & 1) ? 32 : 0);
                            const int qls = (q >= 2) ? 4 : 0;
                            const int qhs = 2 * q;
                            int32_t dlo = 0, dhi = 0;
                            for (int l = 0; l < 16; ++l) {
                                const int32_t wlo = (int32_t) (((qlp[l] >> qls) & 0x0Fu) | (((qh_h[l] >> qhs) & 3u) << 4)) - 32;
                                const int32_t whi = (int32_t) (((qlp[l + 16] >> qls) & 0x0Fu) | (((qh_h[l + 16] >> qhs) & 3u) << 4)) - 32;
                                dlo += wlo * (int32_t) yb.qs[l];
                                dhi += whi * (int32_t) yb.qs[l + 16];
                            }
                            const double t0 = dw * d8 * (double) (dlo * (int32_t) sc_h[2 * q + 0]);
                            const double t1 = dw * d8 * (double) (dhi * (int32_t) sc_h[2 * q + 1]);
                            f64_ref += t0 + t1;
                            l1_norm += std::fabs(t0) + std::fabs(t1);
                        }
                    }
                }
                const double denom = std::max<double>(1.0, l1_norm);
                const double rel   = std::fabs((double) r_sc - (double) r_gpu) / denom;
                const double rel64 = std::fabs((double) r_sc - f64_ref) / denom;
                if (rel > max_rel_gpu_q6k) { max_rel_gpu_q6k = rel; }
                CHECK(rel <= 1e-6);
                CHECK(rel64 <= 1e-6);
            }
        }
    }

    // 2D. Strided -sm tensor GEMV + Fused GLU (SWIGLU, GEGLU, SWIGLU_OAI, SWIGLU_CLAMP).
    {
        const int nrows = 37;  // non-multiple of 32
        const int ncols = 512; // 2 Q4_K blocks
        const size_t row_b  = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_Q4_K, ncols);
        const size_t stride = row_b * 2u;  // simulated 2-GPU axis-0 split pitch
        std::vector<uint8_t> up_buf((size_t) nrows * stride, 0);
        std::vector<uint8_t> gt_buf((size_t) nrows * stride, 0);
        std::vector<moe_cpu_block_q8_1> y((size_t) (ncols / 32));
        for (size_t i = 0; i < up_buf.size(); ++i) {
            up_buf[i] = (uint8_t) dist_u8(rng);
            gt_buf[i] = (uint8_t) dist_u8(rng);
        }
        for (int r = 0; r < nrows; ++r) {
            for (int b = 0; b < ncols / 256; ++b) {
                auto * bu = (moe_cpu_block_q4_K *) (up_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_q4_K));
                auto * bg = (moe_cpu_block_q4_K *) (gt_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_q4_K));
                bu->d = f32_to_f16(0.05f * dist_sc(rng));
                bu->dmin = f32_to_f16(0.02f * dist_sc(rng));
                bg->d = f32_to_f16(0.05f * dist_sc(rng));
                bg->dmin = f32_to_f16(0.02f * dist_sc(rng));
            }
        }
        for (auto & yb : y) {
            yb.d = f32_to_f16(0.1f * dist_sc(rng));
            yb.s = 0u;
            for (int k = 0; k < 32; ++k) { yb.qs[k] = (int8_t) dist_i8(rng); }
        }

        const moe_cpu_glu_op ops[] = {
            MOE_CPU_GLU_SWIGLU, MOE_CPU_GLU_GEGLU, MOE_CPU_GLU_SWIGLU_OAI, MOE_CPU_GLU_SWIGLU_CLAMP
        };
        for (moe_cpu_glu_op op : ops) {
            std::vector<float> out_sc((size_t) nrows, 0.0f);
            std::vector<float> out_ax((size_t) nrows, 0.0f);
            moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_Q4_K, up_buf.data(), stride, gt_buf.data(), stride,
                                  y.data(), ncols, op, 6.0f, out_sc.data(), 0, nrows, false);
            moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_Q4_K, up_buf.data(), stride, gt_buf.data(), stride,
                                  y.data(), ncols, op, 6.0f, out_ax.data(), 0, nrows, can_avx2);
            for (int r = 0; r < nrows; ++r) {
                CHECK(float_ulp_diff(out_sc[(size_t) r], out_ax[(size_t) r]) == 0u);
            }
        }

        // P3-2: NaN clamp parity for SWIGLU_OAI and SWIGLU_CLAMP (matches GPU unary.cuh fminf/fmaxf).
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float oai_nan_up = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_OAI, 1.5f, qnan, 7.0f);
        const float oai_ref_up = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_OAI, 1.5f, 7.0f, 7.0f);
        CHECK(!std::isnan(oai_nan_up));
        CHECK(float_ulp_diff(oai_nan_up, oai_ref_up) == 0u);

        const float oai_nan_gt = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_OAI, qnan, 2.0f, 7.0f);
        const float oai_ref_gt = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_OAI, 7.0f, 2.0f, 7.0f);
        CHECK(!std::isnan(oai_nan_gt));
        CHECK(float_ulp_diff(oai_nan_gt, oai_ref_gt) == 0u);

        const float clp_nan_up = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_CLAMP, 1.5f, qnan, 6.0f);
        const float clp_ref_up = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_CLAMP, 1.5f, 6.0f, 6.0f);
        CHECK(!std::isnan(clp_nan_up));
        CHECK(float_ulp_diff(clp_nan_up, clp_ref_up) == 0u);

        const float clp_nan_gt = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_CLAMP, qnan, -2.5f, 6.0f);
        const float clp_ref_gt = moe_cpu_apply_glu(MOE_CPU_GLU_SWIGLU_CLAMP, 6.0f, -2.5f, 6.0f);
        CHECK(!std::isnan(clp_nan_gt));
        CHECK(float_ulp_diff(clp_nan_gt, clp_ref_gt) == 0u);
    }

    // 2E. IQ3_S x Q8_1 (all 512 grid indices, all sign bits, scales 0..15, pos/neg/zero/subnormal d, ncols 256..4096)
    {
        const int dims[] = { 1, 2, 8, 16 };  // ncols = 256, 512, 2048, 4096
        for (int nb : dims) {
            for (int trial = 0; trial < 8; ++trial) {
                std::vector<moe_cpu_block_iq3_s> bx((size_t) nb);
                std::vector<moe_cpu_block_q8_1>  by((size_t) nb * 8u);
                for (int b = 0; b < nb; ++b) {
                    auto & blk = bx[(size_t) b];
                    if (trial == 0) {  // zero d
                        std::memset(&blk, 0, sizeof(blk));
                    } else if (trial == 1) {  // exhaustive grid 0..511 + all signs + all scales 0..15, positive d
                        blk.d = f32_to_f16(0.375f);
                        for (int g = 0; g < 8; ++g) {
                            uint8_t qh_byte = 0;
                            for (int l = 0; l < 4; ++l) {
                                const int idx0 = (b * 64 + g * 8 + 2 * l + 0) & 511;
                                const int idx1 = (b * 64 + g * 8 + 2 * l + 1) & 511;
                                blk.qs[8 * g + 2 * l + 0] = (uint8_t) (idx0 & 0xFF);
                                blk.qs[8 * g + 2 * l + 1] = (uint8_t) (idx1 & 0xFF);
                                if (idx0 & 0x100) { qh_byte |= (uint8_t) (1u << (2 * l + 0)); }
                                if (idx1 & 0x100) { qh_byte |= (uint8_t) (1u << (2 * l + 1)); }
                                blk.signs[4 * g + l] = (uint8_t) ((b * 32 + g * 4 + l) & 0xFF);
                            }
                            blk.qh[g] = qh_byte;
                        }
                        for (int s = 0; s < 4; ++s) {
                            const uint8_t lo = (uint8_t) ((b * 8 + 2 * s + 0) & 0x0F);
                            const uint8_t hi = (uint8_t) ((b * 8 + 2 * s + 1) & 0x0F);
                            blk.scales[s] = (uint8_t) (lo | (hi << 4));
                        }
                    } else if (trial == 2) {  // worst-case negative d, all signs=0xFF, max scales=0xFF, y=-128
                        blk.d = f32_to_f16(-2.5f);
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = 0xFFu; }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = 0xFFu; }
                        for (int k = 0; k < 32; ++k) { blk.signs[k] = 0xFFu; }
                        for (int k = 0; k < 4;  ++k) { blk.scales[k] = 0xFFu; }
                    } else if (trial == 3) {  // subnormal d
                        blk.d = 0x8013u;
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 32; ++k) { blk.signs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 4;  ++k) { blk.scales[k] = (uint8_t) dist_u8(rng); }
                    } else {  // general randomized
                        blk.d = f32_to_f16(dist_sc(rng));
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 32; ++k) { blk.signs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 4;  ++k) { blk.scales[k] = (uint8_t) dist_u8(rng); }
                    }
                    for (int s = 0; s < 8; ++s) {
                        auto & y = by[(size_t) (b * 8 + s)];
                        y.d = (trial == 0) ? 0u : f32_to_f16(dist_sc(rng));
                        y.s = 0x7FFFu;  // poisoned ds.y
                        for (int k = 0; k < 32; ++k) {
                            y.qs[k] = (trial == 2) ? (int8_t) -128 : (int8_t) dist_i8(rng);
                        }
                    }
                }
                const float r_sc  = moe_cpu_vec_dot_iq3_s_q8_1_scalar(bx.data(), by.data(), nb);
                const float r_gpu = gpu_ref_iq3_s_q8_1(bx.data(), by.data(), nb);
                if (can_avx2) {
                    const float r_avx = moe_cpu_vec_dot_dispatch(
                            MOE_CPU_QTYPE_IQ3_S, bx.data(), by.data(), nb * 256, true);
                    const uint32_t ulp = float_ulp_diff(r_sc, r_avx);
                    if (ulp > max_ulp_avx2_iq3s) { max_ulp_avx2_iq3s = ulp; }
                    CHECK(ulp == 0u);
                }
                double l1_norm = 0.0;
                for (int b = 0; b < nb; ++b) {
                    const double dw = (double) moe_cpu_f16_to_f32(bx[(size_t) b].d);
                    for (int g = 0; g < 8; ++g) {
                        const auto & yb = by[(size_t) (b * 8 + g)];
                        const double d8 = (double) moe_cpu_f16_to_f32(yb.d);
                        const int32_t ls = 1 + 2 * (int32_t) ((bx[(size_t) b].scales[g >> 1] >> ((g & 1) * 4)) & 0x0Fu);
                        int32_t sumi = 0;
                        const uint32_t qh = bx[(size_t) b].qh[g];
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t idx0 = (uint32_t) bx[(size_t) b].qs[8 * g + 2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100u);
                            const uint32_t idx1 = (uint32_t) bx[(size_t) b].qs[8 * g + 2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100u);
                            const uint8_t  sg   = bx[(size_t) b].signs[4 * g + l];
                            const uint32_t v0   = ref_apply_ksigns(moe_cpu_iq3s_grid[idx0], (uint8_t) (sg & 0x0Fu));
                            const uint32_t v1   = ref_apply_ksigns(moe_cpu_iq3s_grid[idx1], (uint8_t) (sg >> 4));
                            sumi = ref_dp4a_s8(v0, ref_ld32(yb.qs, 2 * l + 0), sumi);
                            sumi = ref_dp4a_s8(v1, ref_ld32(yb.qs, 2 * l + 1), sumi);
                        }
                        l1_norm += std::fabs(dw * d8 * (double) (sumi * ls));
                    }
                }
                const double denom = std::max<double>(1.0, l1_norm);
                const double rel   = std::fabs((double) r_sc - (double) r_gpu) / denom;
                if (rel > max_rel_gpu_iq3s) { max_rel_gpu_iq3s = rel; }
                CHECK(rel < 2e-6);
            }
        }

        // Standalone GEMV + Fused SwiGLU for IQ3_S (strided, non-multiple-of-32 rows)
        const int nrows = 37;
        const int ncols = 512;
        const size_t row_b  = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_IQ3_S, ncols);
        const size_t stride = row_b * 2u;
        std::vector<uint8_t> up_buf((size_t) nrows * stride, 0);
        std::vector<uint8_t> gt_buf((size_t) nrows * stride, 0);
        std::vector<moe_cpu_block_q8_1> y((size_t) (ncols / 32));
        for (size_t i = 0; i < up_buf.size(); ++i) {
            up_buf[i] = (uint8_t) dist_u8(rng);
            gt_buf[i] = (uint8_t) dist_u8(rng);
        }
        for (int r = 0; r < nrows; ++r) {
            for (int b = 0; b < ncols / 256; ++b) {
                auto * bu = (moe_cpu_block_iq3_s *) (up_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_iq3_s));
                auto * bg = (moe_cpu_block_iq3_s *) (gt_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_iq3_s));
                bu->d = f32_to_f16(0.05f * dist_sc(rng));
                bg->d = f32_to_f16(0.05f * dist_sc(rng));
            }
        }
        for (auto & yb : y) {
            yb.d = f32_to_f16(0.1f * dist_sc(rng));
            yb.s = 0u;
            for (int k = 0; k < 32; ++k) { yb.qs[k] = (int8_t) dist_i8(rng); }
        }
        std::vector<float> gemv_sc((size_t) nrows), gemv_ax((size_t) nrows);
        std::vector<float> glu_sc((size_t) nrows),  glu_ax((size_t) nrows);
        moe_cpu_gemv_rows(MOE_CPU_QTYPE_IQ3_S, up_buf.data(), stride, y.data(), ncols, gemv_sc.data(), 0, nrows, false);
        moe_cpu_gemv_rows(MOE_CPU_QTYPE_IQ3_S, up_buf.data(), stride, y.data(), ncols, gemv_ax.data(), 0, nrows, can_avx2);
        moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_IQ3_S, up_buf.data(), stride, gt_buf.data(), stride,
                              y.data(), ncols, MOE_CPU_GLU_SWIGLU, 0.0f, glu_sc.data(), 0, nrows, false);
        moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_IQ3_S, up_buf.data(), stride, gt_buf.data(), stride,
                              y.data(), ncols, MOE_CPU_GLU_SWIGLU, 0.0f, glu_ax.data(), 0, nrows, can_avx2);
        for (int r = 0; r < nrows; ++r) {
            CHECK(float_ulp_diff(gemv_sc[(size_t) r], gemv_ax[(size_t) r]) == 0u);
            CHECK(float_ulp_diff(glu_sc[(size_t) r],  glu_ax[(size_t) r])  == 0u);
        }
    }

    // 2F. IQ2_S x Q8_1 (all 1024 grid indices, all sign bits, scales 0..15, pos/neg/zero/subnormal d, ncols 256..4096)
    {
        const int dims[] = { 1, 2, 8, 16 };  // ncols = 256, 512, 2048, 4096
        for (int nb : dims) {
            for (int trial = 0; trial < 8; ++trial) {
                std::vector<moe_cpu_block_iq2_s> bx((size_t) nb);
                std::vector<moe_cpu_block_q8_1>  by((size_t) nb * 8u);
                for (int b = 0; b < nb; ++b) {
                    auto & blk = bx[(size_t) b];
                    if (trial == 0) {  // zero d
                        std::memset(&blk, 0, sizeof(blk));
                    } else if (trial == 1 || trial == 2) {  // exhaustive grid sweep covering all 0..1023 + all signs/scales
                        const int base_idx = (trial == 1) ? 0 : 512;
                        blk.d = f32_to_f16((trial == 1) ? 0.5f : -0.75f);
                        for (int g = 0; g < 8; ++g) {
                            uint8_t qh_byte = 0;
                            for (int l = 0; l < 4; ++l) {
                                const int idx = (base_idx + b * 32 + g * 4 + l) & 1023;
                                blk.qs[4 * g + l]      = (uint8_t) (idx & 0xFF);
                                qh_byte               |= (uint8_t) (((idx >> 8) & 3) << (2 * l));
                                blk.qs[32 + 4 * g + l] = (uint8_t) ((b * 32 + g * 4 + l) & 0xFF);
                            }
                            blk.qh[g]     = qh_byte;
                            blk.scales[g] = (uint8_t) (((b * 8 + g) & 0x0F) | (((b * 8 + g + 7) & 0x0F) << 4));
                        }
                    } else if (trial == 3) {  // worst-case max grid/signs/scales, y=-128
                        blk.d = f32_to_f16(-3.25f);
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = 0xFFu; }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = 0xFFu; }
                        for (int k = 0; k < 8;  ++k) { blk.scales[k] = 0xFFu; }
                    } else if (trial == 4) {  // subnormal d
                        blk.d = 0x001Du;
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.scales[k] = (uint8_t) dist_u8(rng); }
                    } else {  // general randomized
                        blk.d = f32_to_f16(dist_sc(rng));
                        for (int k = 0; k < 64; ++k) { blk.qs[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.qh[k] = (uint8_t) dist_u8(rng); }
                        for (int k = 0; k < 8;  ++k) { blk.scales[k] = (uint8_t) dist_u8(rng); }
                    }
                    for (int s = 0; s < 8; ++s) {
                        auto & y = by[(size_t) (b * 8 + s)];
                        y.d = (trial == 0) ? 0u : f32_to_f16(dist_sc(rng));
                        y.s = 0x7FFFu;  // poisoned ds.y
                        for (int k = 0; k < 32; ++k) {
                            y.qs[k] = (trial == 3) ? (int8_t) -128 : (int8_t) dist_i8(rng);
                        }
                    }
                }
                const float r_sc  = moe_cpu_vec_dot_iq2_s_q8_1_scalar(bx.data(), by.data(), nb);
                const float r_gpu = gpu_ref_iq2_s_q8_1(bx.data(), by.data(), nb);
                if (can_avx2) {
                    const float r_avx = moe_cpu_vec_dot_dispatch(
                            MOE_CPU_QTYPE_IQ2_S, bx.data(), by.data(), nb * 256, true);
                    const uint32_t ulp = float_ulp_diff(r_sc, r_avx);
                    if (ulp > max_ulp_avx2_iq2s) { max_ulp_avx2_iq2s = ulp; }
                    CHECK(ulp == 0u);
                }
                double l1_norm = 0.0;
                for (int b = 0; b < nb; ++b) {
                    const double dw = (double) moe_cpu_f16_to_f32(bx[(size_t) b].d);
                    for (int g = 0; g < 8; ++g) {
                        const auto & yb = by[(size_t) (b * 8 + g)];
                        const double d8 = (double) moe_cpu_f16_to_f32(yb.d);
                        const uint32_t qh = bx[(size_t) b].qh[g];
                        int32_t sumi0 = 0, sumi1 = 0;
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t idx = (uint32_t) bx[(size_t) b].qs[4 * g + l] | ((qh << (8 - 2 * l)) & 0x300u);
                            const uint64_t g64 = moe_cpu_iq2s_grid[idx];
                            const uint8_t  sg  = bx[(size_t) b].qs[32 + 4 * g + l];
                            const uint32_t v0  = ref_apply_ksigns((uint32_t) (g64 & 0xFFFFFFFFull), (uint8_t) (sg & 0x0Fu));
                            const uint32_t v1  = ref_apply_ksigns((uint32_t) (g64 >> 32),           (uint8_t) (sg >> 4));
                            int32_t dp = ref_dp4a_s8(v0, ref_ld32(yb.qs, 2 * l + 0), 0);
                            dp         = ref_dp4a_s8(v1, ref_ld32(yb.qs, 2 * l + 1), dp);
                            if (l < 2) { sumi0 += dp; } else { sumi1 += dp; }
                        }
                        const int32_t ls0  = (int32_t) (bx[(size_t) b].scales[g] & 0x0Fu);
                        const int32_t ls1  = (int32_t) (bx[(size_t) b].scales[g] >> 4);
                        const int32_t sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
                        l1_norm += std::fabs(dw * d8 * (double) sumi);
                    }
                }
                const double denom = std::max<double>(1.0, l1_norm);
                const double rel   = std::fabs((double) r_sc - (double) r_gpu) / denom;
                if (rel > max_rel_gpu_iq2s) { max_rel_gpu_iq2s = rel; }
                CHECK(rel < 2e-6);
            }
        }

        // Standalone GEMV + Fused SwiGLU for IQ2_S (strided, non-multiple-of-32 rows)
        const int nrows = 37;
        const int ncols = 512;
        const size_t row_b  = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_IQ2_S, ncols);
        const size_t stride = row_b * 2u;
        std::vector<uint8_t> up_buf((size_t) nrows * stride, 0);
        std::vector<uint8_t> gt_buf((size_t) nrows * stride, 0);
        std::vector<moe_cpu_block_q8_1> y((size_t) (ncols / 32));
        for (size_t i = 0; i < up_buf.size(); ++i) {
            up_buf[i] = (uint8_t) dist_u8(rng);
            gt_buf[i] = (uint8_t) dist_u8(rng);
        }
        for (int r = 0; r < nrows; ++r) {
            for (int b = 0; b < ncols / 256; ++b) {
                auto * bu = (moe_cpu_block_iq2_s *) (up_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_iq2_s));
                auto * bg = (moe_cpu_block_iq2_s *) (gt_buf.data() + (size_t) r * stride + (size_t) b * sizeof(moe_cpu_block_iq2_s));
                bu->d = f32_to_f16(0.05f * dist_sc(rng));
                bg->d = f32_to_f16(0.05f * dist_sc(rng));
            }
        }
        for (auto & yb : y) {
            yb.d = f32_to_f16(0.1f * dist_sc(rng));
            yb.s = 0u;
            for (int k = 0; k < 32; ++k) { yb.qs[k] = (int8_t) dist_i8(rng); }
        }
        std::vector<float> gemv_sc((size_t) nrows), gemv_ax((size_t) nrows);
        std::vector<float> glu_sc((size_t) nrows),  glu_ax((size_t) nrows);
        moe_cpu_gemv_rows(MOE_CPU_QTYPE_IQ2_S, up_buf.data(), stride, y.data(), ncols, gemv_sc.data(), 0, nrows, false);
        moe_cpu_gemv_rows(MOE_CPU_QTYPE_IQ2_S, up_buf.data(), stride, y.data(), ncols, gemv_ax.data(), 0, nrows, can_avx2);
        moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_IQ2_S, up_buf.data(), stride, gt_buf.data(), stride,
                              y.data(), ncols, MOE_CPU_GLU_SWIGLU, 0.0f, glu_sc.data(), 0, nrows, false);
        moe_cpu_gemv_glu_rows(MOE_CPU_QTYPE_IQ2_S, up_buf.data(), stride, gt_buf.data(), stride,
                              y.data(), ncols, MOE_CPU_GLU_SWIGLU, 0.0f, glu_ax.data(), 0, nrows, can_avx2);
        for (int r = 0; r < nrows; ++r) {
            CHECK(float_ulp_diff(gemv_sc[(size_t) r], gemv_ax[(size_t) r]) == 0u);
            CHECK(float_ulp_diff(glu_sc[(size_t) r],  glu_ax[(size_t) r])  == 0u);
        }
    }

    if (falsify) {
        // Intentional Release-active invariant break to prove non-vacuity under -DNDEBUG.
        const float broken = 1.0f;
        const float expect = 2.0f;
        CHECK(float_ulp_diff(broken, expect) == 0u);
    }

    std::printf("[PASS] test_quant_exactness (avx2=%s | avx2_vs_scalar max_ulp: Q8_0=%u Q4_K=%u Q6_K=%u IQ3_S=%u IQ2_S=%u | "
                "vs_gpu_ref: Q8_0_1blk=%u ULP, max_rel Q8_0=%.2e Q4_K=%.2e Q6_K=%.2e IQ3_S=%.2e IQ2_S=%.2e)\n",
                can_avx2 ? "ON" : "SCALAR",
                max_ulp_avx2_q8, max_ulp_avx2_q4k, max_ulp_avx2_q6k, max_ulp_avx2_iq3s, max_ulp_avx2_iq2s,
                max_ulp_gpu_q8_1, max_rel_gpu_q8, max_rel_gpu_q4k, max_rel_gpu_q6k, max_rel_gpu_iq3s, max_rel_gpu_iq2s);
}

// =================================================================================================
// Test 3: Mock End-to-End Multi-Device Doorbell + Worker Pool Concurrency & Clean Teardown (128x)
// =================================================================================================

static void test_mock_doorbell_and_pool() {
    constexpr int kRows = 128;
    constexpr int kCols = 512;
    constexpr int kIter = 128;
    const size_t row_b = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_Q4_K, kCols);

    std::mt19937 rng(0x12345678u);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-127, 127);

    std::vector<uint8_t> weights((size_t) kRows * row_b);
    for (size_t i = 0; i < weights.size(); ++i) { weights[i] = (uint8_t) dist_u8(rng); }
    for (int r = 0; r < kRows; ++r) {
        for (int b = 0; b < kCols / 256; ++b) {
            auto * blk = (moe_cpu_block_q4_K *) (weights.data() + (size_t) r * row_b + (size_t) b * sizeof(moe_cpu_block_q4_K));
            blk->d    = f32_to_f16(0.03f);
            blk->dmin = f32_to_f16(0.01f);
        }
    }
    std::vector<moe_cpu_block_q8_1> x((size_t) (kCols / 32));
    for (auto & yb : x) {
        yb.d = f32_to_f16(0.125f);
        yb.s = 0u;
        for (int k = 0; k < 32; ++k) { yb.qs[k] = (int8_t) dist_i8(rng); }
    }

    std::vector<float> ref_out((size_t) kRows, 0.0f);
    moe_cpu_gemv_rows(MOE_CPU_QTYPE_Q4_K, weights.data(), row_b, x.data(), kCols, ref_out.data(), 0, kRows, false);

    moe_cpu_worker_pool pool;
    pool.configure_threads(4);
    CHECK(!pool.is_started());  // strictly lazy until first real batch

    // Simulate 2 independent device doorbells running 128 back-to-back iterations concurrently.
    struct mock_doorbell {
        std::atomic<uint32_t> req_seq{0};
        std::atomic<uint32_t> done_seq{0};
        std::atomic<bool>     stop{false};
        std::vector<float>    out;
    };
    mock_doorbell db[2];
    db[0].out.resize((size_t) kRows, 0.0f);
    db[1].out.resize((size_t) kRows, 0.0f);

    const bool use_avx2 = moe_cpu_host_has_avx2_fma();
    std::thread dispatchers[2];
    for (int d = 0; d < 2; ++d) {
        dispatchers[d] = std::thread([&, d]() {
            uint32_t seen = 0u;
            while (!db[d].stop.load(std::memory_order_acquire)) {
                const uint32_t rq = db[d].req_seq.load(std::memory_order_acquire);
                if (rq == seen) {
                    std::this_thread::yield();
                    continue;
                }
                seen = rq;
                moe_cpu_gemv_task tk{};
                tk.qtype         = MOE_CPU_QTYPE_Q4_K;
                tk.up_base       = weights.data();
                tk.up_row_stride = row_b;
                tk.x_q8_1        = x.data();
                tk.out           = db[d].out.data();
                tk.ncols_x       = kCols;
                tk.nrows_x       = kRows;
                pool.run_batch(&tk, 1, use_avx2);
                db[d].done_seq.store(rq, std::memory_order_release);
            }
        });
    }

    for (int it = 1; it <= kIter; ++it) {
        for (int d = 0; d < 2; ++d) {
            std::fill(db[d].out.begin(), db[d].out.end(), 0.0f);
            db[d].req_seq.store((uint32_t) it, std::memory_order_release);
        }
        for (int d = 0; d < 2; ++d) {
            while (db[d].done_seq.load(std::memory_order_acquire) < (uint32_t) it) {
                std::this_thread::yield();
            }
            for (int r = 0; r < kRows; ++r) {
                CHECK(float_ulp_diff(db[d].out[(size_t) r], ref_out[(size_t) r]) == 0u);
            }
        }
    }

    CHECK(pool.is_started());
    for (int d = 0; d < 2; ++d) {
        db[d].stop.store(true, std::memory_order_release);
        dispatchers[d].join();
    }
    pool.shutdown();
    CHECK(!pool.is_started());

    // Verify clean restart after shutdown (model reload lifecycle).
    std::vector<float> out2((size_t) kRows, 0.0f);
    moe_cpu_gemv_task tk2{};
    tk2.qtype         = MOE_CPU_QTYPE_Q4_K;
    tk2.up_base       = weights.data();
    tk2.up_row_stride = row_b;
    tk2.x_q8_1        = x.data();
    tk2.out           = out2.data();
    tk2.ncols_x       = kCols;
    tk2.nrows_x       = kRows;
    pool.run_batch(&tk2, 1, use_avx2);
    for (int r = 0; r < kRows; ++r) {
        CHECK(float_ulp_diff(out2[(size_t) r], ref_out[(size_t) r]) == 0u);
    }
    pool.shutdown();
    CHECK(!pool.is_started());

    // Phase 2b: 2,000-iteration rapid hot-window tiny-batch stress (1..4 experts, >250 ring wraps).
    // Stack-local task structs are immediately overwritten with invalid sentinels upon run_batch()
    // return to prove zero use-after-free under non-straggler done_tiles completion.
    {
        constexpr int kTinyRows = 2 * moe_cpu_worker_pool::kRowTile;  // 2 tiles -> wakes helpers
        constexpr int kStressIt = 2000;
        moe_cpu_worker_pool stress_pool;
        stress_pool.configure_threads(6);
        std::vector<float> tiny_out((size_t) 4 * (size_t) kTinyRows, 0.0f);

        for (int it = 0; it < kStressIt; ++it) {
            const int n_exp = (it % 4) + 1;
            std::fill(tiny_out.begin(), tiny_out.begin() + (ptrdiff_t) n_exp * kTinyRows, 0.0f);
            {
                moe_cpu_gemv_task stack_tasks[4]{};
                for (int e = 0; e < n_exp; ++e) {
                    stack_tasks[e].qtype         = MOE_CPU_QTYPE_Q4_K;
                    stack_tasks[e].up_base       = weights.data();
                    stack_tasks[e].up_row_stride = row_b;
                    stack_tasks[e].x_q8_1        = x.data();
                    stack_tasks[e].out           = tiny_out.data() + (size_t) e * (size_t) kTinyRows;
                    stack_tasks[e].ncols_x       = kCols;
                    stack_tasks[e].nrows_x       = kTinyRows;
                }
                stress_pool.run_batch(stack_tasks, n_exp, use_avx2);
                std::memset(stack_tasks, 0xCC, sizeof(stack_tasks));
            }
            for (int e = 0; e < n_exp; ++e) {
                for (int r = 0; r < kTinyRows; ++r) {
                    CHECK(float_ulp_diff(tiny_out[(size_t) e * (size_t) kTinyRows + (size_t) r], ref_out[(size_t) r]) == 0u);
                }
            }
        }
        CHECK(stress_pool.batch_epochs() == (uint64_t) kStressIt);
        stress_pool.shutdown();
        CHECK(!stress_pool.is_started());
    }

    // Phase 2b: 200x hot->sleep->wake transitions (sleeping >4 ms across cycles to verify Dekker seq_cst zero lost wakeups).
    {
        constexpr int kWakeRows = 2 * moe_cpu_worker_pool::kRowTile;
        constexpr int kWakeCycles = 200;
        moe_cpu_worker_pool wake_pool;
        wake_pool.configure_threads(4);
        std::vector<float> wake_out((size_t) kWakeRows, 0.0f);
        moe_cpu_gemv_task tk{};
        tk.qtype         = MOE_CPU_QTYPE_Q4_K;
        tk.up_base       = weights.data();
        tk.up_row_stride = row_b;
        tk.x_q8_1        = x.data();
        tk.out           = wake_out.data();
        tk.ncols_x       = kCols;
        tk.nrows_x       = kWakeRows;

        for (int c = 0; c < kWakeCycles; ++c) {
            std::fill(wake_out.begin(), wake_out.end(), 0.0f);
            wake_pool.run_batch(&tk, 1, use_avx2);
            for (int r = 0; r < kWakeRows; ++r) {
                CHECK(float_ulp_diff(wake_out[(size_t) r], ref_out[(size_t) r]) == 0u);
            }
            // Sleep >4 ms periodically (exceeding 3 ms worker hot window) to force full park/wake cycles.
            if ((c % 4) == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        CHECK(wake_pool.batch_epochs() == (uint64_t) kWakeCycles);
        wake_pool.shutdown();
        CHECK(!wake_pool.is_started());
    }

    // R5 Part 1: Single-tile (n_tiles == 1) caller-direct fast path vs multi-tile (n_tiles > 1) wakeup.
    {
        constexpr int kOneTileRows = moe_cpu_worker_pool::kRowTile;
        constexpr int kTwoTileRows = 2 * moe_cpu_worker_pool::kRowTile;
        moe_cpu_worker_pool fast_pool;
        fast_pool.configure_threads(4);
        CHECK(!fast_pool.is_started());
        CHECK(fast_pool.batch_epochs() == 0u);

        std::vector<float> out1((size_t) kOneTileRows, 0.0f);
        moe_cpu_gemv_task tk1{};
        tk1.qtype         = MOE_CPU_QTYPE_Q4_K;
        tk1.up_base       = weights.data();
        tk1.up_row_stride = row_b;
        tk1.x_q8_1        = x.data();
        tk1.out           = out1.data();
        tk1.ncols_x       = kCols;
        tk1.nrows_x       = kOneTileRows;
        for (int it = 0; it < 16; ++it) {
            std::fill(out1.begin(), out1.end(), 0.0f);
            fast_pool.run_batch(&tk1, 1, use_avx2);
            for (int r = 0; r < kOneTileRows; ++r) {
                CHECK(float_ulp_diff(out1[(size_t) r], ref_out[(size_t) r]) == 0u);
            }
        }
        // Single tile must execute directly on caller without starting or waking helpers.
        CHECK(!fast_pool.is_started());
        CHECK(fast_pool.batch_epochs() == 0u);

        // Multi-tile (2 tiles) starts and wakes helpers exactly once per batch.
        std::vector<float> out2t((size_t) kTwoTileRows, 0.0f);
        moe_cpu_gemv_task tk2t = tk1;
        tk2t.out     = out2t.data();
        tk2t.nrows_x = kTwoTileRows;
        fast_pool.run_batch(&tk2t, 1, use_avx2);
        CHECK(fast_pool.is_started());
        CHECK(fast_pool.batch_epochs() == 1u);
        for (int r = 0; r < kTwoTileRows; ++r) {
            CHECK(float_ulp_diff(out2t[(size_t) r], ref_out[(size_t) r]) == 0u);
        }

        // Subsequent single-tile call must still take caller-direct fast path (no extra epoch wakeup).
        std::fill(out1.begin(), out1.end(), 0.0f);
        fast_pool.run_batch(&tk1, 1, use_avx2);
        CHECK(fast_pool.batch_epochs() == 1u);
        for (int r = 0; r < kOneTileRows; ++r) {
            CHECK(float_ulp_diff(out1[(size_t) r], ref_out[(size_t) r]) == 0u);
        }
        fast_pool.shutdown();
        CHECK(!fast_pool.is_started());
    }

    std::printf("[PASS] test_mock_doorbell_and_pool (%d iters x 2 mock devices + 2000x hot ring stress + 200x sleep/wake + single-tile fast-path + teardown/restart)\n", kIter);
}

// =================================================================================================
// Test 4: Patch 1 - Prefill Exclusion, Wall-Step ABBA Oracle, Micro-Bench & Dekker Wakeup Stress
// =================================================================================================

static void test_prefill_exclusion_and_unbounded_calib() {
    moe_cpu_pool_activation_plan plan{};
    plan.dormant           = false;
    plan.enabled           = true;
    plan.self_calibrate    = true;
    plan.initial_pcie_frac = 0.25;
    plan.worker_threads    = 12;

    moe_cpu_pool_calibrator cal;
    cal.configure(plan, /*link_gbs=*/28.0, /*force_cpu_on=*/false);

    // 1. Prefill exclusion: 100 prefill windows (active_rows=512 > 4) must not increment updates_,
    //    must not disable calibration, and must not trigger dma_won.
    for (int w = 0; w < 100; ++w) {
        const double u = cal.observe(/*elapsed_us=*/2000.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/512);
        CHECK(u < 0.0);
    }
    CHECK(cal.updates() == 0);
    CHECK(cal.calibrating());
    CHECK(!cal.dma_won());
    CHECK(cal.enabled());
    CHECK(std::fabs(cal.current_pcie_frac() - 0.25) < 1e-9);

    // 2. Subsequent decode windows immediately use the untouched first-window budget (12 windows).
    for (int w = 0; w < 12; ++w) {
        (void) cal.observe(/*elapsed_us=*/160.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
    }
    CHECK(cal.updates() == 1);
    CHECK(cal.calibrating());
    CHECK(!cal.dma_won());

    // 3. No permanent freeze at updates_ >= 4: feed 5 more 64-window decode epochs (total 6 updates),
    //    and verify EMA smoothing + 0.095 hysteresis suppress noisy single-step 0.05 oscillation.
    for (int ep = 0; ep < 5; ++ep) {
        for (int w = 0; w < 64; ++w) {
            const double u = cal.observe(/*elapsed_us=*/160.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
            CHECK(u < 0.0);  // steady bandwidth -> 0 noisy pcie_frac updates
        }
    }
    CHECK(cal.updates() == 6);
    CHECK(cal.calibrating());
    CHECK(!cal.dma_won());
    CHECK(std::fabs(cal.last_cpu_gbs() - 50.0) < 1e-6);

    // Single noisy slow epoch (20 GB/s) is EMA-smoothed (0.7*50 + 0.3*20 = 41 GB/s) and absorbed by hysteresis.
    double noisy_u = -1.0;
    for (int w = 0; w < 64; ++w) {
        const double u = cal.observe(/*elapsed_us=*/400.0, /*expert_bytes=*/8.0e6, /*jobs=*/4, /*active_rows=*/1);
        if (u >= 0.0) {
            noisy_u = u;
        }
    }
    CHECK(cal.updates() == 7);
    CHECK(std::fabs(cal.last_cpu_gbs() - 41.0) < 1e-6);
    CHECK(noisy_u < 0.0);

    std::printf("[PASS] test_prefill_exclusion_and_unbounded_calib (100x prefill excluded + 64-win EMA + 0.095 hysteresis)\n");
}

static void test_wallstep_abba_oracle() {
    auto step_sim = [](moe_cpu_pool_wallstep_oracle & oracle,
                       int64_t & now_ns,
                       double gpu_us,
                       double cpu_us,
                       int ntok,
                       double hit_rate) -> moe_cpu_pool_oracle_decision {
        const bool is_dma = (oracle.live_pcie_q16() >= 65536u);
        const double dt_us = is_dma ? gpu_us : cpu_us;
        now_ns += (int64_t) std::llround(dt_us * 1000.0);
        return oracle.observe_pass(now_ns, ntok, hit_rate);
    };

    // Case 1: Single-split CPU wins (A = 33000 us vs B = 23000 us) with interspersed prefill (ntok=512),
    // non-MoE passes (ntok=0), and turn pauses (800 ms).
    {
        moe_cpu_pool_wallstep_oracle oracle;
        oracle.configure(/*enable=*/true, /*cand_pcie_frac=*/0.25, /*max_decode_rows=*/4);
        CHECK(oracle.enabled());
        CHECK(oracle.state() == MOE_CPU_ORACLE_WARMUP);
        CHECK(oracle.live_pcie_q16() < 65536u);

        int64_t now_ns = 1000000000LL;
        auto d0 = oracle.observe_pass(now_ns, 1, 0.80);
        CHECK(!d0.decided);

        int n_decided = 0;
        for (int step = 0; step < 160 && oracle.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++step) {
            if (step == 3 || step == 19 || step == 41) {
                now_ns += 250000LL * 1000LL;  // 250 ms prefill
                const auto dp = oracle.observe_pass(now_ns, 512, 0.80);
                CHECK(!dp.decided && !dp.changed);
                now_ns += 120000LL * 1000LL;
                const auto da = oracle.observe_pass(now_ns, 1, 0.80);
                CHECK(!da.decided && !da.changed);
            }
            if (step == 10 || step == 33) {
                now_ns += 800000LL * 1000LL;  // 800 ms turn pause
                const auto do_out = oracle.observe_pass(now_ns, 1, 0.80);
                CHECK(!do_out.decided && !do_out.changed);
            }
            if ((step % 5) == 2) {
                const auto dnm = oracle.observe_pass(now_ns + 500000LL, 0, 0.80);
                CHECK(!dnm.decided && !dnm.changed);
            }
            const auto dec = step_sim(oracle, now_ns, /*gpu_us=*/33000.0, /*cpu_us=*/23000.0, 1, 0.80);
            if (dec.decided) {
                ++n_decided;
                CHECK(dec.gpu_passes >= 16 && dec.cpu_passes >= 16);
            }
        }
        CHECK(n_decided == 1);
        CHECK(oracle.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
        CHECK(oracle.live_pcie_q16() == moe_cpu_pool_pcie_frac_to_q16(0.25));
        CHECK(std::fabs(oracle.last_avg_gpu_us() - 33000.0) < 1.0);
        CHECK(std::fabs(oracle.last_avg_cpu_us() - 23000.0) < 1.0);

        // Candidate refinement in STEADY_ACTIVE updates live_pcie_q16 and clamps to [0.10, 0.90].
        CHECK(oracle.set_cand_pcie_frac(0.40));
        CHECK(oracle.live_pcie_q16() == moe_cpu_pool_pcie_frac_to_q16(0.40));
        CHECK(oracle.set_cand_pcie_frac(0.02));
        CHECK(std::fabs(oracle.cand_pcie_frac() - 0.10) < 1e-9);
        CHECK(oracle.set_cand_pcie_frac(0.99));
        CHECK(std::fabs(oracle.cand_pcie_frac() - 0.90) < 1e-9);
    }

    // Case 2: GPU/PCIe wins (A = 20000 us vs B = 27000 us) -> initial ABBA triggers 1 backoff ABBA
    // (cand 0.25 -> 0.65), which also loses -> cleanly stands down to STEADY_DMA_ONLY.
    {
        moe_cpu_pool_wallstep_oracle oracle;
        oracle.configure(/*enable=*/true, /*cand_pcie_frac=*/0.25, /*max_decode_rows=*/4);
        int64_t now_ns = 1000000000LL;
        (void) oracle.observe_pass(now_ns, 1, 0.70);

        int n_decided = 0;
        bool saw_backoff = false;
        for (int step = 0; step < 280 && oracle.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++step) {
            const auto dec = step_sim(oracle, now_ns, /*gpu_us=*/20000.0, /*cpu_us=*/27000.0, 1, 0.70);
            if (dec.decided) {
                ++n_decided;
                CHECK(!dec.is_reprobe);
                if (dec.is_backoff) {
                    saw_backoff = true;
                    CHECK(dec.state == MOE_CPU_ORACLE_PROBE_ABBA);
                }
            }
        }
        CHECK(saw_backoff);
        CHECK(n_decided == 2);
        CHECK(oracle.backoff_tried());
        CHECK(oracle.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(oracle.live_pcie_q16() == 65536u);
    }

    // Case 3: Neutral / within noise (A = 20000 us vs B = 19800 us, +1% < 3% margin) at cand=0.75
    // (>= 0.70 so no backoff) -> STEADY_DMA_ONLY in 1 ABBA.
    {
        moe_cpu_pool_wallstep_oracle oracle;
        oracle.configure(/*enable=*/true, /*cand_pcie_frac=*/0.75, /*max_decode_rows=*/4);
        int64_t now_ns = 1000000000LL;
        (void) oracle.observe_pass(now_ns, 1, 0.85);

        bool saw_decision = false;
        for (int step = 0; step < 160; ++step) {
            const auto dec = step_sim(oracle, now_ns, /*gpu_us=*/20000.0, /*cpu_us=*/19800.0, 1, 0.85);
            if (dec.decided) {
                saw_decision = true;
                CHECK(!dec.is_backoff);
                CHECK(dec.state == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
                CHECK(dec.live_pcie_q16 == 65536u);
                break;
            }
        }
        CHECK(saw_decision);
        CHECK(!oracle.backoff_tried());
        CHECK(oracle.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(oracle.live_pcie_q16() == 65536u);
    }

    // Case 4: Time-windowed periodic re-probe (>= 256 passes && >= 30 s) & hysteresis
    // (CPU-wins -> GPU-wins stand-down -> weak +2.5% stays DMA-only -> strong >= 5% reactivates cleanly).
    {
        moe_cpu_pool_wallstep_oracle oracle;
        oracle.configure(/*enable=*/true, /*cand_pcie_frac=*/0.25, /*max_decode_rows=*/4);
        int64_t now_ns = 1000000000LL;
        (void) oracle.observe_pass(now_ns, 1, 0.80);

        for (int step = 0; step < 160 && oracle.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++step) {
            (void) step_sim(oracle, now_ns, 33000.0, 23000.0, 1, 0.80);
        }
        CHECK(oracle.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
        CHECK(oracle.decisions() == 1);

        // Workload shifts: GPU now beats CPU (A=20ms, B=24ms). 30s / 24ms = 1250 passes + reprobe.
        bool hit_standdown = false;
        for (int step = 0; step < 1600; ++step) {
            const auto dec = step_sim(oracle, now_ns, 20000.0, 24000.0, 1, 0.80);
            if (dec.decided) {
                CHECK(dec.is_reprobe);
                CHECK(dec.state == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
                CHECK(dec.live_pcie_q16 == 65536u);
                hit_standdown = true;
                break;
            }
        }
        CHECK(hit_standdown);
        CHECK(oracle.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(oracle.decisions() == 2);

        // CPU is only +2.5% faster (A=20000 vs B=19500, below 5% hysteresis) -> stays DMA-only.
        bool saw_weak_reprobe = false;
        for (int step = 0; step < 1800; ++step) {
            const auto dec = step_sim(oracle, now_ns, 20000.0, 19500.0, 1, 0.80);
            if (dec.decided) {
                CHECK(dec.is_reprobe);
                CHECK(dec.state == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
                CHECK(dec.live_pcie_q16 == 65536u);
                saw_weak_reprobe = true;
                break;
            }
        }
        CHECK(saw_weak_reprobe);
        CHECK(oracle.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(oracle.decisions() == 3);

        // Strong CPU win (A=30000 vs B=25000 -> +20% >= 5% hysteresis) -> cleanly re-activates.
        bool reactivated = false;
        for (int step = 0; step < 1300; ++step) {
            const auto dec = step_sim(oracle, now_ns, 30000.0, 25000.0, 1, 0.80);
            if (dec.decided) {
                CHECK(dec.is_reprobe);
                CHECK(dec.state == MOE_CPU_ORACLE_STEADY_ACTIVE);
                CHECK(dec.live_pcie_q16 < 65536u);
                reactivated = true;
                break;
            }
        }
        CHECK(reactivated);
        CHECK(oracle.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
        CHECK(oracle.live_pcie_q16() == moe_cpu_pool_pcie_frac_to_q16(0.25));
        CHECK(oracle.decisions() == 4);
    }

    // Case 5: Disabled oracle (explicit PCIE_FRAC or OFF/FORCE) is strictly inert.
    {
        moe_cpu_pool_wallstep_oracle oracle;
        oracle.configure(/*enable=*/false, /*cand_pcie_frac=*/0.20, /*max_decode_rows=*/4);
        CHECK(!oracle.enabled());
        CHECK(oracle.state() == MOE_CPU_ORACLE_DISABLED);
        const auto dec = oracle.observe_pass(1000000000LL, 1, 0.50);
        CHECK(!dec.changed && !dec.decided);
    }

    // Case 6: Multi-split (splits=42 / 40 MoE passes per token) synthetic simulation.
    // Each token has 39 x 30 us async host submits + 1 x 32000 us sync stall on Arm A (~829 us/pass)
    // vs 39 x 30 us + 1 x 22500 us on Arm B (~592 us/pass, +40.1% speedup).
    // Proves time-windowed mean us/pass is immune to 30 us intra-token launch noise.
    {
        moe_cpu_pool_wallstep_oracle oracle;
        oracle.configure(/*enable=*/true, /*cand_pcie_frac=*/0.25, /*max_decode_rows=*/4);
        int64_t now_ns = 1000000000LL;
        (void) oracle.observe_pass(now_ns, 1, 0.55);

        bool decided = false;
        for (int pass = 0; pass < 4000 && !decided; ++pass) {
            const bool is_dma  = (oracle.live_pcie_q16() >= 65536u);
            const bool is_sync = ((pass % 40) == 39);
            const double dt_us = is_sync ? (is_dma ? 32000.0 : 22500.0) : 30.0;
            now_ns += (int64_t) std::llround(dt_us * 1000.0);
            const auto dec = oracle.observe_pass(now_ns, 1, 0.55);
            if (dec.decided) {
                decided = true;
                CHECK(!dec.is_reprobe && !dec.is_backoff);
                CHECK(dec.state == MOE_CPU_ORACLE_STEADY_ACTIVE);
                CHECK(dec.live_pcie_q16 == moe_cpu_pool_pcie_frac_to_q16(0.25));
                // True means: A = 33170/40 = 829.25 us/pass, B = 23670/40 = 591.75 us/pass.
                CHECK(dec.avg_gpu_us > 700.0 && dec.avg_gpu_us < 950.0);
                CHECK(dec.avg_cpu_us > 500.0 && dec.avg_cpu_us < 700.0);
                CHECK(dec.avg_cpu_us < dec.avg_gpu_us * 0.80);
            }
        }
        CHECK(decided);
        CHECK(oracle.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
    }

    // Case 7: Backoff candidate (P2-2) test.
    // Arm B1 at cand=0.15 overloads CPU (28 ms vs 20 ms GPU), triggering automatic backoff cand2=0.60
    // which beats GPU (17 ms vs 20 ms) -> enters STEADY_ACTIVE at 0.60.
    {
        moe_cpu_pool_wallstep_oracle oracle;
        oracle.configure(/*enable=*/true, /*cand_pcie_frac=*/0.15, /*max_decode_rows=*/4);
        int64_t now_ns = 1000000000LL;
        (void) oracle.observe_pass(now_ns, 1, 0.70);

        bool saw_backoff = false;
        bool activated   = false;
        for (int step = 0; step < 300 && !activated; ++step) {
            const uint32_t q16 = oracle.live_pcie_q16();
            double dt_us = 20000.0;  // Arm A (GPU DMA)
            if (q16 < 65536u) {
                const double frac = (double) q16 / 65536.0;
                dt_us = (frac < 0.40) ? 28000.0 : 17000.0;
            }
            now_ns += (int64_t) std::llround(dt_us * 1000.0);
            const auto dec = oracle.observe_pass(now_ns, 1, 0.70);
            if (dec.decided) {
                if (dec.is_backoff) {
                    saw_backoff = true;
                    CHECK(std::fabs(dec.cand_pcie_frac - 0.15) < 1e-6);
                    CHECK(std::fabs(oracle.cand_pcie_frac() - 0.60) < 1e-6);
                    CHECK(dec.state == MOE_CPU_ORACLE_PROBE_ABBA);
                } else if (dec.state == MOE_CPU_ORACLE_STEADY_ACTIVE) {
                    activated = true;
                    CHECK(std::fabs(dec.cand_pcie_frac - 0.60) < 1e-6);
                    CHECK(dec.live_pcie_q16 == moe_cpu_pool_pcie_frac_to_q16(0.60));
                }
            }
        }
        CHECK(saw_backoff);
        CHECK(activated);
        CHECK(oracle.backoff_tried());
        CHECK(oracle.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
        CHECK(oracle.live_pcie_q16() == moe_cpu_pool_pcie_frac_to_q16(0.60));
    }

    // Case 8: High-residency (hit_rate=0.985) & slow-CPU (cpu_bench < 0.85 * link) reprobe suppression.
    {
        // 8a. High residency (hit_rate = 0.985 >= 0.95): immediate stand-down, zero reprobes over > 40s.
        moe_cpu_pool_wallstep_oracle o_hit;
        o_hit.configure(/*enable=*/true, /*cand_pcie_frac=*/0.75, /*max_decode_rows=*/4, 40.0, 28.0);
        int64_t now_ns = 1000000000LL;
        const auto d_init = o_hit.observe_pass(now_ns, 1, 0.985);
        CHECK(d_init.high_hit_standdown);
        CHECK(o_hit.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(o_hit.live_pcie_q16() == 65536u);
        const int d_before = o_hit.decisions();
        for (int step = 0; step < 2000; ++step) {
            const auto dec = step_sim(o_hit, now_ns, 25000.0, 15000.0, 1, 0.985);
            CHECK(!dec.decided);
            CHECK(o_hit.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
            CHECK(o_hit.live_pcie_q16() == 65536u);
        }
        CHECK(o_hit.reprobes() == 0);
        CHECK(o_hit.decisions() == d_before);

        // 8b. Slow CPU (cpu_bench=12.0 < 0.85 * link=28.0 = 23.8), even at low hit_rate=0.60: zero reprobes.
        moe_cpu_pool_wallstep_oracle o_slow;
        o_slow.configure(/*enable=*/true, /*cand_pcie_frac=*/0.75, /*max_decode_rows=*/4, 12.0, 28.0);
        now_ns = 1000000000LL;
        (void) o_slow.observe_pass(now_ns, 1, 0.60);
        for (int step = 0; step < 160 && o_slow.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++step) {
            (void) step_sim(o_slow, now_ns, 20000.0, 25000.0, 1, 0.60);
        }
        CHECK(o_slow.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        const int ds_before = o_slow.decisions();
        for (int step = 0; step < 2000; ++step) {
            const auto dec = step_sim(o_slow, now_ns, 25000.0, 15000.0, 1, 0.60);
            CHECK(!dec.decided);
            CHECK(o_slow.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
            CHECK(o_slow.live_pcie_q16() == 65536u);
        }
        CHECK(o_slow.reprobes() == 0);
        CHECK(o_slow.decisions() == ds_before);
    }

    // Case 9: High-hit-rate (0.984) immediate stand-down from WARMUP, PROBE_ABBA, and STEADY_ACTIVE,
    // negative sample sentinel (-1.0) immunity, 0.93 hysteresis lock, and 0.80 re-activation.
    {
        // 9a. Negative sentinel (-1.0) never stands down during WARMUP.
        moe_cpu_pool_wallstep_oracle o_neg;
        o_neg.configure(/*enable=*/true, /*cand_pcie_frac=*/0.25, /*max_decode_rows=*/4);
        int64_t now_ns = 1000000000LL;
        const auto d_neg = o_neg.observe_pass(now_ns, 1, -1.0);
        CHECK(!d_neg.high_hit_standdown);
        CHECK(o_neg.state() == MOE_CPU_ORACLE_WARMUP);
        CHECK(o_neg.live_pcie_q16() < 65536u);

        // 9b. From WARMUP -> immediate STEADY_DMA_ONLY on 0.984.
        const auto d_wu = o_neg.observe_pass(now_ns + 20000000LL, 1, 0.984);
        CHECK(d_wu.high_hit_standdown && d_wu.changed);
        CHECK(o_neg.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(o_neg.live_pcie_q16() == 65536u);

        // 9c. From PROBE_ABBA -> immediate STEADY_DMA_ONLY on 0.984.
        moe_cpu_pool_wallstep_oracle o_abba;
        o_abba.configure(/*enable=*/true, /*cand_pcie_frac=*/0.25, /*max_decode_rows=*/4);
        now_ns = 1000000000LL;
        (void) o_abba.observe_pass(now_ns, 1, 0.70);
        for (int step = 0; step < 60 && o_abba.state() != MOE_CPU_ORACLE_PROBE_ABBA; ++step) {
            (void) step_sim(o_abba, now_ns, 20000.0, 20000.0, 1, 0.70);
        }
        CHECK(o_abba.state() == MOE_CPU_ORACLE_PROBE_ABBA);
        now_ns += 20000000LL;
        const auto d_pa = o_abba.observe_pass(now_ns, 1, 0.984);
        CHECK(d_pa.high_hit_standdown);
        CHECK(o_abba.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(o_abba.live_pcie_q16() == 65536u);

        // 9d. From STEADY_ACTIVE -> immediate STEADY_DMA_ONLY on 0.984, 0 active batches after,
        // hysteresis at 0.93 (> 30 s, 0 reprobes), then REPROBE_CPU re-activation at 0.80.
        moe_cpu_pool_wallstep_oracle o_act;
        o_act.configure(/*enable=*/true, /*cand_pcie_frac=*/0.25, /*max_decode_rows=*/4);
        now_ns = 1000000000LL;
        (void) o_act.observe_pass(now_ns, 1, 0.70);
        for (int step = 0; step < 160 && o_act.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++step) {
            (void) step_sim(o_act, now_ns, 33000.0, 23000.0, 1, 0.70);
        }
        CHECK(o_act.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
        CHECK(o_act.live_pcie_q16() < 65536u);

        now_ns += 23000000LL;
        const auto d_sd = o_act.observe_pass(now_ns, 1, 0.984);
        CHECK(d_sd.high_hit_standdown && d_sd.changed);
        CHECK(o_act.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(o_act.live_pcie_q16() == 65536u);

        int active_batches = 0;
        for (int step = 0; step < 100; ++step) {
            (void) step_sim(o_act, now_ns, 20000.0, 10000.0, 1, 0.984);
            if (o_act.live_pcie_q16() < 65536u) {
                ++active_batches;
            }
        }
        CHECK(active_batches == 0);

        // Hysteresis: hit_rate drops to 0.93 (>= 0.92 floor) -> stays STEADY_DMA_ONLY for > 40 s.
        const int r_before = o_act.reprobes();
        for (int step = 0; step < 1700; ++step) {
            const auto dec = step_sim(o_act, now_ns, 25000.0, 15000.0, 1, 0.93);
            CHECK(!dec.decided);
            CHECK(o_act.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
            CHECK(o_act.live_pcie_q16() == 65536u);
        }
        CHECK(o_act.reprobes() == r_before);

        // Hit rate drops to 0.80 (< 0.92) with strong CPU win -> REPROBE_CPU re-activates cleanly.
        bool reactivated = false;
        for (int step = 0; step < 1400; ++step) {
            const auto dec = step_sim(o_act, now_ns, 30000.0, 20000.0, 1, 0.80);
            if (dec.decided) {
                CHECK(dec.is_reprobe);
                CHECK(dec.state == MOE_CPU_ORACLE_STEADY_ACTIVE);
                CHECK(dec.live_pcie_q16 < 65536u);
                reactivated = true;
                break;
            }
        }
        CHECK(reactivated);
        CHECK(o_act.reprobes() == r_before + 1);
        CHECK(o_act.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
    }

    // Case 10: A1/A2 warmup-ramp drift rejection & 1-shot retry cap.
    // Pass 1 (ramping): A1 = 800 us/pass, B1 = B2 = 530 us/pass, A2 = 340 us/pass.
    //   Naive avg(A1, A2) = 570 us vs B = 530 us would false-positive (+7.5% -> STEADY_ACTIVE),
    //   but A1 / A2 = 2.35x > 1.25x triggers one clean retry!
    // Pass 2 (settled): A1 = A2 = 340 us/pass, B1 = B2 = 400 us/pass -> STEADY_DMA_ONLY.
    {
        moe_cpu_pool_wallstep_oracle oracle;
        oracle.configure(/*enable=*/true, /*cand_pcie_frac=*/0.75, /*max_decode_rows=*/4);
        int64_t now_ns = 1000000000LL;
        (void) oracle.observe_pass(now_ns, 1, 0.80);

        int  drift_retries = 0;
        int  decided_count = 0;
        bool in_retry      = false;
        int  a_block_idx   = 0;  // tracks first A vs second A within each ABBA
        uint32_t prev_q16  = oracle.live_pcie_q16();
        bool saw_b_in_abba = false;

        for (int pass = 0; pass < 12000 && oracle.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++pass) {
            const auto st_now = oracle.state();
            const uint32_t q16 = oracle.live_pcie_q16();
            if (st_now == MOE_CPU_ORACLE_PROBE_ABBA && prev_q16 != q16 && q16 < 65536u) {
                saw_b_in_abba = true;
            } else if (st_now == MOE_CPU_ORACLE_PROBE_ABBA && prev_q16 != q16 && q16 >= 65536u && saw_b_in_abba) {
                a_block_idx = 1;  // A2 phase
            }
            prev_q16 = q16;

            double dt_us = 340.0;
            if (st_now == MOE_CPU_ORACLE_WARMUP) {
                dt_us = 800.0;
            } else if (st_now == MOE_CPU_ORACLE_PROBE_ABBA) {
                if (!in_retry) {
                    if (q16 >= 65536u) {
                        dt_us = (a_block_idx == 0) ? 800.0 : 340.0;
                    } else {
                        dt_us = 530.0;
                    }
                } else {
                    dt_us = (q16 >= 65536u) ? 340.0 : 400.0;
                }
            }
            now_ns += (int64_t) std::llround(dt_us * 1000.0);
            const auto dec = oracle.observe_pass(now_ns, 1, 0.80);
            if (dec.drift_retry) {
                ++drift_retries;
                CHECK(!dec.decided);
                CHECK(dec.avg_a1_us > 750.0 && dec.avg_a1_us < 850.0);
                CHECK(dec.avg_a2_us > 320.0 && dec.avg_a2_us < 360.0);
                CHECK(dec.state == MOE_CPU_ORACLE_PROBE_ABBA);
                in_retry      = true;
                a_block_idx   = 0;
                saw_b_in_abba = false;
                prev_q16      = dec.live_pcie_q16;
            }
            if (dec.decided) {
                ++decided_count;
                CHECK(in_retry);
                CHECK(dec.state == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
                CHECK(dec.live_pcie_q16 == 65536u);
            }
        }
        CHECK(drift_retries == 1);
        CHECK(decided_count == 1);
        CHECK(oracle.drift_retry_used());
        CHECK(oracle.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(oracle.live_pcie_q16() == 65536u);

        // 10b. Verify retry cap is strictly bounded to 1 (second drifting ABBA decides without looping).
        moe_cpu_pool_wallstep_oracle o_cap;
        o_cap.configure(/*enable=*/true, /*cand_pcie_frac=*/0.75, /*max_decode_rows=*/4);
        now_ns = 1000000000LL;
        (void) o_cap.observe_pass(now_ns, 1, 0.80);
        int cap_retries = 0;
        int cap_decided = 0;
        a_block_idx = 0;
        saw_b_in_abba = false;
        prev_q16 = o_cap.live_pcie_q16();
        for (int pass = 0; pass < 15000 && cap_decided == 0; ++pass) {
            const auto st_now = o_cap.state();
            const uint32_t q16 = o_cap.live_pcie_q16();
            if (st_now == MOE_CPU_ORACLE_PROBE_ABBA && prev_q16 != q16 && q16 < 65536u) {
                saw_b_in_abba = true;
            } else if (st_now == MOE_CPU_ORACLE_PROBE_ABBA && prev_q16 != q16 && q16 >= 65536u && saw_b_in_abba) {
                a_block_idx = 1;
            }
            prev_q16 = q16;
            const double dt_us = (q16 >= 65536u) ? ((a_block_idx == 0) ? 800.0 : 340.0) : 530.0;
            now_ns += (int64_t) std::llround(dt_us * 1000.0);
            const auto dec = o_cap.observe_pass(now_ns, 1, 0.80);
            if (dec.drift_retry) {
                ++cap_retries;
                a_block_idx = 0;
                saw_b_in_abba = false;
                prev_q16 = dec.live_pcie_q16;
            }
            if (dec.decided) {
                ++cap_decided;
            }
        }
        CHECK(cap_retries == 1);
        CHECK(cap_decided == 1);
    }

    std::printf("[PASS] test_wallstep_abba_oracle (time-windowed ABBA + splits=42 + P2-2 backoff + hit/drift/slow-CPU guards)\n");
}

static void test_startup_micro_bench() {
    const bool use_avx2 = moe_cpu_host_has_avx2_fma();
    const unsigned hc   = std::thread::hardware_concurrency();
    const int n_threads = (hc >= 4u) ? 4 : (hc > 0u ? (int) hc : 1);

    moe_cpu_worker_pool pool;
    pool.configure_threads(n_threads);

    const moe_cpu_qtype qtypes[] = {
        MOE_CPU_QTYPE_Q4_K,
        MOE_CPU_QTYPE_Q6_K,
        MOE_CPU_QTYPE_Q8_0,
        MOE_CPU_QTYPE_IQ3_S,
        MOE_CPU_QTYPE_IQ2_S,
    };

    for (moe_cpu_qtype qt : qtypes) {
        const auto t0  = std::chrono::steady_clock::now();
        const double gbs = moe_cpu_pool_micro_bench_gbs<moe_cpu_gemv_task>(
                pool, qt, /*ncols_x=*/2048, use_avx2, moe_cpu_row_bytes_for_qtype);
        const auto t1  = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        CHECK(std::isfinite(gbs) && gbs > 0.0);
        CHECK(ms < 500.0);
    }

    // Unsupported quant returns 0.0 cleanly.
    CHECK(moe_cpu_pool_micro_bench_gbs<moe_cpu_gemv_task>(
            pool, MOE_CPU_QTYPE_UNSUPPORTED, 2048, use_avx2, moe_cpu_row_bytes_for_qtype) == 0.0);

    // Planner incorporates measured cpu_bench_gbs instead of blind 3.5*threads heuristic.
    {
        moe_cpu_pool_activation_input in{};
        in.cfg                   = moe_cpu_pool_parse_config("auto", nullptr, nullptr, nullptr, 16);
        in.n_overflow_tables     = 32;
        in.vram_residency_frac   = 0.50;
        in.link_gbs              = 20.0;
        in.commit_headroom_bytes = (int64_t) 16 << 30;
        in.qtype                 = MOE_CPU_QTYPE_Q4_K;

        in.cpu_bench_gbs = 50.0;
        const auto p_fast = moe_cpu_pool_plan_activation(in);
        in.cpu_bench_gbs = 5.0;
        const auto p_slow = moe_cpu_pool_plan_activation(in);
        CHECK(p_fast.enabled && p_slow.enabled);
        CHECK(p_fast.initial_pcie_frac < p_slow.initial_pcie_frac);
    }

    pool.shutdown();
    std::printf("[PASS] test_startup_micro_bench (all 5 quants 48 MiB L3-evicting < 500 ms, finite positive GB/s, planner integration)\n");
}

static void test_dekker_wakeup_stress() {
    // Stress-test the exact Dekker seq_cst parking/wakeup protocol used by moe-cpu-pool.cu
    // dispatcher_loop() and notify_dispatcher_hot() across 500 rapid sleep/wake cycles.
    // Using a 100 ms fallback wait_for makes any single lost wakeup immediately visible as a
    // >= 100 ms stall.
    struct dekker_test_state {
        std::mutex              mu;
        std::condition_variable wake_cv;
        std::atomic<bool>       stop{false};
        std::atomic<bool>       dispatcher_sleeping{false};
        std::atomic<uint64_t>   wake_epoch{0};
        std::atomic<uint64_t>   req_seq{0};
        std::atomic<uint64_t>   done_seq{0};
    };

    dekker_test_state st;
    constexpr uint64_t kCycles = 500u;

    std::thread consumer([&]() {
        uint64_t last_seen = 0u;
        for (;;) {
            if (st.stop.load(std::memory_order_acquire)) {
                return;
            }
            const uint64_t r = st.req_seq.load(std::memory_order_acquire);
            if (r != last_seen) {
                last_seen = r;
                st.done_seq.store(r, std::memory_order_release);
                continue;
            }
            const uint64_t seen_wake = st.wake_epoch.load(std::memory_order_acquire);
            std::unique_lock<std::mutex> lk(st.mu);
            st.dispatcher_sleeping.store(true, std::memory_order_seq_cst);
            auto pred = [&]() {
                return st.stop.load(std::memory_order_acquire) ||
                       st.wake_epoch.load(std::memory_order_seq_cst) != seen_wake ||
                       st.req_seq.load(std::memory_order_acquire) != last_seen;
            };
            if (!pred()) {
                st.wake_cv.wait_for(lk, std::chrono::milliseconds(100), pred);
            }
            st.dispatcher_sleeping.store(false, std::memory_order_seq_cst);
        }
    });

    double max_wake_ms = 0.0;
    double sum_wake_ms = 0.0;
    for (uint64_t c = 1u; c <= kCycles; ++c) {
        // On alternating cycles, wait until consumer enters sleeping state to exercise the parked
        // path; on the other cycles, race right against the sleep transition to hammer Dekker.
        if ((c & 1u) == 0u) {
            for (int w = 0; w < 2000 && !st.dispatcher_sleeping.load(std::memory_order_acquire); ++w) {
                std::this_thread::yield();
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        st.req_seq.store(c, std::memory_order_release);
        st.wake_epoch.fetch_add(1u, std::memory_order_seq_cst);
        if (st.dispatcher_sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(st.mu);
            st.wake_cv.notify_one();
        }
        while (st.done_seq.load(std::memory_order_acquire) < c) {
            std::this_thread::yield();
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms > max_wake_ms) {
            max_wake_ms = ms;
        }
        sum_wake_ms += ms;
    }

    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.stop.store(true, std::memory_order_seq_cst);
        st.wake_epoch.fetch_add(1u, std::memory_order_seq_cst);
        st.wake_cv.notify_all();
    }
    consumer.join();

    CHECK(st.done_seq.load() == kCycles);
    CHECK(max_wake_ms < 50.0);
    CHECK((sum_wake_ms / (double) kCycles) < 2.0);
    std::printf("[PASS] test_dekker_wakeup_stress (%llu cycles, avg=%.3f ms, max=%.3f ms, 0 lost wakeups)\n",
                (unsigned long long) kCycles, sum_wake_ms / (double) kCycles, max_wake_ms);
}

// =================================================================================================
// Test 6 (wip/moe-cpu-overlap Patch 2): Per-Stream Doorbell Pool Isolation (B3)
// =================================================================================================

static void test_per_stream_doorbell_pool() {
    // Mirrors moe-cpu-pool.cu's per-stream doorbell slot pool (kMaxStreamSlots = 4, slot 0 allocated
    // at arming, slots 1..3 lazily bound): 4 concurrent mock streams complete with independent seq
    // numbers & payloads; a 5th stream fails soft to pure GPU; faulting stream 1 isolates ONLY slot 1.
    constexpr int kRows = 128;
    constexpr int kCols = 512;
    constexpr int kMaxStreamSlots = 4;
    constexpr int kIter = 64;
    const size_t row_b = moe_cpu_row_bytes_for_qtype(MOE_CPU_QTYPE_Q4_K, kCols);

    std::mt19937 rng(0xB3B3C0DEu);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-127, 127);

    std::vector<uint8_t> weights((size_t) kRows * row_b);
    for (size_t i = 0; i < weights.size(); ++i) { weights[i] = (uint8_t) dist_u8(rng); }
    for (int r = 0; r < kRows; ++r) {
        for (int b = 0; b < kCols / 256; ++b) {
            auto * blk = (moe_cpu_block_q4_K *) (weights.data() + (size_t) r * row_b + (size_t) b * sizeof(moe_cpu_block_q4_K));
            blk->d    = f32_to_f16(0.03f);
            blk->dmin = f32_to_f16(0.01f);
        }
    }

    // Distinct activation payload per stream so any cross-stream clobber is immediately detected.
    std::vector<std::vector<moe_cpu_block_q8_1>> x_streams(5);
    std::vector<std::vector<float>> ref_out(5, std::vector<float>((size_t) kRows, 0.0f));
    for (int sid = 0; sid < 5; ++sid) {
        x_streams[sid].resize((size_t) (kCols / 32));
        for (size_t b = 0; b < x_streams[sid].size(); ++b) {
            auto & yb = x_streams[sid][b];
            yb.d = f32_to_f16(0.0625f * (float) (sid + 1) * ((b & 1u) != 0u ? -1.0f : 1.0f));
            yb.s = (uint16_t) (sid * 13);
            for (int k = 0; k < 32; ++k) {
                yb.qs[k] = (int8_t) dist_i8(rng);
            }
        }
        moe_cpu_gemv_rows(MOE_CPU_QTYPE_Q4_K, weights.data(), row_b, x_streams[sid].data(), kCols,
                          ref_out[sid].data(), 0, kRows, false);
    }
    CHECK(float_ulp_diff(ref_out[0][0], ref_out[1][0]) != 0u || float_ulp_diff(ref_out[0][3], ref_out[1][3]) != 0u);

    // P1-2/P2-3: drive the REAL inline binding helper from moe-cpu-pool-plan.h with explicit `bound`.
    // Order A: Stream A (0x100) binds unbound slot 0, then nullptr must NOT collide -> slot 1.
    {
        moe_cpu_pool_stream_slot_table<kMaxStreamSlots> t;
        CHECK(t.add_slot(nullptr, /*is_bound=*/false));
        int si = -2;
        bool need = false;
        t.find_or_bind((void *) (uintptr_t) 0x100, /*allow_alloc=*/true, si, need);
        CHECK(si == 0 && !need && t.bound[0] && t.stream[0] == (void *) (uintptr_t) 0x100);
        t.find_or_bind(nullptr, true, si, need);
        CHECK(si == 1 && need);   // nullptr is a real stream key: no collision with Stream A
        CHECK(t.commit_alloc(si, nullptr));
        CHECK(t.bound[1] && t.stream[1] == nullptr && t.n_slots == 2);
        t.find_or_bind((void *) (uintptr_t) 0x100, true, si, need);
        CHECK(si == 0 && !need);
        t.find_or_bind(nullptr, true, si, need);
        CHECK(si == 1 && !need);
    }
    // Order B: nullptr binds slot 0 (bound=true), then Stream A must NOT steal slot 0 -> slot 1.
    {
        moe_cpu_pool_stream_slot_table<kMaxStreamSlots> t;
        CHECK(t.add_slot(nullptr, /*is_bound=*/false));
        int si = -2;
        bool need = false;
        t.find_or_bind(nullptr, true, si, need);
        CHECK(si == 0 && !need && t.bound[0] && t.stream[0] == nullptr);
        t.find_or_bind((void *) (uintptr_t) 0x100, true, si, need);
        CHECK(si == 1 && need);   // Stream A must not steal slot 0 from nullptr
        CHECK(t.commit_alloc(si, (void *) (uintptr_t) 0x100));
        CHECK(t.bound[1] && t.stream[1] == (void *) (uintptr_t) 0x100);
        t.find_or_bind(nullptr, true, si, need);
        CHECK(si == 0 && !need);
        t.find_or_bind((void *) (uintptr_t) 0x100, true, si, need);
        CHECK(si == 1 && !need);
        void * extra[3] = { (void *) (uintptr_t) 0x200, (void *) (uintptr_t) 0x300, (void *) (uintptr_t) 0x400 };
        for (int k = 0; k < 2; ++k) {
            t.find_or_bind(extra[k], true, si, need);
            CHECK(si == 2 + k && need);
            CHECK(t.commit_alloc(si, extra[k]));
        }
        t.find_or_bind(extra[2], true, si, need);
        CHECK(si == -1 && !need);   // 5th concurrent stream fail-soft
        CHECK(t.n_slots == kMaxStreamSlots);
        t.reset();
        CHECK(t.n_slots == 0 && !t.bound[0] && t.stream[0] == nullptr);
    }

    struct mock_stream_slot {
        std::vector<moe_cpu_block_q8_1> x;
        std::vector<float>       out;
        std::atomic<uint32_t>    req_seq{0};
        std::atomic<uint32_t>    done_seq{0};
        std::atomic<bool>        faulted{false};
        uint32_t                 last_seen = 0;
        uint32_t                 live_pcie_q16 = 65536u;
    };
    mock_stream_slot slots[kMaxStreamSlots];
    std::mutex bind_mu;
    moe_cpu_pool_stream_slot_table<kMaxStreamSlots> slot_table;
    CHECK(slot_table.add_slot(nullptr, /*is_bound=*/false));   // armed slot 0, unbound
    bool slot_ready[kMaxStreamSlots] = {};
    int slot_of_sid[5] = { -1, -1, -1, -1, -1 };
    std::atomic<int> n_slots{1};   // slot 0 allocated at device arming (single-stream doorbell)
    std::atomic<uint32_t> live_pcie_shadow{65536u};
    std::atomic<int> graph_invalidations{0};
    std::atomic<uint64_t> served_requests{0};
    std::atomic<bool> stop{false};
    std::atomic<int> rr{0};

    auto stream_key_of = [](int sid) -> void * {
        return (void *) (uintptr_t) (0x100u * (uintptr_t) (sid + 1));
    };
    auto sid_of_slot = [&](int si) -> int {
        for (int sid = 0; sid < 4; ++sid) {
            if (slot_of_sid[sid] == si) {
                return sid;
            }
        }
        return -1;
    };
    auto find_or_bind = [&](int sid, bool allow_alloc) -> int {
        std::lock_guard<std::mutex> blk(bind_mu);
        void * key = stream_key_of(sid);
        int si = -1;
        bool need_alloc = false;
        slot_table.find_or_bind(key, allow_alloc, si, need_alloc);
        if (si < 0) {
            return -1;   // fail-soft overflow (> 4 concurrent streams) -> pure GPU
        }
        if (need_alloc) {
            if (si >= kMaxStreamSlots || !slot_table.commit_alloc(si, key)) {
                return -1;
            }
        }
        if (!slot_ready[si]) {
            slots[si].faulted.store(false, std::memory_order_release);
            slots[si].req_seq.store(0u, std::memory_order_release);
            slots[si].done_seq.store(0u, std::memory_order_release);
            slots[si].last_seen     = 0u;
            slots[si].live_pcie_q16 = live_pcie_shadow.load(std::memory_order_acquire);
            slots[si].x   = x_streams[sid];
            slots[si].out.assign((size_t) kRows, 0.0f);
            slot_ready[si] = true;
            n_slots.store(slot_table.n_slots, std::memory_order_release);
        }
        slot_of_sid[sid] = si;
        return si;
    };
    auto mock_publish = [&](int sid) -> int {
        const int si = find_or_bind(sid, /*allow_alloc=*/true);
        if (si < 0) {
            return -1;
        }
        if (slots[si].faulted.load(std::memory_order_acquire)) {
            return -1;   // faulted slot -> inactive launch ctx (wait_and_accumulate no-op)
        }
        return si;
    };
    auto broadcast_pcie_q16 = [&](uint32_t q16) {
        live_pcie_shadow.store(q16, std::memory_order_release);
        const int ns = n_slots.load(std::memory_order_acquire);
        for (int i = 0; i < ns; ++i) {
            if (!slots[i].faulted.load(std::memory_order_acquire)) {
                slots[i].live_pcie_q16 = q16;
            }
        }
    };
    auto fault_slot = [&](int si) {
        slots[si].live_pcie_q16 = 65536u;
        slots[si].faulted.store(true, std::memory_order_release);
        graph_invalidations.fetch_add(1, std::memory_order_relaxed);
    };

    moe_cpu_worker_pool pool;
    pool.configure_threads(4);
    const bool use_avx2 = moe_cpu_host_has_avx2_fma();

    std::thread dispatcher([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            const int ns = n_slots.load(std::memory_order_acquire);
            bool handled = false;
            for (int k = 0; k < ns; ++k) {
                const int si = (rr.load(std::memory_order_relaxed) + k) % ns;
                if (slots[si].faulted.load(std::memory_order_acquire)) {
                    continue;
                }
                const uint32_t rq = slots[si].req_seq.load(std::memory_order_acquire);
                if (rq == slots[si].last_seen) {
                    continue;
                }
                slots[si].last_seen = rq;
                moe_cpu_gemv_task tk{};
                tk.qtype         = MOE_CPU_QTYPE_Q4_K;
                tk.up_base       = weights.data();
                tk.up_row_stride = row_b;
                tk.x_q8_1        = slots[si].x.data();
                tk.out           = slots[si].out.data();
                tk.ncols_x       = kCols;
                tk.nrows_x       = kRows;
                pool.run_batch(&tk, 1, use_avx2);
                slots[si].done_seq.store(rq, std::memory_order_release);
                rr.store((si + 1) % ns, std::memory_order_relaxed);
                served_requests.fetch_add(1u, std::memory_order_relaxed);
                handled = true;
                break;
            }
            if (!handled) {
                std::this_thread::yield();
            }
        }
    });

    // Phase 1: 4 concurrent streams, independent seq numbers and payloads.
    broadcast_pcie_q16(20000u);
    std::atomic<int> phase_errors{0};
    // Stream 0 binds the unbound arming slot 0; streams 1..3 lazily bind/allocate slots 1..3.
    CHECK(mock_publish(0) == 0);
    {
        std::thread producers[4];
        for (int sid = 0; sid < 4; ++sid) {
            producers[sid] = std::thread([&, sid]() {
                const int si = mock_publish(sid);
                if (si < 0) {
                    phase_errors.fetch_add(1);
                    return;
                }
                for (uint32_t it = 1u; it <= (uint32_t) kIter; ++it) {
                    std::fill(slots[si].out.begin(), slots[si].out.end(), 0.0f);
                    slots[si].req_seq.store(it, std::memory_order_release);
                    while (slots[si].done_seq.load(std::memory_order_acquire) != it) {
                        std::this_thread::yield();
                    }
                    for (int r = 0; r < kRows; ++r) {
                        if (float_ulp_diff(slots[si].out[(size_t) r], ref_out[sid][(size_t) r]) != 0u) {
                            phase_errors.fetch_add(1);
                            break;
                        }
                    }
                }
            });
        }
        for (int sid = 0; sid < 4; ++sid) {
            producers[sid].join();
        }
    }
    CHECK(phase_errors.load() == 0);
    CHECK(n_slots.load() == 4);
    CHECK(slot_of_sid[0] == 0);
    bool slot_seen[kMaxStreamSlots] = {};
    for (int sid = 0; sid < 4; ++sid) {
        const int si = slot_of_sid[sid];
        CHECK(si >= 0 && si < kMaxStreamSlots);
        CHECK(!slot_seen[si]);
        slot_seen[si] = true;
        CHECK(slot_table.bound[si] && slot_table.stream[si] == stream_key_of(sid));
        CHECK(slots[si].last_seen == (uint32_t) kIter);
    }
    CHECK(served_requests.load() == (uint64_t) (4 * kIter));

    // Phase 2: 5th concurrent stream must fail soft (no slot stolen, device not faulted).
    CHECK(find_or_bind(4, /*allow_alloc=*/true) == -1);
    CHECK(mock_publish(4) == -1);
    CHECK(n_slots.load() == 4);
    CHECK(!slots[0].faulted.load() && !slots[1].faulted.load() && !slots[2].faulted.load() && !slots[3].faulted.load());
    {
        const int si = mock_publish(0);
        CHECK(si == 0);
        std::fill(slots[si].out.begin(), slots[si].out.end(), 0.0f);
        slots[si].req_seq.store((uint32_t) kIter + 1u, std::memory_order_release);
        while (slots[si].done_seq.load(std::memory_order_acquire) != (uint32_t) kIter + 1u) {
            std::this_thread::yield();
        }
        for (int r = 0; r < kRows; ++r) {
            CHECK(float_ulp_diff(slots[si].out[(size_t) r], ref_out[0][(size_t) r]) == 0u);
        }
    }

    // Phase 3: fault whichever stream owns slot 1 -> ONLY slot 1 isolated; the other 3 streams stay
    // healthy and bit-exact.
    const int faulted_sid = sid_of_slot(1);
    CHECK(faulted_sid >= 0);
    int healthy_sids[3];
    {
        int h = 0;
        for (int sid = 0; sid < 4; ++sid) {
            if (sid != faulted_sid) {
                healthy_sids[h++] = sid;
            }
        }
        CHECK(h == 3);
    }
    broadcast_pcie_q16(20000u);
    fault_slot(1);
    CHECK(slots[1].live_pcie_q16 == 65536u);
    CHECK(slots[0].live_pcie_q16 == 20000u);
    CHECK(slots[2].live_pcie_q16 == 20000u);
    CHECK(slots[3].live_pcie_q16 == 20000u);
    CHECK(graph_invalidations.load() == 1);
    CHECK(mock_publish(faulted_sid) == -1);   // faulted stream publishes inactive ctx (wait no-op)
    CHECK(mock_publish(4) == -1);             // overflow still fail-soft
    broadcast_pcie_q16(18000u);               // broadcast must NOT touch the faulted slot 1
    CHECK(slots[1].live_pcie_q16 == 65536u);
    CHECK(slots[0].live_pcie_q16 == 18000u && slots[2].live_pcie_q16 == 18000u && slots[3].live_pcie_q16 == 18000u);

    const uint64_t served_before = served_requests.load();
    {
        std::thread producers[3];
        for (int k = 0; k < 3; ++k) {
            const int sid = healthy_sids[k];
            producers[k] = std::thread([&, sid]() {
                const int si = mock_publish(sid);
                if (si < 0 || si != slot_of_sid[sid] || si == 1) {
                    phase_errors.fetch_add(1);
                    return;
                }
                for (uint32_t it = (uint32_t) kIter + 2u; it < (uint32_t) kIter + 2u + 32u; ++it) {
                    std::fill(slots[si].out.begin(), slots[si].out.end(), 0.0f);
                    slots[si].req_seq.store(it, std::memory_order_release);
                    while (slots[si].done_seq.load(std::memory_order_acquire) != it) {
                        std::this_thread::yield();
                    }
                    for (int r = 0; r < kRows; ++r) {
                        if (float_ulp_diff(slots[si].out[(size_t) r], ref_out[sid][(size_t) r]) != 0u) {
                            phase_errors.fetch_add(1);
                            break;
                        }
                    }
                }
            });
        }
        for (int k = 0; k < 3; ++k) {
            producers[k].join();
        }
    }
    CHECK(phase_errors.load() == 0);
    CHECK(served_requests.load() == served_before + 3u * 32u);
    CHECK(graph_invalidations.load() == 1);
    // Dispatcher must ignore the faulted slot even if its req_seq advances.
    const uint32_t done1_before = slots[1].done_seq.load(std::memory_order_acquire);
    slots[1].req_seq.store(9999u, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(slots[1].done_seq.load(std::memory_order_acquire) == done1_before);

    stop.store(true, std::memory_order_release);
    dispatcher.join();
    pool.shutdown();
    std::printf("[PASS] test_per_stream_doorbell_pool (4 streams x %d iters isolated + 5th fail-soft + slot-1 fault isolation)\n", kIter);
}

// =================================================================================================
// Test 7 (wip/moe-cpu-overlap Patch 2): Host-Pool Slot Dekker Eviction Fence Stress (B4)
// =================================================================================================

static void test_host_pool_slot_dekker_fence() {
    // Mirrors host_pool_t's cpu_readers / fence_slot_expert Dekker seq_cst protocol shared by
    // moe-expert-cache.cu (evictor) and moe-cpu-pool.cu execute_doorbell_request (reader pin):
    // writer stores slot_expert = -1 (seq_cst) then requires cpu_readers == 0 (seq_cst) before
    // overwriting slot bytes; reader fetch_add(seq_cst) then verifies slot_expert == raw (seq_cst),
    // else falls back to the host master. Assert 0 corrupted reads, 0 leaked pins, fallbacks > 0.
    constexpr int kSlots = 8;
    constexpr int kExperts = 64;
    constexpr int kExpertBytes = 4096;
    constexpr int kReaderThreads = 4;
    constexpr int kReaderIters = 10000;
    constexpr int kEvictIters = 3000;

    auto fnv1a = [](const uint8_t * p, size_t n) -> uint32_t {
        uint32_t h = 2166136261u;
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint32_t) p[i];
            h *= 16777619u;
        }
        return h;
    };

    std::vector<uint8_t> host_master((size_t) kExperts * kExpertBytes);
    uint32_t host_sum[kExperts] = {};
    for (int e = 0; e < kExperts; ++e) {
        uint8_t * p = host_master.data() + (size_t) e * kExpertBytes;
        for (int b = 0; b < kExpertBytes; ++b) {
            p[b] = (uint8_t) ((e * 131 + b * 17 + (b >> 5)) & 0xFF);
        }
        host_sum[e] = fnv1a(p, (size_t) kExpertBytes);
    }
    for (int e = 1; e < kExperts; ++e) {
        CHECK(host_sum[e] != host_sum[e - 1]);
    }

    std::vector<uint8_t> slot_bytes((size_t) kSlots * kExpertBytes, 0xEEu);
    std::atomic<uint32_t> cpu_readers[kSlots];
    std::atomic<int32_t>  fence_slot_expert[kSlots];
    for (int s = 0; s < kSlots; ++s) {
        cpu_readers[s].store(0u, std::memory_order_relaxed);
        fence_slot_expert[s].store(-1, std::memory_order_relaxed);
    }

    auto unpublish = [&](int s) -> int32_t {
        const int32_t prev = fence_slot_expert[s].load(std::memory_order_relaxed);
        fence_slot_expert[s].store(-1, std::memory_order_seq_cst);
        if (cpu_readers[s].load(std::memory_order_seq_cst) != 0u) {
            if (prev >= 0) {
                fence_slot_expert[s].store(prev, std::memory_order_release);
            }
            return -2;
        }
        return prev;
    };

    // Deterministic Dekker interlock checks.
    std::memcpy(slot_bytes.data(), host_master.data() + (size_t) 5 * kExpertBytes, (size_t) kExpertBytes);
    fence_slot_expert[0].store(5, std::memory_order_release);
    cpu_readers[0].fetch_add(1u, std::memory_order_seq_cst);
    CHECK(fence_slot_expert[0].load(std::memory_order_seq_cst) == 5);
    CHECK(fnv1a(slot_bytes.data(), (size_t) kExpertBytes) == host_sum[5]);
    CHECK(unpublish(0) == -2);   // busy CPU reader blocks eviction
    CHECK(fence_slot_expert[0].load(std::memory_order_seq_cst) == 5);   // fence restored
    CHECK(fnv1a(slot_bytes.data(), (size_t) kExpertBytes) == host_sum[5]);
    cpu_readers[0].fetch_sub(1u, std::memory_order_release);
    CHECK(cpu_readers[0].load(std::memory_order_seq_cst) == 0u);
    CHECK(unpublish(0) == 5);    // quiescent slot may be evicted
    CHECK(fence_slot_expert[0].load(std::memory_order_seq_cst) == -1);
    std::memset(slot_bytes.data(), 0xEE, (size_t) kExpertBytes);
    std::memcpy(slot_bytes.data(), host_master.data() + (size_t) 9 * kExpertBytes, (size_t) kExpertBytes);
    fence_slot_expert[0].store(9, std::memory_order_release);
    // Stale remap (raw=5) pins slot 0 now holding expert 9 -> fallback to host master.
    cpu_readers[0].fetch_add(1u, std::memory_order_seq_cst);
    CHECK(fence_slot_expert[0].load(std::memory_order_seq_cst) != 5);
    cpu_readers[0].fetch_sub(1u, std::memory_order_release);
    CHECK(fnv1a(host_master.data() + (size_t) 5 * kExpertBytes, (size_t) kExpertBytes) == host_sum[5]);
    // Fresh remap (raw=9) pins slot 0 -> checksum matches.
    cpu_readers[0].fetch_add(1u, std::memory_order_seq_cst);
    CHECK(fence_slot_expert[0].load(std::memory_order_seq_cst) == 9);
    CHECK(fnv1a(slot_bytes.data(), (size_t) kExpertBytes) == host_sum[9]);
    cpu_readers[0].fetch_sub(1u, std::memory_order_release);

    // P1-1/P2-3 regression: delayed CPU fence publication for async D2H demotes.
    // Live slot 2 holds expert 7; eviction unpublishes the fence (-1). A simulated in-flight async
    // D2H demote leaves TORN bytes and assigns expert 12 with publish_cpu_fence=false (fence stays
    // -1). CPU reader raw=12 must fall back to host master (zero torn read); while `drained` is
    // false lazy promotion must not publish; once drained, promotion publishes fence=12 and the next
    // CPU reader hits L2 cleanly.
    {
        const int s = 2;
        uint8_t * sb = slot_bytes.data() + (size_t) s * kExpertBytes;
        std::memcpy(sb, host_master.data() + (size_t) 7 * kExpertBytes, (size_t) kExpertBytes);
        fence_slot_expert[s].store(7, std::memory_order_release);
        CHECK(unpublish(s) == 7);   // live slot 2 evicted for the async demote
        CHECK(fence_slot_expert[s].load(std::memory_order_seq_cst) == -1);
        // Async D2H DMA still in flight: torn half-old/half-poisoned slot bytes.
        std::memcpy(sb, host_master.data() + (size_t) 12 * kExpertBytes, (size_t) (kExpertBytes / 2));
        std::memset(sb + kExpertBytes / 2, 0xDD, (size_t) (kExpertBytes / 2));
        CHECK(fnv1a(sb, (size_t) kExpertBytes) != host_sum[12]);
        CHECK(fnv1a(host_master.data() + (size_t) 12 * kExpertBytes, (size_t) kExpertBytes) == host_sum[12]);
        bool drained = false;
        auto try_promote = [&](int slot_i, int32_t live_expert, bool live_state) -> bool {
            if (!live_state) {
                return false;   // mirrors slot_state != 1 check
            }
            if (fence_slot_expert[slot_i].load(std::memory_order_relaxed) >= 0) {
                return false;   // already published
            }
            if (!drained) {
                return false;   // copy events not drained yet
            }
            fence_slot_expert[slot_i].store(live_expert, std::memory_order_release);
            return true;
        };
        // Assign live with publish_cpu_fence=false: fence stays -1; CPU reader for raw=12 falls back.
        cpu_readers[s].fetch_add(1u, std::memory_order_seq_cst);
        CHECK(fence_slot_expert[s].load(std::memory_order_seq_cst) == -1);
        cpu_readers[s].fetch_sub(1u, std::memory_order_release);
        CHECK(!try_promote(s, 12, /*live_state=*/true));   // NOT drained yet -> stays -1
        CHECK(fence_slot_expert[s].load(std::memory_order_seq_cst) == -1);
        CHECK(!try_promote(s, 12, /*live_state=*/false));  // non-live state never promotes
        // D2H DMA completes: bytes now match host_master[12], slot_ev drained == true.
        std::memcpy(sb, host_master.data() + (size_t) 12 * kExpertBytes, (size_t) kExpertBytes);
        drained = true;
        CHECK(try_promote(s, 12, /*live_state=*/true));
        CHECK(fence_slot_expert[s].load(std::memory_order_seq_cst) == 12);
        // Subsequent CPU reader hits L2 cleanly (checksum matches host master).
        cpu_readers[s].fetch_add(1u, std::memory_order_seq_cst);
        CHECK(fence_slot_expert[s].load(std::memory_order_seq_cst) == 12);
        CHECK(fnv1a(sb, (size_t) kExpertBytes) == host_sum[12]);
        cpu_readers[s].fetch_sub(1u, std::memory_order_release);
        // Restore slot 2 to the empty default state for the stress phase.
        fence_slot_expert[s].store(-1, std::memory_order_seq_cst);
        std::memset(sb, 0xEE, (size_t) kExpertBytes);
    }

    std::atomic<int> corrupted{0};
    std::atomic<int> matches{0};
    std::atomic<int> fallbacks{0};
    std::atomic<int> poisons{0};
    std::atomic<int> busy_evictions{0};
    std::atomic<int> unpublish_seen{0};
    std::atomic<bool> evictor_done{false};

    // Evictor: repeatedly unpublish -> poison -> reassign new expert -> publish (release).
    std::thread evictor([&]() {
        for (int it = 0; it < kEvictIters; ++it) {
            const int s = it % kSlots;
            const int32_t prev = unpublish(s);
            if (prev == -2) {
                busy_evictions.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::yield();
                continue;
            }
            uint8_t * dst = slot_bytes.data() + (size_t) s * kExpertBytes;
            std::memset(dst, 0xEE, (size_t) kExpertBytes);
            // Widen the unpublish->publish window so readers observe -1 and exercise host fallback,
            // while the unpublish() Dekker check already guaranteed no reader still reads old bytes.
            if ((it & 3) == 0) {
                std::this_thread::yield();
            }
            const int e = (it * 7 + 3) % kExperts;
            std::memcpy(dst, host_master.data() + (size_t) e * kExpertBytes, (size_t) kExpertBytes);
            fence_slot_expert[s].store(e, std::memory_order_release);
            poisons.fetch_add(1, std::memory_order_relaxed);
        }
        evictor_done.store(true, std::memory_order_release);
    });

    // 4 CPU reader threads: pin -> verify fence -> checksum slot (or host fallback) -> unpin.
    std::thread readers[kReaderThreads];
    for (int tid = 0; tid < kReaderThreads; ++tid) {
        readers[tid] = std::thread([&, tid]() {
            uint32_t x = 0x9E3779B9u ^ (uint32_t) (tid * 0x45D9F3Bu + 1u);
            int local_corrupt = 0;
            int local_match   = 0;
            int local_fallback = 0;
            for (int it = 0; it < kReaderIters; ++it) {
                x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                const int s = (int) (x % (uint32_t) kSlots);
                int32_t raw = 0;
                if ((x & 1u) != 0u) {
                    raw = fence_slot_expert[s].load(std::memory_order_relaxed);   // likely match
                }
                if (raw < 0) {
                    raw = (int32_t) ((x >> 8) % (uint32_t) kExperts);             // forced mismatch
                }
                if ((it & 7) == 0) {
                    const int32_t other = fence_slot_expert[s].load(std::memory_order_relaxed);
                    if (other >= 0 && other != raw && ((x >> 16) & 1u) != 0u) {
                        raw = other;
                    }
                }
                if (raw < 0 || raw >= kExperts) {
                    raw = (int32_t) ((x >> 8) % (uint32_t) kExperts);
                }
                cpu_readers[s].fetch_add(1u, std::memory_order_seq_cst);
                for (int spin = 0; spin < 8; ++spin) {
                    std::atomic_signal_fence(std::memory_order_seq_cst);
                }
                if (fence_slot_expert[s].load(std::memory_order_seq_cst) == raw) {
                    ++local_match;
                    const uint8_t * src = slot_bytes.data() + (size_t) s * kExpertBytes;
                    if (fnv1a(src, (size_t) kExpertBytes) != host_sum[raw]) {
                        ++local_corrupt;
                    }
                } else {
                    ++local_fallback;
                    if (fence_slot_expert[s].load(std::memory_order_relaxed) < 0) {
                        unpublish_seen.fetch_add(1, std::memory_order_relaxed);
                    }
                    const uint8_t * hsrc = host_master.data() + (size_t) raw * kExpertBytes;
                    if (fnv1a(hsrc, (size_t) kExpertBytes) != host_sum[raw]) {
                        ++local_corrupt;
                    }
                }
                cpu_readers[s].fetch_sub(1u, std::memory_order_release);
            }
            corrupted.fetch_add(local_corrupt, std::memory_order_relaxed);
            matches.fetch_add(local_match, std::memory_order_relaxed);
            fallbacks.fetch_add(local_fallback, std::memory_order_relaxed);
        });
    }
    evictor.join();
    for (int tid = 0; tid < kReaderThreads; ++tid) {
        readers[tid].join();
    }
    CHECK(evictor_done.load());
    CHECK(corrupted.load() == 0);
    CHECK(fallbacks.load() > 0);
    CHECK(poisons.load() > 0);
    CHECK(poisons.load() + busy_evictions.load() == kEvictIters);
    CHECK(matches.load() > 0);
    for (int s = 0; s < kSlots; ++s) {
        CHECK(cpu_readers[s].load(std::memory_order_seq_cst) == 0u);   // zero leaked pins
    }
    std::printf("[PASS] test_host_pool_slot_dekker_fence (%d evictions, %d reader iters: 0 corrupted, 0 leaked pins, "
                "matches=%d fallbacks=%d busy=%d)\n",
                kEvictIters, kReaderThreads * kReaderIters, matches.load(), fallbacks.load(), busy_evictions.load());
}

// =================================================================================================
// Test 8 (wip/moe-cpu-overlap Patch 2): Graph-Capture Invalidation Triggers (B1)
// =================================================================================================

static void test_graph_capture_invalidation_triggers() {
    // Drives the real moe_cpu_pool_wallstep_oracle and the production transition classifier
    // moe_cpu_pool_oracle_graph_event(): only crossing the STEADY_DMA_ONLY boundary invalidates
    // captured graphs; intra-ABBA A <-> B toggles and REPROBE_DMA never do.
    CHECK(moe_cpu_pool_oracle_graph_event(MOE_CPU_ORACLE_DISABLED, MOE_CPU_ORACLE_DISABLED) == MOE_CPU_GRAPH_EVENT_NONE);
    CHECK(moe_cpu_pool_oracle_graph_event(MOE_CPU_ORACLE_WARMUP, MOE_CPU_ORACLE_PROBE_ABBA) == MOE_CPU_GRAPH_EVENT_NONE);
    CHECK(moe_cpu_pool_oracle_graph_event(MOE_CPU_ORACLE_PROBE_ABBA, MOE_CPU_ORACLE_STEADY_ACTIVE) == MOE_CPU_GRAPH_EVENT_NONE);
    CHECK(moe_cpu_pool_oracle_graph_event(MOE_CPU_ORACLE_PROBE_ABBA, MOE_CPU_ORACLE_STEADY_DMA_ONLY) == MOE_CPU_GRAPH_EVENT_ENTER_STEADY_DMA);
    CHECK(moe_cpu_pool_oracle_graph_event(MOE_CPU_ORACLE_STEADY_ACTIVE, MOE_CPU_ORACLE_STEADY_DMA_ONLY) == MOE_CPU_GRAPH_EVENT_ENTER_STEADY_DMA);
    CHECK(moe_cpu_pool_oracle_graph_event(MOE_CPU_ORACLE_STEADY_DMA_ONLY, MOE_CPU_ORACLE_REPROBE_CPU) == MOE_CPU_GRAPH_EVENT_EXIT_STEADY_DMA);
    CHECK(moe_cpu_pool_oracle_graph_event(MOE_CPU_ORACLE_STEADY_DMA_ONLY, MOE_CPU_ORACLE_STEADY_DMA_ONLY) == MOE_CPU_GRAPH_EVENT_NONE);
    CHECK(moe_cpu_pool_oracle_graph_event(MOE_CPU_ORACLE_STEADY_ACTIVE, MOE_CPU_ORACLE_REPROBE_DMA) == MOE_CPU_GRAPH_EVENT_NONE);
    CHECK(moe_cpu_pool_oracle_graph_event(MOE_CPU_ORACLE_REPROBE_DMA, MOE_CPU_ORACLE_STEADY_DMA_ONLY) == MOE_CPU_GRAPH_EVENT_ENTER_STEADY_DMA);
    CHECK(moe_cpu_pool_oracle_graph_event(MOE_CPU_ORACLE_REPROBE_CPU, MOE_CPU_ORACLE_STEADY_ACTIVE) == MOE_CPU_GRAPH_EVENT_NONE);

    struct graph_event_tracker {
        int invalidations = 0;
        int enter_events  = 0;
        int exit_events   = 0;
        int abba_toggles  = 0;
        bool steady_dma_flag = false;   // mirrors moe_cpu_dev_state::oracle_steady_dma_only
        bool steady_dma_plateau_violation = false;

        moe_cpu_pool_oracle_decision step(moe_cpu_pool_wallstep_oracle & o, int64_t & now_ns,
                                          double gpu_us, double cpu_us, double hit_rate) {
            const moe_cpu_pool_oracle_state prev_state = o.state();
            const uint32_t prev_q16 = o.live_pcie_q16();
            const double dt_us = (prev_q16 >= 65536u) ? gpu_us : cpu_us;
            now_ns += (int64_t) std::llround(dt_us * 1000.0);
            const auto dec = o.observe_pass(now_ns, 1, hit_rate);
            const moe_cpu_pool_oracle_state new_state = o.state();
            const moe_cpu_pool_graph_event gev = moe_cpu_pool_oracle_graph_event(prev_state, new_state);
            if (gev == MOE_CPU_GRAPH_EVENT_ENTER_STEADY_DMA) {
                steady_dma_flag = true;
                ++enter_events;
                ++invalidations;
            } else if (gev == MOE_CPU_GRAPH_EVENT_EXIT_STEADY_DMA) {
                steady_dma_flag = false;
                ++exit_events;
                ++invalidations;
            }
            if (prev_state == MOE_CPU_ORACLE_PROBE_ABBA && new_state == MOE_CPU_ORACLE_PROBE_ABBA &&
                prev_q16 != o.live_pcie_q16()) {
                ++abba_toggles;
            }
            // Non-tautological invariant: the event-tracked capture flag must equal
            // (state == STEADY_DMA_ONLY) after every pass, and while set live_pcie_q16 is 65536u.
            if (steady_dma_flag != (new_state == MOE_CPU_ORACLE_STEADY_DMA_ONLY)) {
                steady_dma_plateau_violation = true;
            }
            if (steady_dma_flag && o.live_pcie_q16() != 65536u) {
                steady_dma_plateau_violation = true;
            }
            return dec;
        }
    };

    // Case A: GPU wins ABBA -> STEADY_DMA_ONLY via full ABBA. Intra-ABBA A <-> B toggles must
    // produce ZERO invalidations; exactly ONE ENTER event fires on the decision pass.
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(/*enable=*/true, /*cand_pcie_frac=*/0.80, /*max_decode_rows=*/4);
        int64_t now = 1000000000LL;
        (void) o.observe_pass(now, 1, 0.60);
        graph_event_tracker tr;
        int decided_count = 0;
        for (int step = 0; step < 240 && o.state() != MOE_CPU_ORACLE_STEADY_DMA_ONLY; ++step) {
            const auto dec = tr.step(o, now, /*gpu_us=*/20000.0, /*cpu_us=*/26000.0, 0.60);
            if (dec.decided) {
                ++decided_count;
            }
        }
        CHECK(decided_count == 1);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(o.live_pcie_q16() == 65536u);
        CHECK(tr.abba_toggles >= 2);    // A1 -> B1 and B2 -> A2 toggled mapped q16 without recapture
        CHECK(tr.enter_events == 1);
        CHECK(tr.exit_events == 0);
        CHECK(tr.invalidations == 1);
        CHECK(!tr.steady_dma_plateau_violation);
        const int inv_before = tr.invalidations;
        for (int step = 0; step < 400; ++step) {
            (void) tr.step(o, now, 20000.0, 26000.0, 0.60);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(tr.invalidations == inv_before);
    }

    // Case B: CPU wins -> STEADY_ACTIVE (0 invalidations); REPROBE_DMA cooldown entry toggles
    // live_pcie_q16 to 65536 WITHOUT invalidation; high-hit stand-down -> exactly ONE ENTER;
    // REPROBE_CPU exit -> exactly ONE EXIT; reprobe finishing -> STEADY_ACTIVE (no extra event).
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(/*enable=*/true, /*cand_pcie_frac=*/0.25, /*max_decode_rows=*/4);
        int64_t now = 1000000000LL;
        (void) o.observe_pass(now, 1, 0.70);
        graph_event_tracker tr;
        for (int step = 0; step < 200 && o.state() != MOE_CPU_ORACLE_STEADY_ACTIVE; ++step) {
            (void) tr.step(o, now, /*gpu_us=*/33000.0, /*cpu_us=*/23000.0, 0.70);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
        CHECK(o.live_pcie_q16() < 65536u);
        CHECK(tr.invalidations == 0);
        CHECK(tr.enter_events == 0 && tr.exit_events == 0);

        bool saw_reprobe_dma = false;
        for (int step = 0; step < 4000 && !saw_reprobe_dma; ++step) {
            (void) tr.step(o, now, 33000.0, 23000.0, 0.70);
            if (o.state() == MOE_CPU_ORACLE_REPROBE_DMA) {
                saw_reprobe_dma = true;
            }
        }
        CHECK(saw_reprobe_dma);
        CHECK(o.live_pcie_q16() == 65536u);
        CHECK(tr.invalidations == 0);   // REPROBE_DMA is NOT STEADY_DMA_ONLY: cpu_ids stay wired
        for (int step = 0; step < 2000 && o.state() == MOE_CPU_ORACLE_REPROBE_DMA; ++step) {
            (void) tr.step(o, now, 33000.0, 23000.0, 0.70);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
        CHECK(tr.invalidations == 0);

        // High-hit-rate stand-down -> STEADY_DMA_ONLY: single ENTER / single invalidation.
        const auto d_sd = tr.step(o, now, 33000.0, 23000.0, 0.984);
        CHECK(d_sd.high_hit_standdown);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(o.live_pcie_q16() == 65536u);
        CHECK(tr.enter_events == 1);
        CHECK(tr.exit_events == 0);
        CHECK(tr.invalidations == 1);

        // Steady DMA-only plateau with high hit rate: zero new invalidations.
        for (int step = 0; step < 1200; ++step) {
            (void) tr.step(o, now, 25000.0, 15000.0, 0.984);
            CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        }
        CHECK(tr.invalidations == 1);

        // Hysteresis at 0.93 (>= 0.92 floor): stays STEADY_DMA_ONLY, zero EXIT events over > 40 s.
        const int reprobes_before = o.reprobes();
        for (int step = 0; step < 1700; ++step) {
            (void) tr.step(o, now, 25000.0, 15000.0, 0.93);
            CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        }
        CHECK(o.reprobes() == reprobes_before);
        CHECK(tr.invalidations == 1);

        // Hit rate drops to 0.80: STEADY_DMA_ONLY -> REPROBE_CPU transition is the single EXIT event.
        bool saw_reprobe_cpu = false;
        for (int step = 0; step < 1400 && !saw_reprobe_cpu; ++step) {
            (void) tr.step(o, now, 30000.0, 20000.0, 0.80);
            if (o.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
                saw_reprobe_cpu = true;
            }
        }
        CHECK(saw_reprobe_cpu);
        CHECK(o.live_pcie_q16() < 65536u);
        CHECK(tr.exit_events == 1);
        CHECK(tr.invalidations == 2);

        // Reprobe CPU measurement finishes -> STEADY_ACTIVE: no additional invalidation.
        bool reactivated = false;
        for (int step = 0; step < 400; ++step) {
            const auto dec = tr.step(o, now, 30000.0, 20000.0, 0.80);
            if (dec.decided) {
                CHECK(dec.is_reprobe);
                CHECK(dec.state == MOE_CPU_ORACLE_STEADY_ACTIVE);
                CHECK(dec.live_pcie_q16 < 65536u);
                reactivated = true;
                break;
            }
        }
        CHECK(reactivated);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_ACTIVE);
        CHECK(tr.exit_events == 1);
        CHECK(tr.invalidations == 2);
        CHECK(!tr.steady_dma_plateau_violation);
    }

    // Case C: ABBA settling to STEADY_DMA_ONLY after REPROBE_CPU also fires exactly one ENTER.
    {
        moe_cpu_pool_wallstep_oracle o;
        o.configure(/*enable=*/true, /*cand_pcie_frac=*/0.25, /*max_decode_rows=*/4);
        int64_t now = 1000000000LL;
        (void) o.observe_pass(now, 1, 0.60);
        graph_event_tracker tr;
        // Initial high-hit stand-down: ENTER #1.
        (void) tr.step(o, now, 20000.0, 25000.0, 0.984);
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        // Drop hit rate -> REPROBE_CPU: EXIT #1.
        bool saw_rc = false;
        for (int step = 0; step < 1800 && !saw_rc; ++step) {
            (void) tr.step(o, now, 20000.0, 25000.0, 0.80);
            if (o.state() == MOE_CPU_ORACLE_REPROBE_CPU) {
                saw_rc = true;
            }
        }
        CHECK(saw_rc);
        // CPU is slower during REPROBE_CPU -> oracle falls back to STEADY_DMA_ONLY: ENTER #2.
        for (int step = 0; step < 400 && o.state() == MOE_CPU_ORACLE_REPROBE_CPU; ++step) {
            (void) tr.step(o, now, 20000.0, 26000.0, 0.80);
        }
        CHECK(o.state() == MOE_CPU_ORACLE_STEADY_DMA_ONLY);
        CHECK(tr.enter_events == 2);
        CHECK(tr.exit_events == 1);
        CHECK(tr.invalidations == 3);
    }

    std::printf("[PASS] test_graph_capture_invalidation_triggers (ENTER/EXIT steady_DMA_ONLY only; intra-ABBA toggles = 0 invalidation)\n");
}

// =================================================================================================
// Test 10 (wip/moe-cpu-overlap Patch 3): Diagnostic Fault-Injection Env Parsing (B2)
// =================================================================================================

static void test_fault_injection_env_parsing() {
    // MOE_CPU_MISS_POOL_INJECT_FAULT: default OFF/unset and unrecognized values map to NONE.
    CHECK(moe_cpu_pool_parse_inject_fault(nullptr) == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("   ") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("0") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("none") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("NONE") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("off") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("false") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("no") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("timeout") == MOE_CPU_INJECT_TIMEOUT);
    CHECK(moe_cpu_pool_parse_inject_fault("TIMEOUT") == MOE_CPU_INJECT_TIMEOUT);
    CHECK(moe_cpu_pool_parse_inject_fault("  Timeout  ") == MOE_CPU_INJECT_TIMEOUT);
    CHECK(moe_cpu_pool_parse_inject_fault("invalid") == MOE_CPU_INJECT_INVALID);
    CHECK(moe_cpu_pool_parse_inject_fault(" INVALID ") == MOE_CPU_INJECT_INVALID);
    CHECK(moe_cpu_pool_parse_inject_fault("overflow") == MOE_CPU_INJECT_OVERFLOW);
    CHECK(moe_cpu_pool_parse_inject_fault("Overflow") == MOE_CPU_INJECT_OVERFLOW);
    CHECK(moe_cpu_pool_parse_inject_fault("bogus") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("1") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("timeouts") == MOE_CPU_INJECT_NONE);
    CHECK(moe_cpu_pool_parse_inject_fault("overflowing") == MOE_CPU_INJECT_NONE);

    // moe_cpu_pool_parse_config: default nullptr stays NONE; explicit env value flows into cfg.
    const moe_cpu_pool_config c_def = moe_cpu_pool_parse_config("1", "0.25", "4", "2048", 8);
    CHECK(c_def.mode == MOE_CPU_POOL_FORCE);
    CHECK(c_def.inject_fault == MOE_CPU_INJECT_NONE);
    const moe_cpu_pool_config c_to = moe_cpu_pool_parse_config("1", "0.25", "4", "2048", 8, "1", "1", "timeout");
    CHECK(c_to.mode == MOE_CPU_POOL_FORCE && c_to.inject_fault == MOE_CPU_INJECT_TIMEOUT);
    const moe_cpu_pool_config c_in = moe_cpu_pool_parse_config(nullptr, nullptr, nullptr, nullptr, 8, nullptr, nullptr, "invalid");
    CHECK(c_in.mode == MOE_CPU_POOL_OFF && c_in.inject_fault == MOE_CPU_INJECT_INVALID);
    const moe_cpu_pool_config c_ov = moe_cpu_pool_parse_config("auto", nullptr, nullptr, nullptr, 8, nullptr, nullptr, "overflow");
    CHECK(c_ov.mode == MOE_CPU_POOL_AUTO && c_ov.inject_fault == MOE_CPU_INJECT_OVERFLOW);

    std::printf("[PASS] test_fault_injection_env_parsing (timeout/invalid/overflow exact; unset/0/none/invalid -> NONE)\n");
}

// =================================================================================================
// Test 11 (wip/moe-cpu-overlap Patch 3): Fallback Flag & Decode State Machine (B2)
// =================================================================================================

static void test_fallback_flag_and_decode_state_machine() {
    // publish_kernel fallback_needed decision (covers Case 2: publish fault/overflow with n_jobs == 0).
    CHECK(moe_cpu_fallback_publish_flag(/*abort=*/true,  /*failed=*/false, /*fault=*/false, /*deleg=*/true)  == 0u);
    CHECK(moe_cpu_fallback_publish_flag(/*abort=*/true,  /*failed=*/true,  /*fault=*/true,  /*deleg=*/true)  == 0u);
    CHECK(moe_cpu_fallback_publish_flag(/*abort=*/false, /*failed=*/false, /*fault=*/false, /*deleg=*/true)  == 0u);
    CHECK(moe_cpu_fallback_publish_flag(/*abort=*/false, /*failed=*/false, /*fault=*/false, /*deleg=*/false) == 0u);
    CHECK(moe_cpu_fallback_publish_flag(/*abort=*/false, /*failed=*/true,  /*fault=*/false, /*deleg=*/true)  == 1u);
    CHECK(moe_cpu_fallback_publish_flag(/*abort=*/false, /*failed=*/true,  /*fault=*/false, /*deleg=*/false) == 0u);
    CHECK(moe_cpu_fallback_publish_flag(/*abort=*/false, /*failed=*/false, /*fault=*/true,  /*deleg=*/true)  == 1u);
    CHECK(moe_cpu_fallback_publish_flag(/*abort=*/false, /*failed=*/false, /*fault=*/true,  /*deleg=*/false) == 0u);

    // wait_acc_kernel fallback decision + gpu_fallbacks increment (once per faulted op).
    // 5th arg = publish_kernel's fallback_needed word (P2-1: decides the n_jobs == 0 && failed case).
    {
        const auto d_ok = moe_cpu_fallback_wait_decide(/*abort=*/false, /*s_ready=*/true, /*nj=*/6u, /*failed=*/false, /*pub_fb=*/false);
        CHECK(d_ok.fallback_needed == 0u && !d_ok.count_fallback);
        const auto d_ok_failed = moe_cpu_fallback_wait_decide(false, true, 6u, true, true);
        CHECK(d_ok_failed.fallback_needed == 0u && !d_ok_failed.count_fallback);
        const auto d_abort = moe_cpu_fallback_wait_decide(true, false, 6u, true, true);
        CHECK(d_abort.fallback_needed == 0u && !d_abort.count_fallback);
        const auto d_abort_empty = moe_cpu_fallback_wait_decide(true, false, 0u, false, false);
        CHECK(d_abort_empty.fallback_needed == 0u && !d_abort_empty.count_fallback);
        const auto d_timeout = moe_cpu_fallback_wait_decide(false, false, 6u, true, false);    // status 6 timeout
        CHECK(d_timeout.fallback_needed == 1u && d_timeout.count_fallback);
        const auto d_invalid = moe_cpu_fallback_wait_decide(false, false, 3u, true, false);    // status 1 host invalid
        CHECK(d_invalid.fallback_needed == 1u && d_invalid.count_fallback);
        const auto d_overflow = moe_cpu_fallback_wait_decide(false, false, 0u, true, true);    // status 4/5, n_jobs == 0, publish set flag
        CHECK(d_overflow.fallback_needed == 1u && d_overflow.count_fallback);
        // P2-1 Case 2b/2c: faulted graph, n_jobs == 0, publish scanned ZERO delegated lanes -> no fallback/count.
        const auto d_faulted_empty = moe_cpu_fallback_wait_decide(false, false, 0u, true, false);
        CHECK(d_faulted_empty.fallback_needed == 0u && !d_faulted_empty.count_fallback);
        const auto d_reentrancy_empty = moe_cpu_fallback_wait_decide(false, false, 0u, true, false);
        CHECK(d_reentrancy_empty.fallback_needed == 0u && !d_reentrancy_empty.count_fallback);
        const auto d_healthy_empty = moe_cpu_fallback_wait_decide(false, false, 0u, false, false);
        CHECK(d_healthy_empty.fallback_needed == 0u && !d_healthy_empty.count_fallback);
        uint32_t gpu_fallbacks = 0;
        // 3 faulted ops with delegated lanes (timeout / invalid / overflow) + 1 faulted empty op (no count).
        for (int op = 0; op < 4; ++op) {
            const bool nj_pos = (op == 0 || op == 1);
            const bool pub_fb = (op == 2);
            const auto d = moe_cpu_fallback_wait_decide(false, false, nj_pos ? 4u : 0u, true, pub_fb);
            if (d.count_fallback) {
                ++gpu_fallbacks;
            }
        }
        CHECK(gpu_fallbacks == 3u);
    }

    // MOE_CPU_ID_POOL_BIT pool-slot vs raw-expert decode for cold_base vs x_bias indexing.
    {
        const auto d_neg = moe_cpu_fallback_decode_id(-1);
        CHECK(d_neg.raw_expert == -1 && d_neg.cold_idx == -1 && !d_neg.is_pool);
        const auto d_raw = moe_cpu_fallback_decode_id(37);
        CHECK(!d_raw.is_pool && d_raw.raw_expert == 37 && d_raw.cold_idx == 37);
        const auto d_raw_max = moe_cpu_fallback_decode_id(MOE_CPU_ID_RAW_MASK);
        CHECK(!d_raw_max.is_pool && d_raw_max.raw_expert == MOE_CPU_ID_RAW_MASK && d_raw_max.cold_idx == MOE_CPU_ID_RAW_MASK);
        const int32_t enc_pool0 = moe_cpu_id_encode_pool(37, 0);
        CHECK((enc_pool0 & MOE_CPU_ID_POOL_BIT) != 0);
        const auto d_pool0 = moe_cpu_fallback_decode_id(enc_pool0);
        CHECK(d_pool0.is_pool && d_pool0.raw_expert == 37 && d_pool0.cold_idx == 0);
        const int32_t enc_pool_hi = moe_cpu_id_encode_pool(MOE_CPU_ID_RAW_MASK, MOE_CPU_ID_POOL_MASK);
        const auto d_pool_hi = moe_cpu_fallback_decode_id(enc_pool_hi);
        CHECK(d_pool_hi.is_pool && d_pool_hi.raw_expert == MOE_CPU_ID_RAW_MASK && d_pool_hi.cold_idx == MOE_CPU_ID_POOL_MASK);
        // Fused GLU pair: same raw expert with different pool slots per table -> cold_base index is each
        // side's own pool slot, while x_bias / gate_bias index stays the raw expert on both sides.
        const int32_t enc_up   = moe_cpu_id_encode_pool(123, 4);
        const int32_t enc_gate = moe_cpu_id_encode_pool(123, 900);
        const auto du = moe_cpu_fallback_decode_id(enc_up);
        const auto dg = moe_cpu_fallback_decode_id(enc_gate);
        CHECK(du.is_pool && dg.is_pool);
        CHECK(du.raw_expert == 123 && dg.raw_expert == 123);
        CHECK(du.cold_idx == 4 && dg.cold_idx == 900);
        CHECK(du.raw_expert == moe_cpu_id_raw_expert(enc_up));
        CHECK(du.cold_idx == moe_cpu_id_pool_slot(enc_up));
        CHECK(dg.raw_expert == moe_cpu_id_raw_expert(enc_gate));
        CHECK(dg.cold_idx == moe_cpu_id_pool_slot(enc_gate));
        // Raw host-master encoding: cold_base index == raw expert == bias index.
        const auto dh = moe_cpu_fallback_decode_id(123);
        CHECK(!dh.is_pool && dh.raw_expert == 123 && dh.cold_idx == 123 && dh.cold_idx == moe_cpu_id_raw_expert(123));
    }

    // wip/moe-cpu-overlap B2 R2 (P0-1/P2-3): shared fused-GLU fallback lane resolver across ALL
    // combinations (symmetric pool+pool, asymmetric VRAM-up + pool-gate, pool-up + VRAM-gate,
    // asymmetric cold-up + pool-gate, both < 0 skip, gate-off, raw host-master).
    {
        moe_cpu_fallback_lane_in in{};
        moe_cpu_fallback_lane_out out{};

        // (1) Symmetric pool+pool delegation (each side uses its own pool slot; bias = raw expert).
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = moe_cpu_id_encode_pool(10, 3);
        in.enc_gate = moe_cpu_id_encode_pool(10, 7);
        in.use_gate = true;
        in.has_cold_base = true;
        in.has_cold_gate_base = true;
        in.n_res_cold = 8u;
        in.cold_gate_n_res = 8u;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active && out.up_cold && out.gate_cold);
        CHECK(out.up_idx == 3u && out.up_bias_idx == 10u);
        CHECK(out.gate_idx == 7u && out.gate_bias_idx == 10u);

        // (2) Asymmetric VRAM-up (primary slot 4) + pool-gate (pool slot 5, raw expert 15).
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = -1;
        in.enc_gate = moe_cpu_id_encode_pool(15, 5);
        in.use_gate = true;
        in.primary_up_id = 4;
        in.has_cold_base = true;
        in.has_cold_gate_base = true;
        in.n_res_cold = 8u;
        in.cold_gate_n_res = 8u;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active);
        CHECK(!out.up_cold && out.up_idx == 4u && out.up_bias_idx == 15u);
        CHECK(out.gate_cold && out.gate_idx == 5u && out.gate_bias_idx == 15u);

        // (3) Asymmetric pool-up (pool slot 6, raw expert 21) + VRAM-gate (primary slot 2).
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = moe_cpu_id_encode_pool(21, 6);
        in.enc_gate = -1;
        in.use_gate = true;
        in.primary_gate_id = 2;
        in.has_cold_base = true;
        in.has_cold_gate_base = true;
        in.n_res_cold = 8u;
        in.cold_gate_n_res = 8u;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active);
        CHECK(out.up_cold && out.up_idx == 6u && out.up_bias_idx == 21u);
        CHECK(!out.gate_cold && out.gate_idx == 2u && out.gate_bias_idx == 21u);

        // (4) Asymmetric cold-pool-up (primary_up_id = n_res_cold + pool slot 9) + pool-gate slot 4.
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = -1;
        in.enc_gate = moe_cpu_id_encode_pool(30, 4);
        in.use_gate = true;
        in.primary_up_id = 8 + 9;
        in.has_cold_base = true;
        in.has_cold_gate_base = true;
        in.n_res_cold = 8u;
        in.cold_gate_n_res = 8u;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active);
        CHECK(out.up_cold && out.up_idx == 9u && out.up_bias_idx == 30u);
        CHECK(out.gate_cold && out.gate_idx == 4u && out.gate_bias_idx == 30u);

        // (4b) Primary cold/VRAM boundary on the non-delegated up side: id == n_res_cold -> cold slot 0;
        //      id == n_res_cold - 1 -> VRAM slot 7; has_cold_base false -> always VRAM slot (no subtract).
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = -1;
        in.enc_gate = moe_cpu_id_encode_pool(31, 1);
        in.use_gate = true;
        in.primary_up_id = 8;
        in.has_cold_base = true;
        in.has_cold_gate_base = true;
        in.n_res_cold = 8u;
        in.cold_gate_n_res = 8u;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active && out.up_cold && out.up_idx == 0u && out.up_bias_idx == 31u);
        in.primary_up_id = 7;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active && !out.up_cold && out.up_idx == 7u && out.up_bias_idx == 31u);
        in.primary_up_id = 12;
        in.has_cold_base = false;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active && !out.up_cold && out.up_idx == 12u && out.up_bias_idx == 31u);

        // (4c) Asymmetric cold gate primary id (gate not delegated, primary_gate_id = n_res_gate + 3).
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = moe_cpu_id_encode_pool(40, 2);
        in.enc_gate = -1;
        in.use_gate = true;
        in.primary_gate_id = 5 + 3;
        in.has_cold_base = true;
        in.has_cold_gate_base = true;
        in.n_res_cold = 8u;
        in.cold_gate_n_res = 5u;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active);
        CHECK(out.up_cold && out.up_idx == 2u && out.up_bias_idx == 40u);
        CHECK(out.gate_cold && out.gate_idx == 3u && out.gate_bias_idx == 40u);
        in.primary_gate_id = 4;   // < cold_gate_n_res -> VRAM slot 4
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active && !out.gate_cold && out.gate_idx == 4u && out.gate_bias_idx == 40u);

        // (5) Both sides < 0 -> skip lane (already computed by primary launch; no OOB touches).
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = -1;
        in.enc_gate = -1;
        in.use_gate = true;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(!out.active);
        // Gate off with enc_up < 0 -> skip; enc_gate is ignored when use_gate == false.
        in.enc_gate = moe_cpu_id_encode_pool(50, 3);
        in.use_gate = false;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(!out.active);

        // (6) Non-fused single-table delegation (raw host-master expert 33).
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = 33;
        in.use_gate = false;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active && out.up_cold && out.up_idx == 33u && out.up_bias_idx == 33u);
        CHECK(!out.gate_cold && out.gate_idx == 0u && out.gate_bias_idx == 0u);

        // (7) Symmetric raw host-master fusion (both sides raw expert 123 -> cold idx 123, bias 123).
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = 123;
        in.enc_gate = 123;
        in.use_gate = true;
        in.has_cold_base = true;
        in.has_cold_gate_base = true;
        in.n_res_cold = 8u;
        in.cold_gate_n_res = 8u;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active && out.up_cold && out.gate_cold);
        CHECK(out.up_idx == 123u && out.up_bias_idx == 123u);
        CHECK(out.gate_idx == 123u && out.gate_bias_idx == 123u);

        // (8) P0-1 pool-backed asymmetric guard: raw expert id must NEVER be used as a pool cold index
        //     when the side is not delegated (uses primary id instead) nor for bias on the delegated side.
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = -1;
        in.enc_gate = moe_cpu_id_encode_pool(30000, 1);   // raw expert << n_experts; pool slot 1
        in.use_gate = true;
        in.primary_up_id = 8 + 1;                          // primary up cold id (pool slot 1)
        in.has_cold_base = true;
        in.has_cold_gate_base = true;
        in.n_res_cold = 8u;
        in.cold_gate_n_res = 8u;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active);
        CHECK(out.up_cold && out.up_idx == 1u && out.up_bias_idx == 30000u);
        CHECK(out.gate_cold && out.gate_idx == 1u && out.gate_bias_idx == 30000u);
        in.primary_up_id = 3;                              // VRAM slot 3 (not cold)
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(out.active && !out.up_cold && out.up_idx == 3u && out.up_bias_idx == 30000u);

        // (9) P2-2 negative primary-id defensive guards: a negative non-delegated primary id must
        //     skip the lane (active == false) instead of wrapping to 0xFFFFFFFFu and reading OOB.
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = -1;
        in.enc_gate = moe_cpu_id_encode_pool(15, 5);
        in.use_gate = true;
        in.primary_up_id = -1;
        in.has_cold_base = true;
        in.has_cold_gate_base = true;
        in.n_res_cold = 8u;
        in.cold_gate_n_res = 8u;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(!out.active);
        in.primary_up_id = -7;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(!out.active);

        in = moe_cpu_fallback_lane_in{};
        in.enc_up = moe_cpu_id_encode_pool(21, 6);
        in.enc_gate = -1;
        in.use_gate = true;
        in.primary_gate_id = -1;
        in.has_cold_base = true;
        in.has_cold_gate_base = true;
        in.n_res_cold = 8u;
        in.cold_gate_n_res = 8u;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(!out.active);
        in.primary_gate_id = -3;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(!out.active);

        // Non-fused negative primary id also skips.
        in = moe_cpu_fallback_lane_in{};
        in.enc_up = -1;
        in.use_gate = false;
        in.primary_up_id = -1;
        out = moe_cpu_fallback_resolve_glu_lane(in);
        CHECK(!out.active);
    }

    std::printf("[PASS] test_fallback_flag_and_decode_state_machine (timeout/invalid/overflow->flag+count + P2-1 empty-op, pool vs raw decode, GLU lane resolve all combos + negative-id guards)\n");
}

// =================================================================================================
// Optional --bench: In-RAM 64 MiB Weight Buffer Throughput Probe (Q4_K & IQ3_S)
// =================================================================================================

static void run_in_ram_benchmark() {
    constexpr int kRows = 2048;
    constexpr int kCols = 4096;
    const bool use_avx2 = moe_cpu_host_has_avx2_fma();
    const int thread_counts[] = { 1, 8, 12, 15, 16 };
    const int batch_sizes[]   = { 1, 2, 4, 8 };

    std::mt19937 rng(0xB34C4001u);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_i8(-127, 127);

    std::vector<moe_cpu_block_q8_1> x((size_t) (kCols / 32));
    for (auto & yb : x) {
        yb.d = f32_to_f16(0.0625f);
        yb.s = 0u;
        for (int k = 0; k < 32; ++k) { yb.qs[k] = (int8_t) dist_i8(rng); }
    }

    const moe_cpu_qtype qtypes[] = { MOE_CPU_QTYPE_Q4_K, MOE_CPU_QTYPE_IQ3_S };
    const char * qnames[]        = { "Q4_K", "IQ3_S" };

    std::printf("=== MOE CPU POOL --bench (avx2=%s, nrows=%d, ncols=%d, ~64 MiB DRAM working set) ===\n",
                use_avx2 ? "ON" : "SCALAR", kRows, kCols);

    for (int qi = 0; qi < 2; ++qi) {
        const moe_cpu_qtype qt    = qtypes[qi];
        const size_t row_b        = moe_cpu_row_bytes_for_qtype(qt, kCols);
        const size_t expert_bytes = (size_t) kRows * row_b;
        const int    n_experts    = (int) (((size_t) (64u << 20) + expert_bytes - 1u) / expert_bytes);
        const size_t total_buf    = (size_t) n_experts * expert_bytes;

        std::vector<uint8_t> weights(total_buf);
        for (size_t i = 0; i < total_buf; ++i) {
            weights[i] = (uint8_t) (dist_u8(rng) & 0x7Fu);
        }
        // Stamp finite fp16 block scales so there are zero NaN/Inf traps.
        const uint16_t d_f16 = f32_to_f16(0.02f);
        const size_t blk_sz  = (qt == MOE_CPU_QTYPE_Q4_K) ? sizeof(moe_cpu_block_q4_K) : sizeof(moe_cpu_block_iq3_s);
        for (size_t off = 0; off + blk_sz <= total_buf; off += blk_sz) {
            std::memcpy(weights.data() + off, &d_f16, sizeof(d_f16));
            if (qt == MOE_CPU_QTYPE_Q4_K) {
                std::memcpy(weights.data() + off + 2u, &d_f16, sizeof(d_f16));
            }
        }

        std::vector<float> out((size_t) 8 * (size_t) kRows, 0.0f);
        std::printf("\n[%s] expert=%.2f MiB, experts=%d, buf=%.1f MiB\n",
                    qnames[qi], (double) expert_bytes / (1024.0 * 1024.0), n_experts, (double) total_buf / (1024.0 * 1024.0));
        std::printf("  %-8s %-6s %-10s %-10s %-10s\n", "threads", "batch", "GB/s", "us/batch", "us/job");

        for (int nt : thread_counts) {
            moe_cpu_worker_pool pool;
            pool.configure_threads(nt);
            for (int bs : batch_sizes) {
                moe_cpu_gemv_task tasks[8] = {};
                // Warmup 2 batches.
                for (int w = 0; w < 2; ++w) {
                    for (int j = 0; j < bs; ++j) {
                        const int e = (w * bs + j) % n_experts;
                        tasks[j].qtype         = qt;
                        tasks[j].up_base       = weights.data() + (size_t) e * expert_bytes;
                        tasks[j].up_row_stride = row_b;
                        tasks[j].x_q8_1        = x.data();
                        tasks[j].out           = out.data() + (size_t) j * (size_t) kRows;
                        tasks[j].ncols_x       = kCols;
                        tasks[j].nrows_x       = kRows;
                    }
                    pool.run_batch(tasks, bs, use_avx2);
                }
                // Timed pass: stream >= 128 MiB across experts.
                const int n_batches = std::max(4, (int) (((size_t) (128u << 20)) / ((size_t) bs * expert_bytes)));
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < n_batches; ++it) {
                    for (int j = 0; j < bs; ++j) {
                        const int e = (it * bs + j) % n_experts;
                        tasks[j].up_base = weights.data() + (size_t) e * expert_bytes;
                    }
                    pool.run_batch(tasks, bs, use_avx2);
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double elapsed_us   = std::chrono::duration<double, std::micro>(t1 - t0).count();
                const double total_jobs   = (double) n_batches * (double) bs;
                const double total_bytes  = total_jobs * (double) expert_bytes;
                const double gbs          = (elapsed_us > 0.0) ? (total_bytes / (elapsed_us * 1e3)) : 0.0;
                const double us_per_batch = (n_batches > 0) ? (elapsed_us / (double) n_batches) : 0.0;
                const double us_per_job   = (total_jobs > 0.0) ? (elapsed_us / total_jobs) : 0.0;
                std::printf("  %-8d %-6d %-10.2f %-10.1f %-10.1f\n", nt, bs, gbs, us_per_batch, us_per_job);
            }
            pool.shutdown();
        }
    }
}

int main(int argc, char ** argv) {
    bool falsify = false;
    bool bench   = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--falsify") == 0) {
            falsify = true;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            bench = true;
        }
    }
    if (read_env_flag("TEST_MOE_CPU_POOL_FALSIFY")) {
        falsify = true;
    }

    // Deferred pass-boundary dormancy state machine contract (multi-table split consistency):
    // Table B crossing the 99% AUTO threshold mid-split latches dormant_pending without
    // flipping active synchronously, so Table A and Table C in the same split remain consistent;
    // pass_end() commits the dormancy flip atomically for subsequent passes.
    {
        struct mock_dormancy_state {
            std::atomic<bool> active{true};
            std::atomic<bool> dormant_pending{false};
            int64_t hits = 0;
            int64_t acc  = 0;

            bool observe(int64_t h, int64_t a, const moe_cpu_pool_thresholds & thr) {
                if (!active.load(std::memory_order_acquire)) {
                    return false;
                }
                hits += h;
                acc  += a;
                if (moe_cpu_pool_should_enter_runtime_dormancy(MOE_CPU_POOL_AUTO, hits, acc, thr)) {
                    dormant_pending.store(true, std::memory_order_release);
                }
                return active.load(std::memory_order_acquire);
            }

            void pass_end() {
                if (dormant_pending.exchange(false, std::memory_order_acq_rel)) {
                    active.store(false, std::memory_order_release);
                }
            }
        };

        mock_dormancy_state ds;
        const moe_cpu_pool_thresholds thr{};
        // Table A: cumulative hit rate below min_hit_samples -> stays active, nothing pending
        CHECK(ds.observe(100, 100, thr) == true);
        CHECK(ds.dormant_pending.load() == false);
        // Table B: crosses 99% over >= 1000 samples -> latches pending, stays active in this split
        CHECK(ds.observe(995, 1000, thr) == true);
        CHECK(ds.dormant_pending.load() == true);
        // Table C in the same split still observes active == true
        CHECK(ds.observe(50, 50, thr) == true);
        // Pass boundary commits dormancy atomically
        ds.pass_end();
        CHECK(ds.active.load() == false);
        CHECK(ds.dormant_pending.load() == false);
        // Next pass observes active == false
        CHECK(ds.observe(10, 10, thr) == false);
    }

    test_planner_and_calibrator();
    test_quant_exactness(falsify);
    test_mock_doorbell_and_pool();
    test_prefill_exclusion_and_unbounded_calib();
    test_wallstep_abba_oracle();
    test_startup_micro_bench();
    test_dekker_wakeup_stress();
    test_per_stream_doorbell_pool();
    test_host_pool_slot_dekker_fence();
    test_graph_capture_invalidation_triggers();
    test_fault_injection_env_parsing();
    test_fallback_flag_and_decode_state_machine();
    std::printf("ALL MOE CPU POOL TESTS PASSED\n");
    if (bench) {
        run_in_ram_benchmark();
    }
    return 0;
}

#pragma once

// Exact AVX2+FMA and portable scalar CPU quantized vec-dot kernels for CPU-Miss Expert Pool:
//   - Q4_K x Q8_1
//   - Q6_K x Q8_1
//   - Q8_0 x Q8_1
//   - IQ3_S x Q8_1
//   - IQ2_S x Q8_1
// Plus exact GLU activation helpers and a lazy work-stealing row-tiled CPU worker thread pool.
//
// Design invariants:
//   - Zero CUDA/HIP headers; compiles identically under ROCm clang++ host pass, GCC, and MSVC 14.42
//     both with /arch:AVX2 and without /arch:AVX2 (portable scalar fallback).
//   - AVX2+FMA and scalar kernels compute identical exact int32 block/sub-block dots and apply the
//     exact same FP32 scale & FMA accumulation order, guaranteeing 0-ULP bitwise identity between
//     AVX2+FMA and scalar, and matching GPU vecdotq.cuh q8_1 block semantics (no FP16 ds.y drift,
//     no int8 -128 sign-wrap bug).

#include "moe-cpu-pool-plan.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#if !defined(GGML_IS_DEVICE_COMPILE) && !defined(__HIP_DEVICE_COMPILE__) && \
    (!defined(__CUDA_ARCH__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
#  if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#      define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#      define NOMINMAX
#    endif
#    include <windows.h>
#  elif defined(__linux__)
#    include <sched.h>
#    include <sys/resource.h>
#  endif
#endif

// GCC contracts `a*b + c` into FMA unless told otherwise; the AVX2/scalar kernels must stay
// bit-identical to each other (0-ULP parity), so disable FP contraction on GCC as the clang
// `#pragma clang fp contract(off)` blocks do below.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif

#if !defined(GGML_IS_DEVICE_COMPILE) && !defined(__HIP_DEVICE_COMPILE__) && \
    (!defined(__CUDA_ARCH__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
#  if (defined(__clang__) || defined(__GNUC__)) && (defined(__x86_64__) || defined(_M_X64)) && !defined(MOE_CPU_POOL_FORCE_SCALAR)
#    if defined(_MSC_VER)
#      include <intrin.h>
#    else
#      include <cpuid.h>
#    endif
#    include <immintrin.h>
#    define MOE_CPU_POOL_COMPILED_AVX2 1
#    if defined(__AVX2__) && defined(__FMA__)
#      define MOE_CPU_POOL_AVX2_TARGET
#    else
#      define MOE_CPU_POOL_AVX2_TARGET __attribute__((target("avx2,fma")))
#    endif
#  elif defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#    include <intrin.h>
#    if defined(__AVX2__) && !defined(MOE_CPU_POOL_FORCE_SCALAR)
#      include <immintrin.h>
#      define MOE_CPU_POOL_COMPILED_AVX2 1
#      define MOE_CPU_POOL_AVX2_TARGET
#    else
#      define MOE_CPU_POOL_COMPILED_AVX2 0
#    endif
#  else
#    define MOE_CPU_POOL_COMPILED_AVX2 0
#  endif
#else
#  define MOE_CPU_POOL_COMPILED_AVX2 0
#endif

// Wire-format structs matching ggml-common.h byte-for-byte.
#pragma pack(push, 1)
struct moe_cpu_block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};

struct moe_cpu_block_q8_1 {
    uint16_t d;
    uint16_t s;
    int8_t   qs[32];
};

struct moe_cpu_block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};

struct moe_cpu_block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};

struct moe_cpu_block_iq3_s {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};

struct moe_cpu_block_iq2_s {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  scales[8];
};
#pragma pack(pop)

static_assert(sizeof(moe_cpu_block_q8_0)  == 34,  "block_q8_0 wire size mismatch");
static_assert(sizeof(moe_cpu_block_q8_1)  == 36,  "block_q8_1 wire size mismatch");
static_assert(sizeof(moe_cpu_block_q4_K)  == 144, "block_q4_K wire size mismatch");
static_assert(sizeof(moe_cpu_block_q6_K)  == 210, "block_q6_K wire size mismatch");
static_assert(sizeof(moe_cpu_block_iq3_s) == 110, "block_iq3_s wire size mismatch");
static_assert(sizeof(moe_cpu_block_iq2_s) == 82,  "block_iq2_s wire size mismatch");

// GLU op enum values matching ggml_glu_op in ggml.h (mapped in moe-cpu-pool.cu).
enum moe_cpu_glu_op : int {
    MOE_CPU_GLU_NONE         = -1,
    MOE_CPU_GLU_REGLU        = 0,
    MOE_CPU_GLU_GEGLU        = 1,
    MOE_CPU_GLU_SWIGLU       = 2,
    MOE_CPU_GLU_SWIGLU_OAI   = 3,
    MOE_CPU_GLU_SWIGLU_CLAMP = 4,
};

MOE_CPU_POOL_HD static inline bool moe_cpu_pool_glu_op_wants_gpu_act(moe_cpu_glu_op op) noexcept {
    switch (op) {
        case MOE_CPU_GLU_SWIGLU:
        case MOE_CPU_GLU_GEGLU:
        case MOE_CPU_GLU_SWIGLU_OAI:
        case MOE_CPU_GLU_SWIGLU_CLAMP:
            return true;
        default:
            return false;
    }
}

// Host-side fail-closed guard matching execute_doorbell_request: prevents RDNA4-aligned fused
// GLU ops from silently executing CPU std::exp activation when defer_glu is false or wave_cap == 0.
static inline bool moe_cpu_pool_validate_host_glu_route(
        bool              is_glu,
        moe_cpu_qtype     qtype,
        moe_cpu_q4k_order q4k_order,
        moe_cpu_iq_order  iq_order,
        moe_cpu_glu_op    glu_op,
        bool              defer_glu,
        uint32_t          nrows_x,
        moe_cpu_q6k_order q6k_order = MOE_CPU_Q6K_ORDER_DEFAULT,
        moe_cpu_q80_order q80_order = MOE_CPU_Q80_ORDER_DEFAULT) noexcept {
    if (defer_glu && !is_glu) {
        return false;
    }
    if (defer_glu && moe_cpu_pool_gpu_glu_wave_cap(nrows_x) == 0u) {
        return false;
    }
    const bool req_gpu = moe_cpu_pool_glu_requires_gpu_act(
            is_glu, qtype, q4k_order, iq_order, moe_cpu_pool_glu_op_wants_gpu_act(glu_op),
            q6k_order, q80_order);
    if (req_gpu && !defer_glu) {
        return false;
    }
    return true;
}

// Exact IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, +-0, +-Inf, NaN).
static inline float moe_cpu_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t moe_cpu_ld16(const uint8_t * p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t moe_cpu_ld32(const uint8_t * p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Runtime CPUID probe for AVX2 + FMA + OSXSAVE (YMM state enabled by OS).
static inline bool moe_cpu_host_has_avx2_fma() noexcept {
#if MOE_CPU_POOL_COMPILED_AVX2
    static const bool supported = []() noexcept -> bool {
#  if defined(_MSC_VER)
        int info[4] = { 0, 0, 0, 0 };
        __cpuid(info, 0);
        if (info[0] < 7) {
            return false;
        }
        __cpuid(info, 1);
        const bool osxsave = (info[2] & (1 << 27)) != 0;
        const bool avx     = (info[2] & (1 << 28)) != 0;
        const bool fma     = (info[2] & (1 << 12)) != 0;
        if (!osxsave || !avx || !fma) {
            return false;
        }
#    if defined(__clang__)
        unsigned int xcr0_lo = 0, xcr0_hi = 0;
        __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
        if ((xcr0_lo & 0x6u) != 0x6u) {
            return false;
        }
#    else
        const uint64_t xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6u) != 0x6u) {
            return false;
        }
#    endif
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;  // AVX2
#  elif defined(__clang__) || defined(__GNUC__)
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid_max(0, nullptr) < 7u) {
            return false;
        }
        __cpuid(1, eax, ebx, ecx, edx);
        const bool osxsave = (ecx & (1u << 27)) != 0u;
        const bool avx     = (ecx & (1u << 28)) != 0u;
        const bool fma     = (ecx & (1u << 12)) != 0u;
        if (!osxsave || !avx || !fma) {
            return false;
        }
        unsigned int xcr0_lo = 0, xcr0_hi = 0;
        __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
        if ((xcr0_lo & 0x6u) != 0x6u) {
            return false;
        }
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        return (ebx & (1u << 5)) != 0u;  // AVX2
#  else
        return false;
#  endif
    }();
    return supported;
#else
    return false;
#endif
}

// Exact GLU helpers matching unary.cuh (ggml_cuda_op_glu_single).
static inline float moe_cpu_apply_glu(moe_cpu_glu_op op, float gate, float up, float limit) noexcept {
    switch (op) {
        case MOE_CPU_GLU_SWIGLU: {
            const float silu = gate / (1.0f + std::exp(-gate));
            return up * silu;
        }
        case MOE_CPU_GLU_GEGLU: {
            constexpr float GELU_COEF_A    = 0.044715f;
            constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
            const float gelu = 0.5f * gate * (1.0f + std::tanh(SQRT_2_OVER_PI * gate * (1.0f + GELU_COEF_A * gate * gate)));
            return up * gelu;
        }
        case MOE_CPU_GLU_SWIGLU_OAI: {
            constexpr float alpha = 1.702f;
            constexpr float lim   = 7.0f;
            const float x = std::fminf(gate, lim);
            const float g = std::fmaxf(std::fminf(up, lim), -lim);
            const float out_glu = x / (1.0f + std::exp(-x * alpha));
            return out_glu * (1.0f + g);
        }
        case MOE_CPU_GLU_SWIGLU_CLAMP: {
            const float g = std::fminf(gate, limit);
            const float u = std::fmaxf(std::fminf(up, limit), -limit);
            const float silu = g / (1.0f + std::exp(-g));
            return silu * u;
        }
        case MOE_CPU_GLU_REGLU: {
            const float relu = gate > 0.0f ? gate : 0.0f;
            return up * relu;
        }
        default:
            return up * gate;
    }
}

// =================================================================================================
// Portable Scalar Reference Kernels (always compiled, 0-ULP matched by AVX2+FMA below)
// =================================================================================================

// Exact Q8_0 x Q8_1 (32 weights per block).
// Splits into two 16-element halves (sumi0, sumi1) and sums (d0 * d1) * float(sumi0) + (d0 * d1) * float(sumi1)
// to match RDNA4 vec_dot_q8_0_q8_1_moe (VDR=4, 16 elements per lane) bit-for-bit on every block!
static inline float moe_cpu_vec_dot_q8_0_q8_1_scalar(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    float acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * xp = xb + (size_t) i * sizeof(moe_cpu_block_q8_0);
        const uint8_t * yp = yb + (size_t) i * sizeof(moe_cpu_block_q8_1);
        const float dw = moe_cpu_f16_to_f32(moe_cpu_ld16(xp));
        const float da = moe_cpu_f16_to_f32(moe_cpu_ld16(yp));
        const int8_t * xq = (const int8_t *) (xp + 2);
        const int8_t * yq = (const int8_t *) (yp + 4);

        int32_t sumi0 = 0;
        int32_t sumi1 = 0;
        for (int k = 0; k < 16; ++k) {
            sumi0 += (int32_t) xq[k] * (int32_t) yq[k];
            sumi1 += (int32_t) xq[k + 16] * (int32_t) yq[k + 16];
        }
        const float d  = dw * da;
        const float p0 = d * (float) sumi0;
        const float p1 = d * (float) sumi1;
        acc += (p0 + p1);
    }
    return acc;
}

// Exact Q4_K x Q8_1 (256 weights = 8 block_q8_1 per superblock).
// Computes exact int32 dot1 (q4 * q8) and exact int32 dot2 (sum of q8, NOT fp16 ds.y) per 32-element
// sub-block, matching vecdotq.cuh semantics.
static inline float moe_cpu_vec_dot_q4_K_q8_1_scalar(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    float acc = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * xp = xb + (size_t) i * sizeof(moe_cpu_block_q4_K);
        const uint8_t * yp = yb + (size_t) i * 8u * sizeof(moe_cpu_block_q8_1);
        const float dw    = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const float dminw = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 2));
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

        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const uint8_t * qg  = qs + 32 * g;
            const uint8_t * yp0 = yp + (size_t) (2 * g + 0) * sizeof(moe_cpu_block_q8_1);
            const uint8_t * yp1 = yp + (size_t) (2 * g + 1) * sizeof(moe_cpu_block_q8_1);
            const float d8_0 = moe_cpu_f16_to_f32(moe_cpu_ld16(yp0));
            const float d8_1 = moe_cpu_f16_to_f32(moe_cpu_ld16(yp1));
            const int8_t * y0 = (const int8_t *) (yp0 + 4);
            const int8_t * y1 = (const int8_t *) (yp1 + 4);

            int32_t dot1_0 = 0, dot2_0 = 0;
            int32_t dot1_1 = 0, dot2_1 = 0;
            for (int k = 0; k < 32; ++k) {
                const int32_t w0 = (int32_t) (qg[k] & 0x0Fu);
                const int32_t w1 = (int32_t) (qg[k] >> 4);
                const int32_t a0 = (int32_t) y0[k];
                const int32_t a1 = (int32_t) y1[k];
                dot1_0 += w0 * a0;
                dot2_0 += a0;
                dot1_1 += w1 * a1;
                dot2_1 += a1;
            }
            sumf_d = std::fmaf(d8_0, (float) (dot1_0 * (int32_t) sc[2 * g + 0]), sumf_d);
            sumf_m = std::fmaf(d8_0, (float) (dot2_0 * (int32_t) m[2 * g + 0]),  sumf_m);
            sumf_d = std::fmaf(d8_1, (float) (dot1_1 * (int32_t) sc[2 * g + 1]), sumf_d);
            sumf_m = std::fmaf(d8_1, (float) (dot2_1 * (int32_t) m[2 * g + 1]),  sumf_m);
        }

        acc += std::fmaf(dw, sumf_d, -(dminw * sumf_m));
    }
    return acc;
}

// Exact Q6_K x Q8_1 (256 weights = 8 block_q8_1 = 16 sub-blocks of 16 elements per superblock).
static inline float moe_cpu_vec_dot_q6_K_q8_1_scalar(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    float acc = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * xp = xb + (size_t) i * sizeof(moe_cpu_block_q6_K);
        const uint8_t * yp = yb + (size_t) i * 8u * sizeof(moe_cpu_block_q8_1);
        const uint8_t * ql = xp + 0;
        const uint8_t * qh = xp + 128;
        const int8_t  * sc = (const int8_t *) (xp + 192);
        const float     dw = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 208));

        float sumf = 0.0f;
        for (int h = 0; h < 2; ++h) {
            const uint8_t * ql_h = ql + 64 * h;
            const uint8_t * qh_h = qh + 32 * h;
            const int8_t  * sc_h = sc + 8 * h;
            const uint8_t * yp_h = yp + (size_t) (4 * h) * sizeof(moe_cpu_block_q8_1);

            for (int q = 0; q < 4; ++q) {
                const uint8_t * ypq = yp_h + (size_t) q * sizeof(moe_cpu_block_q8_1);
                const float d8 = moe_cpu_f16_to_f32(moe_cpu_ld16(ypq));
                const int8_t * yq = (const int8_t *) (ypq + 4);
                const uint8_t * ql_ptr = ql_h + ((q & 1) ? 32 : 0);
                const int ql_shift = (q >= 2) ? 4 : 0;
                const int qh_shift = 2 * q;

                int32_t dot_lo = 0;
                int32_t dot_hi = 0;
                for (int l = 0; l < 16; ++l) {
                    const int32_t w_lo = (int32_t) (((ql_ptr[l] >> ql_shift) & 0x0Fu) |
                                                    (((qh_h[l] >> qh_shift) & 0x03u) << 4)) - 32;
                    const int32_t w_hi = (int32_t) (((ql_ptr[l + 16] >> ql_shift) & 0x0Fu) |
                                                    (((qh_h[l + 16] >> qh_shift) & 0x03u) << 4)) - 32;
                    dot_lo += w_lo * (int32_t) yq[l];
                    dot_hi += w_hi * (int32_t) yq[l + 16];
                }
                sumf = std::fmaf(d8, (float) (dot_lo * (int32_t) sc_h[2 * q + 0]), sumf);
                sumf = std::fmaf(d8, (float) (dot_hi * (int32_t) sc_h[2 * q + 1]), sumf);
            }
        }
        acc += dw * sumf;
    }
    return acc;
}

static constexpr uint32_t moe_cpu_iq3s_grid[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

static constexpr uint64_t moe_cpu_iq2s_grid[1024] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192bULL,
    0x0808080808192b19ULL, 0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192bULL,
    0x0808080819082b19ULL, 0x0808080819190808ULL, 0x080808081919082bULL, 0x0808080819191919ULL,
    0x0808080819192b08ULL, 0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x08080808192b192bULL,
    0x08080808192b2b19ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b081919ULL,
    0x080808082b082b08ULL, 0x080808082b190819ULL, 0x080808082b191908ULL, 0x080808082b2b0808ULL,
    0x080808082b2b1919ULL, 0x080808082b2b2b2bULL, 0x0808081908080819ULL, 0x0808081908081908ULL,
    0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL, 0x080808190819082bULL,
    0x0808081908191919ULL, 0x0808081908192b08ULL, 0x08080819082b0819ULL, 0x08080819082b1908ULL,
    0x0808081919080808ULL, 0x080808191908082bULL, 0x0808081919081919ULL, 0x0808081919082b08ULL,
    0x0808081919190819ULL, 0x0808081919191908ULL, 0x080808191919192bULL, 0x0808081919192b19ULL,
    0x08080819192b0808ULL, 0x08080819192b1919ULL, 0x08080819192b2b08ULL, 0x080808192b080819ULL,
    0x080808192b081908ULL, 0x080808192b190808ULL, 0x080808192b19082bULL, 0x080808192b191919ULL,
    0x080808192b2b0819ULL, 0x080808192b2b1908ULL, 0x0808082b08080808ULL, 0x0808082b0808082bULL,
    0x0808082b08081919ULL, 0x0808082b08082b08ULL, 0x0808082b08190819ULL, 0x0808082b08191908ULL,
    0x0808082b082b0808ULL, 0x0808082b082b2b2bULL, 0x0808082b19080819ULL, 0x0808082b19081908ULL,
    0x0808082b1908192bULL, 0x0808082b19082b19ULL, 0x0808082b19190808ULL, 0x0808082b19191919ULL,
    0x0808082b2b080808ULL, 0x0808082b2b081919ULL, 0x0808082b2b082b2bULL, 0x0808082b2b191908ULL,
    0x0808082b2b2b082bULL, 0x0808190808080819ULL, 0x0808190808081908ULL, 0x080819080808192bULL,
    0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL, 0x0808190808191919ULL,
    0x0808190808192b08ULL, 0x08081908082b0819ULL, 0x08081908082b1908ULL, 0x08081908082b192bULL,
    0x08081908082b2b19ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819081919ULL,
    0x0808190819082b08ULL, 0x0808190819082b2bULL, 0x0808190819190819ULL, 0x0808190819191908ULL,
    0x080819081919192bULL, 0x0808190819192b19ULL, 0x08081908192b0808ULL, 0x08081908192b082bULL,
    0x08081908192b1919ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b08192bULL,
    0x080819082b082b19ULL, 0x080819082b190808ULL, 0x080819082b191919ULL, 0x080819082b192b08ULL,
    0x080819082b2b0819ULL, 0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL,
    0x0808191908081919ULL, 0x0808191908082b08ULL, 0x0808191908082b2bULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x080819190819192bULL, 0x0808191908192b19ULL, 0x08081919082b0808ULL,
    0x08081919082b1919ULL, 0x08081919082b2b08ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x080819191908192bULL, 0x0808191919082b19ULL, 0x0808191919190808ULL, 0x080819191919082bULL,
    0x0808191919191919ULL, 0x0808191919192b08ULL, 0x08081919192b0819ULL, 0x08081919192b1908ULL,
    0x080819192b080808ULL, 0x080819192b08082bULL, 0x080819192b081919ULL, 0x080819192b082b08ULL,
    0x080819192b190819ULL, 0x080819192b191908ULL, 0x080819192b2b0808ULL, 0x0808192b08080819ULL,
    0x0808192b08081908ULL, 0x0808192b0808192bULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL,
    0x0808192b08191919ULL, 0x0808192b19080808ULL, 0x0808192b19081919ULL, 0x0808192b19082b08ULL,
    0x0808192b19190819ULL, 0x0808192b19191908ULL, 0x0808192b192b0808ULL, 0x0808192b2b080819ULL,
    0x0808192b2b081908ULL, 0x0808192b2b190808ULL, 0x08082b0808080808ULL, 0x08082b080808082bULL,
    0x08082b0808081919ULL, 0x08082b0808082b08ULL, 0x08082b0808190819ULL, 0x08082b0808191908ULL,
    0x08082b080819192bULL, 0x08082b0808192b19ULL, 0x08082b08082b0808ULL, 0x08082b08082b1919ULL,
    0x08082b08082b2b2bULL, 0x08082b0819080819ULL, 0x08082b0819081908ULL, 0x08082b081908192bULL,
    0x08082b0819082b19ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b0819191919ULL,
    0x08082b0819192b08ULL, 0x08082b08192b0819ULL, 0x08082b08192b1908ULL, 0x08082b082b080808ULL,
    0x08082b082b081919ULL, 0x08082b082b191908ULL, 0x08082b082b2b2b2bULL, 0x08082b1908080819ULL,
    0x08082b1908081908ULL, 0x08082b1908190808ULL, 0x08082b190819082bULL, 0x08082b1908191919ULL,
    0x08082b1908192b08ULL, 0x08082b19082b0819ULL, 0x08082b1919080808ULL, 0x08082b1919081919ULL,
    0x08082b1919082b08ULL, 0x08082b1919190819ULL, 0x08082b1919191908ULL, 0x08082b19192b0808ULL,
    0x08082b192b080819ULL, 0x08082b192b190808ULL, 0x08082b2b08080808ULL, 0x08082b2b08190819ULL,
    0x08082b2b08191908ULL, 0x08082b2b082b082bULL, 0x08082b2b082b2b08ULL, 0x08082b2b082b2b2bULL,
    0x08082b2b19190808ULL, 0x08082b2b2b192b19ULL, 0x0819080808080819ULL, 0x0819080808081908ULL,
    0x081908080808192bULL, 0x0819080808082b19ULL, 0x0819080808190808ULL, 0x081908080819082bULL,
    0x0819080808191919ULL, 0x0819080808192b08ULL, 0x08190808082b0819ULL, 0x08190808082b1908ULL,
    0x08190808082b192bULL, 0x0819080819080808ULL, 0x081908081908082bULL, 0x0819080819081919ULL,
    0x0819080819082b08ULL, 0x0819080819190819ULL, 0x0819080819191908ULL, 0x081908081919192bULL,
    0x0819080819192b19ULL, 0x08190808192b0808ULL, 0x08190808192b082bULL, 0x08190808192b1919ULL,
    0x08190808192b2b08ULL, 0x081908082b080819ULL, 0x081908082b081908ULL, 0x081908082b08192bULL,
    0x081908082b190808ULL, 0x081908082b191919ULL, 0x081908082b192b08ULL, 0x081908082b2b0819ULL,
    0x081908082b2b1908ULL, 0x0819081908080808ULL, 0x081908190808082bULL, 0x0819081908081919ULL,
    0x0819081908082b08ULL, 0x0819081908082b2bULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x081908190819192bULL, 0x0819081908192b19ULL, 0x08190819082b0808ULL, 0x08190819082b082bULL,
    0x08190819082b1919ULL, 0x08190819082b2b08ULL, 0x0819081919080819ULL, 0x0819081919081908ULL,
    0x081908191908192bULL, 0x0819081919082b19ULL, 0x0819081919190808ULL, 0x081908191919082bULL,
    0x0819081919191919ULL, 0x0819081919192b08ULL, 0x08190819192b0819ULL, 0x08190819192b1908ULL,
    0x081908192b080808ULL, 0x081908192b08082bULL, 0x081908192b081919ULL, 0x081908192b082b08ULL,
    0x081908192b190819ULL, 0x081908192b191908ULL, 0x0819082b08080819ULL, 0x0819082b08081908ULL,
    0x0819082b08082b19ULL, 0x0819082b08190808ULL, 0x0819082b08191919ULL, 0x0819082b082b0819ULL,
    0x0819082b082b1908ULL, 0x0819082b19080808ULL, 0x0819082b19081919ULL, 0x0819082b19190819ULL,
    0x0819082b19191908ULL, 0x0819082b2b080819ULL, 0x0819082b2b081908ULL, 0x0819082b2b190808ULL,
    0x0819190808080808ULL, 0x081919080808082bULL, 0x0819190808081919ULL, 0x0819190808082b08ULL,
    0x0819190808190819ULL, 0x0819190808191908ULL, 0x081919080819192bULL, 0x0819190808192b19ULL,
    0x08191908082b0808ULL, 0x08191908082b1919ULL, 0x08191908082b2b08ULL, 0x0819190819080819ULL,
    0x0819190819081908ULL, 0x081919081908192bULL, 0x0819190819082b19ULL, 0x0819190819190808ULL,
    0x081919081919082bULL, 0x0819190819191919ULL, 0x0819190819192b08ULL, 0x08191908192b0819ULL,
    0x08191908192b1908ULL, 0x081919082b080808ULL, 0x081919082b08082bULL, 0x081919082b081919ULL,
    0x081919082b082b08ULL, 0x081919082b190819ULL, 0x081919082b191908ULL, 0x081919082b2b0808ULL,
    0x0819191908080819ULL, 0x0819191908081908ULL, 0x081919190808192bULL, 0x0819191908082b19ULL,
    0x0819191908190808ULL, 0x081919190819082bULL, 0x0819191908191919ULL, 0x0819191908192b08ULL,
    0x08191919082b0819ULL, 0x08191919082b1908ULL, 0x0819191919080808ULL, 0x081919191908082bULL,
    0x0819191919081919ULL, 0x0819191919082b08ULL, 0x0819191919190819ULL, 0x0819191919191908ULL,
    0x08191919192b0808ULL, 0x081919192b080819ULL, 0x081919192b081908ULL, 0x081919192b190808ULL,
    0x0819192b08080808ULL, 0x0819192b08081919ULL, 0x0819192b08082b08ULL, 0x0819192b08190819ULL,
    0x0819192b08191908ULL, 0x0819192b082b0808ULL, 0x0819192b19080819ULL, 0x0819192b19081908ULL,
    0x0819192b19190808ULL, 0x0819192b2b080808ULL, 0x0819192b2b2b2b2bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b080808192bULL, 0x08192b0808082b19ULL, 0x08192b0808190808ULL,
    0x08192b0808191919ULL, 0x08192b0808192b08ULL, 0x08192b08082b0819ULL, 0x08192b0819080808ULL,
    0x08192b081908082bULL, 0x08192b0819081919ULL, 0x08192b0819082b08ULL, 0x08192b0819190819ULL,
    0x08192b0819191908ULL, 0x08192b08192b0808ULL, 0x08192b082b080819ULL, 0x08192b082b081908ULL,
    0x08192b1908080808ULL, 0x08192b190808082bULL, 0x08192b1908081919ULL, 0x08192b1908082b08ULL,
    0x08192b1908190819ULL, 0x08192b1908191908ULL, 0x08192b19082b0808ULL, 0x08192b1919080819ULL,
    0x08192b1919081908ULL, 0x08192b1919190808ULL, 0x08192b19192b2b19ULL, 0x08192b192b2b082bULL,
    0x08192b2b08081908ULL, 0x08192b2b08190808ULL, 0x08192b2b19080808ULL, 0x08192b2b1919192bULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808081919ULL, 0x082b080808082b08ULL,
    0x082b080808190819ULL, 0x082b080808191908ULL, 0x082b08080819192bULL, 0x082b080808192b19ULL,
    0x082b0808082b0808ULL, 0x082b0808082b1919ULL, 0x082b0808082b2b2bULL, 0x082b080819080819ULL,
    0x082b080819081908ULL, 0x082b080819190808ULL, 0x082b08081919082bULL, 0x082b080819191919ULL,
    0x082b0808192b1908ULL, 0x082b08082b080808ULL, 0x082b08082b082b2bULL, 0x082b08082b191908ULL,
    0x082b08082b2b2b2bULL, 0x082b081908080819ULL, 0x082b081908081908ULL, 0x082b081908190808ULL,
    0x082b08190819082bULL, 0x082b081908191919ULL, 0x082b0819082b0819ULL, 0x082b081919080808ULL,
    0x082b08191908082bULL, 0x082b081919081919ULL, 0x082b081919190819ULL, 0x082b081919191908ULL,
    0x082b0819192b0808ULL, 0x082b08192b080819ULL, 0x082b08192b081908ULL, 0x082b08192b190808ULL,
    0x082b082b08080808ULL, 0x082b082b08082b2bULL, 0x082b082b082b082bULL, 0x082b082b082b2b08ULL,
    0x082b082b082b2b2bULL, 0x082b082b19081908ULL, 0x082b082b19190808ULL, 0x082b082b2b082b08ULL,
    0x082b082b2b082b2bULL, 0x082b082b2b2b2b08ULL, 0x082b190808080819ULL, 0x082b190808081908ULL,
    0x082b19080808192bULL, 0x082b190808082b19ULL, 0x082b190808190808ULL, 0x082b190808191919ULL,
    0x082b190808192b08ULL, 0x082b1908082b0819ULL, 0x082b1908082b1908ULL, 0x082b190819080808ULL,
    0x082b19081908082bULL, 0x082b190819081919ULL, 0x082b190819082b08ULL, 0x082b190819190819ULL,
    0x082b190819191908ULL, 0x082b1908192b0808ULL, 0x082b19082b080819ULL, 0x082b19082b081908ULL,
    0x082b19082b190808ULL, 0x082b191908080808ULL, 0x082b191908081919ULL, 0x082b191908082b08ULL,
    0x082b191908190819ULL, 0x082b191908191908ULL, 0x082b1919082b0808ULL, 0x082b191919080819ULL,
    0x082b191919081908ULL, 0x082b191919190808ULL, 0x082b1919192b192bULL, 0x082b19192b080808ULL,
    0x082b192b08080819ULL, 0x082b192b08081908ULL, 0x082b192b08190808ULL, 0x082b192b19080808ULL,
    0x082b192b19192b19ULL, 0x082b2b0808080808ULL, 0x082b2b0808081919ULL, 0x082b2b0808190819ULL,
    0x082b2b0808191908ULL, 0x082b2b0819080819ULL, 0x082b2b0819081908ULL, 0x082b2b0819190808ULL,
    0x082b2b082b082b2bULL, 0x082b2b082b2b2b2bULL, 0x082b2b1908080819ULL, 0x082b2b1908081908ULL,
    0x082b2b1908190808ULL, 0x082b2b192b191919ULL, 0x082b2b2b08082b2bULL, 0x082b2b2b082b082bULL,
    0x082b2b2b192b1908ULL, 0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL, 0x1908080808080819ULL,
    0x1908080808081908ULL, 0x190808080808192bULL, 0x1908080808082b19ULL, 0x1908080808190808ULL,
    0x190808080819082bULL, 0x1908080808191919ULL, 0x1908080808192b08ULL, 0x1908080808192b2bULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x19080808082b192bULL, 0x1908080819080808ULL,
    0x190808081908082bULL, 0x1908080819081919ULL, 0x1908080819082b08ULL, 0x1908080819082b2bULL,
    0x1908080819190819ULL, 0x1908080819191908ULL, 0x190808081919192bULL, 0x1908080819192b19ULL,
    0x19080808192b0808ULL, 0x19080808192b082bULL, 0x19080808192b1919ULL, 0x190808082b080819ULL,
    0x190808082b081908ULL, 0x190808082b190808ULL, 0x190808082b191919ULL, 0x190808082b192b08ULL,
    0x190808082b2b0819ULL, 0x190808082b2b1908ULL, 0x1908081908080808ULL, 0x190808190808082bULL,
    0x1908081908081919ULL, 0x1908081908082b08ULL, 0x1908081908190819ULL, 0x1908081908191908ULL,
    0x190808190819192bULL, 0x1908081908192b19ULL, 0x19080819082b0808ULL, 0x19080819082b082bULL,
    0x19080819082b1919ULL, 0x1908081919080819ULL, 0x1908081919081908ULL, 0x190808191908192bULL,
    0x1908081919082b19ULL, 0x1908081919190808ULL, 0x190808191919082bULL, 0x1908081919191919ULL,
    0x1908081919192b08ULL, 0x19080819192b0819ULL, 0x19080819192b1908ULL, 0x190808192b080808ULL,
    0x190808192b08082bULL, 0x190808192b081919ULL, 0x190808192b082b08ULL, 0x190808192b190819ULL,
    0x190808192b191908ULL, 0x190808192b2b0808ULL, 0x1908082b08080819ULL, 0x1908082b08081908ULL,
    0x1908082b08190808ULL, 0x1908082b0819082bULL, 0x1908082b08191919ULL, 0x1908082b08192b08ULL,
    0x1908082b082b1908ULL, 0x1908082b19080808ULL, 0x1908082b19081919ULL, 0x1908082b19082b08ULL,
    0x1908082b19190819ULL, 0x1908082b19191908ULL, 0x1908082b192b0808ULL, 0x1908082b2b080819ULL,
    0x1908082b2b081908ULL, 0x1908190808080808ULL, 0x190819080808082bULL, 0x1908190808081919ULL,
    0x1908190808082b08ULL, 0x1908190808082b2bULL, 0x1908190808190819ULL, 0x1908190808191908ULL,
    0x190819080819192bULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL, 0x19081908082b082bULL,
    0x19081908082b1919ULL, 0x19081908082b2b08ULL, 0x1908190819080819ULL, 0x1908190819081908ULL,
    0x190819081908192bULL, 0x1908190819082b19ULL, 0x1908190819190808ULL, 0x190819081919082bULL,
    0x1908190819191919ULL, 0x1908190819192b08ULL, 0x19081908192b0819ULL, 0x19081908192b1908ULL,
    0x190819082b080808ULL, 0x190819082b08082bULL, 0x190819082b081919ULL, 0x190819082b082b08ULL,
    0x190819082b190819ULL, 0x190819082b191908ULL, 0x190819082b2b0808ULL, 0x1908191908080819ULL,
    0x1908191908081908ULL, 0x190819190808192bULL, 0x1908191908082b19ULL, 0x1908191908190808ULL,
    0x190819190819082bULL, 0x1908191908191919ULL, 0x1908191908192b08ULL, 0x19081919082b0819ULL,
    0x19081919082b1908ULL, 0x1908191919080808ULL, 0x190819191908082bULL, 0x1908191919081919ULL,
    0x1908191919082b08ULL, 0x1908191919190819ULL, 0x1908191919191908ULL, 0x19081919192b0808ULL,
    0x19081919192b2b2bULL, 0x190819192b080819ULL, 0x190819192b081908ULL, 0x190819192b190808ULL,
    0x1908192b08080808ULL, 0x1908192b0808082bULL, 0x1908192b08081919ULL, 0x1908192b08082b08ULL,
    0x1908192b08190819ULL, 0x1908192b08191908ULL, 0x1908192b082b0808ULL, 0x1908192b19080819ULL,
    0x1908192b19081908ULL, 0x1908192b19190808ULL, 0x1908192b2b080808ULL, 0x1908192b2b2b1919ULL,
    0x19082b0808080819ULL, 0x19082b0808081908ULL, 0x19082b0808082b19ULL, 0x19082b0808190808ULL,
    0x19082b080819082bULL, 0x19082b0808191919ULL, 0x19082b0808192b08ULL, 0x19082b08082b0819ULL,
    0x19082b08082b1908ULL, 0x19082b0819080808ULL, 0x19082b081908082bULL, 0x19082b0819081919ULL,
    0x19082b0819082b08ULL, 0x19082b0819190819ULL, 0x19082b0819191908ULL, 0x19082b08192b0808ULL,
    0x19082b082b081908ULL, 0x19082b082b190808ULL, 0x19082b1908080808ULL, 0x19082b190808082bULL,
    0x19082b1908081919ULL, 0x19082b1908082b08ULL, 0x19082b1908190819ULL, 0x19082b1908191908ULL,
    0x19082b19082b0808ULL, 0x19082b1919080819ULL, 0x19082b1919081908ULL, 0x19082b1919190808ULL,
    0x19082b192b080808ULL, 0x19082b192b19192bULL, 0x19082b2b08080819ULL, 0x19082b2b08081908ULL,
    0x19082b2b08190808ULL, 0x19082b2b19080808ULL, 0x1919080808080808ULL, 0x191908080808082bULL,
    0x1919080808081919ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL, 0x1919080808191908ULL,
    0x191908080819192bULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x19190808082b082bULL,
    0x19190808082b1919ULL, 0x19190808082b2b08ULL, 0x1919080819080819ULL, 0x1919080819081908ULL,
    0x191908081908192bULL, 0x1919080819082b19ULL, 0x1919080819190808ULL, 0x191908081919082bULL,
    0x1919080819191919ULL, 0x1919080819192b08ULL, 0x19190808192b0819ULL, 0x19190808192b1908ULL,
    0x191908082b080808ULL, 0x191908082b08082bULL, 0x191908082b081919ULL, 0x191908082b082b08ULL,
    0x191908082b190819ULL, 0x191908082b191908ULL, 0x1919081908080819ULL, 0x1919081908081908ULL,
    0x191908190808192bULL, 0x1919081908082b19ULL, 0x1919081908190808ULL, 0x191908190819082bULL,
    0x1919081908191919ULL, 0x1919081908192b08ULL, 0x19190819082b0819ULL, 0x19190819082b1908ULL,
    0x1919081919080808ULL, 0x191908191908082bULL, 0x1919081919081919ULL, 0x1919081919082b08ULL,
    0x1919081919190819ULL, 0x1919081919191908ULL, 0x19190819192b0808ULL, 0x191908192b080819ULL,
    0x191908192b081908ULL, 0x191908192b190808ULL, 0x1919082b08080808ULL, 0x1919082b08081919ULL,
    0x1919082b08082b08ULL, 0x1919082b08190819ULL, 0x1919082b08191908ULL, 0x1919082b082b0808ULL,
    0x1919082b19080819ULL, 0x1919082b19081908ULL, 0x1919082b19190808ULL, 0x1919082b192b2b19ULL,
    0x1919082b2b080808ULL, 0x1919190808080819ULL, 0x1919190808081908ULL, 0x191919080808192bULL,
    0x1919190808082b19ULL, 0x1919190808190808ULL, 0x191919080819082bULL, 0x1919190808191919ULL,
    0x1919190808192b08ULL, 0x19191908082b0819ULL, 0x19191908082b1908ULL, 0x1919190819080808ULL,
    0x191919081908082bULL, 0x1919190819081919ULL, 0x1919190819082b08ULL, 0x1919190819190819ULL,
    0x1919190819191908ULL, 0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b081908ULL,
    0x191919082b190808ULL, 0x1919191908080808ULL, 0x191919190808082bULL, 0x1919191908081919ULL,
    0x1919191908082b08ULL, 0x1919191908190819ULL, 0x1919191908191908ULL, 0x19191919082b0808ULL,
    0x1919191919080819ULL, 0x1919191919081908ULL, 0x1919191919190808ULL, 0x191919192b080808ULL,
    0x1919192b08080819ULL, 0x1919192b08081908ULL, 0x1919192b08190808ULL, 0x1919192b082b192bULL,
    0x1919192b19080808ULL, 0x19192b0808080808ULL, 0x19192b080808082bULL, 0x19192b0808081919ULL,
    0x19192b0808082b08ULL, 0x19192b0808190819ULL, 0x19192b0808191908ULL, 0x19192b08082b0808ULL,
    0x19192b0819080819ULL, 0x19192b0819081908ULL, 0x19192b0819190808ULL, 0x19192b0819192b2bULL,
    0x19192b082b080808ULL, 0x19192b1908080819ULL, 0x19192b1908081908ULL, 0x19192b1908190808ULL,
    0x19192b1919080808ULL, 0x19192b2b08080808ULL, 0x19192b2b08192b19ULL, 0x19192b2b2b081919ULL,
    0x19192b2b2b2b2b08ULL, 0x192b080808080819ULL, 0x192b080808081908ULL, 0x192b08080808192bULL,
    0x192b080808190808ULL, 0x192b08080819082bULL, 0x192b080808191919ULL, 0x192b080808192b08ULL,
    0x192b0808082b0819ULL, 0x192b0808082b1908ULL, 0x192b080819080808ULL, 0x192b080819081919ULL,
    0x192b080819082b08ULL, 0x192b080819190819ULL, 0x192b080819191908ULL, 0x192b0808192b0808ULL,
    0x192b08082b081908ULL, 0x192b08082b190808ULL, 0x192b081908080808ULL, 0x192b08190808082bULL,
    0x192b081908081919ULL, 0x192b081908082b08ULL, 0x192b081908190819ULL, 0x192b081908191908ULL,
    0x192b0819082b0808ULL, 0x192b081919080819ULL, 0x192b081919081908ULL, 0x192b081919190808ULL,
    0x192b08192b080808ULL, 0x192b08192b192b19ULL, 0x192b082b08081908ULL, 0x192b082b08190808ULL,
    0x192b082b19080808ULL, 0x192b082b1919192bULL, 0x192b082b2b2b0819ULL, 0x192b190808080808ULL,
    0x192b190808081919ULL, 0x192b190808082b08ULL, 0x192b190808190819ULL, 0x192b190808191908ULL,
    0x192b1908082b0808ULL, 0x192b190819080819ULL, 0x192b190819081908ULL, 0x192b190819190808ULL,
    0x192b19082b080808ULL, 0x192b191908080819ULL, 0x192b191908081908ULL, 0x192b191908190808ULL,
    0x192b191919080808ULL, 0x192b191919082b2bULL, 0x192b1919192b2b08ULL, 0x192b19192b19082bULL,
    0x192b192b08080808ULL, 0x192b192b2b191908ULL, 0x192b2b0808080819ULL, 0x192b2b0808081908ULL,
    0x192b2b0808190808ULL, 0x192b2b08192b1919ULL, 0x192b2b082b192b08ULL, 0x192b2b1908080808ULL,
    0x192b2b19082b2b2bULL, 0x192b2b2b1908082bULL, 0x192b2b2b2b2b0819ULL, 0x2b08080808080808ULL,
    0x2b0808080808082bULL, 0x2b08080808081919ULL, 0x2b08080808082b08ULL, 0x2b08080808190819ULL,
    0x2b08080808191908ULL, 0x2b08080808192b19ULL, 0x2b080808082b0808ULL, 0x2b080808082b1919ULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL, 0x2b0808081919082bULL,
    0x2b08080819191919ULL, 0x2b08080819192b08ULL, 0x2b080808192b0819ULL, 0x2b0808082b080808ULL,
    0x2b0808082b081919ULL, 0x2b0808082b190819ULL, 0x2b0808082b191908ULL, 0x2b08081908080819ULL,
    0x2b08081908081908ULL, 0x2b08081908082b19ULL, 0x2b08081908190808ULL, 0x2b0808190819082bULL,
    0x2b08081908191919ULL, 0x2b08081908192b08ULL, 0x2b080819082b0819ULL, 0x2b080819082b1908ULL,
    0x2b08081919080808ULL, 0x2b0808191908082bULL, 0x2b08081919081919ULL, 0x2b08081919082b08ULL,
    0x2b08081919190819ULL, 0x2b08081919191908ULL, 0x2b0808192b080819ULL, 0x2b0808192b081908ULL,
    0x2b0808192b190808ULL, 0x2b0808192b2b2b19ULL, 0x2b08082b08080808ULL, 0x2b08082b08081919ULL,
    0x2b08082b08082b2bULL, 0x2b08082b08190819ULL, 0x2b08082b08191908ULL, 0x2b08082b19080819ULL,
    0x2b08082b19081908ULL, 0x2b08082b19190808ULL, 0x2b08190808080819ULL, 0x2b08190808081908ULL,
    0x2b0819080808192bULL, 0x2b08190808082b19ULL, 0x2b08190808190808ULL, 0x2b0819080819082bULL,
    0x2b08190808191919ULL, 0x2b08190808192b08ULL, 0x2b081908082b0819ULL, 0x2b08190819080808ULL,
    0x2b0819081908082bULL, 0x2b08190819081919ULL, 0x2b08190819082b08ULL, 0x2b08190819190819ULL,
    0x2b08190819191908ULL, 0x2b081908192b0808ULL, 0x2b0819082b080819ULL, 0x2b0819082b081908ULL,
    0x2b0819082b190808ULL, 0x2b08191908080808ULL, 0x2b0819190808082bULL, 0x2b08191908081919ULL,
    0x2b08191908082b08ULL, 0x2b08191908190819ULL, 0x2b08191908191908ULL, 0x2b081919082b0808ULL,
    0x2b08191919080819ULL, 0x2b08191919081908ULL, 0x2b08191919190808ULL, 0x2b0819192b080808ULL,
    0x2b0819192b082b2bULL, 0x2b08192b08080819ULL, 0x2b08192b08081908ULL, 0x2b08192b08190808ULL,
    0x2b08192b082b2b19ULL, 0x2b08192b19080808ULL, 0x2b082b0808080808ULL, 0x2b082b0808081919ULL,
    0x2b082b0808190819ULL, 0x2b082b0808191908ULL, 0x2b082b0819080819ULL, 0x2b082b0819081908ULL,
    0x2b082b0819190808ULL, 0x2b082b082b2b082bULL, 0x2b082b1908080819ULL, 0x2b082b1908081908ULL,
    0x2b082b1919080808ULL, 0x2b082b19192b1919ULL, 0x2b082b2b082b082bULL, 0x2b082b2b19192b08ULL,
    0x2b082b2b19192b2bULL, 0x2b082b2b2b08082bULL, 0x2b082b2b2b2b082bULL, 0x2b19080808080819ULL,
    0x2b19080808081908ULL, 0x2b19080808082b19ULL, 0x2b19080808190808ULL, 0x2b1908080819082bULL,
    0x2b19080808191919ULL, 0x2b19080808192b08ULL, 0x2b190808082b1908ULL, 0x2b19080819080808ULL,
    0x2b1908081908082bULL, 0x2b19080819081919ULL, 0x2b19080819082b08ULL, 0x2b19080819190819ULL,
    0x2b19080819191908ULL, 0x2b190808192b0808ULL, 0x2b1908082b080819ULL, 0x2b1908082b081908ULL,
    0x2b1908082b190808ULL, 0x2b19081908080808ULL, 0x2b19081908081919ULL, 0x2b19081908190819ULL,
    0x2b19081908191908ULL, 0x2b19081919080819ULL, 0x2b19081919081908ULL, 0x2b19081919190808ULL,
    0x2b19081919192b2bULL, 0x2b19082b08080819ULL, 0x2b19082b08081908ULL, 0x2b19082b08190808ULL,
    0x2b19082b19080808ULL, 0x2b19082b2b2b192bULL, 0x2b19190808080808ULL, 0x2b1919080808082bULL,
    0x2b19190808081919ULL, 0x2b19190808082b08ULL, 0x2b19190808190819ULL, 0x2b19190808191908ULL,
    0x2b191908082b0808ULL, 0x2b19190819080819ULL, 0x2b19190819081908ULL, 0x2b19190819190808ULL,
    0x2b1919082b080808ULL, 0x2b1919082b19192bULL, 0x2b19191908080819ULL, 0x2b19191908081908ULL,
    0x2b19191908190808ULL, 0x2b19191919080808ULL, 0x2b1919192b192b08ULL, 0x2b1919192b2b0819ULL,
    0x2b19192b08080808ULL, 0x2b19192b1908192bULL, 0x2b19192b192b1908ULL, 0x2b192b0808080819ULL,
    0x2b192b0808081908ULL, 0x2b192b0808190808ULL, 0x2b192b08082b192bULL, 0x2b192b0819080808ULL,
    0x2b192b082b2b2b19ULL, 0x2b192b1908080808ULL, 0x2b192b1919082b19ULL, 0x2b192b191919082bULL,
    0x2b192b2b2b190808ULL, 0x2b2b080808080808ULL, 0x2b2b080808081919ULL, 0x2b2b080808082b2bULL,
    0x2b2b080808191908ULL, 0x2b2b0808082b082bULL, 0x2b2b0808082b2b2bULL, 0x2b2b080819080819ULL,
    0x2b2b080819081908ULL, 0x2b2b080819190808ULL, 0x2b2b08082b2b082bULL, 0x2b2b08082b2b2b2bULL,
    0x2b2b081919080808ULL, 0x2b2b0819192b1919ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b2bULL,
    0x2b2b082b082b082bULL, 0x2b2b082b082b2b08ULL, 0x2b2b082b082b2b2bULL, 0x2b2b082b2b08082bULL,
    0x2b2b082b2b082b08ULL, 0x2b2b082b2b082b2bULL, 0x2b2b082b2b2b2b08ULL, 0x2b2b190808080819ULL,
    0x2b2b190808081908ULL, 0x2b2b190808190808ULL, 0x2b2b190819080808ULL, 0x2b2b19082b082b19ULL,
    0x2b2b19082b2b1908ULL, 0x2b2b191908080808ULL, 0x2b2b191908192b19ULL, 0x2b2b192b19190819ULL,
    0x2b2b2b0808082b2bULL, 0x2b2b2b08082b2b08ULL, 0x2b2b2b082b2b082bULL, 0x2b2b2b1919191908ULL,
    0x2b2b2b192b08192bULL, 0x2b2b2b2b08082b08ULL, 0x2b2b2b2b08082b2bULL, 0x2b2b2b2b082b0808ULL,
    0x2b2b2b2b082b082bULL, 0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b2b082b08ULL, 0x2b2b2b2b2b2b2b2bULL,
};

// Exact IQ3_S x Q8_1 (256 weights = 8 block_q8_1 per superblock), matching vecdotq.cuh vec_dot_iq3_s_q8_1.
static inline float moe_cpu_vec_dot_iq3_s_q8_1_scalar(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    float acc = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * xp     = xb + (size_t) i * sizeof(moe_cpu_block_iq3_s);
        const uint8_t * yp     = yb + (size_t) i * 8u * sizeof(moe_cpu_block_q8_1);
        const float     dw     = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const uint8_t * qs     = xp + 2;
        const uint8_t * qh     = xp + 66;
        const uint8_t * signs  = xp + 74;
        const uint8_t * scales = xp + 106;

        float sumf = 0.0f;
        for (int g = 0; g < 8; ++g) {
            const uint8_t * qsg = qs + 8 * g;
            const uint32_t  qhg = (uint32_t) qh[g];
            const uint8_t * sg  = signs + 4 * g;
            const uint8_t * ypg = yp + (size_t) g * sizeof(moe_cpu_block_q8_1);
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
            const int32_t ls = 1 + 2 * (int32_t) ((scales[g >> 1] >> ((g & 1) * 4)) & 0x0Fu);
            sumf = std::fmaf(d8, (float) (sumi * ls), sumf);
        }
        acc += dw * sumf;
    }
    return acc;
}

// Exact IQ2_S x Q8_1 (256 weights = 8 block_q8_1 per superblock), matching vecdotq.cuh vec_dot_iq2_s_q8_1.
static inline float moe_cpu_vec_dot_iq2_s_q8_1_scalar(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    float acc = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * xp     = xb + (size_t) i * sizeof(moe_cpu_block_iq2_s);
        const uint8_t * yp     = yb + (size_t) i * 8u * sizeof(moe_cpu_block_q8_1);
        const float     dw     = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const uint8_t * qs     = xp + 2;
        const uint8_t * signs  = xp + 34;
        const uint8_t * qh     = xp + 66;
        const uint8_t * scales = xp + 74;

        float sumf = 0.0f;
        for (int g = 0; g < 8; ++g) {
            const uint8_t * qsg = qs + 4 * g;
            const uint32_t  qhg = (uint32_t) qh[g];
            const uint8_t * sg  = signs + 4 * g;
            const uint8_t * ypg = yp + (size_t) g * sizeof(moe_cpu_block_q8_1);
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
            const int32_t ls0  = (int32_t) (scales[g] & 0x0Fu);
            const int32_t ls1  = (int32_t) (scales[g] >> 4);
            const int32_t sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            sumf = std::fmaf(d8, (float) sumi, sumf);
        }
        acc += dw * sumf;
    }
    return acc;
}

// =================================================================================================
// AVX2 + FMA Kernels (0-ULP bitwise identical to scalar fallback above)
// =================================================================================================
#if MOE_CPU_POOL_COMPILED_AVX2

MOE_CPU_POOL_AVX2_TARGET
static inline int32_t moe_cpu_hsum_epi32_128(__m128i v) noexcept {
    const __m128i shuf = _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1));
    const __m128i s1   = _mm_add_epi32(v, shuf);
    const __m128i shuf2 = _mm_shuffle_epi32(s1, _MM_SHUFFLE(1, 0, 3, 2));
    return _mm_cvtsi128_si32(_mm_add_epi32(s1, shuf2));
}

MOE_CPU_POOL_AVX2_TARGET
static inline int32_t moe_cpu_hsum_epi32_256(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    return moe_cpu_hsum_epi32_128(_mm_add_epi32(lo, hi));
}

// Exact Q8_0 x Q8_1 via cvtepi8_epi16 + madd_epi16: zero -128 sign-wrap bug, 0-ULP match to scalar!
MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_vec_dot_q8_0_q8_1_avx2(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    float acc = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * xp = xb + (size_t) i * sizeof(moe_cpu_block_q8_0);
        const uint8_t * yp = yb + (size_t) i * sizeof(moe_cpu_block_q8_1);
        if (i + 4 < nb) {
            _mm_prefetch((const char *) (xp + 4 * sizeof(moe_cpu_block_q8_0)), _MM_HINT_T0);
        }
        const float dw = moe_cpu_f16_to_f32(moe_cpu_ld16(xp));
        const float da = moe_cpu_f16_to_f32(moe_cpu_ld16(yp));

        const __m128i xlo8 = _mm_loadu_si128((const __m128i *) (xp + 2));
        const __m128i xhi8 = _mm_loadu_si128((const __m128i *) (xp + 18));
        const __m128i ylo8 = _mm_loadu_si128((const __m128i *) (yp + 4));
        const __m128i yhi8 = _mm_loadu_si128((const __m128i *) (yp + 20));

        const __m256i p0v = _mm256_madd_epi16(_mm256_cvtepi8_epi16(xlo8), _mm256_cvtepi8_epi16(ylo8));
        const __m256i p1v = _mm256_madd_epi16(_mm256_cvtepi8_epi16(xhi8), _mm256_cvtepi8_epi16(yhi8));

        const int32_t sumi0 = moe_cpu_hsum_epi32_256(p0v);
        const int32_t sumi1 = moe_cpu_hsum_epi32_256(p1v);
        const float d  = dw * da;
        const float p0 = d * (float) sumi0;
        const float p1 = d * (float) sumi1;
        acc += (p0 + p1);
    }
    return acc;
}

// Exact Q4_K x Q8_1 via maddubs_epi16 (u4 in [0,15] x s8 in [-128,127], zero overflow) + madd_epi16.
// 0-ULP bitwise identical to moe_cpu_vec_dot_q4_K_q8_1_scalar!
MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_vec_dot_q4_K_q8_1_avx2(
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
    float acc = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * xp = xb + (size_t) i * sizeof(moe_cpu_block_q4_K);
        const uint8_t * yp = yb + (size_t) i * 8u * sizeof(moe_cpu_block_q8_1);
        if (i + 2 < nb) {
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_q4_K)), _MM_HINT_T0);
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_q4_K) + 64), _MM_HINT_T0);
        }
        const float dw    = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const float dminw = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 2));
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

        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const __m256i q  = _mm256_loadu_si256((const __m256i *) (qs + 32 * g));
            const __m256i w0 = _mm256_and_si256(q, lowmask);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);

            const uint8_t * yp0 = yp + (size_t) (2 * g + 0) * sizeof(moe_cpu_block_q8_1);
            const uint8_t * yp1 = yp + (size_t) (2 * g + 1) * sizeof(moe_cpu_block_q8_1);
            const float d8_0 = moe_cpu_f16_to_f32(moe_cpu_ld16(yp0));
            const float d8_1 = moe_cpu_f16_to_f32(moe_cpu_ld16(yp1));

            const __m256i y0 = _mm256_loadu_si256((const __m256i *) (yp0 + 4));
            const __m256i y1 = _mm256_loadu_si256((const __m256i *) (yp1 + 4));

            const int32_t dot1_0 = moe_cpu_hsum_epi32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(w0, y0), ones16));
            const int32_t dot2_0 = moe_cpu_hsum_epi32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y0), ones16));
            const int32_t dot1_1 = moe_cpu_hsum_epi32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(w1, y1), ones16));
            const int32_t dot2_1 = moe_cpu_hsum_epi32_256(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y1), ones16));

            sumf_d = std::fmaf(d8_0, (float) (dot1_0 * (int32_t) sc[2 * g + 0]), sumf_d);
            sumf_m = std::fmaf(d8_0, (float) (dot2_0 * (int32_t) m[2 * g + 0]),  sumf_m);
            sumf_d = std::fmaf(d8_1, (float) (dot1_1 * (int32_t) sc[2 * g + 1]), sumf_d);
            sumf_m = std::fmaf(d8_1, (float) (dot2_1 * (int32_t) m[2 * g + 1]),  sumf_m);
        }

        acc += std::fmaf(dw, sumf_d, -(dminw * sumf_m));
    }
    return acc;
}

// Exact Q6_K x Q8_1 via unsigned q6 in [0,63] maddubs minus 32*y maddubs (zero int16 overflow,
// zero -128 sign-wrap bug).  Low/high 128-bit lanes map directly to the two 16-element sub-blocks.
// 0-ULP bitwise identical to moe_cpu_vec_dot_q6_K_q8_1_scalar!
MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_vec_dot_q6_K_q8_1_avx2(
        const void * vx,
        const void * vy,
        int          nb) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const uint8_t * xb = (const uint8_t *) vx;
    const uint8_t * yb = (const uint8_t *) vy;
    const __m256i lowmask = _mm256_set1_epi8(0x0F);
    const __m256i himask  = _mm256_set1_epi8(0x30);
    const __m256i c32     = _mm256_set1_epi8(32);
    const __m256i ones16  = _mm256_set1_epi16(1);
    float acc = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * xp = xb + (size_t) i * sizeof(moe_cpu_block_q6_K);
        const uint8_t * yp = yb + (size_t) i * 8u * sizeof(moe_cpu_block_q8_1);
        if (i + 2 < nb) {
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_q6_K)), _MM_HINT_T0);
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_q6_K) + 64), _MM_HINT_T0);
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_q6_K) + 128), _MM_HINT_T0);
        }
        const uint8_t * ql = xp + 0;
        const uint8_t * qh = xp + 128;
        const int8_t  * sc = (const int8_t *) (xp + 192);
        const float     dw = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 208));

        float sumf = 0.0f;
        for (int h = 0; h < 2; ++h) {
            const uint8_t * ql_h = ql + 64 * h;
            const uint8_t * qh_h = qh + 32 * h;
            const int8_t  * sc_h = sc + 8 * h;
            const uint8_t * yp_h = yp + (size_t) (4 * h) * sizeof(moe_cpu_block_q8_1);

            const __m256i ql0 = _mm256_loadu_si256((const __m256i *) (ql_h + 0));
            const __m256i ql1 = _mm256_loadu_si256((const __m256i *) (ql_h + 32));
            const __m256i qhv = _mm256_loadu_si256((const __m256i *) qh_h);

            const __m256i w[4] = {
                _mm256_or_si256(_mm256_and_si256(ql0, lowmask),
                                _mm256_and_si256(_mm256_slli_epi16(qhv, 4), himask)),
                _mm256_or_si256(_mm256_and_si256(ql1, lowmask),
                                _mm256_and_si256(_mm256_slli_epi16(qhv, 2), himask)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), lowmask),
                                _mm256_and_si256(qhv, himask)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), lowmask),
                                _mm256_and_si256(_mm256_srli_epi16(qhv, 2), himask)),
            };

            for (int q = 0; q < 4; ++q) {
                const uint8_t * ypq = yp_h + (size_t) q * sizeof(moe_cpu_block_q8_1);
                const float d8 = moe_cpu_f16_to_f32(moe_cpu_ld16(ypq));
                const __m256i yv = _mm256_loadu_si256((const __m256i *) (ypq + 4));

                const __m256i p16   = _mm256_sub_epi16(_mm256_maddubs_epi16(w[q], yv),
                                                       _mm256_maddubs_epi16(c32,  yv));
                const __m256i p32   = _mm256_madd_epi16(p16, ones16);
                const int32_t dot_lo = moe_cpu_hsum_epi32_128(_mm256_castsi256_si128(p32));
                const int32_t dot_hi = moe_cpu_hsum_epi32_128(_mm256_extracti128_si256(p32, 1));

                sumf = std::fmaf(d8, (float) (dot_lo * (int32_t) sc_h[2 * q + 0]), sumf);
                sumf = std::fmaf(d8, (float) (dot_hi * (int32_t) sc_h[2 * q + 1]), sumf);
            }
        }
        acc += dw * sumf;
    }
    return acc;
}

// Exact IQ3_S x Q8_1 via positive/negative masked maddubs_epi16 (zero int16 overflow, zero -128 wrap).
// 0-ULP bitwise identical to moe_cpu_vec_dot_iq3_s_q8_1_scalar.
MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_vec_dot_iq3_s_q8_1_avx2(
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
    float acc = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * xp = xb + (size_t) i * sizeof(moe_cpu_block_iq3_s);
        const uint8_t * yp = yb + (size_t) i * 8u * sizeof(moe_cpu_block_q8_1);
        if (i + 2 < nb) {
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_iq3_s)), _MM_HINT_T0);
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_iq3_s) + 64), _MM_HINT_T0);
        }
        const float     dw     = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const uint8_t * qs     = xp + 2;
        const uint8_t * qh     = xp + 66;
        const uint8_t * signs  = xp + 74;
        const uint8_t * scales = xp + 106;

        float sumf = 0.0f;
        for (int g = 0; g < 8; ++g) {
            const uint8_t * qsg = qs + 8 * g;
            const uint32_t  qhg = (uint32_t) qh[g];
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

            const uint32_t s32      = moe_cpu_ld32(signs + 4 * g);
            const __m256i  sb       = _mm256_shuffle_epi8(_mm256_set1_epi32((int) s32), sign_shuf);
            const __m256i  neg_mask = _mm256_cmpeq_epi8(_mm256_and_si256(sb, bit_mask), bit_mask);
            const __m256i  g_pos    = _mm256_andnot_si256(neg_mask, gv);
            const __m256i  g_neg    = _mm256_and_si256(neg_mask, gv);

            const uint8_t * ypg = yp + (size_t) g * sizeof(moe_cpu_block_q8_1);
            const float     d8  = moe_cpu_f16_to_f32(moe_cpu_ld16(ypg));
            const __m256i   yv  = _mm256_loadu_si256((const __m256i *) (ypg + 4));

            const __m256i p16  = _mm256_sub_epi16(_mm256_maddubs_epi16(g_pos, yv),
                                                  _mm256_maddubs_epi16(g_neg, yv));
            const int32_t sumi = moe_cpu_hsum_epi32_256(_mm256_madd_epi16(p16, ones16));
            const int32_t ls   = 1 + 2 * (int32_t) ((scales[g >> 1] >> ((g & 1) * 4)) & 0x0Fu);
            sumf = std::fmaf(d8, (float) (sumi * ls), sumf);
        }
        acc += dw * sumf;
    }
    return acc;
}

// Exact IQ2_S x Q8_1 via positive/negative masked maddubs_epi16 (zero int16 overflow, zero -128 wrap).
// Low/high 128-bit lanes map directly to sumi0 (ls0) and sumi1 (ls1). 0-ULP identical to scalar.
MOE_CPU_POOL_AVX2_TARGET
static inline float moe_cpu_vec_dot_iq2_s_q8_1_avx2(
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
    float acc = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * xp = xb + (size_t) i * sizeof(moe_cpu_block_iq2_s);
        const uint8_t * yp = yb + (size_t) i * 8u * sizeof(moe_cpu_block_q8_1);
        if (i + 2 < nb) {
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_iq2_s)), _MM_HINT_T0);
            _mm_prefetch((const char *) (xp + 2 * sizeof(moe_cpu_block_iq2_s) + 64), _MM_HINT_T0);
        }
        const float     dw     = moe_cpu_f16_to_f32(moe_cpu_ld16(xp + 0));
        const uint8_t * qs     = xp + 2;
        const uint8_t * signs  = xp + 34;
        const uint8_t * qh     = xp + 66;
        const uint8_t * scales = xp + 74;

        float sumf = 0.0f;
        for (int g = 0; g < 8; ++g) {
            const uint8_t * qsg = qs + 4 * g;
            const uint32_t  qhg = (uint32_t) qh[g];
            const uint64_t  g0  = moe_cpu_iq2s_grid[(uint32_t) qsg[0] | ((qhg << 8) & 0x300u)];
            const uint64_t  g1  = moe_cpu_iq2s_grid[(uint32_t) qsg[1] | ((qhg << 6) & 0x300u)];
            const uint64_t  g2  = moe_cpu_iq2s_grid[(uint32_t) qsg[2] | ((qhg << 4) & 0x300u)];
            const uint64_t  g3  = moe_cpu_iq2s_grid[(uint32_t) qsg[3] | ((qhg << 2) & 0x300u)];
            const __m256i   gv  = _mm256_set_epi64x((long long) g3, (long long) g2,
                                                    (long long) g1, (long long) g0);

            const uint32_t s32      = moe_cpu_ld32(signs + 4 * g);
            const __m256i  sb       = _mm256_shuffle_epi8(_mm256_set1_epi32((int) s32), sign_shuf);
            const __m256i  neg_mask = _mm256_cmpeq_epi8(_mm256_and_si256(sb, bit_mask), bit_mask);
            const __m256i  g_pos    = _mm256_andnot_si256(neg_mask, gv);
            const __m256i  g_neg    = _mm256_and_si256(neg_mask, gv);

            const uint8_t * ypg = yp + (size_t) g * sizeof(moe_cpu_block_q8_1);
            const float     d8  = moe_cpu_f16_to_f32(moe_cpu_ld16(ypg));
            const __m256i   yv  = _mm256_loadu_si256((const __m256i *) (ypg + 4));

            const __m256i p16   = _mm256_sub_epi16(_mm256_maddubs_epi16(g_pos, yv),
                                                   _mm256_maddubs_epi16(g_neg, yv));
            const __m256i p32   = _mm256_madd_epi16(p16, ones16);
            const int32_t sumi0 = moe_cpu_hsum_epi32_128(_mm256_castsi256_si128(p32));
            const int32_t sumi1 = moe_cpu_hsum_epi32_128(_mm256_extracti128_si256(p32, 1));
            const int32_t ls0   = (int32_t) (scales[g] & 0x0Fu);
            const int32_t ls1   = (int32_t) (scales[g] >> 4);
            const int32_t sumi  = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            sumf = std::fmaf(d8, (float) sumi, sumf);
        }
        acc += dw * sumf;
    }
    return acc;
}

#endif  // MOE_CPU_POOL_COMPILED_AVX2

#include "moe-cpu-pool-q4k-rdna4.h"
#include "moe-cpu-pool-iq-rdna4.h"
#include "moe-cpu-pool-q6k-q80-rdna4.h"

// Unified row-range dispatchers (supports contiguous and strided -sm tensor host_pitch rows).
static inline float moe_cpu_vec_dot_dispatch(
        moe_cpu_qtype     qtype,
        const void *      vx,
        const void *      vy,
        int               ncols_x,
        bool              use_avx2,
        moe_cpu_q4k_order q4k_order = MOE_CPU_Q4K_ORDER_DEFAULT,
        moe_cpu_iq_order  iq_order  = MOE_CPU_IQ_ORDER_DEFAULT,
        moe_cpu_q6k_order q6k_order = MOE_CPU_Q6K_ORDER_DEFAULT,
        moe_cpu_q80_order q80_order = MOE_CPU_Q80_ORDER_DEFAULT) noexcept {
    switch (qtype) {
        case MOE_CPU_QTYPE_Q8_0: {
            const int nb = ncols_x / 32;
            if (q80_order == MOE_CPU_Q80_ORDER_RDNA4_VDR4) {
#if MOE_CPU_POOL_COMPILED_AVX2
                if (use_avx2) {
                    return moe_cpu_vec_dot_q8_0_q8_1_rdna4_vdr4_avx2(vx, vy, nb);
                }
#else
                (void) use_avx2;
#endif
                return moe_cpu_vec_dot_q8_0_q8_1_rdna4_vdr4_scalar(vx, vy, nb);
            }
#if MOE_CPU_POOL_COMPILED_AVX2
            if (use_avx2) {
                return moe_cpu_vec_dot_q8_0_q8_1_avx2(vx, vy, nb);
            }
#else
            (void) use_avx2;
#endif
            return moe_cpu_vec_dot_q8_0_q8_1_scalar(vx, vy, nb);
        }
        case MOE_CPU_QTYPE_Q4_K: {
            const int nb = ncols_x / 256;
            if (q4k_order == MOE_CPU_Q4K_ORDER_RDNA4_VDR4) {
#if MOE_CPU_POOL_COMPILED_AVX2
                if (use_avx2) {
                    return moe_cpu_vec_dot_q4_K_q8_1_rdna4_vdr4_avx2(vx, vy, nb);
                }
#else
                (void) use_avx2;
#endif
                return moe_cpu_vec_dot_q4_K_q8_1_rdna4_vdr4_scalar(vx, vy, nb);
            }
#if MOE_CPU_POOL_COMPILED_AVX2
            if (use_avx2) {
                return moe_cpu_vec_dot_q4_K_q8_1_avx2(vx, vy, nb);
            }
#else
            (void) use_avx2;
#endif
            return moe_cpu_vec_dot_q4_K_q8_1_scalar(vx, vy, nb);
        }
        case MOE_CPU_QTYPE_Q6_K: {
            const int nb = ncols_x / 256;
            if (q6k_order == MOE_CPU_Q6K_ORDER_RDNA4_VDR2) {
#if MOE_CPU_POOL_COMPILED_AVX2
                if (use_avx2) {
                    return moe_cpu_vec_dot_q6_K_q8_1_rdna4_vdr2_avx2(vx, vy, nb);
                }
#else
                (void) use_avx2;
#endif
                return moe_cpu_vec_dot_q6_K_q8_1_rdna4_vdr2_scalar(vx, vy, nb);
            }
#if MOE_CPU_POOL_COMPILED_AVX2
            if (use_avx2) {
                return moe_cpu_vec_dot_q6_K_q8_1_avx2(vx, vy, nb);
            }
#else
            (void) use_avx2;
#endif
            return moe_cpu_vec_dot_q6_K_q8_1_scalar(vx, vy, nb);
        }
        case MOE_CPU_QTYPE_IQ3_S: {
            const int nb = ncols_x / 256;
            if (iq_order == MOE_CPU_IQ_ORDER_RDNA4_VDR2) {
#if MOE_CPU_POOL_COMPILED_AVX2
                if (use_avx2) {
                    return moe_cpu_vec_dot_iq3_s_q8_1_rdna4_vdr2_avx2(vx, vy, nb);
                }
#else
                (void) use_avx2;
#endif
                return moe_cpu_vec_dot_iq3_s_q8_1_rdna4_vdr2_scalar(vx, vy, nb);
            }
#if MOE_CPU_POOL_COMPILED_AVX2
            if (use_avx2) {
                return moe_cpu_vec_dot_iq3_s_q8_1_avx2(vx, vy, nb);
            }
#else
            (void) use_avx2;
#endif
            return moe_cpu_vec_dot_iq3_s_q8_1_scalar(vx, vy, nb);
        }
        case MOE_CPU_QTYPE_IQ2_S: {
            const int nb = ncols_x / 256;
            if (iq_order == MOE_CPU_IQ_ORDER_RDNA4_VDR2) {
#if MOE_CPU_POOL_COMPILED_AVX2
                if (use_avx2) {
                    return moe_cpu_vec_dot_iq2_s_q8_1_rdna4_vdr2_avx2(vx, vy, nb);
                }
#else
                (void) use_avx2;
#endif
                return moe_cpu_vec_dot_iq2_s_q8_1_rdna4_vdr2_scalar(vx, vy, nb);
            }
#if MOE_CPU_POOL_COMPILED_AVX2
            if (use_avx2) {
                return moe_cpu_vec_dot_iq2_s_q8_1_avx2(vx, vy, nb);
            }
#else
            (void) use_avx2;
#endif
            return moe_cpu_vec_dot_iq2_s_q8_1_scalar(vx, vy, nb);
        }
        default:
            return 0.0f;
    }
}

static inline size_t moe_cpu_row_bytes_for_qtype(moe_cpu_qtype qtype, int ncols_x) noexcept {
    switch (qtype) {
        case MOE_CPU_QTYPE_Q8_0:  return (size_t) (ncols_x / 32)  * sizeof(moe_cpu_block_q8_0);
        case MOE_CPU_QTYPE_Q4_K:  return (size_t) (ncols_x / 256) * sizeof(moe_cpu_block_q4_K);
        case MOE_CPU_QTYPE_Q6_K:  return (size_t) (ncols_x / 256) * sizeof(moe_cpu_block_q6_K);
        case MOE_CPU_QTYPE_IQ3_S: return (size_t) (ncols_x / 256) * sizeof(moe_cpu_block_iq3_s);
        case MOE_CPU_QTYPE_IQ2_S: return (size_t) (ncols_x / 256) * sizeof(moe_cpu_block_iq2_s);
        default:                  return 0;
    }
}

static inline void moe_cpu_gemv_rows(
        moe_cpu_qtype     qtype,
        const uint8_t *   w_base,
        size_t            row_stride_bytes,
        const void *      x_q8_1,
        int               ncols_x,
        float *           out,
        int               r0,
        int               r1,
        bool              use_avx2,
        moe_cpu_q4k_order q4k_order = MOE_CPU_Q4K_ORDER_DEFAULT,
        moe_cpu_iq_order  iq_order  = MOE_CPU_IQ_ORDER_DEFAULT,
        moe_cpu_q6k_order q6k_order = MOE_CPU_Q6K_ORDER_DEFAULT,
        moe_cpu_q80_order q80_order = MOE_CPU_Q80_ORDER_DEFAULT) noexcept {
    for (int r = r0; r < r1; ++r) {
        out[r] = moe_cpu_vec_dot_dispatch(qtype, w_base + (size_t) r * row_stride_bytes, x_q8_1, ncols_x, use_avx2, q4k_order, iq_order, q6k_order, q80_order);
    }
}

static inline void moe_cpu_gemv_glu_rows(
        moe_cpu_qtype     qtype,
        const uint8_t *   up_base,
        size_t            up_row_stride,
        const uint8_t *   gate_base,
        size_t            gate_row_stride,
        const void *      x_q8_1,
        int               ncols_x,
        moe_cpu_glu_op    glu_op,
        float             glu_limit,
        float *           out,
        int               r0,
        int               r1,
        bool              use_avx2,
        moe_cpu_q4k_order q4k_order         = MOE_CPU_Q4K_ORDER_DEFAULT,
        bool              emit_raw_glu_dots = false,
        int               nrows_x           = 0,
        moe_cpu_iq_order  iq_order          = MOE_CPU_IQ_ORDER_DEFAULT,
        moe_cpu_q6k_order q6k_order         = MOE_CPU_Q6K_ORDER_DEFAULT,
        moe_cpu_q80_order q80_order         = MOE_CPU_Q80_ORDER_DEFAULT) noexcept {
    if (emit_raw_glu_dots) {
        float * out_gate = out + nrows_x;
        for (int r = r0; r < r1; ++r) {
            out[r]      = moe_cpu_vec_dot_dispatch(qtype, up_base   + (size_t) r * up_row_stride,   x_q8_1, ncols_x, use_avx2, q4k_order, iq_order, q6k_order, q80_order);
            out_gate[r] = moe_cpu_vec_dot_dispatch(qtype, gate_base + (size_t) r * gate_row_stride, x_q8_1, ncols_x, use_avx2, q4k_order, iq_order, q6k_order, q80_order);
        }
        return;
    }
    for (int r = r0; r < r1; ++r) {
        const float up_v   = moe_cpu_vec_dot_dispatch(qtype, up_base   + (size_t) r * up_row_stride,   x_q8_1, ncols_x, use_avx2, q4k_order, iq_order, q6k_order, q80_order);
        const float gate_v = moe_cpu_vec_dot_dispatch(qtype, gate_base + (size_t) r * gate_row_stride, x_q8_1, ncols_x, use_avx2, q4k_order, iq_order, q6k_order, q80_order);
        out[r] = moe_cpu_apply_glu(glu_op, gate_v, up_v, glu_limit);
    }
}

// =================================================================================================
// Lazy Work-Stealing Row-Tiled CPU Worker Pool (zero threads when dormant; clean join on shutdown)
// =================================================================================================

struct moe_cpu_gemv_task {
    moe_cpu_qtype   qtype           = MOE_CPU_QTYPE_UNSUPPORTED;
    const uint8_t * up_base         = nullptr;
    size_t          up_row_stride   = 0;
    const uint8_t * gate_base       = nullptr;  // non-null iff fused GLU
    size_t          gate_row_stride = 0;
    const void *    x_q8_1          = nullptr;
    float *         out             = nullptr;
    int             ncols_x         = 0;
    int             nrows_x         = 0;
    moe_cpu_glu_op    glu_op            = MOE_CPU_GLU_NONE;
    float             glu_limit         = 0.0f;
    moe_cpu_q4k_order q4k_order         = MOE_CPU_Q4K_ORDER_DEFAULT;
    moe_cpu_iq_order  iq_order          = MOE_CPU_IQ_ORDER_DEFAULT;
    moe_cpu_q6k_order q6k_order         = MOE_CPU_Q6K_ORDER_DEFAULT;
    moe_cpu_q80_order q80_order         = MOE_CPU_Q80_ORDER_DEFAULT;
    bool              emit_raw_glu_dots = false;
};

#if defined(_MSC_VER) && !defined(__clang__)
#  pragma warning(push)
#  pragma warning(disable: 4324)  // intentional 64B cache-line alignment padding
#endif
class moe_cpu_worker_pool {
public:
    static constexpr size_t kEpochRing = 8u;
    static constexpr int    kRowTile   = 64;

    moe_cpu_worker_pool() {
        for (size_t i = 0; i < kEpochRing; ++i) {
            slots_[i].tiles.reserve(256);
        }
    }

    ~moe_cpu_worker_pool() { shutdown(); }

    moe_cpu_worker_pool(const moe_cpu_worker_pool &) = delete;
    moe_cpu_worker_pool & operator=(const moe_cpu_worker_pool &) = delete;

    void configure_threads(int n_threads) {
        bool need_notify = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (started_.load(std::memory_order_acquire)) {
                const int cap     = want_threads_.load(std::memory_order_relaxed);
                const int clamped = n_threads < 1 ? 1 : (n_threads > cap ? cap : n_threads);
                const int prev    = active_limit_.exchange(clamped, std::memory_order_seq_cst);
                // workers_moe_cpu_ is immutable throughout a started generation; never resize/push here.
                need_notify = (clamped > prev);
            } else if (cap_explicit_) {
                const int cap     = want_threads_.load(std::memory_order_relaxed);
                const int clamped = n_threads < 1 ? 1 : (n_threads > cap ? cap : n_threads);
                active_limit_.store(clamped, std::memory_order_release);
            } else {
                const int clamped = n_threads < 1 ? 1 : (n_threads > 256 ? 256 : n_threads);
                want_threads_.store(clamped, std::memory_order_release);
                active_limit_.store(clamped, std::memory_order_release);
            }
        }
        if (need_notify) {
            cv_work_moe_cpu_.notify_all();
        }
    }

    // Decouples maximum pool capacity (`cap_threads`) from the current active thread ceiling
    // (`active_limit`). When started for the first time, ensure_started_locked() spawns all
    // (cap_threads - 1) low-priority helpers up front (helpers with tid >= active_limit park on
    // cv_work_moe_cpu_ at 0% CPU), keeping workers_moe_cpu_ completely immutable for the entire
    // live generation so concurrent dispatch and configure_threads() are strictly data-race free.
    void configure_threads_ex(int cap_threads, int active_limit) {
        bool need_notify = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const int cap_clamped = cap_threads < 1 ? 1 : (cap_threads > 256 ? 256 : cap_threads);
            if (started_.load(std::memory_order_acquire)) {
                const int cur_cap     = want_threads_.load(std::memory_order_relaxed);
                cap_explicit_         = true;
                const int act_clamped = active_limit < 1 ? 1 : (active_limit > cur_cap ? cur_cap : active_limit);
                const int prev        = active_limit_.exchange(act_clamped, std::memory_order_seq_cst);
                // workers_moe_cpu_ is immutable throughout a started generation; never grow past cur_cap here.
                need_notify = (act_clamped > prev);
            } else {
                const int act_clamped = active_limit < 1 ? 1 : (active_limit > cap_clamped ? cap_clamped : active_limit);
                want_threads_.store(cap_clamped, std::memory_order_release);
                active_limit_.store(act_clamped, std::memory_order_release);
                cap_explicit_ = true;
            }
        }
        if (need_notify) {
            cv_work_moe_cpu_.notify_all();
        }
    }

#ifdef MOE_CPU_POOL_TEST_THREAD_FAIL_HOOK
    static void set_test_thread_fail_after(int helper_idx) noexcept {
        test_thread_fail_after_slot().store(helper_idx, std::memory_order_release);
    }
#endif

    int spawned_helper_count() const noexcept {
        return spawned_helpers_.load(std::memory_order_acquire);
    }

    int configured_threads() const noexcept {
        return want_threads_.load(std::memory_order_acquire);
    }

    int active_limit() const noexcept {
        return active_limit_.load(std::memory_order_acquire);
    }

    bool is_started() const noexcept {
        return started_.load(std::memory_order_acquire);
    }

    uint64_t batch_epochs() const noexcept {
        return epoch_.load(std::memory_order_acquire);
    }

    // Lazily spawns (want_threads_ - 1) background helpers on first multi-tile batch (caller participates as thread 0).
    // Calling run_batch with n_tasks == 0 or n_tiles <= 1 never spawns or wakes helper threads.
    void run_batch(const moe_cpu_gemv_task * tasks, int n_tasks, bool use_avx2) {
        if (tasks == nullptr || n_tasks <= 0) {
            return;
        }
        constexpr int kMaxChunk = (int) MOE_CPU_POOL_MAX_JOBS;
        if (n_tasks > kMaxChunk) {
            for (int off = 0; off < n_tasks; off += kMaxChunk) {
                const int chunk = (n_tasks - off < kMaxChunk) ? (n_tasks - off) : kMaxChunk;
                run_batch_chunk(tasks + off, chunk, use_avx2);
            }
            return;
        }
        run_batch_chunk(tasks, n_tasks, use_avx2);
    }

    void shutdown() {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> run_lk(run_mu_);
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_seq_cst);
            active_gen_.fetch_add(1u, std::memory_order_seq_cst);
            hot_until_ns_.store(0, std::memory_order_release);
            to_join.swap(workers_moe_cpu_);
            spawned_helpers_.store(0, std::memory_order_release);
            started_.store(false, std::memory_order_release);
        }
        cv_work_moe_cpu_.notify_all();
        for (std::thread & th : to_join) {
            if (th.joinable()) {
                th.join();
            }
        }
        {
            std::unique_lock<std::mutex> jlk(join_mu_);
            cv_join_.wait(jlk, [&]() {
                return pending_joins_.load(std::memory_order_acquire) == 0;
            });
        }
        {
            std::lock_guard<std::mutex> run_lk(run_mu_);
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(false, std::memory_order_release);
            if (!started_.load(std::memory_order_relaxed) && workers_moe_cpu_.empty()) {
                sleeping_workers_moe_cpu_.store(0, std::memory_order_relaxed);
                epoch_.store(0u, std::memory_order_relaxed);
                for (size_t i = 0; i < kEpochRing; ++i) {
                    slots_[i].epoch_tag.store(0u, std::memory_order_relaxed);
                    slots_[i].gen_tag.store(0u, std::memory_order_relaxed);
                    slots_[i].next_tile.store(0, std::memory_order_relaxed);
                    slots_[i].done_tiles.store(0, std::memory_order_relaxed);
                    slots_[i].active_workers.store(0, std::memory_order_relaxed);
                    slots_[i].n_tiles = 0;
                }
            }
        }
    }

    // Safely release idle helper threads when no batch is in-flight and `can_release()` holds.
    // Never holds `run_mu_` or `mu_` while joining threads; generation-tagged slots guarantee
    // any concurrent re-start (`run_batch`) can proceed immediately without touching exiting workers.
    template <typename Pred>
    bool release_idle_workers(Pred && can_release) {
        std::vector<std::thread> to_join;
        {
            std::unique_lock<std::mutex> run_lk(run_mu_, std::try_to_lock);
            if (!run_lk.owns_lock()) {
                return false;
            }
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_.load(std::memory_order_relaxed) || workers_moe_cpu_.empty()) {
                return false;
            }
            if (!can_release()) {
                return false;
            }
            active_gen_.fetch_add(1u, std::memory_order_seq_cst);
            hot_until_ns_.store(0, std::memory_order_release);
            to_join.swap(workers_moe_cpu_);
            spawned_helpers_.store(0, std::memory_order_release);
            started_.store(false, std::memory_order_release);
            pending_joins_.fetch_add(1, std::memory_order_acq_rel);
        }
        cv_work_moe_cpu_.notify_all();
        for (std::thread & th : to_join) {
            if (th.joinable()) {
                th.join();
            }
        }
        if (pending_joins_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> jlk(join_mu_);
            cv_join_.notify_all();
        }
        return true;
    }

private:
    struct tile_t {
        int task_idx;
        int r0;
        int r1;
    };

    struct alignas(64) BatchSlot {
        std::atomic<uint64_t> epoch_tag{0};
        std::atomic<uint64_t> gen_tag{0};
        std::atomic<int>      next_tile{0};
        std::atomic<int>      done_tiles{0};
        std::atomic<int>      active_workers{0};
        int                   active_limit = 1;
        int                   n_tiles      = 0;
        bool                  use_avx2     = false;
        moe_cpu_gemv_task     tasks[MOE_CPU_POOL_MAX_JOBS]{};
        std::vector<tile_t>   tiles;
    };

    static inline int64_t steady_now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static inline void cpu_pause() noexcept {
#if !defined(GGML_IS_DEVICE_COMPILE) && !defined(__HIP_DEVICE_COMPILE__) && \
    (!defined(__CUDA_ARCH__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
#  if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_pause();
#  elif defined(__x86_64__) || defined(__i386__)
        __asm__ volatile("pause" ::: "memory");
#  elif defined(__aarch64__) || defined(__arm__)
        __asm__ volatile("yield" ::: "memory");
#  else
        std::this_thread::yield();
#  endif
#endif
    }

    static inline void exec_tile(const moe_cpu_gemv_task * tasks, const tile_t & tl, bool use_avx2) noexcept {
        const moe_cpu_gemv_task & tk = tasks[tl.task_idx];
        if (tk.gate_base != nullptr) {
            moe_cpu_gemv_glu_rows(tk.qtype, tk.up_base, tk.up_row_stride,
                                  tk.gate_base, tk.gate_row_stride,
                                  tk.x_q8_1, tk.ncols_x, tk.glu_op, tk.glu_limit,
                                  tk.out, tl.r0, tl.r1, use_avx2,
                                  tk.q4k_order, tk.emit_raw_glu_dots, tk.nrows_x,
                                  tk.iq_order, tk.q6k_order, tk.q80_order);
        } else {
            moe_cpu_gemv_rows(tk.qtype, tk.up_base, tk.up_row_stride,
                              tk.x_q8_1, tk.ncols_x, tk.out, tl.r0, tl.r1, use_avx2,
                              tk.q4k_order, tk.iq_order, tk.q6k_order, tk.q80_order);
        }
    }

    static inline void drain_slot(BatchSlot * slot) noexcept {
        const int n_tiles = slot->n_tiles;
        const bool avx2   = slot->use_avx2;
        for (;;) {
            const int idx = slot->next_tile.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_tiles) {
                break;
            }
            exec_tile(slot->tasks, slot->tiles[(size_t) idx], avx2);
            slot->done_tiles.fetch_add(1, std::memory_order_release);
        }
    }

    void run_batch_chunk(const moe_cpu_gemv_task * tasks, int n_tasks, bool use_avx2) {
        std::lock_guard<std::mutex> run_lk(run_mu_);

        int n_tiles = 0;
        for (int t = 0; t < n_tasks; ++t) {
            const int nr = tasks[t].nrows_x;
            if (nr > 0) {
                n_tiles += (nr + kRowTile - 1) / kRowTile;
            }
        }
        if (n_tiles == 0) {
            return;
        }

        if (n_tiles <= 1 || want_threads_.load(std::memory_order_acquire) <= 1 ||
            active_limit_.load(std::memory_order_acquire) <= 1) {
            for (int t = 0; t < n_tasks; ++t) {
                const int nr = tasks[t].nrows_x;
                for (int r0 = 0; r0 < nr; r0 += kRowTile) {
                    const int r1 = (r0 + kRowTile < nr) ? (r0 + kRowTile) : nr;
                    exec_tile(tasks, { t, r0, r1 }, use_avx2);
                }
            }
            return;
        }

        ensure_started_locked();
        const int cur_lim = active_limit_.load(std::memory_order_acquire);
        if (spawned_helpers_.load(std::memory_order_acquire) == 0 || cur_lim <= 1) {
            for (int t = 0; t < n_tasks; ++t) {
                const int nr = tasks[t].nrows_x;
                for (int r0 = 0; r0 < nr; r0 += kRowTile) {
                    const int r1 = (r0 + kRowTile < nr) ? (r0 + kRowTile) : nr;
                    exec_tile(tasks, { t, r0, r1 }, use_avx2);
                }
            }
            return;
        }

        const uint64_t next_e = epoch_.load(std::memory_order_relaxed) + 1u;
        BatchSlot * slot = &slots_[next_e & (kEpochRing - 1u)];

        // Invalidate old epoch_tag with seq_cst before checking active_workers (Dekker pair with moe_cpu_worker_loop)
        // so a straggler from 8 batches ago either finishes before we mutate slot or sees epoch_tag != old_e.
        slot->epoch_tag.store(0u, std::memory_order_seq_cst);
        int w_spins = 0;
        while (slot->active_workers.load(std::memory_order_seq_cst) != 0) {
            if (++w_spins < 1024) {
                cpu_pause();
            } else {
                std::this_thread::yield();
            }
        }

        for (int t = 0; t < n_tasks; ++t) {
            slot->tasks[t] = tasks[t];
        }
        slot->tiles.clear();
        for (int t = 0; t < n_tasks; ++t) {
            const int nr = tasks[t].nrows_x;
            for (int r0 = 0; r0 < nr; r0 += kRowTile) {
                const int r1 = (r0 + kRowTile < nr) ? (r0 + kRowTile) : nr;
                slot->tiles.push_back({ t, r0, r1 });
            }
        }
        slot->active_limit = cur_lim;
        slot->n_tiles      = n_tiles;
        slot->use_avx2     = use_avx2;
        slot->next_tile.store(0, std::memory_order_relaxed);
        slot->done_tiles.store(0, std::memory_order_relaxed);
        slot->gen_tag.store(active_gen_.load(std::memory_order_acquire), std::memory_order_relaxed);
        slot->epoch_tag.store(next_e, std::memory_order_release);

        // Extend 400 us hot spin window for workers, then publish epoch with Dekker seq_cst wakeup.
        hot_until_ns_.store(steady_now_ns() + 400000LL, std::memory_order_release);
        epoch_.store(next_e, std::memory_order_seq_cst);
        if (sleeping_workers_moe_cpu_.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(mu_);
            }
            cv_work_moe_cpu_.notify_all();
        }

        // Caller thread drains tiles alongside helpers and waits ONLY on done_tiles == n_tiles.
        drain_slot(slot);
        int d_spins = 0;
        while (slot->done_tiles.load(std::memory_order_acquire) < n_tiles) {
            if (++d_spins < 2048) {
                cpu_pause();
            } else {
                std::this_thread::yield();
            }
        }
    }

    static bool low_prio_enabled() noexcept {
#if !defined(GGML_IS_DEVICE_COMPILE) && !defined(__HIP_DEVICE_COMPILE__) && \
    (!defined(__CUDA_ARCH__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
#  if defined(_MSC_VER)
        char * val = nullptr;
        size_t len = 0;
        const errno_t err = _dupenv_s(&val, &len, "MOE_CPU_POOL_LOW_PRIO");
        if (err != 0 || val == nullptr) {
            return true;
        }
        const bool enabled = moe_cpu_pool_parse_env_bool(val, true);
        std::free(val);
        return enabled;
#  else
        return moe_cpu_pool_parse_env_bool(std::getenv("MOE_CPU_POOL_LOW_PRIO"), true);
#  endif
#else
        return false;
#endif
    }

    static void apply_low_priority_worker() noexcept {
#if !defined(GGML_IS_DEVICE_COMPILE) && !defined(__HIP_DEVICE_COMPILE__) && \
    (!defined(__CUDA_ARCH__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP__))
        if (!low_prio_enabled()) {
            return;
        }
#  if defined(_WIN32)
        (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#  elif defined(__linux__)
        struct sched_param sp{};
        sp.sched_priority = 0;
        (void) sched_setscheduler(0, SCHED_BATCH, &sp);
        (void) setpriority(PRIO_PROCESS, 0, 10);
#  endif
#endif
    }

#ifdef MOE_CPU_POOL_TEST_THREAD_FAIL_HOOK
    static std::atomic<int> & test_thread_fail_after_slot() noexcept {
        static std::atomic<int> s{-1};
        return s;
    }
#endif

    // Called ONLY from ensure_started_locked() while holding both run_mu_ and mu_.
    // Spawns up to (cap - 1) helpers for this generation; afterwards workers_moe_cpu_ stays
    // immutable until shutdown() / release_idle_workers() retires the generation under run_mu_ -> mu_.
    void spawn_helpers_locked(int target_total_threads) {
        const int cap    = want_threads_.load(std::memory_order_relaxed);
        const int capped = target_total_threads < 1 ? 1 : (target_total_threads > cap ? cap : target_total_threads);
        const int want_helpers = capped > 1 ? (capped - 1) : 0;
        const int have_helpers = (int) workers_moe_cpu_.size();
        if (want_helpers <= have_helpers) {
            return;
        }
        const uint64_t init_epoch = epoch_.load(std::memory_order_relaxed);
        const uint64_t my_gen     = active_gen_.load(std::memory_order_acquire);
        try {
            workers_moe_cpu_.reserve((size_t) want_helpers);
            for (int i = have_helpers; i < want_helpers; ++i) {
#ifdef MOE_CPU_POOL_TEST_THREAD_FAIL_HOOK
                const int fail_idx = test_thread_fail_after_slot().load(std::memory_order_acquire);
                if (fail_idx >= 0 && i == fail_idx) {
                    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again),
                                            "injected helper thread creation failure");
                }
#endif
                const int tid = i + 1;  // caller participates as tid 0
                workers_moe_cpu_.emplace_back([this, init_epoch, my_gen, tid]() {
                    apply_low_priority_worker();
                    moe_cpu_worker_loop(init_epoch, my_gen, tid);
                });
            }
        } catch (...) {
            // Keep all already-inserted joinable helpers in workers_moe_cpu_ so shutdown() /
            // release_idle_workers() joins 100% of them with zero leaks, and clamp capacity below.
        }
        const int actual_helpers = (int) workers_moe_cpu_.size();
        const int actual_cap     = 1 + actual_helpers;
        spawned_helpers_.store(actual_helpers, std::memory_order_release);
        if (actual_cap < cap) {
            want_threads_.store(actual_cap, std::memory_order_release);
            const int cur_act = active_limit_.load(std::memory_order_relaxed);
            if (cur_act > actual_cap) {
                active_limit_.store(actual_cap, std::memory_order_release);
            }
        }
    }

    void ensure_started_locked() {
        if (started_.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (started_.load(std::memory_order_relaxed) || stop_.load(std::memory_order_acquire)) {
            return;
        }
        active_gen_.fetch_add(1u, std::memory_order_seq_cst);
        const int cap = want_threads_.load(std::memory_order_relaxed);
        spawn_helpers_locked(cap);
        started_.store(true, std::memory_order_release);
    }

    void moe_cpu_worker_loop(uint64_t last_epoch, uint64_t my_gen, int tid) {
        for (;;) {
            if (stop_.load(std::memory_order_acquire) ||
                active_gen_.load(std::memory_order_acquire) != my_gen) {
                return;
            }
            const uint64_t e = epoch_.load(std::memory_order_acquire);
            if (e != last_epoch) {
                if (active_gen_.load(std::memory_order_acquire) != my_gen) {
                    return;
                }
                if (tid >= active_limit_.load(std::memory_order_acquire)) {
                    last_epoch = e;
                    continue;
                }
                BatchSlot * slot = &slots_[e & (kEpochRing - 1u)];
                slot->active_workers.fetch_add(1, std::memory_order_seq_cst);
                if (slot->epoch_tag.load(std::memory_order_seq_cst) == e &&
                    slot->gen_tag.load(std::memory_order_acquire) == my_gen &&
                    tid < slot->active_limit) {
                    drain_slot(slot);
                }
                slot->active_workers.fetch_sub(1, std::memory_order_acq_rel);
                last_epoch = e;
                continue;
            }

            // Quietly park helper threads outside the active dynamic limit (0 wakeups per batch).
            if (tid >= active_limit_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_moe_cpu_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) ||
                           active_gen_.load(std::memory_order_acquire) != my_gen ||
                           tid < active_limit_.load(std::memory_order_acquire);
                });
                continue;
            }

            // Hot spin window: zero syscalls during active decode bursts.
            while (!stop_.load(std::memory_order_acquire) &&
                   active_gen_.load(std::memory_order_acquire) == my_gen &&
                   epoch_.load(std::memory_order_acquire) == last_epoch &&
                   tid < active_limit_.load(std::memory_order_acquire)) {
                for (int s = 0; s < 64; ++s) {
                    cpu_pause();
                    if (epoch_.load(std::memory_order_acquire) != last_epoch ||
                        stop_.load(std::memory_order_acquire) ||
                        active_gen_.load(std::memory_order_acquire) != my_gen ||
                        tid >= active_limit_.load(std::memory_order_acquire)) {
                        break;
                    }
                }
                if (epoch_.load(std::memory_order_acquire) != last_epoch ||
                    stop_.load(std::memory_order_acquire) ||
                    active_gen_.load(std::memory_order_acquire) != my_gen ||
                    tid >= active_limit_.load(std::memory_order_acquire)) {
                    break;
                }
                if (steady_now_ns() >= hot_until_ns_.load(std::memory_order_relaxed)) {
                    break;
                }
            }

            if (stop_.load(std::memory_order_acquire) ||
                active_gen_.load(std::memory_order_acquire) != my_gen) {
                return;
            }
            if (epoch_.load(std::memory_order_acquire) != last_epoch) {
                continue;
            }
            if (tid >= active_limit_.load(std::memory_order_acquire)) {
                continue;
            }

            // Dekker seq_cst parking protocol: zero lost wakeups, 0.0% idle CPU.
            sleeping_workers_moe_cpu_.fetch_add(1, std::memory_order_seq_cst);
            if (!stop_.load(std::memory_order_acquire) &&
                active_gen_.load(std::memory_order_seq_cst) == my_gen &&
                epoch_.load(std::memory_order_seq_cst) == last_epoch &&
                tid < active_limit_.load(std::memory_order_seq_cst)) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_moe_cpu_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) ||
                           active_gen_.load(std::memory_order_acquire) != my_gen ||
                           epoch_.load(std::memory_order_acquire) != last_epoch ||
                           tid >= active_limit_.load(std::memory_order_acquire);
                });
            }
            sleeping_workers_moe_cpu_.fetch_sub(1, std::memory_order_seq_cst);
        }
    }

    BatchSlot                         slots_[kEpochRing];
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<uint64_t> active_gen_{0};
    alignas(64) std::atomic<int>      sleeping_workers_moe_cpu_{0};
    alignas(64) std::atomic<int64_t>  hot_until_ns_{0};
    alignas(64) std::atomic<int>      want_threads_{1};
    alignas(64) std::atomic<int>      active_limit_{1};
    alignas(64) std::atomic<int>      spawned_helpers_{0};
    bool                              cap_explicit_ = false;
    alignas(64) std::atomic<bool>     started_{false};
    alignas(64) std::atomic<bool>     stop_{false};
    alignas(64) std::atomic<int>      pending_joins_{0};
    std::mutex                        run_mu_;
    std::mutex                        mu_;
    std::condition_variable           cv_work_moe_cpu_;
    std::mutex                        join_mu_;
    std::condition_variable           cv_join_;
    std::vector<std::thread>          workers_moe_cpu_;
};
#if defined(_MSC_VER) && !defined(__clang__)
#  pragma warning(pop)
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

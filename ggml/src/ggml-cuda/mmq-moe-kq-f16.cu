#include "common-context.cuh"
#include "common-reduce.cuh"
// Routed-expert GEMMs on RDNA4 (MUL_MAT_ID for Q4_K / Q5_K / Q6_K, Q5_0 / Q8_0, and the six IQ / Q2_0 layouts),
// taken over after the routing (mm_ids_helper) and before the q8_1 quantization of the activations.
//
// Default exact paths (bit-identical to the routed MMQ chain, same Q8_1 quantization, integer codes and FP32 scale
// accumulation order):
//   * Q4_K / Q5_K / Q6_K: the exact-integer INT8-WMMA kernels (mkqk_* below, v_wmma_i32_16x16x16_iu8), with fused
//     gate+up+SwiGLU and the J=32/J=64 tiles.  `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` turns this path off (and the
//     in-mmq int8 kernel) so stock routed MMQ runs; `GGML_CUDA_MOE_KQ_GEMM_CHECK=1` also keeps the old Q4_K/Q5_K
//     bit-for-bit check arm.
//   * IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / IQ4_NL / Q2_0: the exact-integer INT8-WMMA IQ kernels (mkqi_* below);
//     `GGML_CUDA_MOE_KQ_I8_IQ=0` restores stock MMQ for those six layouts.
//   * Q5_0 / Q8_0: the exact-integer INT8-WMMA per-32 kernels (mkqi_iq128_* below, standalone + fused gate+up+SwiGLU);
//     `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0` restores stock MMQ for Q5_0 and Q8_0.
//
// Opt-in divergent f16 paths (`GGML_CUDA_MOE_KQ_F16=1` for k-quants; `GGML_CUDA_MOE_KQ_F16_IQ=1` for IQ/Q2_0):
// weights and activations are rounded to f16 and f16 WMMA accumulates in f32 over the whole row.  They exceed the
// delivery's prefill-logit limits at the confident reaching points (A4, r555) and are never default; see
// mmq-moe-kq-f16.cuh and DIAGNOSTIC.md section 53.

#include "mmq-moe-kq-f16.cuh"

#include <cstddef>
#include <cstdlib>
#include <type_traits>

// The whole TU is AMD-only: clang/HIP device builtins (`__builtin_amdgcn_perm`), `_Float16`, `half2`/`make_half2` and the gfx12 WMMA
// path.  A CUDA (nvcc) pass of a hybrid tree compiles this backend too, so the host API is a stub outside GGML_USE_HIP and nothing
// takes a routed-expert launch (AGENTS.md scope policy / INVARIANTS.md 261208.015).

#if defined(GGML_USE_HIP)

#include "mmq.cuh"
#include "moe-expert-cache.h"

// OFF by default: this f16 kernel changes values (weights and activations are rounded to f16 instead of MMQ's
// exact per-32 int8 arithmetic) and its exact-fallback A/B exceeds the delivery's prefill-logit limits at the confident
// reaching points (Qwen4-35B-A3B UD-Q4_K_XL: mean KLD 0.007674 / same-top-p 97.434 %; Qwen3.6-35B-A3B UD-Q6_K:
// 0.020436 / 97.886 %; limit 0.005 / 98.0 %), so by the delivery rule a path over the limits is never a default.
// `GGML_CUDA_MOE_KQ_F16=1` opts in; without it the exact INT8-WMMA k-quant path below runs (and restores the same
// values as the exact chain; `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` restores stock routed MMQ).  The r494 direction
// measurement (the f16 product is closer to the BF16/f32 reference than int8 on the reaching model) is recorded in
// DIAGNOSTIC.md §53.
int ggml_cuda_moe_kq_f16_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_MOE_KQ_F16");
        return e != nullptr && atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

// OFF by default (the maintainer's decision, r505): the IQ / Q2_0 extension is a measured prefill win (+12.9 % pp4096 at
// `-ub 2048`, +25.4 % at the default ubatch on Qwen3.8-Flash-Next IQ3_S) but it is a value-changing kernel that exceeds the
// delivery's prefill-logit limits -- mean KLD 0.0229 / 96.2 % same-top-p against the int8 MMQ arm, where the limits are
// 0.005 / 98.0 %, and the r494 direction argument does NOT transfer to these layouts: MMQ keeps the IQ codes exact and
// quantizes only the activation, while this kernel rounds both the dequantized weight and the activation to f16, so its
// product is not closer to the reference (measured PPL 2.7355 vs 2.7238, delta inside the 0.0529 stderr).  Same rule as
// GGML_CUDA_MMB_FP8: a path over the KLD limits is never a default.  `GGML_CUDA_MOE_KQ_F16_IQ=1` opts in; it is inert on
// every other type, and with it unset the six IQ layouts keep their default path (`GGML_CUDA_MOE_KQ_I8_IQ=0` restores
// stock MMQ) (DIAGNOSTIC.md §53).
bool ggml_cuda_moe_kq_f16_iq_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE_KQ_F16_IQ");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// Exact-integer Q8_1 x Q4_K/Q5_K/Q6_K INT8-WMMA path on RDNA4 (default ON): the k-quant sibling of the
// exact INT8-WMMA IQ path below.  It keeps MMQ's exact per-32 Q8_1 activation quantization and integer
// weight codes / scale pairs, uses v_wmma_i32_16x16x16_iu8 with MMQ's own accumulation order, and keeps
// the fused gate+up+SwiGLU and J=32/J=64 structure.  `GGML_CUDA_MOE_KQ_F16=1` still selects the old
// divergent f16 k-quant arm ahead of it; the shared mmq-moe-kq.cu controls decide this early path:
// `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` restores stock routed MMQ for every k-quant (and the in-mmq int8
// kernel), and `GGML_CUDA_MOE_KQ_GEMM_CHECK=1` keeps the old Q4_K/Q5_K bit-for-bit check arm.
static bool ggml_cuda_moe_kq_i8_k_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE_KQ_F16");
        const bool f16 = e != nullptr && atoi(e) != 0;
        return !f16 && ggml_cuda_moe_kq_mode() == 1;
    }();
    return on;
}

static bool mkqk_use_for_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return ggml_cuda_moe_kq_i8_k_enabled();
        default:
            return false;
    }
}

// Exact-integer Q8_1 x IQ/Q2_0 INT8-WMMA path on RDNA4 (v_wmma_i32_16x16x16_iu8, 383 TOPS):
// Uses the exact same 32-element Q8_1 activation quantization and exact integer grid/table codes +
// FP32 sub-block scales as MMQ, eliminating both FP16 weight rounding and FP16 activation mismatch
// against MMQ while running register-resident with fused gate+up+SwiGLU.
// Default ON (=1); `GGML_CUDA_MOE_KQ_I8_IQ=0` restores stock MMQ for IQ/Q2_0.  Independent of the opt-in
// `GGML_CUDA_MOE_KQ_F16` (the f16 k-quant arm, default OFF since r555): the exact INT8-WMMA IQ path is the
// default on RDNA4 regardless of that switch.  If `GGML_CUDA_MOE_KQ_F16_IQ=1` is set explicitly, the opt-in FP16
// IQ path takes precedence to preserve r505 A/B compatibility.
static bool ggml_cuda_moe_kq_i8_iq_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE_KQ_I8_IQ");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// Exact-integer Q8_1 x Q5_0/Q8_0 INT8-WMMA path on RDNA4 (v_wmma_i32_16x16x16_iu8, 383 TOPS):
// Uses the exact same 32-element Q8_1 activation quantization (D4 layout) and exact integer weight
// codes + FP32 block scales as MMQ, with standalone and fused gate+up+SwiGLU J=32/J=64 kernels.
// Default ON (=1); `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0` restores stock routed MMQ for Q5_0 and Q8_0.
static bool ggml_cuda_moe_kq_i8_q50_q80_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE_KQ_I8_Q50_Q80");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool mkqi_use_for_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_0:
            return !ggml_cuda_moe_kq_f16_iq_enabled() && ggml_cuda_moe_kq_i8_iq_enabled();
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
            return ggml_cuda_moe_kq_i8_q50_q80_enabled();
        default:
            return false;
    }
}

bool ggml_cuda_moe_kq_f16_type_ok(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return ggml_cuda_moe_kq_f16_mode() == 1 || ggml_cuda_moe_kq_i8_k_enabled();
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_0:
            return ggml_cuda_moe_kq_f16_iq_enabled() || ggml_cuda_moe_kq_i8_iq_enabled();
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
            return ggml_cuda_moe_kq_i8_q50_q80_enabled();
        default:
            return false;
    }
}

bool ggml_cuda_moe_kq_f16_glu_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE_KQ_F16_GLU");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

typedef int      mkqf_v4i __attribute__((ext_vector_type(4)));
typedef _Float16 mkqf_h2  __attribute__((ext_vector_type(2)));
typedef _Float16 mkqf_h8  __attribute__((ext_vector_type(8)));
typedef float    mkqf_f8  __attribute__((ext_vector_type(8)));

// bytes b, b + 1 of w (values 0..255) as the halves 1024 + v (0x6400 | v), minus 1024: exact
static __device__ __forceinline__ mkqf_h2 mkqf_byte_pair_h2_u8(const unsigned int w, const int b) {
    const unsigned int t = __builtin_amdgcn_perm(0x64646464u, w, b == 0 ? 0x04010400u : 0x04030402u);
    return __builtin_bit_cast(mkqf_h2, t) - (mkqf_h2) {(_Float16) 1024.0f, (_Float16) 1024.0f};
}

// 4 unsigned grid bytes in g4 (0..15) scaled by sc2 and sign-flipped by low 4 bits of sgn4 (bit j = 1 -> negate).
static __device__ __forceinline__ void mkqf_u32_signed_h4(
        const uint32_t g4, const uint32_t sgn4, const mkqf_h2 sc2, mkqf_h2 & o0, mkqf_h2 & o1) {
    const mkqf_h2 v0 = mkqf_byte_pair_h2_u8(g4, 0) * sc2;
    const mkqf_h2 v1 = mkqf_byte_pair_h2_u8(g4, 2) * sc2;
    const uint32_t m0 = ((sgn4 & 1u) << 15) | ((sgn4 & 2u) << 30);
    const uint32_t m1 = ((sgn4 & 4u) << 13) | ((sgn4 & 8u) << 28);
    o0 = __builtin_bit_cast(mkqf_h2, __builtin_bit_cast(uint32_t, v0) ^ m0);
    o1 = __builtin_bit_cast(mkqf_h2, __builtin_bit_cast(uint32_t, v1) ^ m1);
}

// 4 nibbles (lo or hi) from 4 packed bytes q4 mapped through kvalues_iq4nl[16] in registers via v_perm_b32,
// scaled by sc2.  (t0..t3 are kvalues_iq4nl words XORed with 0x80808080u so each output byte is v + 128.)
static __device__ __forceinline__ void mkqf_iq4nl_h4(
        const uint32_t q4, const bool hi_nib, const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3,
        const mkqf_h2 sc2, mkqf_h2 & o0, mkqf_h2 & o1) {
    const uint32_t q    = hi_nib ? (q4 >> 4) : q4;
    const uint32_t q7   = q & 0x07070707u;
    const uint32_t v_lo = __builtin_amdgcn_perm(t1, t0, q7);
    const uint32_t v_hi = __builtin_amdgcn_perm(t3, t2, q7);
    const uint32_t mask = 0x03020100u | ((q & 0x08080808u) >> 1);
    const uint32_t res  = __builtin_amdgcn_perm(v_hi, v_lo, mask);
    const mkqf_h2 b1152 = {(_Float16) 1152.0f, (_Float16) 1152.0f};
    o0 = (__builtin_bit_cast(mkqf_h2, __builtin_amdgcn_perm(0x64646464u, res, 0x04010400u)) - b1152) * sc2;
    o1 = (__builtin_bit_cast(mkqf_h2, __builtin_amdgcn_perm(0x64646464u, res, 0x04030402u)) - b1152) * sc2;
}

// 1 byte of Q2_0 (4 x 2-bit codes c in {0,1,2,3} -> (c - 1) * d) into 2 x mkqf_h2.
static __device__ __forceinline__ void mkqf_q2_0_h4(
        const uint32_t byte, const mkqf_h2 sc2, mkqf_h2 & o0, mkqf_h2 & o1) {
    const uint32_t c4 = (byte & 0x3u) | (((byte >> 2) & 0x3u) << 8) |
                        (((byte >> 4) & 0x3u) << 16) | (((byte >> 6) & 0x3u) << 24);
    const mkqf_h2 b1025 = {(_Float16) 1025.0f, (_Float16) 1025.0f};
    o0 = (__builtin_bit_cast(mkqf_h2, __builtin_amdgcn_perm(0x64646464u, c4, 0x04010400u)) - b1025) * sc2;
    o1 = (__builtin_bit_cast(mkqf_h2, __builtin_amdgcn_perm(0x64646464u, c4, 0x04030402u)) - b1025) * sc2;
}

// The sub-block scale pairs of one Q4_K / Q5_K block for sub-blocks 4*ksc .. 4*ksc + 3, from its first 16 bytes (dm, scales[12]):
// load_tiles_q4_K's values (unpack_scales_q45_K for ksc and ksc + 2, half2(d, -dmin) * half2(sc, m) in half), written without
// taking the address of a local, so nothing lands in scratch.
static __device__ __forceinline__ void mkqf_q4k_scales(const int4 h, const int ksc, half2 out[4]) {
    const int s0 = h.y, s1 = h.z, s2 = h.w;
    const int sc32 = ksc ? ((s2 & 0x0F0F0F0F) | ((s0 >> 2) & 0x30303030))        : (s0 & 0x3F3F3F3F);
    const int  m32 = ksc ? (((s2 >> 4) & 0x0F0F0F0F) | ((s1 >> 2) & 0x30303030)) : (s1 & 0x3F3F3F3F);
    const half2 dm = __builtin_bit_cast(half2, h.x) * make_half2(1.0f, -1.0f);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        out[l] = dm*make_half2(uint8_t((sc32 >> (8*l)) & 0xFF), uint8_t((m32 >> (8*l)) & 0xFF));
    }
}

// bytes b, b + 1 of w (values 0..63) as the halves 1024 + v (0x6400 | v), minus 1024: exact
static __device__ __forceinline__ mkqf_h2 mkqf_byte_pair_h2(const unsigned int w, const int b) {
    const unsigned int t = __builtin_amdgcn_perm(0x64646464u, w, b == 0 ? 0x04010400u : 0x04030402u);   // [b, 0x64, b+1, 0x64]
    return __builtin_bit_cast(mkqf_h2, t) - (mkqf_h2) {(_Float16) 1024.0f, (_Float16) 1024.0f};
}

// QT 0 Q4_K, 1 Q5_K, 2 Q6_K.  ASRC 1: f16 rows yh[row*K], row = ids_dst[column] / ydiv; 2: f32 rows of src1 read directly and
// rounded to f16 when staged (row (token, slot) of ids_dst: token = e / ydiv, slot = (e % ydiv) % yne11).
static __device__ __forceinline__ const char * mkq_l1_expert_base(
        const char * x, const moe_cache_l1_src & l1, const int zt, const int64_t stride_channel_bytes) {
    if (l1.prs != nullptr) {
        const int32_t slot = l1.prs[zt];
        if (slot >= 0 && slot < l1.slots) {
            return l1.arena + (size_t) slot * l1.stride;
        }
    }
    return x + (size_t) zt * (size_t) stride_channel_bytes;
}

template <int NW, int NT, int QT, int ASRC>
__launch_bounds__(NW*32, 2)
static __global__ void mkqf_moe_kernel(
        const char * __restrict__ x, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb,
        const _Float16 * __restrict__ yh, const int ydiv, const float * __restrict__ yf32, const int64_t ys11, const int64_t ys12,
        const int yne11, const moe_cache_l1_src l1) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int I   = NW*NT*16;
    constexpr int J   = 32;
    constexpr int KS  = 256 + 8;                                // halves per column in LDS (16 bytes of padding)
    constexpr int NU  = 2*J*8;                                  // staging units: (column, 16 values)
    constexpr int UPT = (NU + NW*32 - 1) / (NW*32);
    // Q6_K: ql[128], qh[64], scales[16], d: 210 bytes, 2-byte aligned
    constexpr int BS     = QT == 2 ? int(sizeof(block_q6_K)) : QT ? int(sizeof(block_q5_K)) : int(sizeof(block_q4_K));
    constexpr int QS_OFF = QT ? 48 : 16;

    __shared__ int ids_sh[J];
    // Single-buffered ytile keeps LDS at 16.9 KiB (<= 32 KiB) so RDNA4 runs 2-3 WGs/CU instead of 1 WG/CU.
    __shared__ __attribute__((aligned(16))) _Float16 ytile[J][KS];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int h    = lane / 16;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        const bool has_t1  = jt*J + 16 < col_diff;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int row0 = it*I + wave*NT*16;
        const char * x_exp = mkq_l1_expert_base(x, l1, zt, stride_channel_x*BS);
        const char * xrow[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = min(row0 + n*16 + lane % 16, nrows_x - 1);
            xrow[n] = x_exp + int64_t(row)*stride_row_x*BS;
        }

        mkqf_v4i yv[UPT][2];                // ASRC 1: 16 halves of one column
        float4 yf[UPT][4];                 // ASRC 2: 16 floats of one column
        const _Float16 * yrow[UPT];
        const float    * yrowf[UPT];
        {
            const int K = nkb*256;
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = min(tid + u*NW*32, NU - 1);
                const int c = min(jt*J + unit / 16, col_diff - 1);   // columns past the expert's end read its last one (not stored)
                const int e = ids_dst[col_low + c];
                if (ASRC == 1) {
                    yrow[u] = yh + int64_t(e / ydiv)*K + 16*(unit % 16);
                } else {
                    yrowf[u] = yf32 + int64_t(e / ydiv)*ys12 + int64_t((e % ydiv) % yne11)*ys11 + 16*(unit % 16);
                }
            }
        }
        int4 qn[NT][4];       // Q4_K / Q5_K: qs; Q6_K: ql, [half][g % 2]
        int4 hn[NT];          // Q4_K / Q5_K: dm and scales; Q6_K: the 16 int8 scales
        int4 qhn[NT];         // Q5_K: qh; Q6_K: qh of half 0
        int4 qh6[NT];         // Q6_K: qh of half 1
        unsigned short d6[NT];
        auto fetch = [&](const int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                if (ASRC == 1) {
                    yv[u][0] = ((const mkqf_v4i *) (yrow[u] + kb*256))[0];
                    yv[u][1] = ((const mkqf_v4i *) (yrow[u] + kb*256))[1];
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        yf[u][q] = ((const float4 *) (yrowf[u] + kb*256))[q];
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const char * b = xrow[n] + int64_t(kb)*BS;
                if (QT == 2) {
                    // this lane's 16 positions l = 16h .. 16h + 15 of each 32-value group: ql bytes 64*half + 32*(g%2) + l,
                    // qh bytes 128 + 32*half + l (unaligned 16-byte loads)
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                        for (int a = 0; a < 2; ++a) {
                            __builtin_memcpy(&qn[n][2*nn + a], __builtin_assume_aligned(b + 64*nn + 32*a + 16*h, 2), 16);
                        }
                    }
                    __builtin_memcpy(&qhn[n], __builtin_assume_aligned(b + 128 + 16*h, 2), 16);
                    __builtin_memcpy(&qh6[n], __builtin_assume_aligned(b + 160 + 16*h, 2), 16);
                    __builtin_memcpy(&hn[n],  __builtin_assume_aligned(b + 192, 2), 16);
                    __builtin_memcpy(&d6[n],  __builtin_assume_aligned(b + 208, 2), 2);
                    continue;
                }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    qn[n][p] = ((const int4 *) (b + QS_OFF))[2*p + h];
                }
                if (QT) {
                    qhn[n] = ((const int4 *) (b + 16))[h];
                }
                hn[n] = *(const int4 *) b;
            }
        };

        mkqf_f8 acc[2][NT];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        fetch(0);
        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                if (ASRC == 1 && unit < NU) {
                    mkqf_v4i * dstp = (mkqf_v4i *) &ytile[unit / 16][16*(unit % 16)];
                    dstp[0] = yv[u][0];
                    dstp[1] = yv[u][1];
                } else if (ASRC == 2 && unit < NU) {
                    mkqf_h8 * dstp = (mkqf_h8 *) &ytile[unit / 16][16*(unit % 16)];
                    const float4 f0 = yf[u][0], f1 = yf[u][1], f2 = yf[u][2], f3 = yf[u][3];
                    dstp[0] = (mkqf_h8) {(_Float16) f0.x, (_Float16) f0.y, (_Float16) f0.z, (_Float16) f0.w,
                                        (_Float16) f1.x, (_Float16) f1.y, (_Float16) f1.z, (_Float16) f1.w};
                    dstp[1] = (mkqf_h8) {(_Float16) f2.x, (_Float16) f2.y, (_Float16) f2.z, (_Float16) f2.w,
                                        (_Float16) f3.x, (_Float16) f3.y, (_Float16) f3.z, (_Float16) f3.w};
                }
            }
            int qc[NT][4][4];
            int qh[NT][4];
            int qhb[NT][4];        // Q6_K: qh of half 1
            half2 sd[NT][8];
            _Float16 s6[NT][8];    // Q6_K: half(d)*half(sc) of the 8 scales this lane's positions use (16-value groups 8*half + 2g + h)
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    qc[n][p][0] = qn[n][p].x; qc[n][p][1] = qn[n][p].y; qc[n][p][2] = qn[n][p].z; qc[n][p][3] = qn[n][p].w;
                }
                qh[n][0] = qhn[n].x; qh[n][1] = qhn[n].y; qh[n][2] = qhn[n].z; qh[n][3] = qhn[n].w;
                if (QT == 2) {
                    qhb[n][0] = qh6[n].x; qhb[n][1] = qh6[n].y; qhb[n][2] = qh6[n].z; qhb[n][3] = qh6[n].w;
                    const _Float16 dh = __builtin_bit_cast(_Float16, d6[n]);
                    const int sw[4] = {hn[n].x, hn[n].y, hn[n].z, hn[n].w};
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int si = 8*(t / 4) + 2*(t % 4) + h;      // t = 4*half + g
                        s6[n][t] = dh * (_Float16) int8_t((sw[si / 4] >> (8*(si % 4))) & 0xFF);
                    }
                    continue;
                }
                mkqf_q4k_scales(hn[n], 0, &sd[n][0]);
                mkqf_q4k_scales(hn[n], 1, &sd[n][4]);
            }
            __syncthreads();
            if (kb + 1 < nkb) {
                fetch(kb + 1);
            }

            if constexpr (QT == 2) {
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
#pragma unroll
                        for (int k2 = 0; k2 < 2; ++k2) {
                            mkqf_h8 A[NT];
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                const int * ql = qc[n][2*nn + g % 2];
                                const int * qq = nn ? qhb[n] : qh[n];
                                const unsigned int w0 = (((unsigned int) ql[2*k2 + 0] >> (4*(g / 2))) & 0x0F0F0F0Fu) |
                                                        ((((unsigned int) qq[2*k2 + 0] >> (2*g)) & 0x03030303u) << 4);
                                const unsigned int w1 = (((unsigned int) ql[2*k2 + 1] >> (4*(g / 2))) & 0x0F0F0F0Fu) |
                                                        ((((unsigned int) qq[2*k2 + 1] >> (2*g)) & 0x03030303u) << 4);
                                const _Float16 sv = s6[n][4*nn + g];
                                const mkqf_h2 sc2 = {sv, sv};
                                const mkqf_h2 m32 = {(_Float16) 32.0f, (_Float16) 32.0f};
                                const mkqf_h2 a0 = (mkqf_byte_pair_h2(w0, 0) - m32) * sc2;   // (v - 32) exact, one rounding
                                const mkqf_h2 a1 = (mkqf_byte_pair_h2(w0, 2) - m32) * sc2;
                                const mkqf_h2 a2 = (mkqf_byte_pair_h2(w1, 0) - m32) * sc2;
                                const mkqf_h2 a3 = (mkqf_byte_pair_h2(w1, 2) - m32) * sc2;
                                A[n] = (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
                            }
                            const int koff = 128*nn + 32*g + 16*h + 8*k2;
                            {
                                const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                                }
                            }
                            if (has_t1) {
                                const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                                }
                            }
                        }
                    }
                }
                continue;
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int s = 2*p + hi;
#pragma unroll
                    for (int k2 = 0; k2 < 2; ++k2) {
                        mkqf_h8 A[NT];
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            unsigned int w0 = ((unsigned int) qc[n][p][2*k2 + 0] >> (4*hi)) & 0x0F0F0F0Fu;
                            unsigned int w1 = ((unsigned int) qc[n][p][2*k2 + 1] >> (4*hi)) & 0x0F0F0F0Fu;
                            if (QT) {
                                w0 |= (((unsigned int) qh[n][2*k2 + 0] >> s) << 4) & 0x10101010u;
                                w1 |= (((unsigned int) qh[n][2*k2 + 1] >> s) << 4) & 0x10101010u;
                            }
                            const _Float16 dx = __builtin_bit_cast(mkqf_h2, sd[n][s]).x;
                            const _Float16 dy = __builtin_bit_cast(mkqf_h2, sd[n][s]).y;
                            const mkqf_h2 sx = {dx, dx};
                            const mkqf_h2 sy = {dy, dy};
                            const mkqf_h2 a0 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w0, 0), sx, sy);
                            const mkqf_h2 a1 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w0, 2), sx, sy);
                            const mkqf_h2 a2 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w1, 0), sx, sy);
                            const mkqf_h2 a3 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w1, 2), sx, sy);
                            A[n] = (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
                        }
                        const int koff = 64*p + 32*hi + 16*h + 8*k2;
                        {
                            const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                            }
                        }
                        if (has_t1) {
                            const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                            }
                        }
                    }
                }
            }
        }

        // write-back: lane holds rows 8h + 0..7 of column (token) lane % 16 of each 16-column tile
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int j = 16*t + lane % 16;
            if (jt*J + j >= col_diff) {
                continue;
            }
            float * drow = dst + int64_t(ids_sh[j])*stride_col_dst;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int i0 = row0 + n*16 + 8*h;
                const mkqf_f8 sv = acc[t][n];
                if (i0 + 8 <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0], sv[1], sv[2], sv[3]);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4], sv[5], sv[6], sv[7]);
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if (i0 + l < nrows_x) {
                            drow[i0 + l] = sv[l];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x, stride_row_x, stride_channel_x,
                     stride_col_dst, nkb, yh, ydiv, yf32, ys11, ys12, yne11, l1);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
}

// Fused gate + up + SwiGLU routed-expert GEMM in f16: reads yh into ytile ONCE per K-block and overlaps
// gate/up weight loads against each other's WMMA loops, applying silu(gate) * up in registers at write-back.
template <int NW, int NT, int QT>
__launch_bounds__(NW*32, 2)
static __global__ void mkqf_moe_glu_kernel(
        const char * __restrict__ x_gate, const char * __restrict__ x_up,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst_glu,
        const int nrows_x, const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst,
        const int nkb, const _Float16 * __restrict__ yh, const int ydiv,
        const moe_cache_l1_src l1_gate, const moe_cache_l1_src l1_up) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int I   = NW*NT*16;
    constexpr int J   = 32;
    constexpr int KS  = 256 + 8;
    constexpr int NU  = 2*J*8;
    constexpr int UPT = (NU + NW*32 - 1) / (NW*32);
    constexpr int BS     = QT == 2 ? int(sizeof(block_q6_K)) : QT ? int(sizeof(block_q5_K)) : int(sizeof(block_q4_K));
    constexpr int QS_OFF = QT ? 48 : 16;

    __shared__ int ids_sh[J];
    __shared__ __attribute__((aligned(16))) _Float16 ytile[J][KS];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int h    = lane / 16;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        const bool has_t1  = jt*J + 16 < col_diff;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int row0 = it*I + wave*NT*16;
        const char * xrow_g[NT];
        const char * xrow_u[NT];
        const char * x_exp_g = mkq_l1_expert_base(x_gate, l1_gate, zt, stride_channel_x*BS);
        const char * x_exp_u = mkq_l1_expert_base(x_up, l1_up, zt, stride_channel_x*BS);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = min(row0 + n*16 + lane % 16, nrows_x - 1);
            const int64_t off = int64_t(row)*stride_row_x*BS;
            xrow_g[n] = x_exp_g + off;
            xrow_u[n] = x_exp_u + off;
        }

        mkqf_v4i yv[UPT][2];
        const _Float16 * yrow[UPT];
        {
            const int K = nkb*256;
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = min(tid + u*NW*32, NU - 1);
                const int c = min(jt*J + unit / 16, col_diff - 1);
                const int e = ids_dst[col_low + c];
                yrow[u] = yh + int64_t(e / ydiv)*K + 16*(unit % 16);
            }
        }

        int4 qn[NT][4];
        int4 hn[NT];
        int4 qhn[NT];
        int4 qh6[NT];
        unsigned short d6[NT];

        auto fetch_y = [&](const int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                yv[u][0] = ((const mkqf_v4i *) (yrow[u] + kb*256))[0];
                yv[u][1] = ((const mkqf_v4i *) (yrow[u] + kb*256))[1];
            }
        };
        auto fetch_w = [&](const char * const xrow[NT], const int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const char * b = xrow[n] + int64_t(kb)*BS;
                if constexpr (QT == 2) {
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                        for (int a = 0; a < 2; ++a) {
                            __builtin_memcpy(&qn[n][2*nn + a], __builtin_assume_aligned(b + 64*nn + 32*a + 16*h, 2), 16);
                        }
                    }
                    __builtin_memcpy(&qhn[n], __builtin_assume_aligned(b + 128 + 16*h, 2), 16);
                    __builtin_memcpy(&qh6[n], __builtin_assume_aligned(b + 160 + 16*h, 2), 16);
                    __builtin_memcpy(&hn[n],  __builtin_assume_aligned(b + 192, 2), 16);
                    __builtin_memcpy(&d6[n],  __builtin_assume_aligned(b + 208, 2), 2);
                } else {
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        qn[n][p] = ((const int4 *) (b + QS_OFF))[2*p + h];
                    }
                    if constexpr (QT == 1) {
                        qhn[n] = ((const int4 *) (b + 16))[h];
                    }
                    hn[n] = *(const int4 *) b;
                }
            }
        };

        int qc[NT][4][4];
        int qh[NT][4];
        int qhb[NT][4];
        half2 sd[NT][8];
        _Float16 s6[NT][8];

        auto unpack_hdr = [&]() __attribute__((always_inline)) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    qc[n][p][0] = qn[n][p].x; qc[n][p][1] = qn[n][p].y; qc[n][p][2] = qn[n][p].z; qc[n][p][3] = qn[n][p].w;
                }
                if constexpr (QT >= 1) {
                    qh[n][0] = qhn[n].x; qh[n][1] = qhn[n].y; qh[n][2] = qhn[n].z; qh[n][3] = qhn[n].w;
                }
                if constexpr (QT == 2) {
                    qhb[n][0] = qh6[n].x; qhb[n][1] = qh6[n].y; qhb[n][2] = qh6[n].z; qhb[n][3] = qh6[n].w;
                    const _Float16 dh = __builtin_bit_cast(_Float16, d6[n]);
                    const int sw[4] = {hn[n].x, hn[n].y, hn[n].z, hn[n].w};
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int si = 8*(t / 4) + 2*(t % 4) + h;
                        s6[n][t] = dh * (_Float16) int8_t((sw[si / 4] >> (8*(si % 4))) & 0xFF);
                    }
                } else {
                    mkqf_q4k_scales(hn[n], 0, &sd[n][0]);
                    mkqf_q4k_scales(hn[n], 1, &sd[n][4]);
                }
            }
        };

        auto wmma_body = [&](mkqf_f8 acc[2][NT]) __attribute__((always_inline)) {
            if constexpr (QT == 2) {
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
#pragma unroll
                        for (int k2 = 0; k2 < 2; ++k2) {
                            mkqf_h8 A[NT];
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                const int * ql = qc[n][2*nn + g % 2];
                                const int * qq = nn ? qhb[n] : qh[n];
                                const unsigned int w0 = (((unsigned int) ql[2*k2 + 0] >> (4*(g / 2))) & 0x0F0F0F0Fu) |
                                                        ((((unsigned int) qq[2*k2 + 0] >> (2*g)) & 0x03030303u) << 4);
                                const unsigned int w1 = (((unsigned int) ql[2*k2 + 1] >> (4*(g / 2))) & 0x0F0F0F0Fu) |
                                                        ((((unsigned int) qq[2*k2 + 1] >> (2*g)) & 0x03030303u) << 4);
                                const _Float16 sv = s6[n][4*nn + g];
                                const mkqf_h2 sc2 = {sv, sv};
                                const mkqf_h2 m32 = {(_Float16) 32.0f, (_Float16) 32.0f};
                                const mkqf_h2 a0 = (mkqf_byte_pair_h2(w0, 0) - m32) * sc2;
                                const mkqf_h2 a1 = (mkqf_byte_pair_h2(w0, 2) - m32) * sc2;
                                const mkqf_h2 a2 = (mkqf_byte_pair_h2(w1, 0) - m32) * sc2;
                                const mkqf_h2 a3 = (mkqf_byte_pair_h2(w1, 2) - m32) * sc2;
                                A[n] = (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
                            }
                            const int koff = 128*nn + 32*g + 16*h + 8*k2;
                            {
                                const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                                }
                            }
                            if (has_t1) {
                                const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                                }
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi) {
                        const int s = 2*p + hi;
#pragma unroll
                        for (int k2 = 0; k2 < 2; ++k2) {
                            mkqf_h8 A[NT];
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                unsigned int w0 = ((unsigned int) qc[n][p][2*k2 + 0] >> (4*hi)) & 0x0F0F0F0Fu;
                                unsigned int w1 = ((unsigned int) qc[n][p][2*k2 + 1] >> (4*hi)) & 0x0F0F0F0Fu;
                                if constexpr (QT == 1) {
                                    w0 |= (((unsigned int) qh[n][2*k2 + 0] >> s) << 4) & 0x10101010u;
                                    w1 |= (((unsigned int) qh[n][2*k2 + 1] >> s) << 4) & 0x10101010u;
                                }
                                const _Float16 dx = __builtin_bit_cast(mkqf_h2, sd[n][s]).x;
                                const _Float16 dy = __builtin_bit_cast(mkqf_h2, sd[n][s]).y;
                                const mkqf_h2 sx = {dx, dx};
                                const mkqf_h2 sy = {dy, dy};
                                const mkqf_h2 a0 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w0, 0), sx, sy);
                                const mkqf_h2 a1 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w0, 2), sx, sy);
                                const mkqf_h2 a2 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w1, 0), sx, sy);
                                const mkqf_h2 a3 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w1, 2), sx, sy);
                                A[n] = (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
                            }
                            const int koff = 64*p + 32*hi + 16*h + 8*k2;
                            {
                                const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                                }
                            }
                            if (has_t1) {
                                const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                                }
                            }
                        }
                    }
                }
            }
        };

        mkqf_f8 acc_g[2][NT];
        mkqf_f8 acc_u[2][NT];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc_g[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                acc_u[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        fetch_y(0);
        fetch_w(xrow_g, 0);
        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                if (unit < NU) {
                    mkqf_v4i * dstp = (mkqf_v4i *) &ytile[unit / 16][16*(unit % 16)];
                    dstp[0] = yv[u][0];
                    dstp[1] = yv[u][1];
                }
            }
            unpack_hdr();
            __syncthreads();
            fetch_w(xrow_u, kb);
            wmma_body(acc_g);
            unpack_hdr();
            if (kb + 1 < nkb) {
                fetch_y(kb + 1);
                fetch_w(xrow_g, kb + 1);
            }
            wmma_body(acc_u);
        }

#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int j = 16*t + lane % 16;
            if (jt*J + j >= col_diff) {
                continue;
            }
            float * drow = dst_glu + int64_t(ids_sh[j])*stride_col_dst;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int i0 = row0 + n*16 + 8*h;
                const mkqf_f8 sg = acc_g[t][n];
                const mkqf_f8 su = acc_u[t][n];
                float sv[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float g = sg[l];
                    sv[l] = (g / (1.0f + expf(-g))) * su[l];
                }
                if (i0 + 8 <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0], sv[1], sv[2], sv[3]);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4], sv[5], sv[6], sv[7]);
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if (i0 + l < nrows_x) {
                            drow[i0 + l] = sv[l];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_gate, x_up, ids_dst, expert_bounds, descriptors, max_descriptors, dst_glu,
                     nrows_x, stride_row_x, stride_channel_x, stride_col_dst, nkb, yh, ydiv, l1_gate, l1_up);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
}

// -------------------------------------------------------------------------------------------------
// IQ (256-element super-blocks: IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS) and QK32/QK64 (128-element K-step:
// IQ4_NL, Q2_0) routed-expert F16 WMMA kernels + fused gate+up+SwiGLU on RDNA4.
// Grid tables (1..8 KiB) are preloaded once per workgroup into LDS to eliminate random global LUT
// traffic, and each 256/128-element weight slice is prefetched into VGPRs overlapped with WMMA.
// -------------------------------------------------------------------------------------------------

#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
template <int QT>
struct mkqf_iq256_blk {
    static constexpr int NW_DW = (QT == 3) ? 12 : (QT == 4) ? 16 : (QT == 5) ? 15 : 18;
    unsigned short d_raw;
    uint32_t w[NW_DW];
};

template <int QT>
static __device__ __forceinline__ void mkqf_iq256_load_blk(
        const char * __restrict__ b, const int h, mkqf_iq256_blk<QT> & dst) {
    __builtin_memcpy(&dst.d_raw, __builtin_assume_aligned(b, 2), 2);
    if constexpr (QT == 3) {
        // IQ2_S (82 B): pack only this lane's h bytes from qs_lo (8->4 dw) and signs (8->4 dw), plus qh (2) & scales (2) = 12 dw.
        const uint32_t psel = h ? 0x07050301u : 0x06040200u;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint32_t v[4];
            __builtin_memcpy(v, __builtin_assume_aligned(b + 2 + 16*p, 2), 16);
            dst.w[2*p + 0] = __builtin_amdgcn_perm(v[1], v[0], psel);
            dst.w[2*p + 1] = __builtin_amdgcn_perm(v[3], v[2], psel);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint32_t v[4];
            __builtin_memcpy(v, __builtin_assume_aligned(b + 34 + 16*p, 2), 16);
            dst.w[4 + 2*p + 0] = __builtin_amdgcn_perm(v[1], v[0], psel);
            dst.w[4 + 2*p + 1] = __builtin_amdgcn_perm(v[3], v[2], psel);
        }
        __builtin_memcpy(&dst.w[8], __builtin_assume_aligned(b + 66, 2), 16); // qh[8] (w[8..9]) + scales[8] (w[10..11])
    } else if constexpr (QT == 4) {
        // IQ3_XXS (98 B): pack only this lane's h uint16 from q3 (16->8 dw) + gas (8 dw) = 16 dw.
        const uint32_t psel = h ? 0x07060302u : 0x05040100u;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t v[4];
            __builtin_memcpy(v, __builtin_assume_aligned(b + 2 + 16*p, 2), 16);
            dst.w[2*p + 0] = __builtin_amdgcn_perm(v[1], v[0], psel);
            dst.w[2*p + 1] = __builtin_amdgcn_perm(v[3], v[2], psel);
        }
        __builtin_memcpy(&dst.w[8],  __builtin_assume_aligned(b + 66, 2), 16);
        __builtin_memcpy(&dst.w[12], __builtin_assume_aligned(b + 82, 2), 16);
    } else if constexpr (QT == 5) {
        // IQ3_S (110 B): pack qs (16->8 dw) + signs (8->4 dw) + qh (2 dw) + scales (1 dw) = 15 dw.
        const uint32_t psel16 = h ? 0x07060302u : 0x05040100u;
        const uint32_t psel8  = h ? 0x07050301u : 0x06040200u;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t v[4];
            __builtin_memcpy(v, __builtin_assume_aligned(b + 2 + 16*p, 2), 16);
            dst.w[2*p + 0] = __builtin_amdgcn_perm(v[1], v[0], psel16);
            dst.w[2*p + 1] = __builtin_amdgcn_perm(v[3], v[2], psel16);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint32_t v[4];
            __builtin_memcpy(v, __builtin_assume_aligned(b + 74 + 16*p, 2), 16);
            dst.w[8 + 2*p + 0] = __builtin_amdgcn_perm(v[1], v[0], psel8);
            dst.w[8 + 2*p + 1] = __builtin_amdgcn_perm(v[3], v[2], psel8);
        }
        __builtin_memcpy(&dst.w[12], __builtin_assume_aligned(b + 66,  2), 8); // qh[8]
        __builtin_memcpy(&dst.w[14], __builtin_assume_aligned(b + 106, 2), 4); // scales[4]
    } else {
        // QT == 6: IQ4_XS (136 B): scales_h(2) + scales_l(4) + this lane's 8B/ib x 8 = 18 dw.
        __builtin_memcpy(&dst.w[0], __builtin_assume_aligned(b + 2, 2), 6);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            __builtin_memcpy(&dst.w[2 + 2*ib], __builtin_assume_aligned(b + 8 + 16*ib + 8*h, 2), 8);
        }
    }
}

template <int QT>
static __device__ __forceinline__ mkqf_h8 mkqf_iq256_dequant_reg(
        const mkqf_iq256_blk<QT> & blk, const float d_f, const int ib, const int k2, const int h,
        const uint32_t * __restrict__ grid32_sh, const uint64_t * __restrict__ grid64_sh,
        const uint8_t * __restrict__ ksigns_sh,
        const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    if constexpr (QT == 3) {
        // IQ2_S packed: w[0..3] = qs_lo (2 bytes/ib: k2=0, k2=1), w[4..7] = signs (2 bytes/ib), w[8..9] = qh, w[10..11] = scales
        const int il = 2*k2 + h;
        const int shft = 16*(ib & 1) + 8*k2;
        const uint32_t q_b  = (blk.w[ib >> 1]     >> shft) & 0xFFu;
        const uint32_t sgn  = (blk.w[4 + (ib>>1)] >> shft) & 0xFFu;
        const uint32_t qh_b = (blk.w[8  + (ib >> 2)] >> (8*(ib & 3))) & 0xFFu;
        const uint32_t sc_b = (blk.w[10 + (ib >> 2)] >> (8*(ib & 3))) & 0xFFu;
        const _Float16 sh   = (_Float16) (d_f * (0.5f + (float) ((sc_b >> (4*k2)) & 0xFu)));
        const mkqf_h2  sc2  = {sh, sh};
        const uint32_t idx  = q_b | ((qh_b << (8 - 2*il)) & 0x300u);
        const uint64_t g64  = grid64_sh[idx];
        mkqf_h2 a0, a1, a2, a3;
        mkqf_u32_signed_h4((uint32_t) g64,         sgn & 0xFu, sc2, a0, a1);
        mkqf_u32_signed_h4((uint32_t) (g64 >> 32), sgn >> 4,   sc2, a2, a3);
        return (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
    } else if constexpr (QT == 4) {
        // IQ3_XXS packed: w[0..7] = q3 (lo16: k2=0, hi16: k2=1), w[8..15] = gas[8]
        const int il = 2*k2 + h;
        const uint32_t aux32 = blk.w[8 + ib];
        const _Float16 sh    = (_Float16) (d_f * (0.5f + (float) (aux32 >> 28)));
        const mkqf_h2  sc2   = {sh, sh};
        const uint32_t q_w   = blk.w[ib] >> (16*k2);
        const uint32_t g0    = grid32_sh[q_w & 0xFFu];
        const uint32_t g1    = grid32_sh[(q_w >> 8) & 0xFFu];
        const uint32_t sgn   = (uint32_t) ksigns_sh[(aux32 >> (7*il)) & 127u];
        mkqf_h2 a0, a1, a2, a3;
        mkqf_u32_signed_h4(g0, sgn & 0xFu, sc2, a0, a1);
        mkqf_u32_signed_h4(g1, sgn >> 4,   sc2, a2, a3);
        return (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
    } else if constexpr (QT == 5) {
        // IQ3_S packed: w[0..7] = qs (lo16: k2=0, hi16: k2=1), w[8..11] = signs (2 bytes/ib), w[12..13] = qh, w[14] = scales
        const int il = 2*k2 + h;
        const uint32_t qh_b = (blk.w[12 + (ib >> 2)] >> (8*(ib & 3))) & 0xFFu;
        const uint32_t sc_b = (blk.w[14] >> (8*(ib >> 1))) & 0xFFu;
        const _Float16 sh   = (_Float16) (d_f * (float) (1 + 2*((sc_b >> (4*(ib & 1))) & 0xFu)));
        const mkqf_h2  sc2  = {sh, sh};
        const uint32_t q_w  = blk.w[ib] >> (16*k2);
        const uint32_t i0   = (q_w & 0xFFu)        | ((qh_b << (8 - 2*il)) & 256u);
        const uint32_t i1   = ((q_w >> 8) & 0xFFu) | ((qh_b << (7 - 2*il)) & 256u);
        const uint32_t g0   = grid32_sh[i0];
        const uint32_t g1   = grid32_sh[i1];
        const uint32_t sgn  = (blk.w[8 + (ib >> 1)] >> (16*(ib & 1) + 8*k2)) & 0xFFu;
        mkqf_h2 a0, a1, a2, a3;
        mkqf_u32_signed_h4(g0, sgn & 0xFu, sc2, a0, a1);
        mkqf_u32_signed_h4(g1, sgn >> 4,   sc2, a2, a3);
        return (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
    } else {
        // QT == 6: IQ4_XS
        const uint32_t scales_h = blk.w[0] & 0xFFFFu;
        const uint32_t scales_l = (blk.w[0] >> 16) | (blk.w[1] << 16);
        const uint32_t sl = (scales_l >> (8*(ib >> 1))) & 0xFFu;
        const int ls = (int)(((sl >> (4*(ib & 1))) & 0xFu) | (((scales_h >> (2*ib)) & 3u) << 4));
        const _Float16 sh = (_Float16) (d_f * (float) (ls - 32));
        const mkqf_h2 sc2 = {sh, sh};
        const uint32_t q0 = blk.w[2 + 2*ib + 0];
        const uint32_t q1 = blk.w[2 + 2*ib + 1];
        mkqf_h2 a0, a1, a2, a3;
        mkqf_iq4nl_h4(q0, k2 != 0, t0, t1, t2, t3, sc2, a0, a1);
        mkqf_iq4nl_h4(q1, k2 != 0, t0, t1, t2, t3, sc2, a2, a3);
        return (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
    }
}

struct mkqf_iq128_blk {
    unsigned short d_raw[4]; // IQ4_NL: 4 blocks; Q2_0: 2 blocks (d_raw[0..1])
    uint32_t q[8];           // IQ4_NL: 4 x 2 dwords (8B/block); Q2_0: 2 x 2 dwords (8B/block)
};

template <int QT>
static __device__ __forceinline__ void mkqf_iq128_load_blk(
        const char * __restrict__ xrow, const int kb128, const int h, mkqf_iq128_blk & dst) {
    if constexpr (QT == 7) {
        // IQ4_NL: 4 blocks of 18 B; each lane loads d (2B) + qs[8*h..8*h+7] (8B) per block
#pragma unroll
        for (int ib = 0; ib < 4; ++ib) {
            const char * b = xrow + int64_t(4*kb128 + ib) * int(sizeof(block_iq4_nl));
            __builtin_memcpy(&dst.d_raw[ib], __builtin_assume_aligned(b, 2), 2);
            __builtin_memcpy(&dst.q[2*ib],   __builtin_assume_aligned(b + 2 + 8*h, 2), 8);
        }
    } else {
        // Q2_0: 2 blocks of 18 B; each lane loads d (2B) + 16B qs then selects its h 16-bit half per 4B lane via perm.
        const uint32_t psel = h ? 0x07060302u : 0x05040100u;
#pragma unroll
        for (int ib2 = 0; ib2 < 2; ++ib2) {
            const char * b = xrow + int64_t(2*kb128 + ib2) * int(sizeof(block_q2_0));
            __builtin_memcpy(&dst.d_raw[ib2], __builtin_assume_aligned(b, 2), 2);
            uint32_t v[4];
            __builtin_memcpy(v, __builtin_assume_aligned(b + 2, 2), 16);
            dst.q[2*ib2 + 0] = __builtin_amdgcn_perm(v[1], v[0], psel);
            dst.q[2*ib2 + 1] = __builtin_amdgcn_perm(v[3], v[2], psel);
        }
    }
}

template <int QT>
static __device__ __forceinline__ mkqf_h8 mkqf_iq128_dequant_reg(
        const mkqf_iq128_blk & blk, const int step16,
        const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    if constexpr (QT == 7) {
        const int ib = step16 >> 1;
        const int k2 = step16 & 1;
        const _Float16 sh = __builtin_bit_cast(_Float16, blk.d_raw[ib]);
        const mkqf_h2 sc2 = {sh, sh};
        mkqf_h2 a0, a1, a2, a3;
        mkqf_iq4nl_h4(blk.q[2*ib + 0], k2 != 0, t0, t1, t2, t3, sc2, a0, a1);
        mkqf_iq4nl_h4(blk.q[2*ib + 1], k2 != 0, t0, t1, t2, t3, sc2, a2, a3);
        return (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
    } else {
        const int ib2 = step16 >> 2;
        const int k4  = step16 & 3;
        const _Float16 sh = __builtin_bit_cast(_Float16, blk.d_raw[ib2]);
        const mkqf_h2 sc2 = {sh, sh};
        const uint32_t q16 = (blk.q[2*ib2 + (k4 >> 1)] >> (16*(k4 & 1))) & 0xFFFFu;
        mkqf_h2 a0, a1, a2, a3;
        mkqf_q2_0_h4(q16 & 0xFFu, sc2, a0, a1);
        mkqf_q2_0_h4(q16 >> 8,    sc2, a2, a3);
        return (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
    }
}
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)

template <int NW, int NT, int QT, int ASRC>
__launch_bounds__(NW*32, 2)
static __global__ void mkqf_iq256_kernel(
        const char * __restrict__ x, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb,
        const _Float16 * __restrict__ yh, const int ydiv, const float * __restrict__ yf32, const int64_t ys11, const int64_t ys12,
        const int yne11, const moe_cache_l1_src l1) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int I   = NW*NT*16;
    constexpr int J   = 32;
    constexpr int KS  = 256 + 8;
    constexpr int NU  = 2*J*8;
    constexpr int UPT = (NU + NW*32 - 1) / (NW*32);
    constexpr int BS  = QT == 3 ? int(sizeof(block_iq2_s)) :
                        QT == 4 ? int(sizeof(block_iq3_xxs)) :
                        QT == 5 ? int(sizeof(block_iq3_s)) : int(sizeof(block_iq4_xs));
    constexpr float POST_SCALE = (QT == 3) ? 0.25f : (QT == 4) ? 0.5f : 1.0f;
    constexpr int G32_N = (QT == 4) ? 256 : (QT == 5) ? 512 : 1;
    constexpr int G64_N = (QT == 3) ? 1024 : 1;
    constexpr int KS_N  = (QT == 4) ? 128 : 1;

    __shared__ int ids_sh[J];
    __shared__ __attribute__((aligned(16))) _Float16 ytile[J][KS];
    __shared__ uint32_t grid32_sh[G32_N];
    __shared__ uint64_t grid64_sh[G64_N];
    __shared__ uint8_t  ksigns_sh[KS_N];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int h    = lane / 16;

    // Preload grid LUT once per workgroup into LDS
    if constexpr (QT == 3) {
        for (int i = tid; i < 1024; i += NW*32) {
            grid64_sh[i] = iq2s_grid[i];
        }
    } else if constexpr (QT == 4) {
        if (tid < 256) {
            grid32_sh[tid] = iq3xxs_grid[tid];
        }
        if (tid < 128) {
            ksigns_sh[tid] = ksigns_iq2xs[tid];
        }
    } else if constexpr (QT == 5) {
        for (int i = tid; i < 512; i += NW*32) {
            grid32_sh[i] = iq3s_grid[i];
        }
    }
    __syncthreads();

    const uint32_t * kv = (const uint32_t *) kvalues_iq4nl;
    const uint32_t t0 = (QT == 6) ? (kv[0] ^ 0x80808080u) : 0u;
    const uint32_t t1 = (QT == 6) ? (kv[1] ^ 0x80808080u) : 0u;
    const uint32_t t2 = (QT == 6) ? (kv[2] ^ 0x80808080u) : 0u;
    const uint32_t t3 = (QT == 6) ? (kv[3] ^ 0x80808080u) : 0u;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        const bool has_t1  = jt*J + 16 < col_diff;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int row0 = it*I + wave*NT*16;
        const char * x_exp = mkq_l1_expert_base(x, l1, zt, stride_channel_x*BS);
        const char * xrow[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = min(row0 + n*16 + lane % 16, nrows_x - 1);
            xrow[n] = x_exp + int64_t(row)*stride_row_x*BS;
        }

        mkqf_v4i yv[UPT][2];
        float4   yf[UPT][4];
        const _Float16 * yrow[UPT];
        const float    * yrowf[UPT];
        {
            const int K = nkb*256;
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = min(tid + u*NW*32, NU - 1);
                const int c = min(jt*J + unit / 16, col_diff - 1);
                const int e = ids_dst[col_low + c];
                if (ASRC == 1) {
                    yrow[u] = yh + int64_t(e / ydiv)*K + 16*(unit % 16);
                } else {
                    yrowf[u] = yf32 + int64_t(e / ydiv)*ys12 + int64_t((e % ydiv) % yne11)*ys11 + 16*(unit % 16);
                }
            }
        }

        mkqf_iq256_blk<QT> wn[NT];
        auto fetch = [&](const int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                if (ASRC == 1) {
                    yv[u][0] = ((const mkqf_v4i *) (yrow[u] + kb*256))[0];
                    yv[u][1] = ((const mkqf_v4i *) (yrow[u] + kb*256))[1];
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        yf[u][q] = ((const float4 *) (yrowf[u] + kb*256))[q];
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                mkqf_iq256_load_blk<QT>(xrow[n] + int64_t(kb)*BS, h, wn[n]);
            }
        };

        mkqf_f8 acc[2][NT];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        fetch(0);
        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                if (ASRC == 1 && unit < NU) {
                    mkqf_v4i * dstp = (mkqf_v4i *) &ytile[unit / 16][16*(unit % 16)];
                    dstp[0] = yv[u][0];
                    dstp[1] = yv[u][1];
                } else if (ASRC == 2 && unit < NU) {
                    mkqf_h8 * dstp = (mkqf_h8 *) &ytile[unit / 16][16*(unit % 16)];
                    const float4 f0 = yf[u][0], f1 = yf[u][1], f2 = yf[u][2], f3 = yf[u][3];
                    dstp[0] = (mkqf_h8) {(_Float16) f0.x, (_Float16) f0.y, (_Float16) f0.z, (_Float16) f0.w,
                                        (_Float16) f1.x, (_Float16) f1.y, (_Float16) f1.z, (_Float16) f1.w};
                    dstp[1] = (mkqf_h8) {(_Float16) f2.x, (_Float16) f2.y, (_Float16) f2.z, (_Float16) f2.w,
                                        (_Float16) f3.x, (_Float16) f3.y, (_Float16) f3.z, (_Float16) f3.w};
                }
            }
            mkqf_iq256_blk<QT> wc[NT];
            float d_f[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                wc[n] = wn[n];
                d_f[n] = (float) __builtin_bit_cast(_Float16, wc[n].d_raw);
            }
            __syncthreads();
            if (kb + 1 < nkb) {
                fetch(kb + 1);
            }

#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
#pragma unroll
                for (int k2 = 0; k2 < 2; ++k2) {
                    const int koff = 32*ib + 16*k2 + 8*h;
                    mkqf_h8 A[NT];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        A[n] = mkqf_iq256_dequant_reg<QT>(wc[n], d_f[n], ib, k2, h, grid32_sh, grid64_sh, ksigns_sh, t0, t1, t2, t3);
                    }
                    {
                        const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                        }
                    }
                    if (has_t1) {
                        const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int j = 16*t + lane % 16;
            if (jt*J + j >= col_diff) {
                continue;
            }
            float * drow = dst + int64_t(ids_sh[j])*stride_col_dst;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int i0 = row0 + n*16 + 8*h;
                const mkqf_f8 sv = acc[t][n];
                if (i0 + 8 <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0]*POST_SCALE, sv[1]*POST_SCALE, sv[2]*POST_SCALE, sv[3]*POST_SCALE);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4]*POST_SCALE, sv[5]*POST_SCALE, sv[6]*POST_SCALE, sv[7]*POST_SCALE);
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if (i0 + l < nrows_x) {
                            drow[i0 + l] = sv[l] * POST_SCALE;
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x, stride_row_x, stride_channel_x,
                     stride_col_dst, nkb, yh, ydiv, yf32, ys11, ys12, yne11, l1);
    NO_DEVICE_CODE;
#endif
}

template <int NW, int NT, int QT>
__launch_bounds__(NW*32, 2)
static __global__ void mkqf_iq256_glu_kernel(
        const char * __restrict__ x_gate, const char * __restrict__ x_up,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst_glu,
        const int nrows_x, const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst,
        const int nkb, const _Float16 * __restrict__ yh, const int ydiv,
        const moe_cache_l1_src l1_gate, const moe_cache_l1_src l1_up) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int I   = NW*NT*16;
    constexpr int J   = 32;
    constexpr int KS  = 256 + 8;
    constexpr int NU  = 2*J*8;
    constexpr int UPT = (NU + NW*32 - 1) / (NW*32);
    constexpr int BS  = QT == 3 ? int(sizeof(block_iq2_s)) :
                        QT == 4 ? int(sizeof(block_iq3_xxs)) :
                        QT == 5 ? int(sizeof(block_iq3_s)) : int(sizeof(block_iq4_xs));
    constexpr float POST_SCALE = (QT == 3) ? 0.25f : (QT == 4) ? 0.5f : 1.0f;
    constexpr int G32_N = (QT == 4) ? 256 : (QT == 5) ? 512 : 1;
    constexpr int G64_N = (QT == 3) ? 1024 : 1;
    constexpr int KS_N  = (QT == 4) ? 128 : 1;

    __shared__ int ids_sh[J];
    __shared__ __attribute__((aligned(16))) _Float16 ytile[J][KS];
    __shared__ uint32_t grid32_sh[G32_N];
    __shared__ uint64_t grid64_sh[G64_N];
    __shared__ uint8_t  ksigns_sh[KS_N];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int h    = lane / 16;

    if constexpr (QT == 3) {
        for (int i = tid; i < 1024; i += NW*32) {
            grid64_sh[i] = iq2s_grid[i];
        }
    } else if constexpr (QT == 4) {
        if (tid < 256) {
            grid32_sh[tid] = iq3xxs_grid[tid];
        }
        if (tid < 128) {
            ksigns_sh[tid] = ksigns_iq2xs[tid];
        }
    } else if constexpr (QT == 5) {
        for (int i = tid; i < 512; i += NW*32) {
            grid32_sh[i] = iq3s_grid[i];
        }
    }
    __syncthreads();

    const uint32_t * kv = (const uint32_t *) kvalues_iq4nl;
    const uint32_t t0 = (QT == 6) ? (kv[0] ^ 0x80808080u) : 0u;
    const uint32_t t1 = (QT == 6) ? (kv[1] ^ 0x80808080u) : 0u;
    const uint32_t t2 = (QT == 6) ? (kv[2] ^ 0x80808080u) : 0u;
    const uint32_t t3 = (QT == 6) ? (kv[3] ^ 0x80808080u) : 0u;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        const bool has_t1  = jt*J + 16 < col_diff;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int row0 = it*I + wave*NT*16;
        const char * xrow_g[NT];
        const char * xrow_u[NT];
        const char * x_exp_g = mkq_l1_expert_base(x_gate, l1_gate, zt, stride_channel_x*BS);
        const char * x_exp_u = mkq_l1_expert_base(x_up, l1_up, zt, stride_channel_x*BS);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = min(row0 + n*16 + lane % 16, nrows_x - 1);
            const int64_t off = int64_t(row)*stride_row_x*BS;
            xrow_g[n] = x_exp_g + off;
            xrow_u[n] = x_exp_u + off;
        }

        mkqf_v4i yv[UPT][2];
        const _Float16 * yrow[UPT];
        {
            const int K = nkb*256;
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = min(tid + u*NW*32, NU - 1);
                const int c = min(jt*J + unit / 16, col_diff - 1);
                const int e = ids_dst[col_low + c];
                yrow[u] = yh + int64_t(e / ydiv)*K + 16*(unit % 16);
            }
        }

        mkqf_iq256_blk<QT> wn[NT];
        mkqf_iq256_blk<QT> wc[NT];
        float d_f[NT];

        auto fetch_y = [&](const int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                yv[u][0] = ((const mkqf_v4i *) (yrow[u] + kb*256))[0];
                yv[u][1] = ((const mkqf_v4i *) (yrow[u] + kb*256))[1];
            }
        };
        auto fetch_w = [&](const char * const xrow[NT], const int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                mkqf_iq256_load_blk<QT>(xrow[n] + int64_t(kb)*BS, h, wn[n]);
            }
        };
        auto commit_w = [&]() __attribute__((always_inline)) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                wc[n] = wn[n];
                d_f[n] = (float) __builtin_bit_cast(_Float16, wc[n].d_raw);
            }
        };
        auto wmma_body = [&](mkqf_f8 (&acc)[2][NT]) __attribute__((always_inline)) {
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
#pragma unroll
                for (int k2 = 0; k2 < 2; ++k2) {
                    const int koff = 32*ib + 16*k2 + 8*h;
                    mkqf_h8 A[NT];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        A[n] = mkqf_iq256_dequant_reg<QT>(wc[n], d_f[n], ib, k2, h, grid32_sh, grid64_sh, ksigns_sh, t0, t1, t2, t3);
                    }
                    {
                        const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                        }
                    }
                    if (has_t1) {
                        const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                        }
                    }
                }
            }
        };

        mkqf_f8 acc_g[2][NT];
        mkqf_f8 acc_u[2][NT];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc_g[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                acc_u[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        fetch_y(0);
        fetch_w(xrow_g, 0);
        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                if (unit < NU) {
                    mkqf_v4i * dstp = (mkqf_v4i *) &ytile[unit / 16][16*(unit % 16)];
                    dstp[0] = yv[u][0];
                    dstp[1] = yv[u][1];
                }
            }
            commit_w();
            __syncthreads();
            // Overlap up-weight fetch with gate WMMA, then next (y, gate-weight) fetch with up WMMA
            fetch_w(xrow_u, kb);
            wmma_body(acc_g);
            commit_w();
            if (kb + 1 < nkb) {
                fetch_y(kb + 1);
                fetch_w(xrow_g, kb + 1);
            }
            wmma_body(acc_u);
        }

#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int j = 16*t + lane % 16;
            if (jt*J + j >= col_diff) {
                continue;
            }
            float * drow = dst_glu + int64_t(ids_sh[j])*stride_col_dst;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int i0 = row0 + n*16 + 8*h;
                const mkqf_f8 sg = acc_g[t][n];
                const mkqf_f8 su = acc_u[t][n];
                float sv[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float g = sg[l] * POST_SCALE;
                    const float u = su[l] * POST_SCALE;
                    sv[l] = (g / (1.0f + expf(-g))) * u;
                }
                if (i0 + 8 <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0], sv[1], sv[2], sv[3]);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4], sv[5], sv[6], sv[7]);
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if (i0 + l < nrows_x) {
                            drow[i0 + l] = sv[l];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_gate, x_up, ids_dst, expert_bounds, descriptors, max_descriptors, dst_glu,
                     nrows_x, stride_row_x, stride_channel_x, stride_col_dst, nkb, yh, ydiv, l1_gate, l1_up);
    NO_DEVICE_CODE;
#endif
}

template <int NW, int NT, int QT, int ASRC>
__launch_bounds__(NW*32, 2)
static __global__ void mkqf_iq128_kernel(
        const char * __restrict__ x, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb128,
        const _Float16 * __restrict__ yh, const int ydiv, const float * __restrict__ yf32, const int64_t ys11, const int64_t ys12,
        const int yne11, const moe_cache_l1_src l1) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int I   = NW*NT*16;
    constexpr int J   = 32;
    constexpr int KS  = 128 + 8;
    constexpr int BS  = QT == 7 ? int(sizeof(block_iq4_nl)) : int(sizeof(block_q2_0));

    __shared__ int ids_sh[J];
    __shared__ __attribute__((aligned(16))) _Float16 ytile[J][KS];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int h    = lane / 16;

    const uint32_t * kv = (const uint32_t *) kvalues_iq4nl;
    const uint32_t t0 = (QT == 7) ? (kv[0] ^ 0x80808080u) : 0u;
    const uint32_t t1 = (QT == 7) ? (kv[1] ^ 0x80808080u) : 0u;
    const uint32_t t2 = (QT == 7) ? (kv[2] ^ 0x80808080u) : 0u;
    const uint32_t t3 = (QT == 7) ? (kv[3] ^ 0x80808080u) : 0u;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        const bool has_t1  = jt*J + 16 < col_diff;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int row0 = it*I + wave*NT*16;
        const char * x_exp = mkq_l1_expert_base(x, l1, zt, stride_channel_x*BS);
        const char * xrow[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = min(row0 + n*16 + lane % 16, nrows_x - 1);
            xrow[n] = x_exp + int64_t(row)*stride_row_x*BS;
        }

        mkqf_v4i yv[2];
        float4   yf[4];
        const _Float16 * yrow = nullptr;
        const float    * yrowf = nullptr;
        {
            const int K = nkb128*128;
            const int c = min(jt*J + (tid >> 3), col_diff - 1);
            const int e = ids_dst[col_low + c];
            if (ASRC == 1) {
                yrow = yh + int64_t(e / ydiv)*K + 16*(tid & 7);
            } else {
                yrowf = yf32 + int64_t(e / ydiv)*ys12 + int64_t((e % ydiv) % yne11)*ys11 + 16*(tid & 7);
            }
        }

        mkqf_iq128_blk wn[NT];
        auto fetch = [&](const int kb128) __attribute__((always_inline)) {
            if (has_t1 || tid < 128) {
                if (ASRC == 1) {
                    yv[0] = ((const mkqf_v4i *) (yrow + kb128*128))[0];
                    yv[1] = ((const mkqf_v4i *) (yrow + kb128*128))[1];
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        yf[q] = ((const float4 *) (yrowf + kb128*128))[q];
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                mkqf_iq128_load_blk<QT>(xrow[n], kb128, h, wn[n]);
            }
        };

        mkqf_f8 acc[2][NT];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        fetch(0);
        for (int kb128 = 0; kb128 < nkb128; ++kb128) {
            if (kb128 > 0) {
                __syncthreads();
            }
            if (has_t1 || tid < 128) {
                if (ASRC == 1) {
                    mkqf_v4i * dstp = (mkqf_v4i *) &ytile[tid >> 3][16*(tid & 7)];
                    dstp[0] = yv[0];
                    dstp[1] = yv[1];
                } else {
                    mkqf_h8 * dstp = (mkqf_h8 *) &ytile[tid >> 3][16*(tid & 7)];
                    const float4 f0 = yf[0], f1 = yf[1], f2 = yf[2], f3 = yf[3];
                    dstp[0] = (mkqf_h8) {(_Float16) f0.x, (_Float16) f0.y, (_Float16) f0.z, (_Float16) f0.w,
                                        (_Float16) f1.x, (_Float16) f1.y, (_Float16) f1.z, (_Float16) f1.w};
                    dstp[1] = (mkqf_h8) {(_Float16) f2.x, (_Float16) f2.y, (_Float16) f2.z, (_Float16) f2.w,
                                        (_Float16) f3.x, (_Float16) f3.y, (_Float16) f3.z, (_Float16) f3.w};
                }
            }
            mkqf_iq128_blk wc[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                wc[n] = wn[n];
            }
            __syncthreads();
            if (kb128 + 1 < nkb128) {
                fetch(kb128 + 1);
            }

#pragma unroll
            for (int step16 = 0; step16 < 8; ++step16) {
                const int koff = 16*step16 + 8*h;
                mkqf_h8 A[NT];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    A[n] = mkqf_iq128_dequant_reg<QT>(wc[n], step16, t0, t1, t2, t3);
                }
                {
                    const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                    }
                }
                if (has_t1) {
                    const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                    }
                }
            }
        }

#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int j = 16*t + lane % 16;
            if (jt*J + j >= col_diff) {
                continue;
            }
            float * drow = dst + int64_t(ids_sh[j])*stride_col_dst;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int i0 = row0 + n*16 + 8*h;
                const mkqf_f8 sv = acc[t][n];
                if (i0 + 8 <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0], sv[1], sv[2], sv[3]);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4], sv[5], sv[6], sv[7]);
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if (i0 + l < nrows_x) {
                            drow[i0 + l] = sv[l];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x, stride_row_x, stride_channel_x,
                     stride_col_dst, nkb128, yh, ydiv, yf32, ys11, ys12, yne11, l1);
    NO_DEVICE_CODE;
#endif
}

template <int NW, int NT, int QT>
__launch_bounds__(NW*32, 2)
static __global__ void mkqf_iq128_glu_kernel(
        const char * __restrict__ x_gate, const char * __restrict__ x_up,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst_glu,
        const int nrows_x, const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst,
        const int nkb128, const _Float16 * __restrict__ yh, const int ydiv,
        const moe_cache_l1_src l1_gate, const moe_cache_l1_src l1_up) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int I   = NW*NT*16;
    constexpr int J   = 32;
    constexpr int KS  = 128 + 8;
    constexpr int BS  = QT == 7 ? int(sizeof(block_iq4_nl)) : int(sizeof(block_q2_0));

    __shared__ int ids_sh[J];
    __shared__ __attribute__((aligned(16))) _Float16 ytile[J][KS];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int h    = lane / 16;

    const uint32_t * kv = (const uint32_t *) kvalues_iq4nl;
    const uint32_t t0 = (QT == 7) ? (kv[0] ^ 0x80808080u) : 0u;
    const uint32_t t1 = (QT == 7) ? (kv[1] ^ 0x80808080u) : 0u;
    const uint32_t t2 = (QT == 7) ? (kv[2] ^ 0x80808080u) : 0u;
    const uint32_t t3 = (QT == 7) ? (kv[3] ^ 0x80808080u) : 0u;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        const bool has_t1  = jt*J + 16 < col_diff;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int row0 = it*I + wave*NT*16;
        const char * xrow_g[NT];
        const char * xrow_u[NT];
        const char * x_exp_g = mkq_l1_expert_base(x_gate, l1_gate, zt, stride_channel_x*BS);
        const char * x_exp_u = mkq_l1_expert_base(x_up, l1_up, zt, stride_channel_x*BS);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = min(row0 + n*16 + lane % 16, nrows_x - 1);
            const int64_t off = int64_t(row)*stride_row_x*BS;
            xrow_g[n] = x_exp_g + off;
            xrow_u[n] = x_exp_u + off;
        }

        mkqf_v4i yv[2];
        const _Float16 * yrow;
        {
            const int K = nkb128*128;
            const int c = min(jt*J + (tid >> 3), col_diff - 1);
            const int e = ids_dst[col_low + c];
            yrow = yh + int64_t(e / ydiv)*K + 16*(tid & 7);
        }

        mkqf_iq128_blk wn[NT];
        mkqf_iq128_blk wc[NT];
        auto fetch_y = [&](const int kb128) __attribute__((always_inline)) {
            if (!has_t1 && tid >= 128) {
                return;
            }
            yv[0] = ((const mkqf_v4i *) (yrow + kb128*128))[0];
            yv[1] = ((const mkqf_v4i *) (yrow + kb128*128))[1];
        };
        auto fetch_w = [&](const char * const xrow[NT], const int kb128) __attribute__((always_inline)) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                mkqf_iq128_load_blk<QT>(xrow[n], kb128, h, wn[n]);
            }
        };
        auto wmma_body = [&](mkqf_f8 (&acc)[2][NT]) __attribute__((always_inline)) {
#pragma unroll
            for (int step16 = 0; step16 < 8; ++step16) {
                const int koff = 16*step16 + 8*h;
                mkqf_h8 A[NT];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    A[n] = mkqf_iq128_dequant_reg<QT>(wc[n], step16, t0, t1, t2, t3);
                }
                {
                    const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                    }
                }
                if (has_t1) {
                    const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                    }
                }
            }
        };

        mkqf_f8 acc_g[2][NT];
        mkqf_f8 acc_u[2][NT];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc_g[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                acc_u[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        fetch_y(0);
        fetch_w(xrow_g, 0);
        for (int kb128 = 0; kb128 < nkb128; ++kb128) {
            if (kb128 > 0) {
                __syncthreads();
            }
            if (has_t1 || tid < 128) {
                mkqf_v4i * dstp = (mkqf_v4i *) &ytile[tid >> 3][16*(tid & 7)];
                dstp[0] = yv[0];
                dstp[1] = yv[1];
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                wc[n] = wn[n];
            }
            __syncthreads();
            fetch_w(xrow_u, kb128);
            wmma_body(acc_g);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                wc[n] = wn[n];
            }
            if (kb128 + 1 < nkb128) {
                fetch_y(kb128 + 1);
                fetch_w(xrow_g, kb128 + 1);
            }
            wmma_body(acc_u);
        }

#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int j = 16*t + lane % 16;
            if (jt*J + j >= col_diff) {
                continue;
            }
            float * drow = dst_glu + int64_t(ids_sh[j])*stride_col_dst;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int i0 = row0 + n*16 + 8*h;
                const mkqf_f8 sg = acc_g[t][n];
                const mkqf_f8 su = acc_u[t][n];
                float sv[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float g = sg[l];
                    sv[l] = (g / (1.0f + expf(-g))) * su[l];
                }
                if (i0 + 8 <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0], sv[1], sv[2], sv[3]);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4], sv[5], sv[6], sv[7]);
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if (i0 + l < nrows_x) {
                            drow[i0 + l] = sv[l];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_gate, x_up, ids_dst, expert_bounds, descriptors, max_descriptors, dst_glu,
                     nrows_x, stride_row_x, stride_channel_x, stride_col_dst, nkb128, yh, ydiv, l1_gate, l1_up);
    NO_DEVICE_CODE;
#endif
}

template <int QT>
__launch_bounds__(256, 2)
static __global__ void mkqf_iq256_glu_j64_kernel(
        const char * __restrict__ x_gate, const char * __restrict__ x_up,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst_glu,
        const int nrows_x, const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst,
        const int nkb, const _Float16 * __restrict__ yh, const int ydiv,
        const moe_cache_l1_src l1_gate, const moe_cache_l1_src l1_up) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    if (int(blockIdx.y) >= max_descriptors || descriptors[blockIdx.y] == UINT32_MAX) {
        return;
    }
    constexpr int NW     = 8;
    constexpr int J      = 64;
    constexpr int N_TILE = 64; // 4 warps compute gate, 4 warps compute up for the same 64 output rows
    constexpr int KS     = 128 + 8;
    constexpr int BS     = QT == 3 ? int(sizeof(block_iq2_s)) :
                           QT == 4 ? int(sizeof(block_iq3_xxs)) :
                           QT == 5 ? int(sizeof(block_iq3_s)) : int(sizeof(block_iq4_xs));
    constexpr float POST_SCALE = (QT == 3) ? 0.25f : (QT == 4) ? 0.5f : 1.0f;
    constexpr int G32_N = (QT == 4) ? 256 : (QT == 5) ? 512 : 1;
    constexpr int G64_N = (QT == 3) ? 1024 : 1;
    constexpr int KS_N  = (QT == 4) ? 128 : 1;

    __shared__ int ids_sh[J];
    __shared__ union {
        __attribute__((aligned(16))) _Float16 ytile[J][KS];
        __attribute__((aligned(16))) float    g_sh[4][J][16];
    } sh;
    __shared__ uint32_t grid32_sh[G32_N];
    __shared__ uint64_t grid64_sh[G64_N];
    __shared__ uint8_t  ksigns_sh[KS_N];

    const int lane   = threadIdx.x;
    const int wave   = threadIdx.y;
    const int tid    = wave*32 + lane;
    const int it     = blockIdx.x;
    const int h      = lane / 16;
    const int nslice = wave & 3;
    const bool is_up = wave >= 4;

    if constexpr (QT == 3) {
        for (int i = tid; i < 1024; i += NW*32) {
            grid64_sh[i] = iq2s_grid[i];
        }
    } else if constexpr (QT == 4) {
        if (tid < 256) {
            grid32_sh[tid] = iq3xxs_grid[tid];
        }
        if (tid < 128) {
            ksigns_sh[tid] = ksigns_iq2xs[tid];
        }
    } else if constexpr (QT == 5) {
        for (int i = tid; i < 512; i += NW*32) {
            grid32_sh[i] = iq3s_grid[i];
        }
    }
    __syncthreads();

    const uint32_t * kv = (const uint32_t *) kvalues_iq4nl;
    const uint32_t t0 = (QT == 6) ? (kv[0] ^ 0x80808080u) : 0u;
    const uint32_t t1 = (QT == 6) ? (kv[1] ^ 0x80808080u) : 0u;
    const uint32_t t2 = (QT == 6) ? (kv[2] ^ 0x80808080u) : 0u;
    const uint32_t t3 = (QT == 6) ? (kv[3] ^ 0x80808080u) : 0u;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        const bool has_t1  = jt*J + 16 < col_diff;
        const bool has_t2  = jt*J + 32 < col_diff;
        const bool has_t3  = jt*J + 48 < col_diff;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int row0 = it*N_TILE + nslice*16;
        const int row  = min(row0 + lane % 16, nrows_x - 1);
        const char * x_exp = is_up
            ? mkq_l1_expert_base(x_up, l1_up, zt, stride_channel_x*BS)
            : mkq_l1_expert_base(x_gate, l1_gate, zt, stride_channel_x*BS);
        const char * xrow = x_exp + int64_t(row)*stride_row_x*BS;

        mkqf_f8 acc[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[t] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        mkqf_iq256_blk<QT> wn;
        mkqf_iq256_blk<QT> wc;

        auto run_ib_range = [&](const int ib_start, const int ib_end, const float d_f, const int kbase) __attribute__((always_inline)) {
#pragma unroll
            for (int ib = ib_start; ib < ib_end; ++ib) {
#pragma unroll
                for (int k2 = 0; k2 < 2; ++k2) {
                    const int koff = 32*(ib - kbase) + 16*k2 + 8*h;
                    const mkqf_h8 A = mkqf_iq256_dequant_reg<QT>(wc, d_f, ib, k2, h, grid32_sh, grid64_sh, ksigns_sh, t0, t1, t2, t3);
                    {
                        const mkqf_h8 B0 = *(const mkqf_h8 *) &sh.ytile[lane % 16][koff];
                        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B0, acc[0]);
                    }
                    if (has_t1) {
                        const mkqf_h8 B1 = *(const mkqf_h8 *) &sh.ytile[16 + lane % 16][koff];
                        acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B1, acc[1]);
                    }
                    if (has_t2) {
                        const mkqf_h8 B2 = *(const mkqf_h8 *) &sh.ytile[32 + lane % 16][koff];
                        acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B2, acc[2]);
                    }
                    if (has_t3) {
                        const mkqf_h8 B3 = *(const mkqf_h8 *) &sh.ytile[48 + lane % 16][koff];
                        acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B3, acc[3]);
                    }
                }
            }
        };

        mkqf_v4i yv[2][2];
        const _Float16 * yrow[2];
        const int K = nkb*256;
        const int m0 = tid >> 3; // 0..31
        const int k0 = 16*(tid & 7);
        const bool act0 = (m0 < 16) || has_t1;
        const bool act1 = (m0 < 16) ? has_t2 : has_t3;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int c = min(jt*J + 32*u + m0, col_diff - 1);
            const int e = ids_dst[col_low + c];
            yrow[u] = yh + int64_t(e / ydiv)*K + k0;
        }
        auto fetch_y = [&](const int koff128) __attribute__((always_inline)) {
            if (act0) {
                yv[0][0] = ((const mkqf_v4i *) (yrow[0] + koff128))[0];
                yv[0][1] = ((const mkqf_v4i *) (yrow[0] + koff128))[1];
            }
            if (act1) {
                yv[1][0] = ((const mkqf_v4i *) (yrow[1] + koff128))[0];
                yv[1][1] = ((const mkqf_v4i *) (yrow[1] + koff128))[1];
            }
        };
        auto store_y = [&]() __attribute__((always_inline)) {
            if (act0) {
                ((mkqf_v4i *) &sh.ytile[m0][k0])[0] = yv[0][0];
                ((mkqf_v4i *) &sh.ytile[m0][k0])[1] = yv[0][1];
            }
            if (act1) {
                ((mkqf_v4i *) &sh.ytile[32 + m0][k0])[0] = yv[1][0];
                ((mkqf_v4i *) &sh.ytile[32 + m0][k0])[1] = yv[1][1];
            }
        };
        fetch_y(0);
        mkqf_iq256_load_blk<QT>(xrow, h, wn);
        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
            store_y();
            wc = wn;
            const float d_f = (float) __builtin_bit_cast(_Float16, wc.d_raw);
            __syncthreads();
            fetch_y(kb*256 + 128);
            if (kb + 1 < nkb) {
                mkqf_iq256_load_blk<QT>(xrow + int64_t(kb + 1)*BS, h, wn);
            }
            run_ib_range(0, 4, d_f, 0);
            __syncthreads();
            store_y();
            __syncthreads();
            if (kb + 1 < nkb) {
                fetch_y((kb + 1)*256);
            }
            run_ib_range(4, 8, d_f, 4);
        }

        // Epilogue: exchange gate accumulators via sh.g_sh (reusing dead ytile LDS), then SwiGLU + store.
        __syncthreads();
        if (!is_up) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t == 1 && !has_t1) { break; }
                if (t == 2 && !has_t2) { break; }
                if (t == 3 && !has_t3) { break; }
                const int j = 16*t + lane % 16;
                const mkqf_f8 sg = acc[t];
                *(float4 *) &sh.g_sh[nslice][j][8*h + 0] = make_float4(sg[0], sg[1], sg[2], sg[3]);
                *(float4 *) &sh.g_sh[nslice][j][8*h + 4] = make_float4(sg[4], sg[5], sg[6], sg[7]);
            }
        }
        __syncthreads();
        if (is_up) {
            const int i0 = row0 + 8*h;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int j = 16*t + lane % 16;
                if (jt*J + j >= col_diff) {
                    continue;
                }
                float * drow = dst_glu + int64_t(ids_sh[j])*stride_col_dst;
                const float4 g0 = *(const float4 *) &sh.g_sh[nslice][j][8*h + 0];
                const float4 g1 = *(const float4 *) &sh.g_sh[nslice][j][8*h + 4];
                const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                const mkqf_f8 su = acc[t];
                float sv[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float g = gv[l] * POST_SCALE;
                    const float u = su[l] * POST_SCALE;
                    sv[l] = (g / (1.0f + expf(-g))) * u;
                }
                if (i0 + 8 <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0], sv[1], sv[2], sv[3]);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4], sv[5], sv[6], sv[7]);
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if (i0 + l < nrows_x) {
                            drow[i0 + l] = sv[l];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_gate, x_up, ids_dst, expert_bounds, descriptors, max_descriptors, dst_glu,
                     nrows_x, stride_row_x, stride_channel_x, stride_col_dst, nkb, yh, ydiv, l1_gate, l1_up);
    NO_DEVICE_CODE;
#endif
}

template <int QT, int NT, int ASRC>
__launch_bounds__(256, 2)
static __global__ void mkqf_iq128_j64_kernel(
        const char * __restrict__ x, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb128,
        const _Float16 * __restrict__ yh, const int ydiv, const float * __restrict__ yf32, const int64_t ys11, const int64_t ys12,
        const int yne11, const moe_cache_l1_src l1) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    if (int(blockIdx.y) >= max_descriptors || descriptors[blockIdx.y] == UINT32_MAX) {
        return;
    }
    constexpr int NW  = 8;
    constexpr int I   = NW*NT*16;
    constexpr int J   = 64;
    constexpr int KS  = 128 + 8;
    constexpr int BS  = QT == 7 ? int(sizeof(block_iq4_nl)) : int(sizeof(block_q2_0));

    __shared__ int ids_sh[J];
    __shared__ __attribute__((aligned(16))) _Float16 ytile[J][KS];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int h    = lane / 16;

    const uint32_t * kv = (const uint32_t *) kvalues_iq4nl;
    const uint32_t t0 = (QT == 7) ? (kv[0] ^ 0x80808080u) : 0u;
    const uint32_t t1 = (QT == 7) ? (kv[1] ^ 0x80808080u) : 0u;
    const uint32_t t2 = (QT == 7) ? (kv[2] ^ 0x80808080u) : 0u;
    const uint32_t t3 = (QT == 7) ? (kv[3] ^ 0x80808080u) : 0u;

    const int m0 = tid >> 3;     // 0..31
    const int k0 = 16*(tid & 7); // 0..112

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        const bool has_t1  = jt*J + 16 < col_diff;
        const bool has_t2  = jt*J + 32 < col_diff;
        const bool has_t3  = jt*J + 48 < col_diff;
        const bool act0    = (m0 < 16) || has_t1;
        const bool act1    = (m0 < 16) ? has_t2 : has_t3;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int row0 = it*I + wave*NT*16;
        const char * x_exp = mkq_l1_expert_base(x, l1, zt, stride_channel_x*BS);
        const char * xrow[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = min(row0 + n*16 + lane % 16, nrows_x - 1);
            xrow[n] = x_exp + int64_t(row)*stride_row_x*BS;
        }

        mkqf_v4i yv[2][2];
        float4   yf[2][4];
        const _Float16 * yrow[2]  = {nullptr, nullptr};
        const float    * yrowf[2] = {nullptr, nullptr};
        {
            const int K = nkb128*128;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c = min(jt*J + 32*u + m0, col_diff - 1);
                const int e = ids_dst[col_low + c];
                if (ASRC == 1) {
                    yrow[u] = yh + int64_t(e / ydiv)*K + k0;
                } else {
                    yrowf[u] = yf32 + int64_t(e / ydiv)*ys12 + int64_t((e % ydiv) % yne11)*ys11 + k0;
                }
            }
        }

        mkqf_iq128_blk wn[NT];
        auto fetch = [&](const int kb128) __attribute__((always_inline)) {
            if (act0) {
                if (ASRC == 1) {
                    yv[0][0] = ((const mkqf_v4i *) (yrow[0] + kb128*128))[0];
                    yv[0][1] = ((const mkqf_v4i *) (yrow[0] + kb128*128))[1];
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        yf[0][q] = ((const float4 *) (yrowf[0] + kb128*128))[q];
                    }
                }
            }
            if (act1) {
                if (ASRC == 1) {
                    yv[1][0] = ((const mkqf_v4i *) (yrow[1] + kb128*128))[0];
                    yv[1][1] = ((const mkqf_v4i *) (yrow[1] + kb128*128))[1];
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        yf[1][q] = ((const float4 *) (yrowf[1] + kb128*128))[q];
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                mkqf_iq128_load_blk<QT>(xrow[n], kb128, h, wn[n]);
            }
        };

        mkqf_f8 acc[4][NT];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        fetch(0);
        for (int kb128 = 0; kb128 < nkb128; ++kb128) {
            if (kb128 > 0) {
                __syncthreads();
            }
            if (act0) {
                if (ASRC == 1) {
                    ((mkqf_v4i *) &ytile[m0][k0])[0] = yv[0][0];
                    ((mkqf_v4i *) &ytile[m0][k0])[1] = yv[0][1];
                } else {
                    mkqf_h8 * dstp = (mkqf_h8 *) &ytile[m0][k0];
                    const float4 f0 = yf[0][0], f1 = yf[0][1], f2 = yf[0][2], f3 = yf[0][3];
                    dstp[0] = (mkqf_h8) {(_Float16) f0.x, (_Float16) f0.y, (_Float16) f0.z, (_Float16) f0.w,
                                        (_Float16) f1.x, (_Float16) f1.y, (_Float16) f1.z, (_Float16) f1.w};
                    dstp[1] = (mkqf_h8) {(_Float16) f2.x, (_Float16) f2.y, (_Float16) f2.z, (_Float16) f2.w,
                                        (_Float16) f3.x, (_Float16) f3.y, (_Float16) f3.z, (_Float16) f3.w};
                }
            }
            if (act1) {
                if (ASRC == 1) {
                    ((mkqf_v4i *) &ytile[32 + m0][k0])[0] = yv[1][0];
                    ((mkqf_v4i *) &ytile[32 + m0][k0])[1] = yv[1][1];
                } else {
                    mkqf_h8 * dstp = (mkqf_h8 *) &ytile[32 + m0][k0];
                    const float4 f0 = yf[1][0], f1 = yf[1][1], f2 = yf[1][2], f3 = yf[1][3];
                    dstp[0] = (mkqf_h8) {(_Float16) f0.x, (_Float16) f0.y, (_Float16) f0.z, (_Float16) f0.w,
                                        (_Float16) f1.x, (_Float16) f1.y, (_Float16) f1.z, (_Float16) f1.w};
                    dstp[1] = (mkqf_h8) {(_Float16) f2.x, (_Float16) f2.y, (_Float16) f2.z, (_Float16) f2.w,
                                        (_Float16) f3.x, (_Float16) f3.y, (_Float16) f3.z, (_Float16) f3.w};
                }
            }
            mkqf_iq128_blk wc[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                wc[n] = wn[n];
            }
            __syncthreads();
            if (kb128 + 1 < nkb128) {
                fetch(kb128 + 1);
            }

#pragma unroll
            for (int step16 = 0; step16 < 8; ++step16) {
                const int koff = 16*step16 + 8*h;
                mkqf_h8 A[NT];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    A[n] = mkqf_iq128_dequant_reg<QT>(wc[n], step16, t0, t1, t2, t3);
                }
                {
                    const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                    }
                }
                if (has_t1) {
                    const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                    }
                }
                if (has_t2) {
                    const mkqf_h8 B2 = *(const mkqf_h8 *) &ytile[32 + lane % 16][koff];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[2][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B2, acc[2][n]);
                    }
                }
                if (has_t3) {
                    const mkqf_h8 B3 = *(const mkqf_h8 *) &ytile[48 + lane % 16][koff];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[3][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B3, acc[3][n]);
                    }
                }
            }
        }

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int j = 16*t + lane % 16;
            if (jt*J + j >= col_diff) {
                continue;
            }
            float * drow = dst + int64_t(ids_sh[j])*stride_col_dst;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int i0 = row0 + n*16 + 8*h;
                const mkqf_f8 sv = acc[t][n];
                if (i0 + 8 <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0], sv[1], sv[2], sv[3]);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4], sv[5], sv[6], sv[7]);
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if (i0 + l < nrows_x) {
                            drow[i0 + l] = sv[l];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x, stride_row_x, stride_channel_x,
                     stride_col_dst, nkb128, yh, ydiv, yf32, ys11, ys12, yne11, l1);
    NO_DEVICE_CODE;
#endif
}

struct mkqf_args {
    const char     * x;                  // weights, all experts
    const char     * x_up;               // non-null when fused gate + up + SwiGLU
    const int32_t  * ids_dst;
    const int32_t  * expert_bounds;
    const uint32_t * descriptors;        // (expert, 32-column tile) pairs, UINT32_MAX ends the list
    int              max_descriptors;
    int              descriptor_blocks;
    float          * dst;
    int              nrows_x;            // rows of one expert's weight matrix
    int              stride_row_x;       // in blocks
    int64_t          stride_channel_x;   // in blocks, one expert to the next
    int              stride_col_dst;
    int              nkb;                // blocks of 256 values per row
    int              qtype;              // 0 Q4_K, 1 Q5_K, 2 Q6_K
    const _Float16 * yh;                 // f16 activation rows (nullptr: the f32 rows of src1 in yf32)
    int              ydiv;               // row = ids_dst[column] / ydiv
    const float    * yf32;
    int64_t          ys11, ys12;         // src1 slot / token strides in floats
    int              yne11;              // src1->ne[1]
    moe_cache_l1_src l1;
    moe_cache_l1_src l1_up;
};

template <int QT>
static void mkqf_moe_launch(const mkqf_args & a, cudaStream_t stream) {
    constexpr int NW = 8;
    const dim3 block(32, NW, 1);
    if (a.x_up != nullptr) {
        constexpr int NT = 1;
        constexpr int I  = NW*NT*16;
        const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
        mkqf_moe_glu_kernel<NW, NT, QT><<<grid, block, 0, stream>>>(a.x, a.x_up, a.ids_dst, a.expert_bounds,
            a.descriptors, a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
            a.nkb, a.yh, a.ydiv, a.l1, a.l1_up);
        return;
    }
    constexpr int NT = 2;
    constexpr int I  = NW*NT*16;
    const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
    if (a.yh != nullptr) {
        mkqf_moe_kernel<NW, NT, QT, 1><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst, a.nkb,
            a.yh, a.ydiv, nullptr, 0, 0, 1, a.l1);
    } else {
        mkqf_moe_kernel<NW, NT, QT, 2><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst, a.nkb,
            nullptr, a.ydiv, a.yf32, a.ys11, a.ys12, a.yne11, a.l1);
    }
}

// The `J = 64` 4+4 warp-split fused kernel (IQ256 types) and the `J = 64` down kernel (IQ4_NL / Q2_0).  Taken above 24 tokens
// per expert on average, where `J = 32` splits most experts across two M-tiles and pays the weight read twice.  Tuning
// inside the opt-in IQ arm, not a default of its own: the tiling reorders nothing (each output accumulates over K in the
// same order), so `GGML_CUDA_MOE_KQ_F16_J64=0` is bit-identical and its oracle is that the arm MOVES the rate (+2.2 %
// pp4096 at `-ub 2048` on Qwen3.8-Flash-Next IQ3_S, and nothing below the threshold because it is never selected).
static bool mkqf_j64_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_CUDA_MOE_KQ_F16_J64");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

template <int QT>
static void mkqf_moe_launch_iq256(const mkqf_args & a, const bool use_j64, cudaStream_t stream) {
    constexpr int NW = 8;
    const dim3 block(32, NW, 1);
    if (a.x_up != nullptr) {
        if (use_j64) {
            constexpr int N_TILE = 64;
            const dim3 grid((a.nrows_x + N_TILE - 1) / N_TILE, a.descriptor_blocks, 1);
            mkqf_iq256_glu_j64_kernel<QT><<<grid, block, 0, stream>>>(a.x, a.x_up, a.ids_dst, a.expert_bounds,
                a.descriptors, a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
                a.nkb, a.yh, a.ydiv, a.l1, a.l1_up);
            return;
        }
        constexpr int NT = 1;
        constexpr int I  = NW*NT*16;
        const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
        mkqf_iq256_glu_kernel<NW, NT, QT><<<grid, block, 0, stream>>>(a.x, a.x_up, a.ids_dst, a.expert_bounds,
            a.descriptors, a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
            a.nkb, a.yh, a.ydiv, a.l1, a.l1_up);
        return;
    }
    constexpr int NT = 2;
    constexpr int I  = NW*NT*16;
    const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
    if (a.yh != nullptr) {
        mkqf_iq256_kernel<NW, NT, QT, 1><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst, a.nkb,
            a.yh, a.ydiv, nullptr, 0, 0, 1, a.l1);
    } else {
        mkqf_iq256_kernel<NW, NT, QT, 2><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst, a.nkb,
            nullptr, a.ydiv, a.yf32, a.ys11, a.ys12, a.yne11, a.l1);
    }
}

template <int QT>
static void mkqf_moe_launch_iq128(const mkqf_args & a, const bool use_j64, cudaStream_t stream) {
    constexpr int NW = 8;
    const dim3 block(32, NW, 1);
    if (a.x_up != nullptr) {
        constexpr int NT = 1;
        constexpr int I  = NW*NT*16;
        const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
        mkqf_iq128_glu_kernel<NW, NT, QT><<<grid, block, 0, stream>>>(a.x, a.x_up, a.ids_dst, a.expert_bounds,
            a.descriptors, a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
            a.nkb, a.yh, a.ydiv, a.l1, a.l1_up);
        return;
    }
    if (use_j64) {
        if (a.yh != nullptr) {
            constexpr int I = NW*2*16;
            const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
            mkqf_iq128_j64_kernel<QT, 2, 1><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
                a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst, a.nkb,
                a.yh, a.ydiv, nullptr, 0, 0, 1, a.l1);
        } else {
            constexpr int I = NW*16;
            const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
            mkqf_iq128_j64_kernel<QT, 1, 2><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
                a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst, a.nkb,
                nullptr, a.ydiv, a.yf32, a.ys11, a.ys12, a.yne11, a.l1);
        }
        return;
    }
    constexpr int NT = 2;
    constexpr int I  = NW*NT*16;
    const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
    if (a.yh != nullptr) {
        mkqf_iq128_kernel<NW, NT, QT, 1><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst, a.nkb,
            a.yh, a.ydiv, nullptr, 0, 0, 1, a.l1);
    } else {
        mkqf_iq128_kernel<NW, NT, QT, 2><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst, a.nkb,
            nullptr, a.ydiv, a.yf32, a.ys11, a.ys12, a.yne11, a.l1);
    }
}

static bool mkqf_type_uses_128(const ggml_type type) {
    return type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q2_0 ||
           type == GGML_TYPE_Q5_0   || type == GGML_TYPE_Q8_0;
}

static bool mkqf_type_is_iq256(const ggml_type type) {
    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_XS;
}

static void mkqf_dispatch_launch(const ggml_type type, const mkqf_args & a, const bool use_j64, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q4_K:    mkqf_moe_launch<0>(a, stream); break;
        case GGML_TYPE_Q5_K:    mkqf_moe_launch<1>(a, stream); break;
        case GGML_TYPE_Q6_K:    mkqf_moe_launch<2>(a, stream); break;
        case GGML_TYPE_IQ2_S:   mkqf_moe_launch_iq256<3>(a, use_j64, stream); break;
        case GGML_TYPE_IQ3_XXS: mkqf_moe_launch_iq256<4>(a, use_j64, stream); break;
        case GGML_TYPE_IQ3_S:   mkqf_moe_launch_iq256<5>(a, use_j64, stream); break;
        case GGML_TYPE_IQ4_XS:  mkqf_moe_launch_iq256<6>(a, use_j64, stream); break;
        case GGML_TYPE_IQ4_NL:  mkqf_moe_launch_iq128<7>(a, use_j64, stream); break;
        case GGML_TYPE_Q2_0:    mkqf_moe_launch_iq128<8>(a, use_j64, stream); break;
        default: GGML_ABORT("unsupported type in mkqf_dispatch_launch");
    }
}

// =================================================================================================
// Exact-integer Q8_1 x IQ/Q2_0/Q5_0/Q8_0 RDNA4 INT8-WMMA routed-expert kernels (v_wmma_i32_16x16x16_iu8)
// =================================================================================================
// Uses the exact same 32-element Q8_1 activation quantization (D4 layout) and exact integer weight
// grid/table codes + FP32 sub-block scales as MMQ, computing exact int32 sub-block dot products in
// hardware (383 TOPS vs 191 TFLOPS FP16 WMMA) with register-resident weights and fused gate+up+SwiGLU.

typedef int mkqi_v2i __attribute__((ext_vector_type(2)));
typedef int mkqi_v8i __attribute__((ext_vector_type(8)));

#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
// 4 nibbles (lo or hi) from 4 packed bytes q4 mapped directly to 4 signed int8 in kvalues_iq4nl[16] via 3x v_perm_b32.
static __device__ __forceinline__ int mkqi_iq4nl_i4(
        const uint32_t q4, const bool hi_nib,
        const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    const uint32_t q    = hi_nib ? (q4 >> 4) : q4;
    const uint32_t q7   = q & 0x07070707u;
    const uint32_t v_lo = __builtin_amdgcn_perm(t1, t0, q7);
    const uint32_t v_hi = __builtin_amdgcn_perm(t3, t2, q7);
    const uint32_t mask = 0x03020100u | ((q & 0x08080808u) >> 1);
    return (int) __builtin_amdgcn_perm(v_hi, v_lo, mask);
}

// 1 byte of Q2_0 (4 x 2-bit codes c in {0,1,2,3} -> signed int8 (c - 1) in {-1,0,1,2}) via 1x v_perm_b32.
static __device__ __forceinline__ int mkqi_q2_0_i4(const uint32_t byte) {
    const uint32_t idx = (byte & 0x03u) | ((byte & 0x0Cu) << 6) | ((byte & 0x30u) << 12) | ((byte & 0xC0u) << 18);
    return (int) __builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, idx);
}

// 4 packed Q5_0 nibbles (lo or hi) + 4 high bits (hb4 in bits 0..3) -> 4 exact signed int8 in [-16, +15].
// For u = nib | (bit << 4): u - 16 equals nib (bit == 1) or nib | 0xF0 (bit == 0).
static __device__ __forceinline__ int mkqi_q50_i4(const uint32_t q4, const bool hi_nib, const uint32_t hb4) {
    const uint32_t nib = (hi_nib ? (q4 >> 4) : q4) & 0x0F0F0F0Fu;
    const uint32_t b   = ((hb4 & 1u) << 4) | ((hb4 & 2u) << 11) | ((hb4 & 4u) << 18) | ((hb4 & 8u) << 25);
    return (int) (nib | (((~b) & 0x10101010u) * 0xFu));
}

template <int QT>
static __device__ __forceinline__ float mkqi_iq256_scale_f32(
        const mkqf_iq256_blk<QT> & blk, const float d_f, const int ib, const int k2) {
    if constexpr (QT == 3) {
        const uint32_t sc_b = (blk.w[10 + (ib >> 2)] >> (8*(ib & 3))) & 0xFFu;
        const int ls = (int) ((sc_b >> (4*k2)) & 0xFu);
        return (ls * d_f + d_f * 0.5f) * 0.25f;
    } else if constexpr (QT == 4) {
        const int ls = (int) (blk.w[8 + ib] >> 28);
        return (ls * d_f + d_f * 0.5f) * 0.5f;
    } else if constexpr (QT == 5) {
        const uint32_t sc_b = (blk.w[14] >> (8*(ib >> 1))) & 0xFFu;
        const int ls = (int) ((sc_b >> (4*(ib & 1))) & 0xFu);
        return d_f * (float) (1 + 2*ls);
    } else {
        const uint32_t scales_h = blk.w[0] & 0xFFFFu;
        const uint32_t scales_l = (blk.w[0] >> 16) | (blk.w[1] << 16);
        const uint32_t sl = (scales_l >> (8*(ib >> 1))) & 0xFFu;
        const int ls = (int) (((sl >> (4*(ib & 1))) & 0xFu) | (((scales_h >> (2*ib)) & 3u) << 4));
        return d_f * (float) (ls - 32);
    }
}

template <int QT>
static __device__ __forceinline__ mkqi_v2i mkqi_iq256_dequant_i8(
        const mkqf_iq256_blk<QT> & blk, const int ib, const int k2, const int h,
        const uint32_t * __restrict__ grid32_sh, const uint64_t * __restrict__ grid64_sh,
        const uint8_t * __restrict__ ksigns_sh,
        const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    if constexpr (QT == 3) {
        const int il = 2*k2 + h;
        const int shft = 16*(ib & 1) + 8*k2;
        const uint32_t q_b  = (blk.w[ib >> 1]       >> shft) & 0xFFu;
        const uint32_t sgn  = (blk.w[4 + (ib >> 1)] >> shft) & 0xFFu;
        const uint32_t qh_b = (blk.w[8 + (ib >> 2)] >> (8*(ib & 3))) & 0xFFu;
        const uint32_t idx  = q_b | ((qh_b << (8 - 2*il)) & 0x300u);
        const uint64_t g64  = grid64_sh[idx];
        return mkqi_v2i{
            apply_ksigns((uint32_t) g64,         sgn, 0),
            apply_ksigns((uint32_t) (g64 >> 32), sgn, 4)
        };
    } else if constexpr (QT == 4) {
        const int il = 2*k2 + h;
        const uint32_t aux32 = blk.w[8 + ib];
        const uint32_t q_w   = blk.w[ib] >> (16*k2);
        const uint32_t g0    = grid32_sh[q_w & 0xFFu];
        const uint32_t g1    = grid32_sh[(q_w >> 8) & 0xFFu];
        const uint32_t sgn   = (uint32_t) ksigns_sh[(aux32 >> (7*il)) & 127u];
        return mkqi_v2i{
            apply_ksigns(g0, sgn, 0),
            apply_ksigns(g1, sgn, 4)
        };
    } else if constexpr (QT == 5) {
        const int il = 2*k2 + h;
        const uint32_t qh_b = (blk.w[12 + (ib >> 2)] >> (8*(ib & 3))) & 0xFFu;
        const uint32_t q_w  = blk.w[ib] >> (16*k2);
        const uint32_t i0   = (q_w & 0xFFu)        | ((qh_b << (8 - 2*il)) & 256u);
        const uint32_t i1   = ((q_w >> 8) & 0xFFu) | ((qh_b << (7 - 2*il)) & 256u);
        const uint32_t g0   = grid32_sh[i0];
        const uint32_t g1   = grid32_sh[i1];
        const uint32_t sgn  = (blk.w[8 + (ib >> 1)] >> (16*(ib & 1) + 8*k2)) & 0xFFu;
        return mkqi_v2i{
            apply_ksigns(g0, sgn, 0),
            apply_ksigns(g1, sgn, 4)
        };
    } else {
        const uint32_t q0 = blk.w[2 + 2*ib + 0];
        const uint32_t q1 = blk.w[2 + 2*ib + 1];
        return mkqi_v2i{
            mkqi_iq4nl_i4(q0, k2 != 0, t0, t1, t2, t3),
            mkqi_iq4nl_i4(q1, k2 != 0, t0, t1, t2, t3)
        };
    }
}

struct mkqi_q50_blk {
    unsigned short d_raw[4];
    unsigned short qh16[4]; // per block: byte0 = qh[8*h..8*h+7] (k2=0), byte1 = qh[16+8*h..23+8*h] (k2=1)
    uint32_t q[8];          // 4 blocks x 2 dwords (8B qs[8*h..8*h+7] per block)
};

struct mkqi_q80_blk {
    unsigned short d_raw[4];
    int q[16];              // 4 blocks x (2 words k2=0, 2 words k2=1), already signed int8
};

template <int QT> struct mkqi_iq128_blk_t { using type = mkqf_iq128_blk; };
template <> struct mkqi_iq128_blk_t<9>  { using type = mkqi_q50_blk; };
template <> struct mkqi_iq128_blk_t<10> { using type = mkqi_q80_blk; };
template <int QT> using mkqi_iq128_blk = typename mkqi_iq128_blk_t<QT>::type;

template <int QT>
static __device__ __forceinline__ void mkqi_iq128_load_blk(
        const char * __restrict__ xrow, const int kb128, const int h, mkqi_iq128_blk<QT> & dst) {
    if constexpr (QT == 9) {
        static_assert(sizeof(block_q5_0) == 22 && offsetof(block_q5_0, d) == 0 &&
                      offsetof(block_q5_0, qh) == 2 && offsetof(block_q5_0, qs) == 6,
                      "block_q5_0 layout must be 2B half d + 4B qh + 16B qs");
        const uint32_t psel = h ? 0x04040301u : 0x04040200u;
#pragma unroll
        for (int ib = 0; ib < 4; ++ib) {
            const char * b = xrow + int64_t(4*kb128 + ib) * int(sizeof(block_q5_0));
            __builtin_memcpy(&dst.d_raw[ib], __builtin_assume_aligned(b, 2), 2);
            uint32_t qh = 0u;
            __builtin_memcpy(&qh, __builtin_assume_aligned(b + 2, 2), 4);
            dst.qh16[ib] = (unsigned short) __builtin_amdgcn_perm(0u, qh, psel);
            __builtin_memcpy(&dst.q[2*ib], __builtin_assume_aligned(b + 6 + 8*h, 2), 8);
        }
    } else if constexpr (QT == 10) {
        static_assert(sizeof(block_q8_0) == 34 && offsetof(block_q8_0, d) == 0 && offsetof(block_q8_0, qs) == 2,
                      "block_q8_0 layout must be 2B half d + 32B int8 qs");
#pragma unroll
        for (int ib = 0; ib < 4; ++ib) {
            const char * b = xrow + int64_t(4*kb128 + ib) * int(sizeof(block_q8_0));
            __builtin_memcpy(&dst.d_raw[ib], __builtin_assume_aligned(b, 2), 2);
            __builtin_memcpy(&dst.q[4*ib + 0], __builtin_assume_aligned(b + 2  + 8*h, 2), 8);
            __builtin_memcpy(&dst.q[4*ib + 2], __builtin_assume_aligned(b + 18 + 8*h, 2), 8);
        }
    } else {
        mkqf_iq128_load_blk<QT>(xrow, kb128, h, dst);
    }
}

template <int QT>
static __device__ __forceinline__ float mkqi_iq128_scale_f32(const mkqi_iq128_blk<QT> & blk, const int ib) {
    if constexpr (QT == 8) {
        return (float) __builtin_bit_cast(_Float16, blk.d_raw[ib >> 1]);
    } else {
        return (float) __builtin_bit_cast(_Float16, blk.d_raw[ib]);
    }
}

template <int QT>
static __device__ __forceinline__ mkqi_v2i mkqi_iq128_dequant_i8(
        const mkqi_iq128_blk<QT> & blk, const int ib, const int k2,
        const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    if constexpr (QT == 7) {
        return mkqi_v2i{
            mkqi_iq4nl_i4(blk.q[2*ib + 0], k2 != 0, t0, t1, t2, t3),
            mkqi_iq4nl_i4(blk.q[2*ib + 1], k2 != 0, t0, t1, t2, t3)
        };
    } else if constexpr (QT == 8) {
        const int ib2 = ib >> 1;
        const int k4  = 2*(ib & 1) + k2;
        const uint32_t q16 = (blk.q[2*ib2 + (k4 >> 1)] >> (16*(k4 & 1))) & 0xFFFFu;
        return mkqi_v2i{
            mkqi_q2_0_i4(q16 & 0xFFu),
            mkqi_q2_0_i4(q16 >> 8)
        };
    } else if constexpr (QT == 9) {
        const uint32_t qh_k = ((uint32_t) blk.qh16[ib]) >> (8*k2);
        return mkqi_v2i{
            mkqi_q50_i4(blk.q[2*ib + 0], k2 != 0, qh_k),
            mkqi_q50_i4(blk.q[2*ib + 1], k2 != 0, qh_k >> 4)
        };
    } else {
        return mkqi_v2i{
            blk.q[4*ib + 2*k2 + 0],
            blk.q[4*ib + 2*k2 + 1]
        };
    }
}
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)

// Exact 32-element Q8_1 (D4 layout) activation quantizer matching quantize_mmq_q8_1 bit-for-bit.
// Quantizes nrows_y rows (ne12 unique tokens for gate/up, or ne12*n_expert_used rows for down)
// into contiguous int8 yq[nrows_y][K] + float yd[nrows_y][K/32].
static __global__ void mkqi_quantize_q8_1_kernel(
        const float * __restrict__ src1, const int64_t ys11, const int64_t ys12, const int yne11,
        const int K, int8_t * __restrict__ yq, float * __restrict__ yd) {
    const int64_t r   = blockIdx.x;
    const int64_t tok = yne11 == 1 ? r : (r / yne11);
    const int64_t slt = yne11 == 1 ? 0 : (r % yne11);
    const float * xrow = src1 + tok*ys12 + slt*ys11;
    const int n_blocks32 = K >> 5;
    const int lane8 = threadIdx.x & 7;
    const int gstep = blockDim.x >> 3;
    char4 * yq4 = (char4 *) (yq + r * K);
    float * ydr = yd + r * n_blocks32;

    for (int ib = (threadIdx.x >> 3); ib < n_blocks32; ib += gstep) {
        const float4 xi = *(const float4 *) (xrow + ib*32 + lane8*4);
        float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 4, WARP_SIZE));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 2, WARP_SIZE));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 1, WARP_SIZE));
        const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const float d     = amax > 0.0f ? (1.0f / d_inv)  : 0.0f;
        char4 q;
        q.x = (int8_t) roundf(xi.x * d_inv);
        q.y = (int8_t) roundf(xi.y * d_inv);
        q.z = (int8_t) roundf(xi.z * d_inv);
        q.w = (int8_t) roundf(xi.w * d_inv);
        yq4[ib*8 + lane8] = q;
        if (lane8 == 0) {
            ydr[ib] = d;
        }
    }
}

// Flat coalesced Q8_1 (D4 layout) quantizer for contiguous activations (100% lane utilization even at small K=640).
static __global__ void mkqi_quantize_q8_1_flat_kernel(
        const float * __restrict__ src, const int64_t total_blocks32,
        int8_t * __restrict__ yq, float * __restrict__ yd) {
    const int64_t ib = (int64_t(blockIdx.x) * (blockDim.x >> 3)) + (threadIdx.x >> 3);
    if (ib >= total_blocks32) {
        return;
    }
    const int lane8 = threadIdx.x & 7;
    const float4 xi = *(const float4 *) (src + ib*32 + lane8*4);
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 4, WARP_SIZE));
    amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 2, WARP_SIZE));
    amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 1, WARP_SIZE));
    const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const float d     = amax > 0.0f ? (1.0f / d_inv)  : 0.0f;
    char4 q;
    q.x = (int8_t) roundf(xi.x * d_inv);
    q.y = (int8_t) roundf(xi.y * d_inv);
    q.z = (int8_t) roundf(xi.z * d_inv);
    q.w = (int8_t) roundf(xi.w * d_inv);
    ((char4 *) yq)[ib*8 + lane8] = q;
    if (lane8 == 0) {
        yd[ib] = d;
    }
}

struct mkqi_args {
    const char * x;
    const char * x_up;
    const int32_t * ids_dst;
    const int32_t * expert_bounds;
    const uint32_t * descriptors;
    int max_descriptors;
    int descriptor_blocks;
    float * dst;
    int nrows_x;
    int stride_row_x;
    int64_t stride_channel_x;
    int stride_col_dst;
    int nkb;
    int ydiv;
    const int8_t * yq;
    const float * yd;
    moe_cache_l1_src l1;
    moe_cache_l1_src l1_up;
};

// Exact-integer IQ256 (IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS) non-GLU routed-expert INT8-WMMA kernel.
// NW=8, NT=1 (128 rows/WG) for both J=32 and J=64 -> zero spill, <=128 VGPRs (2 WGs/CU).
template <int QT, int J>
__launch_bounds__(256, 2)
static __global__ void mkqi_iq256_kernel(
        const char * __restrict__ x, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb,
        const int8_t * __restrict__ yq, const float * __restrict__ yd, const int ydiv, const moe_cache_l1_src l1) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int NW    = 8;
    constexpr int I     = NW*16; // 128 rows/WG
    constexpr int NTJ   = J / 16;
    constexpr int KS    = 256 + 16;
    constexpr int NTHR  = NW*32;
    constexpr int NY_LP = (J * 16) / NTHR; // 2 (J=32) or 4 (J=64)
    constexpr int ND_LP = (J * 8) / NTHR;  // 1 (J=32) or 2 (J=64)
    constexpr int BS    = QT == 3 ? int(sizeof(block_iq2_s)) :
                          QT == 4 ? int(sizeof(block_iq3_xxs)) :
                          QT == 5 ? int(sizeof(block_iq3_s)) : int(sizeof(block_iq4_xs));
    constexpr int G32_N = (QT == 4) ? 256 : (QT == 5) ? 512 : 1;
    constexpr int G64_N = (QT == 3) ? 1024 : 1;
    constexpr int KS_N  = (QT == 4) ? 128 : 1;

    __shared__ int ids_sh[J];
    __shared__ __attribute__((aligned(16))) int8_t ytile[J][KS];
    __shared__ __attribute__((aligned(16))) float  ydtile[8][J];
    __shared__ uint32_t grid32_sh[G32_N];
    __shared__ uint64_t grid64_sh[G64_N];
    __shared__ uint8_t  ksigns_sh[KS_N];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int l16  = lane & 15;
    const int h    = lane >> 4;
    const int m0_y = tid >> 4;
    const int k16  = 16*(tid & 15);
    const int r0_d = tid >> 3;
    const int ib_d = tid & 7;

    if constexpr (QT == 3) {
        for (int i = tid; i < 1024; i += NTHR) {
            grid64_sh[i] = iq2s_grid[i];
        }
    } else if constexpr (QT == 4) {
        if (tid < 256) {
            grid32_sh[tid] = iq3xxs_grid[tid];
        }
        if (tid < 128) {
            ksigns_sh[tid] = ksigns_iq2xs[tid];
        }
    } else if constexpr (QT == 5) {
        for (int i = tid; i < 512; i += NTHR) {
            grid32_sh[i] = iq3s_grid[i];
        }
    }
    __syncthreads();

    const uint32_t * kv = (const uint32_t *) kvalues_iq4nl;
    const uint32_t t0 = (QT == 6) ? kv[0] : 0u;
    const uint32_t t1 = (QT == 6) ? kv[1] : 0u;
    const uint32_t t2 = (QT == 6) ? kv[2] : 0u;
    const uint32_t t3 = (QT == 6) ? kv[3] : 0u;

    const int K   = nkb*256;
    const int n32 = nkb*8;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        bool has_t[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            has_t[t] = (t == 0) || (jt*J + 16*t < col_diff);
        }

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : ids_dst[col_low + col_diff - 1];
        }
        __syncthreads();

        const int row  = min(it*I + wave*16 + l16, nrows_x - 1);
        const char * x_exp = mkq_l1_expert_base(x, l1, zt, stride_channel_x*BS);
        const char * xrow = x_exp + int64_t(row)*stride_row_x*BS;

        mkqf_f8 acc[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            acc[t] = mkqf_f8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        mkqf_v4i yv[NY_LP];
        float    ydv[ND_LP];
        mkqf_iq256_blk<QT> wn, wc;

        auto fetch_y = [&](const int kb) __attribute__((always_inline)) {
            const int koff = kb*256 + k16;
            const int doff = kb*8 + ib_d;
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                if (p == 0 || has_t[p]) {
                    const int e = ids_sh[m0_y + 16*p];
                    yv[p] = *(const mkqf_v4i *) (yq + int64_t(e / ydiv)*K + koff);
                }
            }
#pragma unroll
            for (int p = 0; p < ND_LP; ++p) {
                const int r = r0_d + 32*p;
                if (r < 16 || has_t[r >> 4]) {
                    const int e = ids_sh[r];
                    ydv[p] = yd[int64_t(e / ydiv)*n32 + doff];
                }
            }
        };
        auto store_y = [&]() __attribute__((always_inline)) {
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                if (p == 0 || has_t[p]) {
                    *(mkqf_v4i *) &ytile[m0_y + 16*p][k16] = yv[p];
                }
            }
#pragma unroll
            for (int p = 0; p < ND_LP; ++p) {
                const int r = r0_d + 32*p;
                if (r < 16 || has_t[r >> 4]) {
                    ydtile[ib_d][r] = ydv[p];
                }
            }
        };

        fetch_y(0);
        mkqf_iq256_load_blk<QT>(xrow, h, wn);

        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
            store_y();
            wc = wn;
            __syncthreads();

            if (kb + 1 < nkb) {
                fetch_y(kb + 1);
                mkqf_iq256_load_blk<QT>(xrow + int64_t(kb + 1)*BS, h, wn);
            }

            const float d_f = (float) __builtin_bit_cast(_Float16, wc.d_raw);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                if constexpr (QT == 3) {
#pragma unroll
                    for (int k2 = 0; k2 < 2; ++k2) {
                        const int koff = 32*ib + 16*k2 + 8*h;
                        const mkqi_v2i A = mkqi_iq256_dequant_i8<QT>(wc, ib, k2, h, grid32_sh, grid64_sh, ksigns_sh, t0, t1, t2, t3);
                        const float ws   = mkqi_iq256_scale_f32<QT>(wc, d_f, ib, k2);
#pragma unroll
                        for (int t = 0; t < NTJ; ++t) {
                            if (has_t[t]) {
                                const mkqi_v2i B = *(const mkqi_v2i *) &ytile[16*t + l16][koff];
                                mkqi_v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                                iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, iacc, false);
                                const float4 yd0 = *(const float4 *) &ydtile[ib][16*t + 8*h + 0];
                                const float4 yd1 = *(const float4 *) &ydtile[ib][16*t + 8*h + 4];
                                const float yda[8] = {yd0.x, yd0.y, yd0.z, yd0.w, yd1.x, yd1.y, yd1.z, yd1.w};
#pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    acc[t][e] += ((float) iacc[e] * ws) * yda[e];
                                }
                            }
                        }
                    }
                } else {
                    const int koff0 = 32*ib + 8*h;
                    const int koff1 = 32*ib + 16 + 8*h;
                    const mkqi_v2i A0 = mkqi_iq256_dequant_i8<QT>(wc, ib, 0, h, grid32_sh, grid64_sh, ksigns_sh, t0, t1, t2, t3);
                    const mkqi_v2i A1 = mkqi_iq256_dequant_i8<QT>(wc, ib, 1, h, grid32_sh, grid64_sh, ksigns_sh, t0, t1, t2, t3);
                    const float ws    = mkqi_iq256_scale_f32<QT>(wc, d_f, ib, 0);
#pragma unroll
                    for (int t = 0; t < NTJ; ++t) {
                        if (has_t[t]) {
                            const mkqi_v2i B0 = *(const mkqi_v2i *) &ytile[16*t + l16][koff0];
                            const mkqi_v2i B1 = *(const mkqi_v2i *) &ytile[16*t + l16][koff1];
                            mkqi_v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B0, true, A0, iacc, false);
                            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B1, true, A1, iacc, false);
                            const float4 yd0 = *(const float4 *) &ydtile[ib][16*t + 8*h + 0];
                            const float4 yd1 = *(const float4 *) &ydtile[ib][16*t + 8*h + 4];
                            const float yda[8] = {yd0.x, yd0.y, yd0.z, yd0.w, yd1.x, yd1.y, yd1.z, yd1.w};
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                acc[t][e] += ((float) iacc[e] * ws) * yda[e];
                            }
                        }
                    }
                }
            }
        }

        const int r_out = it*I + wave*16 + l16;
        if (r_out < nrows_x) {
#pragma unroll
            for (int t = 0; t < NTJ; ++t) {
                if (has_t[t]) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = 16*t + 8*h + e;
                        if (jt*J + col < col_diff) {
                            dst[int64_t(ids_sh[col])*stride_col_dst + r_out] = acc[t][e];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x,
        stride_row_x, stride_channel_x, stride_col_dst, nkb, yq, yd, ydiv, l1);
#endif
}

// Exact-integer IQ256 fused gate+up+SwiGLU INT8-WMMA kernel (8 warps = 4 gate + 4 up, 64 rows/WG).
template <int QT, int J>
__launch_bounds__(256, 2)
static __global__ void mkqi_iq256_glu_kernel(
        const char * __restrict__ x_gate, const char * __restrict__ x_up,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb,
        const int8_t * __restrict__ yq, const float * __restrict__ yd, const int ydiv,
        const moe_cache_l1_src l1_gate, const moe_cache_l1_src l1_up) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int NW     = 8;
    constexpr int N_TILE = 64;
    constexpr int NTJ    = J / 16;
    constexpr int KS     = 256 + 16;
    constexpr int NTHR   = NW*32;
    constexpr int NY_LP  = (J * 16) / NTHR; // 2 (J=32) or 4 (J=64)
    constexpr int ND_LP  = (J * 8) / NTHR;  // 1 (J=32) or 2 (J=64)
    constexpr int BS     = QT == 3 ? int(sizeof(block_iq2_s)) :
                           QT == 4 ? int(sizeof(block_iq3_xxs)) :
                           QT == 5 ? int(sizeof(block_iq3_s)) : int(sizeof(block_iq4_xs));
    constexpr int G32_N  = (QT == 4) ? 256 : (QT == 5) ? 512 : 1;
    constexpr int G64_N  = (QT == 3) ? 1024 : 1;
    constexpr int KS_N   = (QT == 4) ? 128 : 1;

    __shared__ int ids_sh[J];
    __shared__ union {
        __attribute__((aligned(16))) int8_t ytile[J][KS];
        __attribute__((aligned(16))) float  g_sh[4][J][16];
    } sh;
    __shared__ __attribute__((aligned(16))) float ydtile[8][J];
    __shared__ uint32_t grid32_sh[G32_N];
    __shared__ uint64_t grid64_sh[G64_N];
    __shared__ uint8_t  ksigns_sh[KS_N];

    const int lane   = threadIdx.x;
    const int wave   = threadIdx.y;
    const int tid    = wave*32 + lane;
    const int it     = blockIdx.x;
    const int l16    = lane & 15;
    const int h      = lane >> 4;
    const int nslice = wave & 3;
    const bool is_up = wave >= 4;
    const int m0_y   = tid >> 4;
    const int k16    = 16*(tid & 15);
    const int r0_d   = tid >> 3;
    const int ib_d   = tid & 7;

    if constexpr (QT == 3) {
        for (int i = tid; i < 1024; i += NTHR) {
            grid64_sh[i] = iq2s_grid[i];
        }
    } else if constexpr (QT == 4) {
        if (tid < 256) {
            grid32_sh[tid] = iq3xxs_grid[tid];
        }
        if (tid < 128) {
            ksigns_sh[tid] = ksigns_iq2xs[tid];
        }
    } else if constexpr (QT == 5) {
        for (int i = tid; i < 512; i += NTHR) {
            grid32_sh[i] = iq3s_grid[i];
        }
    }
    __syncthreads();

    const uint32_t * kv = (const uint32_t *) kvalues_iq4nl;
    const uint32_t t0 = (QT == 6) ? kv[0] : 0u;
    const uint32_t t1 = (QT == 6) ? kv[1] : 0u;
    const uint32_t t2 = (QT == 6) ? kv[2] : 0u;
    const uint32_t t3 = (QT == 6) ? kv[3] : 0u;

    const int K   = nkb*256;
    const int n32 = nkb*8;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        bool has_t[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            has_t[t] = (t == 0) || (jt*J + 16*t < col_diff);
        }

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : ids_dst[col_low + col_diff - 1];
        }
        __syncthreads();

        const int row0 = it*N_TILE + nslice*16;
        const int row  = min(row0 + l16, nrows_x - 1);
        const char * x_exp = is_up
            ? mkq_l1_expert_base(x_up, l1_up, zt, stride_channel_x*BS)
            : mkq_l1_expert_base(x_gate, l1_gate, zt, stride_channel_x*BS);
        const char * xrow = x_exp + int64_t(row)*stride_row_x*BS;

        mkqf_f8 acc[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            acc[t] = mkqf_f8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        mkqf_v4i yv[NY_LP];
        float    ydv[ND_LP];
        mkqf_iq256_blk<QT> wn, wc;

        auto fetch_y = [&](const int kb) __attribute__((always_inline)) {
            const int koff = kb*256 + k16;
            const int doff = kb*8 + ib_d;
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                if (p == 0 || has_t[p]) {
                    const int e = ids_sh[m0_y + 16*p];
                    yv[p] = *(const mkqf_v4i *) (yq + int64_t(e / ydiv)*K + koff);
                }
            }
#pragma unroll
            for (int p = 0; p < ND_LP; ++p) {
                const int r = r0_d + 32*p;
                if (r < 16 || has_t[r >> 4]) {
                    const int e = ids_sh[r];
                    ydv[p] = yd[int64_t(e / ydiv)*n32 + doff];
                }
            }
        };
        auto store_y = [&]() __attribute__((always_inline)) {
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                if (p == 0 || has_t[p]) {
                    *(mkqf_v4i *) &sh.ytile[m0_y + 16*p][k16] = yv[p];
                }
            }
#pragma unroll
            for (int p = 0; p < ND_LP; ++p) {
                const int r = r0_d + 32*p;
                if (r < 16 || has_t[r >> 4]) {
                    ydtile[ib_d][r] = ydv[p];
                }
            }
        };

        fetch_y(0);
        mkqf_iq256_load_blk<QT>(xrow, h, wn);

        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
            store_y();
            wc = wn;
            __syncthreads();

            if (kb + 1 < nkb) {
                fetch_y(kb + 1);
                mkqf_iq256_load_blk<QT>(xrow + int64_t(kb + 1)*BS, h, wn);
            }

            const float d_f = (float) __builtin_bit_cast(_Float16, wc.d_raw);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                if constexpr (QT == 3) {
#pragma unroll
                    for (int k2 = 0; k2 < 2; ++k2) {
                        const int koff = 32*ib + 16*k2 + 8*h;
                        const mkqi_v2i A = mkqi_iq256_dequant_i8<QT>(wc, ib, k2, h, grid32_sh, grid64_sh, ksigns_sh, t0, t1, t2, t3);
                        const float ws   = mkqi_iq256_scale_f32<QT>(wc, d_f, ib, k2);
#pragma unroll
                        for (int t = 0; t < NTJ; ++t) {
                            if (has_t[t]) {
                                const mkqi_v2i B = *(const mkqi_v2i *) &sh.ytile[16*t + l16][koff];
                                mkqi_v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                                iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, iacc, false);
                                const float4 yd0 = *(const float4 *) &ydtile[ib][16*t + 8*h + 0];
                                const float4 yd1 = *(const float4 *) &ydtile[ib][16*t + 8*h + 4];
                                const float yda[8] = {yd0.x, yd0.y, yd0.z, yd0.w, yd1.x, yd1.y, yd1.z, yd1.w};
#pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    acc[t][e] += ((float) iacc[e] * ws) * yda[e];
                                }
                            }
                        }
                    }
                } else {
                    const int koff0 = 32*ib + 8*h;
                    const int koff1 = 32*ib + 16 + 8*h;
                    const mkqi_v2i A0 = mkqi_iq256_dequant_i8<QT>(wc, ib, 0, h, grid32_sh, grid64_sh, ksigns_sh, t0, t1, t2, t3);
                    const mkqi_v2i A1 = mkqi_iq256_dequant_i8<QT>(wc, ib, 1, h, grid32_sh, grid64_sh, ksigns_sh, t0, t1, t2, t3);
                    const float ws    = mkqi_iq256_scale_f32<QT>(wc, d_f, ib, 0);
#pragma unroll
                    for (int t = 0; t < NTJ; ++t) {
                        if (has_t[t]) {
                            const mkqi_v2i B0 = *(const mkqi_v2i *) &sh.ytile[16*t + l16][koff0];
                            const mkqi_v2i B1 = *(const mkqi_v2i *) &sh.ytile[16*t + l16][koff1];
                            mkqi_v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B0, true, A0, iacc, false);
                            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B1, true, A1, iacc, false);
                            const float4 yd0 = *(const float4 *) &ydtile[ib][16*t + 8*h + 0];
                            const float4 yd1 = *(const float4 *) &ydtile[ib][16*t + 8*h + 4];
                            const float yda[8] = {yd0.x, yd0.y, yd0.z, yd0.w, yd1.x, yd1.y, yd1.z, yd1.w};
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                acc[t][e] += ((float) iacc[e] * ws) * yda[e];
                            }
                        }
                    }
                }
            }
        }

        __syncthreads();
        if (!is_up) {
#pragma unroll
            for (int t = 0; t < NTJ; ++t) {
                if (has_t[t]) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sh.g_sh[nslice][16*t + 8*h + e][l16] = acc[t][e];
                    }
                }
            }
        }
        __syncthreads();
        if (is_up && row0 + l16 < nrows_x) {
            const int r_out = row0 + l16;
#pragma unroll
            for (int t = 0; t < NTJ; ++t) {
                if (has_t[t]) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = 16*t + 8*h + e;
                        if (jt*J + col < col_diff) {
                            const float g = sh.g_sh[nslice][col][l16];
                            const float u = acc[t][e];
                            dst[int64_t(ids_sh[col])*stride_col_dst + r_out] = (g / (1.0f + expf(-g))) * u;
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_gate, x_up, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x,
        stride_row_x, stride_channel_x, stride_col_dst, nkb, yq, yd, ydiv, l1_gate, l1_up);
#endif
}

// Exact-integer 128-K (IQ4_NL, Q2_0, Q5_0, Q8_0) non-GLU routed-expert INT8-WMMA kernel.
// NW=8, NT=1 (128 rows/WG) for both J=32 and J=64 -> zero spill (J=32 <=128 VGPRs, 2 WGs/CU; J=64 142-153 VGPRs).
template <int QT, int J>
__launch_bounds__(256, 2)
static __global__ void mkqi_iq128_kernel(
        const char * __restrict__ x, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb,
        const int8_t * __restrict__ yq, const float * __restrict__ yd, const int ydiv, const moe_cache_l1_src l1) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int NW    = 8;
    constexpr int I     = NW*16; // 128 rows/WG
    constexpr int NTJ   = J / 16;
    constexpr int KS    = 128 + 16;
    constexpr int NTHR  = NW*32;
    constexpr int NY_LP = (J * 8) / NTHR; // 1 (J=32) or 2 (J=64)
    constexpr int BS    = QT == 7 ? int(sizeof(block_iq4_nl))
                        : QT == 8 ? int(sizeof(block_q2_0))
                        : QT == 9 ? int(sizeof(block_q5_0))
                                  : int(sizeof(block_q8_0));

    __shared__ int ids_sh[J];
    __shared__ __attribute__((aligned(16))) int8_t ytile[J][KS];
    __shared__ __attribute__((aligned(16))) float  ydtile[4][J];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int l16  = lane & 15;
    const int h    = lane >> 4;
    const int r0_y = tid >> 3;
    const int k16  = 16*(tid & 7);
    const bool d_act = tid < J*4;
    const int r0_d = d_act ? (tid >> 2) : 0;
    const int ib_d = tid & 3;

    const uint32_t * kv = (const uint32_t *) kvalues_iq4nl;
    const uint32_t t0 = (QT == 7) ? kv[0] : 0u;
    const uint32_t t1 = (QT == 7) ? kv[1] : 0u;
    const uint32_t t2 = (QT == 7) ? kv[2] : 0u;
    const uint32_t t3 = (QT == 7) ? kv[3] : 0u;

    const int K   = nkb*128;
    const int n32 = nkb*4;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        bool has_t[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            has_t[t] = (t == 0) || (jt*J + 16*t < col_diff);
        }

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : ids_dst[col_low + col_diff - 1];
        }
        __syncthreads();

        const int row = min(it*I + wave*16 + l16, nrows_x - 1);
        const char * x_exp = mkq_l1_expert_base(x, l1, zt, stride_channel_x*BS);
        const char * xrow = x_exp + int64_t(row)*stride_row_x*BS;

        mkqf_f8 acc[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            acc[t] = mkqf_f8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        mkqf_v4i yv[NY_LP];
        float    ydv = 0.0f;
        mkqi_iq128_blk<QT> wn, wc;

        auto fetch_y = [&](const int kb) __attribute__((always_inline)) {
            const int koff = kb*128 + k16;
            const int doff = kb*4 + ib_d;
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                const int r = r0_y + 32*p;
                if (r < 16 || has_t[r >> 4]) {
                    const int e = ids_sh[r];
                    yv[p] = *(const mkqf_v4i *) (yq + int64_t(e / ydiv)*K + koff);
                }
            }
            if (d_act && (r0_d < 16 || has_t[r0_d >> 4])) {
                const int e = ids_sh[r0_d];
                ydv = yd[int64_t(e / ydiv)*n32 + doff];
            }
        };
        auto store_y = [&]() __attribute__((always_inline)) {
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                const int r = r0_y + 32*p;
                if (r < 16 || has_t[r >> 4]) {
                    *(mkqf_v4i *) &ytile[r][k16] = yv[p];
                }
            }
            if (d_act && (r0_d < 16 || has_t[r0_d >> 4])) {
                ydtile[ib_d][r0_d] = ydv;
            }
        };

        fetch_y(0);
        mkqi_iq128_load_blk<QT>(xrow, 0, h, wn);

        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
            store_y();
            wc = wn;
            __syncthreads();

            if (kb + 1 < nkb) {
                fetch_y(kb + 1);
                mkqi_iq128_load_blk<QT>(xrow, kb + 1, h, wn);
            }

#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                const int koff0 = 32*ib + 8*h;
                const int koff1 = 32*ib + 16 + 8*h;
                const mkqi_v2i A0 = mkqi_iq128_dequant_i8<QT>(wc, ib, 0, t0, t1, t2, t3);
                const mkqi_v2i A1 = mkqi_iq128_dequant_i8<QT>(wc, ib, 1, t0, t1, t2, t3);
                const float ws    = mkqi_iq128_scale_f32<QT>(wc, ib);
#pragma unroll
                for (int t = 0; t < NTJ; ++t) {
                    if (has_t[t]) {
                        const mkqi_v2i B0 = *(const mkqi_v2i *) &ytile[16*t + l16][koff0];
                        const mkqi_v2i B1 = *(const mkqi_v2i *) &ytile[16*t + l16][koff1];
                        mkqi_v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                        iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B0, true, A0, iacc, false);
                        iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B1, true, A1, iacc, false);
                        const float4 yd0 = *(const float4 *) &ydtile[ib][16*t + 8*h + 0];
                        const float4 yd1 = *(const float4 *) &ydtile[ib][16*t + 8*h + 4];
                        const float yda[8] = {yd0.x, yd0.y, yd0.z, yd0.w, yd1.x, yd1.y, yd1.z, yd1.w};
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc[t][e] += ((float) iacc[e] * ws) * yda[e];
                        }
                    }
                }
            }
        }

        const int r_out = it*I + wave*16 + l16;
        if (r_out < nrows_x) {
#pragma unroll
            for (int t = 0; t < NTJ; ++t) {
                if (has_t[t]) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = 16*t + 8*h + e;
                        if (jt*J + col < col_diff) {
                            dst[int64_t(ids_sh[col])*stride_col_dst + r_out] = acc[t][e];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x,
        stride_row_x, stride_channel_x, stride_col_dst, nkb, yq, yd, ydiv, l1);
#endif
}

// Exact-integer 128-K (IQ4_NL, Q2_0, Q5_0, Q8_0) fused gate+up+SwiGLU INT8-WMMA kernel (8 warps = 4 gate + 4 up, 64 rows/WG).
template <int QT, int J>
__launch_bounds__(256, 2)
static __global__ void mkqi_iq128_glu_kernel(
        const char * __restrict__ x_gate, const char * __restrict__ x_up,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb,
        const int8_t * __restrict__ yq, const float * __restrict__ yd, const int ydiv,
        const moe_cache_l1_src l1_gate, const moe_cache_l1_src l1_up) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int NW     = 8;
    constexpr int N_TILE = 64;
    constexpr int NTJ    = J / 16;
    constexpr int KS     = 128 + 16;
    constexpr int NTHR   = NW*32;
    constexpr int NY_LP  = (J * 8) / NTHR; // 1 (J=32) or 2 (J=64)
    constexpr int BS     = QT == 7 ? int(sizeof(block_iq4_nl))
                         : QT == 8 ? int(sizeof(block_q2_0))
                         : QT == 9 ? int(sizeof(block_q5_0))
                                   : int(sizeof(block_q8_0));

    __shared__ int ids_sh[J];
    __shared__ union {
        __attribute__((aligned(16))) int8_t ytile[J][KS];
        __attribute__((aligned(16))) float  g_sh[4][J][16];
    } sh;
    __shared__ __attribute__((aligned(16))) float ydtile[4][J];

    const int lane   = threadIdx.x;
    const int wave   = threadIdx.y;
    const int tid    = wave*32 + lane;
    const int it     = blockIdx.x;
    const int l16    = lane & 15;
    const int h      = lane >> 4;
    const int nslice = wave & 3;
    const bool is_up = wave >= 4;
    const int r0_y   = tid >> 3;
    const int k16    = 16*(tid & 7);
    const bool d_act = tid < J*4;
    const int r0_d   = d_act ? (tid >> 2) : 0;
    const int ib_d   = tid & 3;

    const uint32_t * kv = (const uint32_t *) kvalues_iq4nl;
    const uint32_t t0 = (QT == 7) ? kv[0] : 0u;
    const uint32_t t1 = (QT == 7) ? kv[1] : 0u;
    const uint32_t t2 = (QT == 7) ? kv[2] : 0u;
    const uint32_t t3 = (QT == 7) ? kv[3] : 0u;

    const int K   = nkb*128;
    const int n32 = nkb*4;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        bool has_t[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            has_t[t] = (t == 0) || (jt*J + 16*t < col_diff);
        }

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : ids_dst[col_low + col_diff - 1];
        }
        __syncthreads();

        const int row0 = it*N_TILE + nslice*16;
        const int row  = min(row0 + l16, nrows_x - 1);
        const char * x_exp = is_up
            ? mkq_l1_expert_base(x_up, l1_up, zt, stride_channel_x*BS)
            : mkq_l1_expert_base(x_gate, l1_gate, zt, stride_channel_x*BS);
        const char * xrow = x_exp + int64_t(row)*stride_row_x*BS;

        mkqf_f8 acc[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            acc[t] = mkqf_f8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        mkqf_v4i yv[NY_LP];
        float    ydv = 0.0f;
        mkqi_iq128_blk<QT> wn, wc;

        auto fetch_y = [&](const int kb) __attribute__((always_inline)) {
            const int koff = kb*128 + k16;
            const int doff = kb*4 + ib_d;
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                const int r = r0_y + 32*p;
                if (r < 16 || has_t[r >> 4]) {
                    const int e = ids_sh[r];
                    yv[p] = *(const mkqf_v4i *) (yq + int64_t(e / ydiv)*K + koff);
                }
            }
            if (d_act && (r0_d < 16 || has_t[r0_d >> 4])) {
                const int e = ids_sh[r0_d];
                ydv = yd[int64_t(e / ydiv)*n32 + doff];
            }
        };
        auto store_y = [&]() __attribute__((always_inline)) {
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                const int r = r0_y + 32*p;
                if (r < 16 || has_t[r >> 4]) {
                    *(mkqf_v4i *) &sh.ytile[r][k16] = yv[p];
                }
            }
            if (d_act && (r0_d < 16 || has_t[r0_d >> 4])) {
                ydtile[ib_d][r0_d] = ydv;
            }
        };

        fetch_y(0);
        mkqi_iq128_load_blk<QT>(xrow, 0, h, wn);

        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
            store_y();
            wc = wn;
            __syncthreads();

            if (kb + 1 < nkb) {
                fetch_y(kb + 1);
                mkqi_iq128_load_blk<QT>(xrow, kb + 1, h, wn);
            }

#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                const int koff0 = 32*ib + 8*h;
                const int koff1 = 32*ib + 16 + 8*h;
                const mkqi_v2i A0 = mkqi_iq128_dequant_i8<QT>(wc, ib, 0, t0, t1, t2, t3);
                const mkqi_v2i A1 = mkqi_iq128_dequant_i8<QT>(wc, ib, 1, t0, t1, t2, t3);
                const float ws    = mkqi_iq128_scale_f32<QT>(wc, ib);
#pragma unroll
                for (int t = 0; t < NTJ; ++t) {
                    if (has_t[t]) {
                        const mkqi_v2i B0 = *(const mkqi_v2i *) &sh.ytile[16*t + l16][koff0];
                        const mkqi_v2i B1 = *(const mkqi_v2i *) &sh.ytile[16*t + l16][koff1];
                        mkqi_v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                        iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B0, true, A0, iacc, false);
                        iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B1, true, A1, iacc, false);
                        const float4 yd0 = *(const float4 *) &ydtile[ib][16*t + 8*h + 0];
                        const float4 yd1 = *(const float4 *) &ydtile[ib][16*t + 8*h + 4];
                        const float yda[8] = {yd0.x, yd0.y, yd0.z, yd0.w, yd1.x, yd1.y, yd1.z, yd1.w};
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc[t][e] += ((float) iacc[e] * ws) * yda[e];
                        }
                    }
                }
            }
        }

        __syncthreads();
        if (!is_up) {
#pragma unroll
            for (int t = 0; t < NTJ; ++t) {
                if (has_t[t]) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sh.g_sh[nslice][16*t + 8*h + e][l16] = acc[t][e];
                    }
                }
            }
        }
        __syncthreads();
        if (is_up && row0 + l16 < nrows_x) {
            const int r_out = row0 + l16;
#pragma unroll
            for (int t = 0; t < NTJ; ++t) {
                if (has_t[t]) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = 16*t + 8*h + e;
                        if (jt*J + col < col_diff) {
                            const float g = sh.g_sh[nslice][col][l16];
                            const float u = acc[t][e];
                            dst[int64_t(ids_sh[col])*stride_col_dst + r_out] = (g / (1.0f + expf(-g))) * u;
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_gate, x_up, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x,
        stride_row_x, stride_channel_x, stride_col_dst, nkb, yq, yd, ydiv, l1_gate, l1_up);
#endif
}

template <int QT>
static void mkqi_launch_iq256(const mkqi_args & a, const bool use_j64, cudaStream_t stream) {
    const dim3 block(32, 8, 1);
    if (a.x_up != nullptr) {
        const dim3 grid((a.nrows_x + 63) / 64, a.descriptor_blocks, 1);
        if (use_j64) {
            mkqi_iq256_glu_kernel<QT, 64><<<grid, block, 0, stream>>>(a.x, a.x_up, a.ids_dst, a.expert_bounds,
                a.descriptors, a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x,
                a.stride_col_dst, a.nkb, a.yq, a.yd, a.ydiv, a.l1, a.l1_up);
        } else {
            mkqi_iq256_glu_kernel<QT, 32><<<grid, block, 0, stream>>>(a.x, a.x_up, a.ids_dst, a.expert_bounds,
                a.descriptors, a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x,
                a.stride_col_dst, a.nkb, a.yq, a.yd, a.ydiv, a.l1, a.l1_up);
        }
        return;
    }
    const dim3 grid((a.nrows_x + 127) / 128, a.descriptor_blocks, 1);
    if (use_j64) {
        mkqi_iq256_kernel<QT, 64><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
            a.nkb, a.yq, a.yd, a.ydiv, a.l1);
    } else {
        mkqi_iq256_kernel<QT, 32><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
            a.nkb, a.yq, a.yd, a.ydiv, a.l1);
    }
}

template <int QT>
static void mkqi_launch_iq128(const mkqi_args & a, const bool use_j64, cudaStream_t stream) {
    const dim3 block(32, 8, 1);
    if (a.x_up != nullptr) {
        const dim3 grid((a.nrows_x + 63) / 64, a.descriptor_blocks, 1);
        if (use_j64) {
            mkqi_iq128_glu_kernel<QT, 64><<<grid, block, 0, stream>>>(a.x, a.x_up, a.ids_dst, a.expert_bounds,
                a.descriptors, a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x,
                a.stride_col_dst, a.nkb, a.yq, a.yd, a.ydiv, a.l1, a.l1_up);
        } else {
            mkqi_iq128_glu_kernel<QT, 32><<<grid, block, 0, stream>>>(a.x, a.x_up, a.ids_dst, a.expert_bounds,
                a.descriptors, a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x,
                a.stride_col_dst, a.nkb, a.yq, a.yd, a.ydiv, a.l1, a.l1_up);
        }
        return;
    }
    const dim3 grid((a.nrows_x + 127) / 128, a.descriptor_blocks, 1);
    if (use_j64) {
        mkqi_iq128_kernel<QT, 64><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
            a.nkb, a.yq, a.yd, a.ydiv, a.l1);
    } else {
        mkqi_iq128_kernel<QT, 32><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
            a.nkb, a.yq, a.yd, a.ydiv, a.l1);
    }
}

static void mkqi_dispatch_launch(const ggml_type type, const mkqi_args & a, const bool use_j64, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   mkqi_launch_iq256<3>(a, use_j64, stream); break;
        case GGML_TYPE_IQ3_XXS: mkqi_launch_iq256<4>(a, use_j64, stream); break;
        case GGML_TYPE_IQ3_S:   mkqi_launch_iq256<5>(a, use_j64, stream); break;
        case GGML_TYPE_IQ4_XS:  mkqi_launch_iq256<6>(a, use_j64, stream); break;
        case GGML_TYPE_IQ4_NL:  mkqi_launch_iq128<7>(a, use_j64, stream); break;
        case GGML_TYPE_Q2_0:    mkqi_launch_iq128<8>(a, use_j64, stream); break;
        case GGML_TYPE_Q5_0:    mkqi_launch_iq128<9>(a, use_j64, stream); break;
        case GGML_TYPE_Q8_0:    mkqi_launch_iq128<10>(a, use_j64, stream); break;
        default: GGML_ABORT("unsupported type in mkqi_dispatch_launch");
    }
}

static size_t mkqf_walign(const ggml_type t);

static moe_cache_l1_src mkqf_resolve_prefill_l1(const ggml_tensor * w, int device, cudaStream_t stream) {
    moe_cache_l1_src res = {};
    if (w == nullptr || !moe_cache_has_prefill_l1_staged()) {
        return res;
    }
    const void * arena_v = nullptr;
    if (!moe_cache_get_prefill_l1(w, device, &arena_v, &res.prs, &res.slots, &res.stride)) {
        moe_cache_materialize_prefill_l1(w->data, device, stream);
        return moe_cache_l1_src{};
    }
    res.arena = (const char *) arena_v;
    const size_t wa = mkqf_walign(w->type);
    if (res.arena == nullptr || res.slots <= 0 ||
            ((uintptr_t) res.arena & (wa - 1u)) != 0u ||
            (res.stride & (wa - 1u)) != 0u) {
        moe_cache_materialize_prefill_l1(w->data, device, stream);
        return moe_cache_l1_src{};
    }
    return res;
}

static bool mkqi_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, const int n,
        const ggml_tensor * src1, const int64_t n_expert_used, const int32_t * ids_dst, const int32_t * expert_bounds, cudaStream_t stream,
        ggml_tensor * glu_dst, const bool fused_glu) {
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2];
    const int64_t n_experts   = src0s[0]->ne[2];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    const bool    per_token   = ne11 == 1;
    if (!per_token && ne11 != n_expert_used) {
        return false;
    }
    const bool    use_j64     = mkqf_j64_enabled() && ne_get_rows > 24 * n_experts;

    const int64_t nrows_y = per_token ? ne12 : ne_get_rows;
    const int64_t n32     = ne10 >> 5;
    ggml_cuda_pool_alloc<int8_t> yq(ctx.pool(), nrows_y * ne10);
    ggml_cuda_pool_alloc<float>  yd(ctx.pool(), nrows_y * n32);
    const bool contiguous_y = (per_token && src1->nb[2] == (size_t) ne10 * sizeof(float)) ||
                              (!per_token && ne11 == n_expert_used &&
                               src1->nb[1] == (size_t) ne10 * sizeof(float) &&
                               src1->nb[2] == (size_t) ne11 * src1->nb[1]);
    if (contiguous_y) {
        const int64_t total_blocks32 = nrows_y * n32;
        mkqi_quantize_q8_1_flat_kernel<<<int((total_blocks32 + 31) / 32), 256, 0, stream>>>(
            (const float *) src1->data, total_blocks32, yq.get(), yd.get());
    } else {
        mkqi_quantize_q8_1_kernel<<<int(nrows_y), 256, 0, stream>>>(
            (const float *) src1->data, int64_t(src1->nb[1] / sizeof(float)), int64_t(src1->nb[2] / sizeof(float)),
            int(ne11), int(ne10), yq.get(), yd.get());
    }

    const int J_tile = use_j64 ? 64 : 32;
    const int max_descriptors = int((ne_get_rows + J_tile - 1) / J_tile + n_experts);
    ggml_cuda_pool_alloc<uint32_t> descriptors(ctx.pool(), max_descriptors);
    if (use_j64) {
        build_mmq_routed_descriptors<64><<<1, MMQ_ROUTED_MAX_EXPERTS, 0, stream>>>(expert_bounds, descriptors.get(), int(n_experts), max_descriptors);
    } else {
        build_mmq_routed_descriptors<32><<<1, MMQ_ROUTED_MAX_EXPERTS, 0, stream>>>(expert_bounds, descriptors.get(), int(n_experts), max_descriptors);
    }

    if (fused_glu) {
        const ggml_tensor * wg = src0s[0];
        const ggml_tensor * wu = src0s[1];
        const size_t ts = ggml_type_size(wg->type);
        const int k_step = mkqf_type_uses_128(wg->type) ? 128 : 256;
        mkqi_args a = {};
        a.x = (const char *) wg->data;
        a.x_up = (const char *) wu->data;
        a.ids_dst = ids_dst;
        a.expert_bounds = expert_bounds;
        a.descriptors = descriptors.get();
        a.max_descriptors = max_descriptors;
        a.descriptor_blocks = use_j64 ? max_descriptors : int((ne_get_rows + 31) / 32);
        a.dst = (float *) glu_dst->data;
        a.nrows_x = int(wg->ne[1]);
        a.stride_row_x = int(wg->nb[1] / ts);
        a.stride_channel_x = int64_t(wg->nb[2] / ts);
        a.stride_col_dst = int(glu_dst->nb[1] / sizeof(float));
        a.nkb = int(ne10 / k_step);
        a.ydiv = int(n_expert_used);
        a.yq = yq.get();
        a.yd = yd.get();
        a.l1    = mkqf_resolve_prefill_l1(wg, ctx.device, stream);
        a.l1_up = mkqf_resolve_prefill_l1(wu, ctx.device, stream);
        mkqi_dispatch_launch(wg->type, a, use_j64, stream);
        return true;
    }

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * w = src0s[i];
        ggml_tensor * d = dsts[i];
        const size_t ts = ggml_type_size(w->type);
        const int k_step = mkqf_type_uses_128(w->type) ? 128 : 256;
        mkqi_args a = {};
        a.x = (const char *) w->data;
        a.ids_dst = ids_dst;
        a.expert_bounds = expert_bounds;
        a.descriptors = descriptors.get();
        a.max_descriptors = max_descriptors;
        a.descriptor_blocks = use_j64 ? max_descriptors : int((ne_get_rows + 31) / 32);
        a.dst = (float *) d->data;
        a.nrows_x = int(w->ne[1]);
        a.stride_row_x = int(w->nb[1] / ts);
        a.stride_channel_x = int64_t(w->nb[2] / ts);
        a.stride_col_dst = int(d->nb[1] / sizeof(float));
        a.nkb = int(ne10 / k_step);
        a.ydiv = per_token ? int(n_expert_used) : 1;
        a.yq = yq.get();
        a.yd = yd.get();
        a.l1 = mkqf_resolve_prefill_l1(w, ctx.device, stream);
        mkqi_dispatch_launch(w->type, a, use_j64, stream);
    }
    return true;
}

// =================================================================================================
// Exact-integer Q8_1 x Q4_K/Q5_K/Q6_K RDNA4 INT8-WMMA routed-expert kernels (v_wmma_i32_16x16x16_iu8)
// =================================================================================================
// MMQ's exact arithmetic for the k-quant routed-expert path, replicated bit for bit:
//   Q4_K / Q5_K: per 32-value sub-block, C = sum(q_weight * q8_activation) in int32, then
//     sum += (half(d*sc)_f * half(d_y)_f) * float(C); sum += (half(-dmin*m)_f * half(s_y)_f);
//     (the weight scale pair and the activation (d, sum) pair are the same half2 values the MMQ path
//     computes with load_tiles_q4_K/q5_K and quantize_mmq_q8_1's DS4 layout).
//   Q6_K: per 16-value chunk, C = sum((q_weight-32) * q8_activation) in int32, then
//     sum += (float(C) * (float(sc) * float(d))) * d_y; (D4 activation layout, float d per 32 values).
// The activation quantization is quantize_mmq_q8_1's formula (roundf(x * 127/amax), the same reduction
// order for the DS4 partial sum), and the WMMA accumulator is our direct iu8 call with the same
// lane/K-offset mapping the exact IQ path above uses.

struct mkqk_q45k_blk {
    int4 hd;             // dm (half2) + scales[12]
    int  qsraw[4][2][2]; // [group g][c][word]: 8 bytes of the 32-byte qs segment
    int  qhraw[2][2];    // [c][word]: Q5_K only
};

struct mkqk_q6k_blk {
    int qlraw[2][2][2][2]; // [half nn][offset 0/32][c][word]
    int qhraw[2][2][2];    // [half nn][c][word]
    int scraw[4];
    unsigned short draw;
};

template <int QT> struct mkqk_blk_t;
template <> struct mkqk_blk_t<0> { using type = mkqk_q45k_blk; };
template <> struct mkqk_blk_t<1> { using type = mkqk_q45k_blk; };
template <> struct mkqk_blk_t<2> { using type = mkqk_q6k_blk; };
template <int QT> using mkqk_blk = typename mkqk_blk_t<QT>::type;

#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
template <int QT>
static __device__ __forceinline__ void mkqk_q45k_load(const char * __restrict__ b, const int h, mkqk_q45k_blk & dst) {
    constexpr int QS_OFF = QT == 1 ? 48 : 16;
    __builtin_memcpy(&dst.hd, __builtin_assume_aligned(b, 16), 16);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            int2 t;
            __builtin_memcpy(&t, __builtin_assume_aligned(b + QS_OFF + 32*g + 16*c + 8*h, 8), 8);
            dst.qsraw[g][c][0] = t.x;
            dst.qsraw[g][c][1] = t.y;
        }
    }
    if constexpr (QT == 1) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            int2 t;
            __builtin_memcpy(&t, __builtin_assume_aligned(b + 16 + 16*c + 8*h, 8), 8);
            dst.qhraw[c][0] = t.x;
            dst.qhraw[c][1] = t.y;
        }
    }
}

static __device__ __forceinline__ void mkqk_q6k_load(const char * __restrict__ b, const int h, mkqk_q6k_blk & dst) {
#pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
        for (int off = 0; off < 2; ++off) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                int2 t;
                __builtin_memcpy(&t, __builtin_assume_aligned(b + 64*nn + 32*off + 16*c + 8*h, 2), 8);
                dst.qlraw[nn][off][c][0] = t.x;
                dst.qlraw[nn][off][c][1] = t.y;
            }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            int2 t;
            __builtin_memcpy(&t, __builtin_assume_aligned(b + 128 + 32*nn + 16*c + 8*h, 2), 8);
            dst.qhraw[nn][c][0] = t.x;
            dst.qhraw[nn][c][1] = t.y;
        }
    }
    int4 sc;
    __builtin_memcpy(&sc, __builtin_assume_aligned(b + 192, 2), 16);
    dst.scraw[0] = sc.x; dst.scraw[1] = sc.y; dst.scraw[2] = sc.z; dst.scraw[3] = sc.w;
    __builtin_memcpy(&dst.draw, __builtin_assume_aligned(b + 208, 2), 2);
}

template <int QT>
static __device__ __forceinline__ void mkqk_load(const char * __restrict__ b, const int h, mkqk_blk<QT> & dst) {
    if constexpr (QT == 2) {
        mkqk_q6k_load(b, h, dst);
    } else {
        mkqk_q45k_load<QT>(b, h, dst);
    }
}
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)

// Exact 32-element Q8_1 quantizer matching quantize_mmq_q8_1: DS4 stores the (d, sum) half2 pair as the
// floats __half22float2 would read back; D4 stores the float d per 32-value block.  src_t is the
// activation type (F32 or BF16): 4 consecutive values widened exactly to float, as quantize_load4 does.
template <typename src_t>
static __device__ __forceinline__ float4 mkqk_q8_load4(const src_t * x, const int64_t i) {
    if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

template <bool DS4, typename src_t>
static __global__ void mkqk_quantize_q8_1_kernel(
        const src_t * __restrict__ src1, const int64_t ys11, const int64_t ys12, const int yne11,
        const int K, int8_t * __restrict__ yq, void * __restrict__ ysc_v) {
    const int64_t r   = blockIdx.x;
    const int64_t tok = yne11 == 1 ? r : (r / yne11);
    const int64_t slt = yne11 == 1 ? 0 : (r % yne11);
    const src_t * xrow = src1 + tok*ys12 + slt*ys11;
    const int n_blocks32 = K >> 5;
    const int lane8 = threadIdx.x & 7;
    const int gstep = blockDim.x >> 3;
    char4 * yq4 = (char4 *) (yq + r * K);
    half2 * ysh = (half2 *) ysc_v + r * n_blocks32;
    float * ysf = (float *) ysc_v + r * n_blocks32;

    for (int ib = (threadIdx.x >> 3); ib < n_blocks32; ib += gstep) {
        const float4 xi = mkqk_q8_load4(xrow + ib*32 + lane8*4, 0);
        float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 4, WARP_SIZE));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 2, WARP_SIZE));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 1, WARP_SIZE));
        const float d_inv = 127.0f / amax;
        char4 q;
        q.x = (int8_t) roundf(xi.x * d_inv);
        q.y = (int8_t) roundf(xi.y * d_inv);
        q.z = (int8_t) roundf(xi.z * d_inv);
        q.w = (int8_t) roundf(xi.w * d_inv);
        yq4[ib*8 + lane8] = q;
        const float d = 1.0f / d_inv;
        if constexpr (DS4) {
            int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
            sum_q += ggml_cuda_shfl_xor(sum_q, 4, WARP_SIZE);
            sum_q += ggml_cuda_shfl_xor(sum_q, 2, WARP_SIZE);
            sum_q += ggml_cuda_shfl_xor(sum_q, 1, WARP_SIZE);
            const float sum = d * float(sum_q);
            if (lane8 == 0) {
                ysh[ib] = make_half2(d, sum);
            }
        } else {
            if (lane8 == 0) {
                ysf[ib] = d;
            }
        }
    }
}

template <bool DS4, typename src_t>
static __global__ void mkqk_quantize_q8_1_flat_kernel(
        const src_t * __restrict__ src, const int64_t total_blocks32,
        int8_t * __restrict__ yq, void * __restrict__ ysc) {
    const int64_t ib = (int64_t(blockIdx.x) * (blockDim.x >> 3)) + (threadIdx.x >> 3);
    if (ib >= total_blocks32) {
        return;
    }
    const int lane8 = threadIdx.x & 7;
    const float4 xi = mkqk_q8_load4(src + ib*32 + lane8*4, 0);
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 4, WARP_SIZE));
    amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 2, WARP_SIZE));
    amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 1, WARP_SIZE));
    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = (int8_t) roundf(xi.x * d_inv);
    q.y = (int8_t) roundf(xi.y * d_inv);
    q.z = (int8_t) roundf(xi.z * d_inv);
    q.w = (int8_t) roundf(xi.w * d_inv);
    ((char4 *) yq)[ib*8 + lane8] = q;
    const float d = 1.0f / d_inv;
    if constexpr (DS4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
        sum_q += ggml_cuda_shfl_xor(sum_q, 4, WARP_SIZE);
        sum_q += ggml_cuda_shfl_xor(sum_q, 2, WARP_SIZE);
        sum_q += ggml_cuda_shfl_xor(sum_q, 1, WARP_SIZE);
        const float sum = d * float(sum_q);
        if (lane8 == 0) {
            ((half2 *) ysc)[ib] = make_half2(d, sum);
        }
    } else {
        if (lane8 == 0) {
            ((float *) ysc)[ib] = d;
        }
    }
}

struct mkqk_args {
    const char * x;
    const char * x_up;
    const int32_t * ids_dst;
    const int32_t * expert_bounds;
    const uint32_t * descriptors;
    int max_descriptors;
    int descriptor_blocks;
    void * dst;
    ggml_type type_dst;
    int nrows_x;
    int stride_row_x;
    int64_t stride_channel_x;
    int stride_col_dst;
    int nkb;
    int ydiv;
    const int8_t * yq;
    const void * ysc;
    moe_cache_l1_src l1;
    moe_cache_l1_src l1_up;
};

template <int QT, int J>
__launch_bounds__(256, 2)
static __global__ void mkqk_kernel(
        const char * __restrict__ x, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, void * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb,
        const int8_t * __restrict__ yq, const void * __restrict__ ysc, const int ydiv, const moe_cache_l1_src l1,
        const ggml_type type_dst) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int NW    = 8;
    constexpr int I     = NW*16;
    constexpr int NTJ   = J / 16;
    constexpr int KS    = 256 + 16;
    constexpr int NTHR  = NW*32;
    constexpr int NY_LP = (J * 16) / NTHR;
    constexpr int ND_LP = (J * 8) / NTHR;
    constexpr int NY_STEP = NTHR >> 4;
    constexpr int ND_STEP = NTHR >> 3;
    constexpr int BS    = QT == 0 ? int(sizeof(block_q4_K)) : QT == 1 ? int(sizeof(block_q5_K)) : int(sizeof(block_q6_K));

    __shared__ int ids_sh[J];
    __shared__ __attribute__((aligned(16))) int8_t ytile[J][KS];
    __shared__ __attribute__((aligned(16))) float2 ystile[8][J];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int l16  = lane & 15;
    const int h    = lane >> 4;
    const int m0_y = tid >> 4;
    const int k16  = 16*(tid & 15);
    const int r0_d = tid >> 3;
    const int ib_d = tid & 7;
    const int K    = nkb*256;
    const int n32  = nkb*8;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        bool has_t[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            has_t[t] = (t == 0) || (jt*J + 16*t < col_diff);
        }

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : ids_dst[col_low + col_diff - 1];
        }
        __syncthreads();

        const int row = min(it*I + wave*16 + l16, nrows_x - 1);
        const char * x_exp = mkq_l1_expert_base(x, l1, zt, stride_channel_x*BS);
        const char * xrow = x_exp + int64_t(row)*stride_row_x*BS;

        mkqf_f8 acc[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            acc[t] = mkqf_f8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        mkqf_v4i yv[NY_LP];
        float2   ysv[ND_LP];
        mkqk_blk<QT> wcur;

        auto fetch_y = [&](const int kb) __attribute__((always_inline)) {
            const int koff = kb*256 + k16;
            const int doff = kb*8 + ib_d;
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                const int r = m0_y + NY_STEP*p;
                if (r < J && (r < 16 || has_t[r >> 4])) {
                    const int e = ids_sh[r];
                    yv[p] = *(const mkqf_v4i *) (yq + int64_t(e / ydiv)*K + koff);
                }
            }
#pragma unroll
            for (int p = 0; p < ND_LP; ++p) {
                const int r = r0_d + ND_STEP*p;
                if (r < J && (r < 16 || has_t[r >> 4])) {
                    const int e = ids_sh[r];
                    if constexpr (QT < 2) {
                        ysv[p] = __half22float2(((const half2 *) ysc)[int64_t(e / ydiv)*n32 + doff]);
                    } else {
                        ysv[p] = make_float2(((const float *) ysc)[int64_t(e / ydiv)*n32 + doff], 0.0f);
                    }
                }
            }
        };
        auto store_y = [&]() __attribute__((always_inline)) {
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                const int r = m0_y + NY_STEP*p;
                if (r < J && (r < 16 || has_t[r >> 4])) {
                    *(mkqf_v4i *) &ytile[r][k16] = yv[p];
                }
            }
#pragma unroll
            for (int p = 0; p < ND_LP; ++p) {
                const int r = r0_d + ND_STEP*p;
                if (r < J && (r < 16 || has_t[r >> 4])) {
                    ystile[ib_d][r] = ysv[p];
                }
            }
        };

        fetch_y(0);
        mkqk_load<QT>(xrow, h, wcur);

        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
            store_y();
            __syncthreads();

            if (kb + 1 < nkb) {
                fetch_y(kb + 1);
            }

            if constexpr (QT < 2) {
                half2 sdm[8];
                mkqf_q4k_scales(wcur.hd, 0, &sdm[0]);
                mkqf_q4k_scales(wcur.hd, 1, &sdm[4]);
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int g   = ib >> 1;
                    const int nib = ib & 1;
                    int a00 = (wcur.qsraw[g][0][0] >> (4*nib)) & 0x0F0F0F0F;
                    int a01 = (wcur.qsraw[g][0][1] >> (4*nib)) & 0x0F0F0F0F;
                    if constexpr (QT == 1) {
                        a00 |= ((wcur.qhraw[0][0] >> ib) & 0x01010101) << 4;
                        a01 |= ((wcur.qhraw[0][1] >> ib) & 0x01010101) << 4;
                    }
                    int a10 = (wcur.qsraw[g][1][0] >> (4*nib)) & 0x0F0F0F0F;
                    int a11 = (wcur.qsraw[g][1][1] >> (4*nib)) & 0x0F0F0F0F;
                    if constexpr (QT == 1) {
                        a10 |= ((wcur.qhraw[1][0] >> ib) & 0x01010101) << 4;
                        a11 |= ((wcur.qhraw[1][1] >> ib) & 0x01010101) << 4;
                    }
                    const mkqi_v2i A0 = {a00, a01};
                    const mkqi_v2i A1 = {a10, a11};
                    const float2 dmf = __half22float2(sdm[ib]);
#pragma unroll
                    for (int t = 0; t < NTJ; ++t) {
                        if (has_t[t]) {
                            const mkqi_v2i B0 = *(const mkqi_v2i *) &ytile[16*t + l16][32*ib + 8*h];
                            const mkqi_v2i B1 = *(const mkqi_v2i *) &ytile[16*t + l16][32*ib + 16 + 8*h];
                            mkqi_v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B0, true, A0, iacc, false);
                            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B1, true, A1, iacc, false);
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float2 dsB = ystile[ib][16*t + 8*h + e];
                                const float cf = float(iacc[e]);
                                acc[t][e] += dmf.x*dsB.x*cf;
                                acc[t][e] += dmf.y*dsB.y;
                            }
                        }
                    }
                }
            } else {
                const float d_f = (float) __builtin_bit_cast(_Float16, wcur.draw);
#pragma unroll
                for (int chunk = 0; chunk < 16; ++chunk) {
                    const int nn  = chunk >> 3;
                    const int rem = chunk & 7;
                    const int g   = rem >> 1;
                    const int c   = rem & 1;
                    const int off = g & 1;
                    const int nib = g >> 1;
                    const int ql0 = wcur.qlraw[nn][off][c][0];
                    const int ql1 = wcur.qlraw[nn][off][c][1];
                    const int qh0 = wcur.qhraw[nn][c][0];
                    const int qh1 = wcur.qhraw[nn][c][1];
                    const int a0 = __vsub4(((ql0 >> (4*nib)) & 0x0F0F0F0F) | (((qh0 >> (2*g)) & 0x03030303) << 4), 0x20202020);
                    const int a1 = __vsub4(((ql1 >> (4*nib)) & 0x0F0F0F0F) | (((qh1 >> (2*g)) & 0x03030303) << 4), 0x20202020);
                    const mkqi_v2i A = {a0, a1};
                    const int sb = (wcur.scraw[chunk >> 2] >> (8*(chunk & 3))) & 0xFF;
                    const float sx = (float) (int8_t) sb * d_f;
                    const int s32 = chunk >> 1;
#pragma unroll
                    for (int t = 0; t < NTJ; ++t) {
                        if (has_t[t]) {
                            const mkqi_v2i B = *(const mkqi_v2i *) &ytile[16*t + l16][16*chunk + 8*h];
                            mkqi_v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, iacc, false);
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float db = ystile[s32][16*t + 8*h + e].x;
                                acc[t][e] += ((float) iacc[e] * sx) * db;
                            }
                        }
                    }
                }
            }

            if (kb + 1 < nkb) {
                mkqk_load<QT>(xrow + int64_t(kb + 1)*BS, h, wcur);
            }
        }

        const int r_out = it*I + wave*16 + l16;
        if (r_out < nrows_x) {
#pragma unroll
            for (int t = 0; t < NTJ; ++t) {
                if (has_t[t]) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = 16*t + 8*h + e;
                        if (jt*J + col < col_diff) {
                            const int64_t oidx = int64_t(ids_sh[col])*stride_col_dst + r_out;
                            if (type_dst == GGML_TYPE_BF16) ((nv_bfloat16 *) dst)[oidx] = ggml_cuda_cast<nv_bfloat16>(acc[t][e]);
                            else                            ((float *)       dst)[oidx] = acc[t][e];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x,
        stride_row_x, stride_channel_x, stride_col_dst, nkb, yq, ysc, ydiv, l1, type_dst);
#endif
}

template <int QT, int J>
__launch_bounds__(512, 1)
static __global__ void mkqk_glu_kernel(
        const char * __restrict__ x_gate, const char * __restrict__ x_up,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, void * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb,
        const int8_t * __restrict__ yq, const void * __restrict__ ysc, const int ydiv,
        const moe_cache_l1_src l1_gate, const moe_cache_l1_src l1_up, const ggml_type type_dst) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int NW     = 16;
    constexpr int N_TILE = 128;
    constexpr int NTJ    = J / 16;
    constexpr int KS     = 256 + 16;
    constexpr int NTHR   = NW*32;
    constexpr int NY_LP  = (J * 16 + NTHR - 1) / NTHR;
    constexpr int ND_LP  = (J * 8 + NTHR - 1) / NTHR;
    constexpr int NY_STEP = NTHR >> 4;
    constexpr int ND_STEP = NTHR >> 3;
    constexpr int BS     = QT == 0 ? int(sizeof(block_q4_K)) : QT == 1 ? int(sizeof(block_q5_K)) : int(sizeof(block_q6_K));

    __shared__ int ids_sh[J];
    __shared__ union {
        __attribute__((aligned(16))) int8_t ytile[J][KS];
        __attribute__((aligned(16))) float  g_sh[8][J][16];
    } sh;
    __shared__ __attribute__((aligned(16))) float2 ystile[8][J];

    const int lane   = threadIdx.x;
    const int wave   = threadIdx.y;
    const int tid    = wave*32 + lane;
    const int it     = blockIdx.x;
    const int l16    = lane & 15;
    const int h      = lane >> 4;
    const int nslice = wave & 7;
    const bool is_up = wave >= 8;
    const int m0_y   = tid >> 4;
    const int k16    = 16*(tid & 15);
    const int r0_d   = tid >> 3;
    const int ib_d   = tid & 7;
    const int K      = nkb*256;
    const int n32    = nkb*8;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        bool has_t[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            has_t[t] = (t == 0) || (jt*J + 16*t < col_diff);
        }

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : ids_dst[col_low + col_diff - 1];
        }
        __syncthreads();

        const int row0 = it*N_TILE + nslice*16;
        const int row  = min(row0 + l16, nrows_x - 1);
        const char * x_exp = is_up
            ? mkq_l1_expert_base(x_up, l1_up, zt, stride_channel_x*BS)
            : mkq_l1_expert_base(x_gate, l1_gate, zt, stride_channel_x*BS);
        const char * xrow = x_exp + int64_t(row)*stride_row_x*BS;

        mkqf_f8 acc[NTJ];
#pragma unroll
        for (int t = 0; t < NTJ; ++t) {
            acc[t] = mkqf_f8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        mkqf_v4i yv[NY_LP];
        float2   ysv[ND_LP];
        mkqk_blk<QT> wcur;

        auto fetch_y = [&](const int kb) __attribute__((always_inline)) {
            const int koff = kb*256 + k16;
            const int doff = kb*8 + ib_d;
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                const int r = m0_y + NY_STEP*p;
                if (r < J && (r < 16 || has_t[r >> 4])) {
                    const int e = ids_sh[r];
                    yv[p] = *(const mkqf_v4i *) (yq + int64_t(e / ydiv)*K + koff);
                }
            }
#pragma unroll
            for (int p = 0; p < ND_LP; ++p) {
                const int r = r0_d + ND_STEP*p;
                if (r < J && (r < 16 || has_t[r >> 4])) {
                    const int e = ids_sh[r];
                    if constexpr (QT < 2) {
                        ysv[p] = __half22float2(((const half2 *) ysc)[int64_t(e / ydiv)*n32 + doff]);
                    } else {
                        ysv[p] = make_float2(((const float *) ysc)[int64_t(e / ydiv)*n32 + doff], 0.0f);
                    }
                }
            }
        };
        auto store_y = [&]() __attribute__((always_inline)) {
#pragma unroll
            for (int p = 0; p < NY_LP; ++p) {
                const int r = m0_y + NY_STEP*p;
                if (r < J && (r < 16 || has_t[r >> 4])) {
                    *(mkqf_v4i *) &sh.ytile[r][k16] = yv[p];
                }
            }
#pragma unroll
            for (int p = 0; p < ND_LP; ++p) {
                const int r = r0_d + ND_STEP*p;
                if (r < J && (r < 16 || has_t[r >> 4])) {
                    ystile[ib_d][r] = ysv[p];
                }
            }
        };

        fetch_y(0);
        mkqk_load<QT>(xrow, h, wcur);

        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
            store_y();
            __syncthreads();

            if (kb + 1 < nkb) {
                fetch_y(kb + 1);
            }

            if constexpr (QT < 2) {
                half2 sdm[8];
                mkqf_q4k_scales(wcur.hd, 0, &sdm[0]);
                mkqf_q4k_scales(wcur.hd, 1, &sdm[4]);
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int g   = ib >> 1;
                    const int nib = ib & 1;
                    int a00 = (wcur.qsraw[g][0][0] >> (4*nib)) & 0x0F0F0F0F;
                    int a01 = (wcur.qsraw[g][0][1] >> (4*nib)) & 0x0F0F0F0F;
                    if constexpr (QT == 1) {
                        a00 |= ((wcur.qhraw[0][0] >> ib) & 0x01010101) << 4;
                        a01 |= ((wcur.qhraw[0][1] >> ib) & 0x01010101) << 4;
                    }
                    int a10 = (wcur.qsraw[g][1][0] >> (4*nib)) & 0x0F0F0F0F;
                    int a11 = (wcur.qsraw[g][1][1] >> (4*nib)) & 0x0F0F0F0F;
                    if constexpr (QT == 1) {
                        a10 |= ((wcur.qhraw[1][0] >> ib) & 0x01010101) << 4;
                        a11 |= ((wcur.qhraw[1][1] >> ib) & 0x01010101) << 4;
                    }
                    const mkqi_v2i A0 = {a00, a01};
                    const mkqi_v2i A1 = {a10, a11};
                    const float2 dmf = __half22float2(sdm[ib]);
#pragma unroll
                    for (int t = 0; t < NTJ; ++t) {
                        if (has_t[t]) {
                            const mkqi_v2i B0 = *(const mkqi_v2i *) &sh.ytile[16*t + l16][32*ib + 8*h];
                            const mkqi_v2i B1 = *(const mkqi_v2i *) &sh.ytile[16*t + l16][32*ib + 16 + 8*h];
                            mkqi_v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B0, true, A0, iacc, false);
                            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B1, true, A1, iacc, false);
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float2 dsB = ystile[ib][16*t + 8*h + e];
                                const float cf = float(iacc[e]);
                                acc[t][e] += dmf.x*dsB.x*cf;
                                acc[t][e] += dmf.y*dsB.y;
                            }
                        }
                    }
                }
            } else {
                const float d_f = (float) __builtin_bit_cast(_Float16, wcur.draw);
#pragma unroll
                for (int chunk = 0; chunk < 16; ++chunk) {
                    const int nn  = chunk >> 3;
                    const int rem = chunk & 7;
                    const int g   = rem >> 1;
                    const int c   = rem & 1;
                    const int off = g & 1;
                    const int nib = g >> 1;
                    const int ql0 = wcur.qlraw[nn][off][c][0];
                    const int ql1 = wcur.qlraw[nn][off][c][1];
                    const int qh0 = wcur.qhraw[nn][c][0];
                    const int qh1 = wcur.qhraw[nn][c][1];
                    const int a0 = __vsub4(((ql0 >> (4*nib)) & 0x0F0F0F0F) | (((qh0 >> (2*g)) & 0x03030303) << 4), 0x20202020);
                    const int a1 = __vsub4(((ql1 >> (4*nib)) & 0x0F0F0F0F) | (((qh1 >> (2*g)) & 0x03030303) << 4), 0x20202020);
                    const mkqi_v2i A = {a0, a1};
                    const int sb = (wcur.scraw[chunk >> 2] >> (8*(chunk & 3))) & 0xFF;
                    const float sx = (float) (int8_t) sb * d_f;
                    const int s32 = chunk >> 1;
#pragma unroll
                    for (int t = 0; t < NTJ; ++t) {
                        if (has_t[t]) {
                            const mkqi_v2i B = *(const mkqi_v2i *) &sh.ytile[16*t + l16][16*chunk + 8*h];
                            mkqi_v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, iacc, false);
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float db = ystile[s32][16*t + 8*h + e].x;
                                acc[t][e] += ((float) iacc[e] * sx) * db;
                            }
                        }
                    }
                }
            }

            if (kb + 1 < nkb) {
                mkqk_load<QT>(xrow + int64_t(kb + 1)*BS, h, wcur);
            }
        }

        __syncthreads();
        if (!is_up) {
#pragma unroll
            for (int t = 0; t < NTJ; ++t) {
                if (has_t[t]) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sh.g_sh[nslice][16*t + 8*h + e][l16] = acc[t][e];
                    }
                }
            }
        }
        __syncthreads();
        if (is_up && row0 + l16 < nrows_x) {
            const int r_out = row0 + l16;
#pragma unroll
            for (int t = 0; t < NTJ; ++t) {
                if (has_t[t]) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = 16*t + 8*h + e;
                        if (jt*J + col < col_diff) {
                            float gv = sh.g_sh[nslice][col][l16];
                            float u  = acc[t][e];
                            // A BF16 result stream rounds the gate and up matmul results to BF16 before
                            // the GLU op reads them (the unfused chain's two MUL_MAT_ID stores), then
                            // rounds the GLU product once more on store.
                            if (type_dst == GGML_TYPE_BF16) {
                                gv = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(gv));
                                u  = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(u));
                            }
                            const float r = (gv / (1.0f + expf(-gv))) * u;
                            const int64_t oidx = int64_t(ids_sh[col])*stride_col_dst + r_out;
                            if (type_dst == GGML_TYPE_BF16) ((nv_bfloat16 *) dst)[oidx] = ggml_cuda_cast<nv_bfloat16>(r);
                            else                            ((float *)       dst)[oidx] = r;
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_gate, x_up, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x,
        stride_row_x, stride_channel_x, stride_col_dst, nkb, yq, ysc, ydiv, l1_gate, l1_up, type_dst);
#endif
}

template <int QT>
static void mkqk_launch(const mkqk_args & a, const bool use_j64, cudaStream_t stream) {
    if (a.x_up != nullptr) {
        const dim3 block(32, 16, 1);
        const dim3 grid((a.nrows_x + 127) / 128, a.descriptor_blocks, 1);
        mkqk_glu_kernel<QT, 32><<<grid, block, 0, stream>>>(a.x, a.x_up, a.ids_dst, a.expert_bounds,
            a.descriptors, a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x,
            a.stride_col_dst, a.nkb, a.yq, a.ysc, a.ydiv, a.l1, a.l1_up, a.type_dst);
        return;
    }
    const dim3 block(32, 8, 1);
    const dim3 grid((a.nrows_x + 127) / 128, a.descriptor_blocks, 1);
    if (use_j64) {
        mkqk_kernel<QT, 64><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
            a.nkb, a.yq, a.ysc, a.ydiv, a.l1, a.type_dst);
    } else {
        mkqk_kernel<QT, 32><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
            a.nkb, a.yq, a.ysc, a.ydiv, a.l1, a.type_dst);
    }
}

static void mkqk_dispatch_launch(const ggml_type type, const mkqk_args & a, const bool use_j64, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q4_K: mkqk_launch<0>(a, use_j64, stream); break;
        case GGML_TYPE_Q5_K: mkqk_launch<1>(a, use_j64, stream); break;
        case GGML_TYPE_Q6_K: mkqk_launch<2>(a, use_j64, stream); break;
        default: GGML_ABORT("unsupported type in mkqk_dispatch_launch");
    }
}

static bool mkqk_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, const int n,
        const ggml_tensor * src1, const int64_t n_expert_used, const int32_t * ids_dst, const int32_t * expert_bounds, cudaStream_t stream,
        ggml_tensor * glu_dst, const bool fused_glu) {
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2];
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || src1->ne[3] != 1 ||
            src1->nb[0] != ggml_type_size(src1->type) ||
            (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 ||
            src1->data == nullptr || ((uintptr_t) src1->data & 15u) != 0u) {
        return false;
    }
    const int64_t n_experts   = src0s[0]->ne[2];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    const bool    per_token   = ne11 == 1;
    if (!per_token && ne11 != n_expert_used) {
        return false;
    }
    const bool    use_j64     = !fused_glu && mkqf_j64_enabled() && ne_get_rows > 24 * n_experts;

    const int64_t nrows_y = per_token ? ne12 : ne_get_rows;
    const int64_t n32     = ne10 >> 5;
    ggml_cuda_pool_alloc<int8_t> yq(ctx.pool(), nrows_y * ne10);
    const bool ds4 = src0s[0]->type != GGML_TYPE_Q6_K;
    const int64_t ts_src1 = ggml_type_size(src1->type);
    ggml_cuda_pool_alloc<char> yscb(ctx.pool(), nrows_y * n32 * (ds4 ? int64_t(sizeof(half2)) : int64_t(sizeof(float))));
    void * ysc = yscb.get();
    const bool contiguous_y = (per_token && src1->nb[2] == (size_t) ne10 * ts_src1) ||
                              (!per_token && ne11 == n_expert_used &&
                               src1->nb[1] == (size_t) ne10 * ts_src1 &&
                               src1->nb[2] == (size_t) ne11 * src1->nb[1]);
    if (src1->type == GGML_TYPE_BF16) {
        if (contiguous_y) {
            const int64_t total_blocks32 = nrows_y * n32;
            const int grid = int((total_blocks32 + 31) / 32);
            if (ds4) {
                mkqk_quantize_q8_1_flat_kernel<true, nv_bfloat16><<<grid, 256, 0, stream>>>(
                    (const nv_bfloat16 *) src1->data, total_blocks32, yq.get(), ysc);
            } else {
                mkqk_quantize_q8_1_flat_kernel<false, nv_bfloat16><<<grid, 256, 0, stream>>>(
                    (const nv_bfloat16 *) src1->data, total_blocks32, yq.get(), ysc);
            }
        } else {
            if (ds4) {
                mkqk_quantize_q8_1_kernel<true, nv_bfloat16><<<int(nrows_y), 256, 0, stream>>>(
                    (const nv_bfloat16 *) src1->data, int64_t(src1->nb[1] / ts_src1), int64_t(src1->nb[2] / ts_src1),
                    int(ne11), int(ne10), yq.get(), ysc);
            } else {
                mkqk_quantize_q8_1_kernel<false, nv_bfloat16><<<int(nrows_y), 256, 0, stream>>>(
                    (const nv_bfloat16 *) src1->data, int64_t(src1->nb[1] / ts_src1), int64_t(src1->nb[2] / ts_src1),
                    int(ne11), int(ne10), yq.get(), ysc);
            }
        }
    } else if (contiguous_y) {
        const int64_t total_blocks32 = nrows_y * n32;
        const int grid = int((total_blocks32 + 31) / 32);
        if (ds4) {
            mkqk_quantize_q8_1_flat_kernel<true, float><<<grid, 256, 0, stream>>>(
                (const float *) src1->data, total_blocks32, yq.get(), ysc);
        } else {
            mkqk_quantize_q8_1_flat_kernel<false, float><<<grid, 256, 0, stream>>>(
                (const float *) src1->data, total_blocks32, yq.get(), ysc);
        }
    } else {
        if (ds4) {
            mkqk_quantize_q8_1_kernel<true, float><<<int(nrows_y), 256, 0, stream>>>(
                (const float *) src1->data, int64_t(src1->nb[1] / ts_src1), int64_t(src1->nb[2] / ts_src1),
                int(ne11), int(ne10), yq.get(), ysc);
        } else {
            mkqk_quantize_q8_1_kernel<false, float><<<int(nrows_y), 256, 0, stream>>>(
                (const float *) src1->data, int64_t(src1->nb[1] / ts_src1), int64_t(src1->nb[2] / ts_src1),
                int(ne11), int(ne10), yq.get(), ysc);
        }
    }

    const int J_tile = use_j64 ? 64 : 32;
    const int max_descriptors = int((ne_get_rows + J_tile - 1) / J_tile + n_experts);
    ggml_cuda_pool_alloc<uint32_t> descriptors(ctx.pool(), max_descriptors);
    if (use_j64) {
        build_mmq_routed_descriptors<64><<<1, MMQ_ROUTED_MAX_EXPERTS, 0, stream>>>(expert_bounds, descriptors.get(), int(n_experts), max_descriptors);
    } else {
        build_mmq_routed_descriptors<32><<<1, MMQ_ROUTED_MAX_EXPERTS, 0, stream>>>(expert_bounds, descriptors.get(), int(n_experts), max_descriptors);
    }

    if (fused_glu) {
        const ggml_tensor * wg = src0s[0];
        const ggml_tensor * wu = src0s[1];
        const size_t ts = ggml_type_size(wg->type);
        mkqk_args a = {};
        a.x = (const char *) wg->data;
        a.x_up = (const char *) wu->data;
        a.ids_dst = ids_dst;
        a.expert_bounds = expert_bounds;
        a.descriptors = descriptors.get();
        a.max_descriptors = max_descriptors;
        a.descriptor_blocks = use_j64 ? max_descriptors : int((ne_get_rows + 31) / 32);
        a.dst = (void *) glu_dst->data;
        a.type_dst = glu_dst->type;
        a.nrows_x = int(wg->ne[1]);
        a.stride_row_x = int(wg->nb[1] / ts);
        a.stride_channel_x = int64_t(wg->nb[2] / ts);
        a.stride_col_dst = int(glu_dst->nb[1] / ggml_type_size(glu_dst->type));
        a.nkb = int(ne10 / 256);
        a.ydiv = int(n_expert_used);
        a.yq = yq.get();
        a.ysc = ysc;
        a.l1    = mkqf_resolve_prefill_l1(wg, ctx.device, stream);
        a.l1_up = mkqf_resolve_prefill_l1(wu, ctx.device, stream);
        mkqk_dispatch_launch(wg->type, a, use_j64, stream);
        return true;
    }

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * w = src0s[i];
        ggml_tensor * d = dsts[i];
        const size_t ts = ggml_type_size(w->type);
        mkqk_args a = {};
        a.x = (const char *) w->data;
        a.ids_dst = ids_dst;
        a.expert_bounds = expert_bounds;
        a.descriptors = descriptors.get();
        a.max_descriptors = max_descriptors;
        a.descriptor_blocks = use_j64 ? max_descriptors : int((ne_get_rows + 31) / 32);
        a.dst = (void *) d->data;
        a.type_dst = d->type;
        a.nrows_x = int(w->ne[1]);
        a.stride_row_x = int(w->nb[1] / ts);
        a.stride_channel_x = int64_t(w->nb[2] / ts);
        a.stride_col_dst = int(d->nb[1] / ggml_type_size(d->type));
        a.nkb = int(ne10 / 256);
        a.ydiv = per_token ? int(n_expert_used) : 1;
        a.yq = yq.get();
        a.ysc = ysc;
        a.l1 = mkqf_resolve_prefill_l1(w, ctx.device, stream);
        mkqk_dispatch_launch(w->type, a, use_j64, stream);
    }
    return true;
}

// the activation rows this kernel reads, as f16: row r is token r (per_token: gate / up, src1 broadcast to the experts); one rounding
static __global__ void mkqf_rows_to_f16(const float * __restrict__ src1, const int64_t s12, const int K, _Float16 * __restrict__ yh) {
    const int64_t r = blockIdx.x;
    const int k = (blockIdx.y*blockDim.x + threadIdx.x)*4;
    if (k >= K) {
        return;
    }
    const float4 v = *(const float4 *) (src1 + r*s12 + k);
    _Float16 * o = yh + r*K + k;
    o[0] = (_Float16) v.x; o[1] = (_Float16) v.y; o[2] = (_Float16) v.z; o[3] = (_Float16) v.w;
}

// Flat coalesced F32 -> F16 pre-pass for contiguous per-(token,slot) down activations (8 elements/thread).
static __global__ void mkqf_flat_to_f16(const float * __restrict__ src, const int64_t n_elem, _Float16 * __restrict__ dst) {
    const int64_t idx = (int64_t(blockIdx.x)*blockDim.x + threadIdx.x)*8;
    if (idx + 8 > n_elem) {
        return;
    }
    const float4 v0 = *(const float4 *) (src + idx + 0);
    const float4 v1 = *(const float4 *) (src + idx + 4);
    *(mkqf_h8 *) (dst + idx) = (mkqf_h8) {
        (_Float16) v0.x, (_Float16) v0.y, (_Float16) v0.z, (_Float16) v0.w,
        (_Float16) v1.x, (_Float16) v1.y, (_Float16) v1.z, (_Float16) v1.w
    };
}

static size_t mkqf_walign(const ggml_type t) {
    // Q4_K (144 B) and Q5_K (176 B) loaders dereference 16-byte `const int4 *`;
    // Q6_K, Q5_0, Q8_0, and all IQ/Q2_0 loaders use `__builtin_assume_aligned(b, 2)`.
    return (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) ? 16u : 2u;
}

static bool mkqf_weight_aligned(const ggml_tensor * w) {
    const size_t wa = mkqf_walign(w->type);
    const size_t ts = ggml_type_size(w->type);
    if (w->data != nullptr && ((uintptr_t) w->data & (wa - 1u)) != 0u) {
        return false;
    }
    return (w->nb[1] & (wa - 1u)) == 0u && (w->nb[2] & (wa - 1u)) == 0u &&
           (w->nb[1] % ts) == 0u && (w->nb[2] % ts) == 0u;
}

static bool mkqf_glu_shape_ok(const ggml_tensor * const * src0s, const ggml_tensor * src1, const int64_t n_expert_used,
        const ggml_tensor * glu_dst) {
    if (glu_dst == nullptr || !ggml_cuda_moe_kq_f16_glu_enabled()) {
        return false;
    }
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1];
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || src1->ne[3] != 1 || ne11 != 1 ||
            src1->nb[0] != ggml_type_size(src1->type) || (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 ||
            (src1->data != nullptr && ((uintptr_t) src1->data & 15u) != 0u)) {
        return false;
    }
    const int64_t n_experts = src0s[0]->ne[2];
    if (!mmq_rdna3_5_id_n_experts_ok(n_experts)) {
        return false;
    }
    const ggml_tensor * wg = src0s[0];
    const ggml_tensor * wu = src0s[1];
    const int64_t k_align = mkqf_type_uses_128(wg->type) ? 128 : 256;
    if (!ggml_cuda_moe_kq_f16_type_ok(wg->type) || ne10 % k_align != 0 ||
            wg->type != wu->type || wg->ne[0] != ne10 || wg->ne[3] != 1 ||
            !ggml_are_same_shape(wg, wu) || !ggml_are_same_stride(wg, wu) ||
            !mkqf_weight_aligned(wg) || !mkqf_weight_aligned(wu)) {
        return false;
    }
    if ((glu_dst->type != GGML_TYPE_F32 && glu_dst->type != GGML_TYPE_BF16) ||
            glu_dst->nb[0] != ggml_type_size(glu_dst->type) ||
            glu_dst->nb[2] != n_expert_used * glu_dst->nb[1] ||
            (glu_dst->data != nullptr && ((uintptr_t) glu_dst->data & 15u) != 0u)) {
        return false;
    }
    return true;
}

bool ggml_cuda_moe_kq_f16_glu_ok(const ggml_tensor * const * src0s, const ggml_tensor * src1, const int64_t n_expert_used,
        const ggml_tensor * glu_dst, const bool eligible) {
    return eligible && mkqf_glu_shape_ok(src0s, src1, n_expert_used, glu_dst);
}

static bool mkqf_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, const int n,
        const ggml_tensor * src1, const int64_t n_expert_used, const int32_t * ids_dst, const int32_t * expert_bounds, cudaStream_t stream,
        ggml_tensor * glu_dst) {
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2];
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || src1->ne[3] != 1 ||
            src1->nb[0] != ggml_type_size(src1->type) ||
            (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 ||
            src1->data == nullptr || ((uintptr_t) src1->data & 15u) != 0u) {
        return false;
    }
    const int64_t n_experts = src0s[0]->ne[2];
    if (!mmq_rdna3_5_id_n_experts_ok(n_experts)) {
        return false;
    }
    const bool fused_glu = n == 2 && glu_dst != nullptr;
    if (fused_glu) {
        if (!mkqf_glu_shape_ok(src0s, src1, n_expert_used, glu_dst) ||
                src0s[0]->data == nullptr || src0s[1]->data == nullptr || glu_dst->data == nullptr) {
            return false;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const ggml_tensor * w = src0s[i];
            const ggml_tensor * d = dsts[i];
            const int64_t k_align = mkqf_type_uses_128(w->type) ? 128 : 256;
            if (!ggml_cuda_moe_kq_f16_type_ok(w->type) || ne10 % k_align != 0 || w->ne[0] != ne10 ||
                    w->ne[2] != n_experts || w->ne[3] != 1 || d->nb[2] != n_expert_used*d->nb[1] ||
                    (d->type != GGML_TYPE_F32 && d->type != GGML_TYPE_BF16) ||
                    d->nb[0] != ggml_type_size(d->type) ||
                    w->data == nullptr || !mkqf_weight_aligned(w) ||
                    d->data == nullptr || ((uintptr_t) d->data & 15u) != 0u) {
                return false;
            }
        }
    }
    const int64_t ne_get_rows = ne12*n_expert_used;
    {
        bool any_i8 = false, all_i8 = true;
        for (int i = 0; i < n; ++i) {
            const bool u = mkqi_use_for_type(src0s[i]->type);
            any_i8 = any_i8 || u;
            all_i8 = all_i8 && u;
        }
        if (any_i8) {
            if (!all_i8) {
                return false;
            }
            // the exact IQ/Q5_0/Q8_0 kernels are F32-stream only so far; a BF16 stream keeps stock MMQ
            if (src1->type != GGML_TYPE_F32) {
                return false;
            }
            if (!fused_glu) {
                for (int i = 0; i < n; ++i) {
                    if (dsts[i]->type != GGML_TYPE_F32) {
                        return false;
                    }
                }
            } else if (glu_dst->type != GGML_TYPE_F32) {
                return false;
            }
            return mkqi_mul_mat_id(ctx, src0s, dsts, n, src1, n_expert_used, ids_dst, expert_bounds, stream, glu_dst, fused_glu);
        }
    }
    {
        bool any_k = false, all_k = true, all_q45 = true, all_q6 = true;
        for (int i = 0; i < n; ++i) {
            const bool k = mkqk_use_for_type(src0s[i]->type);
            any_k = any_k || k;
            all_k = all_k && k;
            if (k) {
                if (src0s[i]->type == GGML_TYPE_Q6_K) {
                    all_q45 = false;
                } else {
                    all_q6 = false;
                }
            }
        }
        if (any_k) {
            if (!all_k || !(all_q45 || all_q6)) {
                return false;
            }
            if (!fused_glu) {
                for (int i = 0; i < n; ++i) {
                    if (dsts[i]->type != GGML_TYPE_F32 && dsts[i]->type != GGML_TYPE_BF16) {
                        return false;
                    }
                }
            } else if (glu_dst->type != GGML_TYPE_F32 && glu_dst->type != GGML_TYPE_BF16) {
                return false;
            }
            return mkqk_mul_mat_id(ctx, src0s, dsts, n, src1, n_expert_used, ids_dst, expert_bounds, stream, glu_dst, fused_glu);
        }
    }
    // the opt-in f16 arms below read F32 activations
    if (src1->type != GGML_TYPE_F32) {
        return false;
    }
    bool use_j64 = false;
    if (mkqf_j64_enabled() && ne_get_rows > 24 * n_experts) {
        if (fused_glu) {
            if (mkqf_type_is_iq256(src0s[0]->type)) {
                use_j64 = true;
            }
        } else {
            bool all_iq128 = true;
            for (int i = 0; i < n; ++i) {
                if (!mkqf_type_uses_128(src0s[i]->type)) {
                    all_iq128 = false;
                    break;
                }
            }
            if (all_iq128) {
                use_j64 = true;
            }
        }
    }
    // gate / up (src1 one row per token, broadcast to the experts): f16 pre-pass, ydiv = n_expert_used.
    // down (one row per (token, slot)): when contiguous and J=64, pre-convert once to f16 (ydiv = 1) so each N-block reads
    // half the activation bytes instead of re-reading and re-converting F32 N_blocks times.
    const bool per_token = ne11 == 1;
    const bool down_f16_pre = !per_token && use_j64 && ne11 == n_expert_used &&
                              src1->nb[1] == (size_t) ne10 * sizeof(float) &&
                              src1->nb[2] == (size_t) ne11 * src1->nb[1];
    ggml_cuda_pool_alloc<_Float16> yh(ctx.pool());
    if (per_token) {
        yh.alloc(ne12*ne10);
        const dim3 grid(ne12, (ne10/4 + 63) / 64, 1);
        mkqf_rows_to_f16<<<grid, 64, 0, stream>>>((const float *) src1->data, src1->nb[2] / sizeof(float), int(ne10), yh.get());
    } else if (down_f16_pre) {
        const int64_t n_elem = ne_get_rows * ne10;
        yh.alloc(n_elem);
        mkqf_flat_to_f16<<<int((n_elem/8 + 255) / 256), 256, 0, stream>>>((const float *) src1->data, n_elem, yh.get());
    }
    const int J_tile = use_j64 ? 64 : 32;
    const int max_descriptors = int((ne_get_rows + J_tile - 1) / J_tile + n_experts);
    ggml_cuda_pool_alloc<uint32_t> descriptors(ctx.pool(), max_descriptors);
    if (use_j64) {
        build_mmq_routed_descriptors<64><<<1, MMQ_ROUTED_MAX_EXPERTS, 0, stream>>>(expert_bounds, descriptors.get(), int(n_experts), max_descriptors);
    } else {
        build_mmq_routed_descriptors<32><<<1, MMQ_ROUTED_MAX_EXPERTS, 0, stream>>>(expert_bounds, descriptors.get(), int(n_experts), max_descriptors);
    }

    if (fused_glu) {
        const ggml_tensor * wg = src0s[0];
        const ggml_tensor * wu = src0s[1];
        const size_t ts = ggml_type_size(wg->type);
        const int k_step = mkqf_type_uses_128(wg->type) ? 128 : 256;
        mkqf_args a = {};
        a.x = (const char *) wg->data;
        a.x_up = (const char *) wu->data;
        a.ids_dst = ids_dst;
        a.expert_bounds = expert_bounds;
        a.descriptors = descriptors.get();
        a.max_descriptors = max_descriptors;
        a.descriptor_blocks = use_j64 ? max_descriptors : int((ne_get_rows + 31) / 32);
        a.dst = (float *) glu_dst->data;
        a.nrows_x = int(wg->ne[1]);
        a.stride_row_x = int(wg->nb[1] / ts);
        a.stride_channel_x = int64_t(wg->nb[2] / ts);
        a.stride_col_dst = int(glu_dst->nb[1] / sizeof(float));
        a.nkb = int(ne10 / k_step);
        a.ydiv = int(n_expert_used);
        a.yh = yh.get();
        a.l1    = mkqf_resolve_prefill_l1(wg, ctx.device, stream);
        a.l1_up = mkqf_resolve_prefill_l1(wu, ctx.device, stream);
        mkqf_dispatch_launch(wg->type, a, use_j64, stream);
        return true;
    }

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * w = src0s[i];
        ggml_tensor * d = dsts[i];
        const size_t ts = ggml_type_size(w->type);
        const int k_step = mkqf_type_uses_128(w->type) ? 128 : 256;
        mkqf_args a = {};
        a.x = (const char *) w->data;
        a.ids_dst = ids_dst;
        a.expert_bounds = expert_bounds;
        a.descriptors = descriptors.get();
        a.max_descriptors = max_descriptors;
        a.descriptor_blocks = use_j64 ? max_descriptors : int((ne_get_rows + 31) / 32);
        a.dst = (float *) d->data;
        a.nrows_x = int(w->ne[1]);
        a.stride_row_x = int(w->nb[1] / ts);
        a.stride_channel_x = int64_t(w->nb[2] / ts);
        a.stride_col_dst = int(d->nb[1] / sizeof(float));
        a.nkb = int(ne10 / k_step);
        a.ydiv = down_f16_pre ? 1 : int(n_expert_used);
        if (per_token || down_f16_pre) {
            a.yh = yh.get();
        } else {
            a.yf32 = (const float *) src1->data;
            a.ys11 = int64_t(src1->nb[1] / sizeof(float));
            a.ys12 = int64_t(src1->nb[2] / sizeof(float));
            a.yne11 = int(ne11);
        }
        a.l1 = mkqf_resolve_prefill_l1(w, ctx.device, stream);
        mkqf_dispatch_launch(w->type, a, use_j64, stream);
    }
    return true;
}

bool ggml_cuda_moe_kq_f16_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, const int n,
        const ggml_tensor * src1, const int64_t n_expert_used, const int32_t * ids_dst, const int32_t * expert_bounds, const bool eligible,
        cudaStream_t stream, ggml_tensor * glu_dst) {
    if (ggml_cuda_moe_kq_f16_mode() != 1 && !ggml_cuda_moe_kq_f16_iq_enabled() && !ggml_cuda_moe_kq_i8_iq_enabled() &&
            !ggml_cuda_moe_kq_i8_k_enabled() && !ggml_cuda_moe_kq_i8_q50_q80_enabled()) {
        return false;
    }
    const bool took = eligible && mkqf_mul_mat_id(ctx, src0s, dsts, n, src1, n_expert_used, ids_dst, expert_bounds, stream, glu_dst);
    ctx.moe_kq_census[took ? 5 : 6]++;
    if (took && glu_dst != nullptr) {
        // [7]: the triple fusion {MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU} really ran, and the graph skipped the GLU node.  A
        // bit-identical kernel is invisible to a text arm, so this counter is the only oracle that says the fusion fired
        // (AGENTS.md: "the census is the oracle, not the text").
        ctx.moe_kq_census[7]++;
    }
    return took;
}

#else // !defined(GGML_USE_HIP)

// A CUDA/nvcc pass of a hybrid tree (or any non-HIP backend) reaches none of the above: the f16 kernel is AMD-only and opt-in, so
// the host API declines and every routed-expert MMQ launch keeps its q8_1 quantize and the MMQ kernel.
int ggml_cuda_moe_kq_f16_mode() {
    return 0;
}

bool ggml_cuda_moe_kq_f16_iq_enabled() {
    return false;
}

bool ggml_cuda_moe_kq_f16_type_ok(const ggml_type type) {
    GGML_UNUSED(type);
    return false;
}

bool ggml_cuda_moe_kq_f16_glu_enabled() {
    return false;
}

bool ggml_cuda_moe_kq_f16_glu_ok(const ggml_tensor * const * src0s, const ggml_tensor * src1, const int64_t n_expert_used,
        const ggml_tensor * glu_dst, const bool eligible) {
    GGML_UNUSED_VARS(src0s, src1, n_expert_used, glu_dst, eligible);
    return false;
}

bool ggml_cuda_moe_kq_f16_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, const int n,
        const ggml_tensor * src1, const int64_t n_expert_used, const int32_t * ids_dst, const int32_t * expert_bounds, const bool eligible,
        cudaStream_t stream, ggml_tensor * glu_dst) {
    GGML_UNUSED_VARS(ctx, src0s, dsts, n, src1, n_expert_used, ids_dst, expert_bounds, eligible, stream, glu_dst);
    return false;
}

#endif // defined(GGML_USE_HIP)

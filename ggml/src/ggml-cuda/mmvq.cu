#include "q4k-strips.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "mmvq-wmma.cuh"        // the verify-band WMMA iu8 family (block 07, opt-in: --wmma-verify)
#include "graph.cuh"            // ggml_cuda_stream_context is defined there (the concurrent-region guard)
#include "gdn-conv.cuh"        // the ksplit body's GDN epilogue chain (block 10)
#include "mmq-few.cuh"          // ggml_cuda_should_use_mmq_few (upstream #32065's early-out)
#include "moe-expert-cache.h"   // Phase 1b: moe_cache_enabled/moe_cache_get_cold (the UVA cold seam)
#include "mmvf.cuh"
#include "mmb.cuh"
#include "fwht.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "ggml-cuda-try-fuse.cuh"
#include "ggml-moe-weighted-reduction.h"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "ssm-gate-beta-q8.cuh"   // the Q8_0 merged gate / beta row, shared with the GDN conv launch
#include "topk-moe-dev.cuh"       // the router + topk body of the shexp-down co-launch

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>

// A product and a sum that must each ROUND on their own, i.e. that must not be contracted into an fma.
// HIP clang's default is -ffp-contract=fast-honor-pragmas, so a plain `a*b + c` becomes v_fmac_f32, and
// `__fmul_rn` is NOT a fix: HIP lowers it to a plain op and contracts that too (GREEDY-PURITY.md §102.2).
// An epilogue that stands in for two graph nodes (a MUL and an ADD, as the shared-expert output chain does)
// therefore pins its rounding here, the same way ple_mul_rn / gm_mul_rn / hc_mul_rn do in their own files.
// On a non-AMD backend __fmul_rn/__fadd_rn are the exact form (nvcc never contracts them, and clang-CUDA's
// plain `fast` ignores the pragma, so this keeps CUDA's arithmetic as it was).
#if defined(__HIP_PLATFORM_AMD__)
static __device__ __forceinline__ float mmvq_mul_rn(const float a, const float b) {
    float result;
    asm("v_mul_f32_e32 %0, %1, %2" : "=v"(result) : "v"(a), "v"(b));
    return result;
}

static __device__ __forceinline__ float mmvq_add_rn(const float a, const float b) {
    float result;
    asm("v_add_f32_e32 %0, %1, %2" : "=v"(result) : "v"(a), "v"(b));
    return result;
}
#else
static __device__ __forceinline__ float mmvq_mul_rn(const float a, const float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ float mmvq_add_rn(const float a, const float b) { return __fadd_rn(a, b); }
#endif

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

#include "mmvq-vecdot.cuh"
#include "mmvq-moe.cuh"


#include "mmvq-rdna.cuh"
#include "common-rdna-host.cuh"

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_NAVI21;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

// VDR of the dense mmvq kernels.  get_vec_dot_q_cuda() picks vec_dot_q4_K_q8_1_vdr4_dense for dense Q4_K on RDNA3_0,
// and on RDNA4 when built with GGML_HIP_RDNA4_Q4K_DENSE_VDR4 (device side, by arch macro); the host's K-split
// arithmetic must use the same VDR, so both sides read it here.  Q5_K mirrors it (vec_dot_q5_K_q8_1_vdr4_dense,
// GGML_HIP_RDNA4_Q5K_DENSE_VDR4): the same dense 32-element form, and the same caveat -- it is a K partition, so
// greedy text changes once on the arch that takes it while W = 1..N stay bit-identical.  Its RDNA3_0 escape is
// GGML_HIP_RDNA3_Q5K_DENSE_VDR2 (GitHub issue #403).
template <bool q4_0_vdr4 = true>
static constexpr __host__ __device__ int get_vdr_mmvq_dense(ggml_type type, mmvq_parameter_table_id table_id) {
#if defined(GGML_HIP_RDNA4_Q4K_DENSE_VDR4)
    const bool q4k_dense_vdr4 = table_id == MMVQ_PARAMETERS_RDNA3_0 || table_id == MMVQ_PARAMETERS_RDNA4;
#else
    const bool q4k_dense_vdr4 = table_id == MMVQ_PARAMETERS_RDNA3_0;
#endif
#if defined(GGML_HIP_RDNA4_Q5K_DENSE_VDR4)
    const bool q5k_dense_vdr4 = table_id == MMVQ_PARAMETERS_RDNA3_0 || table_id == MMVQ_PARAMETERS_RDNA4;
#elif defined(GGML_HIP_RDNA3_Q5K_DENSE_VDR2)
    // -DGGML_HIP_RDNA3_Q5K_DENSE_VDR2: the pre-r368 16-element dense Q5_K form on RDNA3_0 (issue #403).  Must match
    // the GGML_CUDA_Q5K_DENSE_VDR4 gate in vecdotq.cuh, or the host K-split and the device kernel disagree.
    const bool q5k_dense_vdr4 = false;
#else
    const bool q5k_dense_vdr4 = table_id == MMVQ_PARAMETERS_RDNA3_0;
#endif
    if (q4k_dense_vdr4 && type == GGML_TYPE_Q4_K) {
        return VDR_Q4_K_Q8_1_MMVQ_RDNA3_0;
    }
    if (q5k_dense_vdr4 && type == GGML_TYPE_Q5_K) {
        return VDR_Q5_K_Q8_1_MMVQ_RDNA3_0;
    }
#if defined(GGML_HIP_RDNA4_Q6K_DENSE_VDR4) && !defined(GGML_HIP_Q6K_DENSE_VDR1)
    // must match GGML_CUDA_Q6K_DENSE_VDR4 / vec_dot_q6_K_q8_1_vdr4_dense in vecdotq.cuh (RDNA4 only)
    if (table_id == MMVQ_PARAMETERS_RDNA4 && type == GGML_TYPE_Q6_K) {
        return VDR_Q6_K_Q8_1_MMVQ_DENSE4;
    }
#endif
    return get_vdr_mmvq<q4_0_vdr4>(type);
}


// Dense RDNA4 Q4_0 VDR-4 family switch: default on, GGML_CUDA_Q4_0_VDR4=0 restores stock VDR-2.
// The host pass has no arch macro (RDNA4 is defined in the device pass by vendors/hip.h), so this
// selection is plain runtime host code: on a non-RDNA4 device pass both template variants resolve to
// stock VDR-2, while on RDNA4 the device selector honours q4_0_vdr4.
static bool ggml_cuda_q4_0_vdr4_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_Q4_0_VDR4"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 7;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// rdna-boosts: floor the per-type mmvq cap at the decode/verify band.
//
// The caps above are a throughput heuristic for the generic MUL_MAT_ID mmvq-vs-MMQ choice, but
// they subdivide the decode/verify band (ncols_dst <= MMVQ_MAX_BATCH_SIZE).  Greedy MTP requires a
// 1-token decode and an (n_draft + 1)-token speculative verify batch of the same MoE matmul to be
// bit-identical, and MUL_MAT_ID mmvq (mul_mat_vec_q_moe, one warp per token) and MMQ reduce in
// different orders, so no cap may split the band.  The cap still applies above the band.
//
// The extended (16-wide) band is an RDNA4 win only.  On RDNA3_5 (gfx1151) the gfx1151-tuned
// routed-compact MMQ (mmq_rdna3_5_id_get_J) beats the one-warp-per-token MoE MMVQ kernel for
// n_tokens 9..16 on every routed type measured (Q3_K/Q4_K/Q4_1/Q5_K/IQ4_NL/IQ4_XS, -2..-8 % at
// B = 9..12).  On RDNA3_0 (gfx1100) the extended band is not merely untuned but incorrect:
// test-backend-ops -o MUL_MAT_ID fails 23/929 cases (all n_tokens = 16, every routed type, any
// weight K) on gfx1100 with the band on, and passes 929/929 once it is floored back to 8.  Both
// RDNA3 parts therefore keep the pre-extension 8-wide band and routed MoE returns to MMQ above it;
// `floor_band` carries the arch decision at the call site.
static constexpr __host__ __device__ int mmvq_mmid_max_batch_band(int cap, int floor_band) {
    return cap > floor_band ? cap : floor_band;
}

// Host function: returns the max batch size for the current arch+type at runtime.
static int get_mmvq_mmid_max_batch_impl(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_rdna4(type), MMVQ_MOE_MAX_BATCH_SIZE);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            // gfx1100 (RDNA3_0) and gfx1151 (RDNA3_5): the routed-expert 16-wide band is not used.
            const int floor_band = MMVQ_MAX_BATCH_SIZE;
            return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_rdna3(type), floor_band);
        }
        if (GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_rdna3(type), MMVQ_MAX_BATCH_SIZE);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_rdna1_rdna2(type), MMVQ_MOE_MAX_BATCH_SIZE);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_cdna(type), MMVQ_MOE_MAX_BATCH_SIZE);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_gcn(type), MMVQ_MOE_MAX_BATCH_SIZE);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

// Kill-switch for the extended routed-expert band (bisect / A-B only; the extended band is the
// default).  Setting it clamps every MUL_MAT_ID mmvq cap back to the dense MMVQ band, i.e. the
// pre-extension behaviour (routed MoE falls back to MMQ above 8 columns).
int ggml_cuda_mmvq_get_mmid_max_batch(ggml_type type, int cc) {
    const int cap = get_mmvq_mmid_max_batch_impl(type, cc);
    static const bool legacy_band = getenv("GGML_CUDA_DISABLE_MMVQ_MOE_BAND") != nullptr;
    return (legacy_band && cap > MMVQ_MAX_BATCH_SIZE) ? MMVQ_MAX_BATCH_SIZE : cap;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type) || type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0 || type == GGML_TYPE_Q4_K_STRIPS) {
        return false; // TQ1_0 / TQ2_0: tq.cu, Q4_K_STRIPS: q4k-strips.cu
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        // rdna-boosts: gfx1151 (Radeon 8060S) takes the FULL dense band, for every type.  Upstream's row
        // here (c7518dbec, PR #32308 -- "tuned on Radeon 8060S") narrowed Q8_0 to n <= 6, a throughput
        // tuning taken without a purity check.  A cap below MMVQ_MAX_BATCH_SIZE splits the matmul FAMILY
        // INSIDE the decode/verify band: W = 1..6 then run mul_mat_vec_q and W = 7..8 run mul_mat_q, whose
        // K-split accumulation orders differ, so row 0's own logits move with the batch width -- 1.011
        // maxdiff at P=1024 on Qwen3.5-4B Q8_0 (`test-logits-width-probe RS=0`), on every Q8_0 model and
        // on no other arch (gfx1201/gfx1100 have no such row and read 0 at every width).  That breaks
        // GREEDY-PURITY.md invariant 1 at the BASE configuration: a speculator's 7-8-token verify batch
        // cannot reproduce plain decode's text (`plain != draft-mtp n_max 7`), and
        // `test-recurrent-state-depth` Phase A failed from n_rs_seq = 6 instead of 8.
        // The band is a purity contract, not a tuning surface (GREEDY-PURITY.md section 118, INVARIANTS r419):
        // a Q8_0 win at 7..8 columns belongs in a band-UNIFORM knob (nwarps or rows-per-block, a row-block
        // decomposition), never in where the family boundary falls.
        return ne11 <= MMVQ_MAX_BATCH_SIZE;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_rdna4(type), MMVQ_MOE_MAX_BATCH_SIZE);
#elif defined(RDNA3_5)
    return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_rdna3(type), MMVQ_MAX_BATCH_SIZE);
#elif defined(RDNA3)
    return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_rdna3(type), MMVQ_MAX_BATCH_SIZE);
#elif defined(RDNA4_M)
    return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_rdna3(type));
#elif defined(RDNA2) || defined(RDNA1)
    return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_rdna1_rdna2(type), MMVQ_MOE_MAX_BATCH_SIZE);
#elif defined(CDNA)
    return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_cdna(type), MMVQ_MOE_MAX_BATCH_SIZE);
#elif defined(GCN)
    return mmvq_mmid_max_batch_band(get_mmvq_mmid_max_batch_gcn(type), MMVQ_MOE_MAX_BATCH_SIZE);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false, bool small_m = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token
        // (upstream #25479).  No RDNA table reaches this branch.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    // Delivery RDNA band-uniform policy; 0 = not ours (fall through to upstream logic).
    const int rdna_nwarps = mmvq_rdna_nwarps(type, ncols_dst, table_id, small_m);
    if (rdna_nwarps > 0) {
        return rdna_nwarps;
    }

    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    // Navi21 (V620, from llama-navi21-furnace): upstream had no RDNA2 entry, so every dispatch ran as one wave32
    // workgroup. ncols_dst == 1 wants 4 waves to keep enough loads in flight; the verify shapes carry ncols_dst
    // accumulators per wave, so wider blocks stop paying (V620, Qwen3.8-27B: 2..4 at 2 waves +6.3%, 5..8 at 1 wave
    // with 4 rows per block +7.6%)
    if (table_id == MMVQ_PARAMETERS_NAVI21) {
        if (ncols_dst == 1) {
            return 4;
        }
        if (ncols_dst <= 4) {
            return 2;
        }
        return 1;
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    // Navi21 (V620, from llama-navi21-furnace): upstream had no RDNA2 entry, so every dispatch ran as one wave32
    // workgroup. ncols_dst == 1 wants 4 waves to keep enough loads in flight; the verify shapes carry ncols_dst
    // accumulators per wave, so wider blocks stop paying (V620, Qwen3.8-27B: 2..4 at 2 waves +6.3%, 5..8 at 1 wave
    // with 4 rows per block +7.6%)
    if (table_id == MMVQ_PARAMETERS_NAVI21) {
        switch (ncols_dst) {
            case 1:
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
                return 2;
            // 5..8 (block-drafter verify): 4 rows amortise the 8 y-columns each wave holds; 8 rows regress
            case 5:
            case 6:
            case 7:
            case 8:
                return 4;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// gfx1100 (RDNA3_0) Q8_0 verify-width row-block fallback floor: 256 blocks (two-row blocks apply from 512 rows;
// every other type keeps the shared GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS floor).  See mmvq-rdna-params.cuh.
#ifndef GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS
#define GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS 256
#endif
#include "mmvq-rdna-params.cuh"

// GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB=0: disable the RDNA3_5 verify-width multi-row row-block rule
// (mmvq-rdna-params.cuh) and restore one row per block for those launches.  Read on the host only:
// the device body takes rows_per_block as its kernel template argument, so the host launcher must
// pass 1 when the rule is off (getenv() cannot run in device code).  RDNA4 / RDNA3_0 are untouched.
static bool ggml_mmvq_rdna35_verify_rpb_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// Host-side rows-per-block policy: the pure constexpr rule plus the RDNA3_5 verify-band kill switch.
static int calc_rows_per_block_weight_host(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k, int nwarps) {
    if (table_id == MMVQ_PARAMETERS_RDNA3_5 && !ggml_mmvq_rdna35_verify_rpb_enabled()) {
        return 1;
    }
    return calc_rows_per_block_weight(type, ncols_dst, table_id, small_k, nwarps);
}

// The weights and outputs of MUL_MATs on one src1; matrix m owns the row blocks [m > 0 ? block_end[m - 1] : 0, block_end[m]).
struct mmvq_group_args {
    const void * x[MMVQ_MAX_GROUP_SIZE];
    float      * dst[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_row_x[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_col_dst[MMVQ_MAX_GROUP_SIZE]; // The row count dst->ne[0], also the column stride as dst is contiguous.
    uint32_t     block_end[MMVQ_MAX_GROUP_SIZE];
    int          n;
};

// The group args from the parameter pack of a group mul_mat_vec_q.
static __device__ __forceinline__ const mmvq_group_args & mmvq_group(const mmvq_group_args & group) {
    return group;
}

// The type of dst is a runtime value upstream; the delivery kernel is F32 dst only (ggml_cuda_mul_mat_vec_q asserts it).
// For a group launch, group holds the mmvq_group_args (one weight type, 2D src1, F32 dst, no fusion, ids, channels or samples), otherwise it is empty.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, int rows_per_block = 0, bool q4_0_vdr4 = true, typename... group_t>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const uint32_t ncols_x, uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const ggml_type type_dst, group_t... group) {
    constexpr bool is_group = sizeof...(group_t) > 0;
    static_assert(sizeof...(group_t) <= 1 && !(is_group && has_fusion), "MMVQ groups take one mmvq_group_args and no fusion");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)
    // groups only run with Volta+ device code other than cc 12.1 (ggml_cuda_mul_mat_vec_q_group_supported), so the other archs get a stub
    if constexpr (is_group) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst_v = dst_ptr;
    ggml_type       dst_type_eff = type_dst;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq_dense<q4_0_vdr4>(type, get_device_table_id());
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block_override(rows_per_block, type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda<q4_0_vdr4>(type);

    // in a group, find this block's matrix m, its first block and its row stride
    uint32_t block0 = 0;
    [[maybe_unused]] uint32_t group_stride_row_x = 0;
    if constexpr (is_group) {
        const mmvq_group_args & args = mmvq_group(group...);
        int m = 0;
        while (m < args.n - 1 && blockIdx.x >= args.block_end[m]) {
            ++m;
        }
        block0             = m > 0 ? args.block_end[m - 1] : 0;
        vx                 = args.x[m];
        dst_v              = args.dst[m];
        dst_type_eff       = GGML_TYPE_F32;
        stride_col_dst     = args.stride_col_dst[m];
        nrows_dst          = args.stride_col_dst[m];
        group_stride_row_x = args.stride_row_x[m];
        ids                = nullptr; // groups have no ids, so the ids branch below compiles out
    }

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*(blockIdx.x - block0);
    const     int blocks_per_row_x = ncols_x / qk;

    // rows past the end of a group matrix read its last row, their results are not written
    int row_offset[rows_per_cuda_block];
    if constexpr (is_group) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            row_offset[i] = min(row0 + i, int(stride_col_dst) - 1) * int(group_stride_row_x);
        }
    }

    const uint32_t channel_dst = blockIdx.y;

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t idx = int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst + row0 + threadIdx.x;
                if (dst_type_eff == GGML_TYPE_BF16) ((nv_bfloat16 *) dst_v)[idx] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                else                              ((float *)       dst_v)[idx] = 0.0f;
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }
    // zero in a group, so the compiler drops the src1 channel term and the sample terms
    if constexpr (is_group) {
        channel_y  = 0;
        sample_dst = 0;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    bool use_dst_gate = false;
    bool use_conv_input = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const void * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    [[maybe_unused]] const void * dst_gate = nullptr;
    [[maybe_unused]] float * conv_input = nullptr;
    [[maybe_unused]] const float * conv_states = nullptr;
    [[maybe_unused]] int conv_kernel_size = 0;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        use_dst_gate  = fusion.dst_gate != nullptr && use_gate;
        if (use_dst_gate) {
            dst_gate = fusion.dst_gate;
        }
        use_conv_input = fusion.conv_input != nullptr && fusion.conv_states != nullptr;
        if (use_conv_input) {
            conv_input       = (float *) fusion.conv_input;
            conv_states      = (const float *) fusion.conv_states;
            conv_kernel_size = fusion.conv_kernel_size;
        }
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
        // Per-token scale (MoE down x topk weights). Indexed by channel_dst.
        if (fusion.x_scale_channel_dst) {
            use_scale = true;
            x_scale   = (const float *) fusion.x_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                const int64_t bias_base = int64_t(sample_dst) * stride_sample_dst +
                                          int64_t(channel_bias) * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = ggml_cuda_load_f32(x_bias, fusion.x_bias_type,
                        bias_base + int64_t(j) * stride_col_dst + threadIdx.x);
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_scale) {
                x_scales = fusion.x_scale_channel_dst ? x_scale[channel_dst] : x_scale[ids ? channel_x : 0];
            }
            if (use_gate_scale) {
                gate_scales = gate_scale[ids ? channel_x : 0];
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    // split (token, row, kblock) items across the thread groups: the plain K-split
    // loop leaves most groups idle on short-K decode GEMMs (MoE down K=512, router
    // K=2048, qkv K=8192), wasting ~3/4 of the issue slots on RDNA4
    const int n_items  = ncols_dst * rows_per_cuda_block * blocks_per_row_x;
    const int n_groups = nwarps * warp_size / (qi/vdr);
    const int blocks_per_iter = vdr * nwarps * warp_size / qi;
    const int kqs      = vdr * (tid % (qi/vdr)); // x block quant index when casting the quants to int
    for (int it = tid / (qi/vdr); it < n_items; it += n_groups) {
        const int j   = it / (rows_per_cuda_block * blocks_per_row_x);
        const int rem = it % (rows_per_cuda_block * blocks_per_row_x);
        const int i   = rem / blocks_per_row_x;
        const int kbx = rem % blocks_per_row_x;

        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

        tmp[j][i] += vec_dot_q_cuda(
            vx, &y[j*stride_col_y + kby], (is_group ? row_offset[i] : kbx_offset + i*stride_row_x) + kbx, kqs);
        if constexpr (has_fusion && !small_k) {
            if (use_gate) {
                tmp_gate[j][i] += vec_dot_q_cuda(
                    vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    // cross-warp combine: each warp reduces its own lanes first (deterministic
    // tree), then one value per warp is summed serially by warp 0. The shared
    // footprint no longer scales with ncols_dst x rows_per_block, which lets the
    // short-K rows_per_block override fill the thread groups at any batch size.
    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block];

    {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                // upstream ec3dac264: row 0's sum is consumed by lane 0 only, rows > 0 by their own lane
                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }
                if (threadIdx.y > 0) {
                    // one write per warp (upstream ec3dac264's rule, as in mmvf.cu): with a lane-0-only
                    // reduction the other lanes' values are not the sum, and an unguarded write would
                    // race a different value into the same slot
                    if (threadIdx.x % warp_size == 0) {
                        tmp_shared[threadIdx.y-1][j][i] = tmp[j][i];
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_shared_gate[threadIdx.y-1][j][i] = tmp_gate[j][i];
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t dst_offset = int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst + row0;
    auto dst_store = [&](const int64_t idx, const float v) {
        switch (dst_type_eff) {
            case GGML_TYPE_F32:  ((float *) dst_v)[idx] = v; break;
            case GGML_TYPE_BF16: ((nv_bfloat16 *) dst_v)[idx] = ggml_cuda_cast<nv_bfloat16>(v); break;
            default: __trap();
        }
    };

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i];
                    }
                }
            }

            float result_val = 0.0f;
            if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                result_val = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_scale) {
                        if (fusion.x_scale_channel_dst && dst_type_eff == GGML_TYPE_BF16) {
                            result_val = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(result_val));
                        }
                        result_val *= x_scales;
                    }
                    result_val += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        if (use_dst_gate) {
                            // separate output: write the gate result to its own destination
                            const int64_t gidx = int64_t(sample_dst)*stride_sample_dst +
                                int64_t(channel_dst)*stride_channel_dst + row0 + int64_t(j)*stride_col_dst + i;
                            if (fusion.dst_gate_type == GGML_TYPE_BF16) {
                                ((nv_bfloat16 *) dst_gate)[gidx] = ggml_cuda_cast<nv_bfloat16>(gate_value);
                            } else {
                                ((float *) dst_gate)[gidx] = gate_value;
                            }
                        } else {
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result_val *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result_val *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result_val = ggml_cuda_op_swiglu_oai_single(gate_value, result_val);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result_val = ggml_cuda_op_swiglu_clamp_single(gate_value, result_val, glu_limit);
                                    break;
                                default:
                                    result_val = result_val * gate_value;
                                    break;
                            }
                        }
                    }
                }
            }
            if (use_conv_input) {
                // interleaved conv input: [state0, state1, ..., state_{cs-2}, result] per
                // channel. conv_input [cs, C] has nb1 = cs floats, conv_states [(cs-1), C]
                // has nb1 = cs-1 floats. Spread the 4 writes over threads 0..cs-1.
                const float r_bcast = ggml_cuda_shfl(result_val, i, warp_size);
                const int c = row0 + i;
                const int cs = conv_kernel_size;
                if (threadIdx.x < cs) {
                    const int k = threadIdx.x;
                    const float v = k < cs - 1 ? conv_states[(cs-1)*c + k] : r_bcast;
                    conv_input[cs*c + k] = v;
                }
            } else if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                dst_store(dst_offset + int64_t(j)*stride_col_dst + i, result_val);
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, use_dst_gate, use_conv_input, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate, dst_gate, conv_input, conv_states, conv_kernel_size);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// ---------------------------------------------------------------------------
// Llama-Frankenstein R1 helpers: reduce n per-lane values (n <= width) so that every value ends up summed over
// the whole warp, using the butterfly's pairing tree (offsets width/2 ... 1, own value + partner value).
// Returns the sum held by this lane: value index lane / (width / pow2_ceil(n)); the padding values are zeros that
// are only ever added to each other.
static constexpr int ggml_cuda_lf_pow2_ceil(const int n) {
    int p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

static constexpr int ggml_cuda_lf_log2(const int n) {
    int l = 0;
    while ((1 << l) < n) {
        ++l;
    }
    return l;
}

// One halving step: keep half of the values, exchange the other half with lane ^ offset. half and offset are
// template constants so every index stays a compile-time constant (a runtime index turns v[] into selects).
template <int half, int offset, int width, int p>
static __device__ __forceinline__ void ggml_cuda_lf_halving_step(float (&v)[p], const int lane) {
    const bool upper = (lane & offset) != 0;
#pragma unroll
    for (int k = 0; k < half; ++k) {
        const float send = upper ? v[k]        : v[k + half];
        const float keep = upper ? v[k + half] : v[k];
        v[k] = keep + ggml_cuda_shfl_xor(send, offset, width);
    }
    if constexpr (half > 1) {
        ggml_cuda_lf_halving_step<half/2, offset/2, width, p>(v, lane);
    }
}

template <int offset, int width>
static __device__ __forceinline__ float ggml_cuda_lf_butterfly_rest(float x) {
    if constexpr (offset > 0) {
        x += ggml_cuda_shfl_xor(x, offset, width);
        return ggml_cuda_lf_butterfly_rest<offset/2, width>(x);
    } else {
        return x;
    }
}

template <int n, int width>
static __device__ __forceinline__ float ggml_cuda_lf_reduce_scatter(const float (&v_in)[n]) {
    constexpr int p = ggml_cuda_lf_pow2_ceil(n);
    static_assert(p >= 2 && p <= width, "2..width values");
    float v[p];
#pragma unroll
    for (int k = 0; k < p; ++k) {
        v[k] = k < n ? v_in[k] : 0.0f;
    }
    ggml_cuda_lf_halving_step<p/2, width/2, width, p>(v, threadIdx.x % width);
    return ggml_cuda_lf_butterfly_rest<width/(2*p), width>(v[0]);
}

// ksplit variant of mul_mat_vec_q: the pre-block-13 K-split accumulation.
// Block 13's item-split kernel wins for ncols_dst == 1 short-K rows (MoE
// down/router) but its per-thread accumulator fan-out (tmp[ncols_dst][rpb])
// collapses multi-token decode batches (ncols_dst 2..8, e.g. the speculative
// verify step). Those batches dispatch here instead. Kept bit-identical to the
// 12-block release kernel (same per-row chunk->group mapping as the old
// ncols_dst == 1 path).
// ---------------------------------------------------------------------------
// GDN gate / beta epilogue of a row concat (ggml_cuda_mm_fusion_args_host::gdn_*, mmvq_gdn_epi_find): the ADD(dt) ->
// SOFTPLUS -> MUL(ssm_a) and SIGMOID nodes after ssm_alpha / ssm_beta, computed as unary.cu's op_softplus / op_sigmoid and
// the binbcast add / mul compute them, with rounded add / mul so nothing contracts into an FMA: bit-identical.

static __device__ __forceinline__ float mmvq_gdn_epi(const float v, const int seg, const int row,
                                                     const ggml_cuda_mm_fusion_args_device & fusion) {
    if (seg == fusion.gdn_gate_seg) {
        const float x = __fadd_rn(v, fusion.gb_dt[row]);
        return __fmul_rn((x > 20.0f) ? x : log1pf(expf(x)), fusion.gb_a[row]);
    }
    if (seg == fusion.gdn_beta_seg) {
        return 1.0f / (1.0f + expf(-v));
    }
    return v;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, int rows_per_block = 0, bool long_k = false, bool small_m = false, bool row_cat = false, bool gdn_epi = false, bool q4_0_vdr4 = true>
static __device__ __forceinline__ void mul_mat_vec_q_ksplit_body(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const uint32_t nrows_loop, const ggml_type type_dst) {
#include "mmvq-ksplit-body.inc"
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, int rows_per_block = 0, bool long_k = false, bool small_m = false, bool row_cat = false, bool gdn_epi = false, bool q4_0_vdr4 = true>
__launch_bounds__(calc_nwarps_weight(type, ncols_dst, get_device_table_id(), long_k, small_m)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_ksplit(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const uint32_t nrows_loop, const ggml_type type_dst) {
#include "mmvq-ksplit-body.inc"
}

// Q4_K on RDNA3_0: the same body with a lower occupancy target.  At the default target (16 waves per SIMD = 96
// VGPRs) the scheduler squeezes this kernel's registers and keeps few loads in flight; allowing 6 waves gives it
// room.  Codegen only: every row keeps its own dot product, so the outputs are bit-identical.  A separate kernel,
// so no other type is recompiled.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k, bool halve_iters, int rows_per_block, bool long_k, bool small_m>
#if defined(RDNA3_0)
__attribute__((amdgpu_waves_per_eu(1, 6)))
#endif
__launch_bounds__(calc_nwarps_weight(type, ncols_dst, get_device_table_id(), long_k, small_m)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_ksplit_wide(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const uint32_t nrows_loop, const ggml_type type_dst) {
    constexpr bool row_cat = false, gdn_epi = false, q4_0_vdr4 = true;
#include "mmvq-ksplit-body.inc"
}

// Where the lower occupancy pays (7900 XTX sweep, 2560x1024 .. 21504x5376, 1..8 tokens): both sides >= 4096, and at one
// token also >= 48M weights.  Below that the launch is too short for the extra registers and the waves are worth more.
static bool mmvq_q4k_wide_large(const int64_t ncols, const int64_t nrows) {
    return ncols * nrows >= 48000000;
}

static bool mmvq_q4k_wide_shape(const int64_t ncols, const int64_t nrows, const int ntokens) {
    return ncols >= 4096 && nrows >= 4096 && (ntokens > 1 || mmvq_q4k_wide_large(ncols, nrows));
}

// Presence-only census (GGML_CUDA_RDNA_FEW_WAVES_LOG=1): one line per process per selected shape, because the
// kernel variant is value-neutral and a selection that stopped firing reads the same text.
static void mmvq_q4k_wide_trace(const int ncols_dst, const int rows_per_block) {
    if (!ggml_cuda_rdna_few_waves_log()) {
        return;
    }
    static std::map<std::string, int> seen;
    const std::string k = std::to_string(ncols_dst) + "/" + std::to_string(rows_per_block);
    if (!seen.emplace(k, 1).second) {
        return;
    }
    GGML_LOG_INFO("rdna-few-waves: mmvq_q4k_wide ncols=%d rows_per_block=%d max_waves=6\n", ncols_dst, rows_per_block);
}

// Q4_K on RDNA3_0 at 7 and 8 tokens, large matrices: mul_mat_vec_q_ksplit_wide with 4 rows per block and the activation as
// block_q8_1x2_half (vecdotq.cuh).  From 7 tokens on the lanes run out of registers and compute the sums of the activation
// again for every row; the records hold them, and what one dot product needs is adjacent.  Same operations in the same
// order, the outputs are bit-identical.
template <int ncols_dst>
#if defined(RDNA3_0)
__attribute__((amdgpu_waves_per_eu(1, 6)))
#endif
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_ksplit_x2_half(
        const void * vx_ptr, const void * vy_ptr, void * dst_ptr,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const ggml_type type_dst) {
#if defined(RDNA3_0)
    constexpr ggml_type type = GGML_TYPE_Q4_K;
    constexpr bool has_fusion = false, small_k = false, long_k = true, small_m = false, row_cat = false, gdn_epi = false;
    constexpr bool q4_0_vdr4 = true;
    constexpr int  rows_per_block = 4;
    static_assert(calc_nwarps_weight(type, ncols_dst, get_device_table_id(), long_k, small_m) == 1, "the launcher uses one warp");
    // one matrix: no ids, channels, samples
    const ggml_cuda_mm_fusion_args_device fusion{};
    const int32_t * ids_ptr = nullptr;
    const uint3    nchannels_y = make_uint3(0, 0, 1), channel_ratio = nchannels_y, sample_ratio = nchannels_y;
    const uint32_t stride_channel_x = 0, stride_channel_y = 0, stride_channel_dst = 0;
    const uint32_t stride_sample_x  = 0, stride_sample_y  = 0, stride_sample_dst  = 0;
    const uint32_t nrows_loop = 0;
#define MMVQ_KSPLIT_Y_X2_HALF
#include "mmvq-ksplit-body.inc"
#undef MMVQ_KSPLIT_Y_X2_HALF
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, dst_ptr, ncols_x, stride_row_x, stride_col_y, stride_col_dst, type_dst);
    NO_DEVICE_CODE;
#endif // defined(RDNA3_0)
}

// block_q8_1 -> block_q8_1x2_half, one pair of blocks per thread
static __global__ void mmvq_q8_1_to_x2_half(const block_q8_1 * GGML_CUDA_RESTRICT y, block_q8_1x2_half * GGML_CUDA_RESTRICT r, const int npairs) {
    const int ip = blockIdx.x*blockDim.x + threadIdx.x;
    if (ip >= npairs) {
        return;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        block_q8_1x2_half * rh = r + 2*ip + h;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1 * b = y + 2*ip + i;
            const int *        q = (const int *) b->qs + 2*h;
            const float        d = __low2float(b->ds);
            int sum = ggml_cuda_dp4a(0x01010101, q[0], 0);
            sum     = ggml_cuda_dp4a(0x01010101, q[4], sum);
            sum     = ggml_cuda_dp4a(0x01010101, q[1], sum);
            sum     = ggml_cuda_dp4a(0x01010101, q[5], sum);
            rh->qs[i][0] = q[0];
            rh->qs[i][1] = q[1];
            rh->qs[i][2] = q[4];
            rh->qs[i][3] = q[5];
            rh->d[i]     = d;
            rh->dsum[i]  = d * (float) sum;
        }
    }
}

// GGML_CUDA_MMVQ_X2_HALF=0: off, also off with GGML_CUDA_RDNA_FEW_WAVES=0.  5 and 6 tokens and smaller matrices do not earn
// back the repacking (~1.6 us per activation).  7900 XTX at 8 tokens, repacking included: 27M weights 3 to 7 % faster,
// 26M and less between 1.5 % faster and 4 % slower.  At 7 tokens 41.9M weights (8192x5120) read 4 to 6 % slower, so the
// lower floor is 8 tokens only and 7 tokens keeps the 48M floor.
static bool mmvq_use_x2_half(const ggml_tensor * src0, const ggml_tensor * src1, const int cc) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVQ_X2_HALF"); return e == nullptr || atoi(e) != 0; }();
    if (!on || src0->type != GGML_TYPE_Q4_K || !GGML_CUDA_CC_IS_RDNA3_0(cc) || !ggml_cuda_rdna3_0_few_waves()) {
        return false;
    }
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    if (src0->ne[0] != src1->ne[0] || src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != ggml_type_size(src1->type)) {
        return false;
    }
    return src1->ne[1] >= 7 && src1->ne[1] <= 8 && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        mmvq_q4k_wide_shape(ncols, nrows, (int) src1->ne[1]) &&
        (mmvq_q4k_wide_large(ncols, nrows) || (src1->ne[1] == 8 && ncols * nrows >= 27000000)) && nrows % 4 == 0 &&
        ggml_cuda_rdna3_wave_stall_pad(dim3(nrows/4, 1, 1), dim3(32, 1, 1)) == 0;
}

static void mmvq_launch_x2_half(const ggml_tensor * src0, const void * y, const ggml_tensor * dst, const int64_t stride_col_y, cudaStream_t stream) {
    const int64_t ncols_dst = dst->ne[1];
    if (ggml_cuda_rdna_few_waves_log()) {
        static bool seen[MMVQ_MAX_BATCH_SIZE + 1] = {};
        if (!seen[ncols_dst]) {
            seen[ncols_dst] = true;
            GGML_LOG_INFO("rdna-few-waves: mmvq_q4k_x2_half ncols=%d rows_per_block=4 max_waves=6\n", (int) ncols_dst);
        }
    }
    const auto launch = [&](auto n) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit_x2_half<decltype(n)::value>,
            ggml_cuda_kernel_launch_params(dim3(src0->ne[1]/4, 1, 1), dim3(32, 1, 1), 0, stream),
            (const void *) src0->data, y, dst->data, (uint32_t) src0->ne[0], (uint32_t) (src0->nb[1]/sizeof(block_q4_K)),
            (uint32_t) stride_col_y, (uint32_t) (dst->nb[1]/ggml_type_size(dst->type)), dst->type);
    };
    switch (ncols_dst) {
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("fatal error");
    }
}

// Mixed-type dense row concat (1 token, RDNA4; ggml_cuda_mmvq_cat2_ok): the row blocks of segment fusion.cat2_k run the body
// of its own type (type_b, row stride fusion.cat2_stride_row), every other block the launch type's.  The type is chosen once
// per block, so the RDNA4 decode grid loop (a block walking several row groups) is off for these launches.  Both types take the
// same nwarps and the launch's rows per block, and each row keeps its own one-warp dot product, so every row computes
// exactly what its standalone launch does.
template <ggml_type type, ggml_type type_b, int rows_per_block, bool long_k, bool small_m>
__launch_bounds__(calc_nwarps_weight(type, 1, get_device_table_id(), long_k, small_m)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_ksplit_cat2(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const uint32_t nrows_loop, const ggml_type type_dst) {
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    if constexpr (table_id == MMVQ_PARAMETERS_RDNA4 || table_id == MMVQ_PARAMETERS_RDNA3_5) {
        static_assert(calc_nwarps_weight(type, 1, table_id, long_k, small_m) == calc_nwarps_weight(type_b, 1, table_id, long_k, small_m),
                      "mixed row concat: both types must take the same nwarps");
        constexpr int rpb = rows_per_block > 0 ? rows_per_block :
            calc_rows_per_block_weight(type, 1, table_id, false, calc_nwarps_weight(type, 1, table_id, long_k, small_m));
        const uint32_t row0 = rpb*blockIdx.x;
        const int      kb   = fusion.cat2_k;
        const uint32_t lo   = fusion.cat_row[kb];
        const uint32_t hi   = (kb == 0 && fusion.cat_dst[1] != nullptr) ? fusion.cat_row[1] : 0xFFFFFFFFu;
        if (row0 >= lo && row0 < hi) {
            mul_mat_vec_q_ksplit_body<type_b, 1, false, false, false, rpb, long_k, small_m, true>(vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, fusion.cat2_stride_row, stride_col_y, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
        } else {
            mul_mat_vec_q_ksplit_body<type, 1, false, false, false, rpb, long_k, small_m, true>(vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
        }
    } else {
        GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
                         stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
        NO_DEVICE_CODE;
    }
}

// Shared-expert down projection run as extra blocks of the router + topk launch (RDNA4, Q8_0/Q5_0/IQ4_NL down,
// 1..4 tokens, 512 experts, F32/BF16 router; ggml_cuda_router_shexp_down_try_fuse): blocks [0, blk_off) run
// topk_moe_cuda's body, the rest the down launch's ksplit body with its own block index.  When the down type uses
// 1-warp blocks (Q5_0, IQ4_NL, long-K Q8_0), 8 logical down blocks pack into one 256-thread block (one per warp).
// Neither half waits for the other, and each block/warp computes exactly what it computes in its own launch.
template <ggml_type type, int ncols_dst, bool small_k, bool halve_iters, int rows_per_block, bool long_k, bool small_m>
static __device__ __forceinline__ void mul_mat_vec_q_ksplit_body_off(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const uint32_t nrows_loop, const uint32_t down_blk_x, const ggml_type type_dst) {
    constexpr bool has_fusion = false, row_cat = false, gdn_epi = false, q4_0_vdr4 = true;
#define MMVQ_KSPLIT_BLOCK_X (down_blk_x)
#include "mmvq-ksplit-body.inc"
#undef MMVQ_KSPLIT_BLOCK_X
}

template <typename T> struct router_shexp_type_tag { using type = T; };

template <ggml_type type, int ncols_dst, bool small_k, bool halve_iters, int rows_per_block, bool long_k, bool small_m, int n_experts, bool r_has_bias, typename r_T, typename r_Ty>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK*WARP_SIZE, 1)
static __global__ void mul_mat_vec_q_ksplit_router_topk(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const uint32_t nrows_loop,
        const float * r_logits, float * r_weights, int32_t * r_ids, const float * r_bias, const int r_n_expert_used, const float r_clamp_val,
        const float r_scale_val, const topk_moe_config r_config, const r_T * r_x, const r_Ty * r_y, const int r_ncols2,
        const int64_t r_stride_row, int * r_cnt, const uint32_t blk_off, const uint32_t down_blocks, const ggml_type type_dst) {
    if constexpr (get_device_table_id() != MMVQ_PARAMETERS_RDNA4 && get_device_table_id() != MMVQ_PARAMETERS_RDNA3_0 &&
                  get_device_table_id() != MMVQ_PARAMETERS_RDNA3_5) {
        GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
                         stride_sample_y, stride_sample_dst, ids_stride, nrows_loop,
                         r_logits, r_weights, r_ids, r_bias, r_n_expert_used, r_clamp_val, r_scale_val, r_config,
                         r_x, r_y, r_ncols2, r_stride_row, r_cnt, blk_off, down_blocks, type_dst);
        NO_DEVICE_CODE;
        return;
    } else {
        constexpr int nwarps = calc_nwarps_weight(type, ncols_dst, get_device_table_id(), long_k, small_m);
        static_assert(!mmvq_decode_grid_loop_type(type), "router_topk co-launch: row-loop types are not supported");
        if constexpr (nwarps != TOPK_MOE_ROWS_PER_BLOCK && nwarps != 1) {
            GGML_UNUSED_VARS(vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
                             stride_sample_y, stride_sample_dst, ids_stride, nrows_loop,
                             r_logits, r_weights, r_ids, r_bias, r_n_expert_used, r_clamp_val, r_scale_val, r_config,
                             r_x, r_y, r_ncols2, r_stride_row, r_cnt, blk_off, down_blocks, type_dst);
            NO_DEVICE_CODE;
            return;
        } else {
            if (blockIdx.x < blk_off) {
                topk_moe_cuda_body<n_experts, r_has_bias, true, r_T, ncols_dst, r_Ty>(r_logits, r_weights, r_ids,
                    r_has_bias ? const_cast<float *>(r_bias) : (float *) nullptr, ncols_dst,
                    r_n_expert_used, r_clamp_val, r_scale_val, r_config, r_x, r_y, r_ncols2, r_stride_row, r_cnt);
                return;
            }
            const uint32_t down_blk_x = (nwarps == 1)
                ? (blockIdx.x - blk_off) * TOPK_MOE_ROWS_PER_BLOCK + threadIdx.y
                : (blockIdx.x - blk_off);
            if (down_blk_x >= down_blocks) {
                return;
            }
            mul_mat_vec_q_ksplit_body_off<type, ncols_dst, small_k, halve_iters, rows_per_block, long_k, small_m>(
                vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
                stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, down_blk_x, type_dst);
        }
    }
}

// The router + topk launch the next down projection may take (set by ggml_cuda_router_shexp_down_try_fuse around that
// down node's own dispatch; .consumed tells it the down node launched both).
struct ggml_cuda_router_shexp_request {
    const void  *                        dst = nullptr;   // the down projection's output
    const ggml_cuda_router_topk_launch * L   = nullptr;
    bool                                 consumed = false;
};
static thread_local ggml_cuda_router_shexp_request ggml_cuda_router_shexp_req;

// GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1 (exactness check; needs GGML_CUDA_DISABLE_GRAPHS=1): after each co-launch the
// standalone down and router + topk launches run again into the real buffers and every output word is compared with
// the co-launch's (one stream sync per call).
static bool ggml_cuda_router_shexp_check_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
static __global__ void router_shexp_bitcmp(const uint32_t * a, const uint32_t * b, const size_t n, unsigned int * bad) {
    const size_t i = (size_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n && a[i] != b[i]) {
        atomicAdd(bad, 1u);
    }
}
struct router_shexp_check_state {
    void * snap = nullptr; size_t snap_size = 0; unsigned int * bad = nullptr;
    long long calls = 0, bad_down = 0, bad_router = 0;
};
static router_shexp_check_state g_router_shexp_chk[GGML_CUDA_MAX_DEVICES];
static void router_shexp_snapshot(router_shexp_check_state & c, size_t off, const void * src, size_t bytes, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync((char *) c.snap + off, src, bytes, cudaMemcpyDeviceToDevice, stream));
}
static unsigned int router_shexp_compare(router_shexp_check_state & c, size_t off, const void * cur, size_t bytes, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(c.bad, 0, sizeof(unsigned int), stream));
    const size_t n = bytes / 4;
    router_shexp_bitcmp<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>((const uint32_t *) ((const char *) c.snap + off), (const uint32_t *) cur, n, c.bad);
    unsigned int h = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h, c.bad, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return h;
}

void ggml_cuda_router_shexp_arm(const ggml_tensor * down, const ggml_cuda_router_topk_launch * L) {
    ggml_cuda_router_shexp_req.dst      = down->data;
    ggml_cuda_router_shexp_req.L        = L;
    ggml_cuda_router_shexp_req.consumed = false;
}

bool ggml_cuda_router_shexp_taken() {
    const bool taken = ggml_cuda_router_shexp_req.consumed;
    ggml_cuda_router_shexp_req = {};
    return taken;
}


template<ggml_type type, bool weight_rule = false>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false, const bool long_k = false, const bool small_m = false) {
    const int nwarps = weight_rule ? calc_nwarps_weight(type, ncols_dst, table_id, long_k, small_m) : calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = weight_rule ? calc_rows_per_block_weight_host(type, ncols_dst, table_id, small_k, nwarps) : calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

static bool mmvq_has_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.x_scale_channel_dst ||
           fusion.conv_input != nullptr;
}

// The mixed-type row concat pairs (RDNA4, 1 token): a K-quant launch type and a Q6_K segment (the attn_v of the
// K-quant "M" mixes), both with the same nwarps on RDNA4 (1; static_assert in mul_mat_vec_q_ksplit_cat2).  GGML_CUDA_MMVQ_ROW_CONCAT_MIXED=0: off.
static bool ggml_cuda_mmvq_cat2_ok(ggml_type type, ggml_type type_b, int cc) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVQ_ROW_CONCAT_MIXED"); return e == nullptr || atoi(e) != 0; }();
    // RDNA4 and RDNA3_5: on both, every listed type takes one warp (Q6_K included), so the mixed pair shares its
    // launch config.  RDNA3_0's Q6_K takes 8 warps against 1 for the listed K-quants, so the pair cannot share.
    return on && (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) && type_b == GGML_TYPE_Q6_K &&
           (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ4_XS);
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, int rows_per_block = 0, bool long_k = false, bool small_m = false, bool q4_0_vdr4 = true>
static void mul_mat_vec_q_switch_fusion_ksplit(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream, const uint32_t nrows_loop, const ggml_type type_dst) {

    const bool has_fusion = mmvq_has_fusion(fusion);
    if constexpr (type == GGML_TYPE_Q4_K && !small_k && !halve_iters && c_ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_cuda_rdna3_0_few_waves() && ids == nullptr && fusion.gdn_gate_seg < 0 && fusion.cat_dst[0] == nullptr &&
                fusion.cat2_k < 0) {
            const mmvq_parameter_table_id table_id_h = get_device_table_id(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
            const int rpb0 = rows_per_block > 0 ? rows_per_block : calc_rows_per_block_weight_host(type, c_ncols_dst, table_id_h, false, 1);
            const int64_t nrows_dst = nrows_loop != 0 ? (int64_t) nrows_loop : (int64_t) block_nums.x * rpb0;
            if (mmvq_q4k_wide_shape(ncols_x, nrows_dst, c_ncols_dst)) {
                if constexpr (c_ncols_dst == 1) {
                    if (has_fusion) {
                        mmvq_q4k_wide_trace(c_ncols_dst, rpb0);
                        ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit_wide<type, c_ncols_dst, true, false, false, rows_per_block, long_k, small_m>,
                            ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream),
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
                        return;
                    }
                }
                if (!has_fusion) {
                    // four rows per block pay from 6 tokens on: the block reads its activations once for all its rows
                    if constexpr (c_ncols_dst >= 6) {
                        if (rpb0 == 2 && mmvq_q4k_wide_large(ncols_x, nrows_dst) && nrows_loop == 0 && block_nums.x % 2 == 0 &&
                                ggml_cuda_rdna3_wave_stall_pad(dim3(block_nums.x / 2, block_nums.y, block_nums.z), block_dims) == 0) {
                            mmvq_q4k_wide_trace(c_ncols_dst, 4);
                            ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit_wide<type, c_ncols_dst, false, false, false, 4, long_k, small_m>,
                                ggml_cuda_kernel_launch_params(dim3(block_nums.x / 2, block_nums.y, block_nums.z), block_dims, nbytes_shared, stream),
                                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
                            return;
                        }
                    }
                    mmvq_q4k_wide_trace(c_ncols_dst, rpb0);
                    ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit_wide<type, c_ncols_dst, false, false, false, rows_per_block, long_k, small_m>,
                        ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream),
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
                    return;
                }
            }
        }
    }
    if (fusion.gdn_gate_seg >= 0) {
        // row concat with the GDN gate / beta epilogue: decode (alpha, beta and z), the verify band (alpha and beta) and the
        // RDNA4 verify row concat (wg | alpha | beta at 2..8 tokens)
        // Q8_0 at 2..8 columns: the RDNA4 verify row concat (never small_m there; long-K declined by its matcher)
        if constexpr (mmvq_gdn_epi_direct_type(type) && (type != GGML_TYPE_Q8_0 || c_ncols_dst == 1 || (c_ncols_dst <= MMVQ_MAX_BATCH_SIZE && !small_m && !long_k)) && !small_k && !halve_iters &&
                      c_ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
            GGML_ASSERT(!has_fusion && fusion.cat2_k < 0 && fusion.cat_dst[0] != nullptr);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit<type, c_ncols_dst, false, false, false, rows_per_block, long_k, small_m, true, true, q4_0_vdr4>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
            return;
        }
        GGML_ABORT("GDN epilogue: unsupported launch");
    }
    if constexpr (c_ncols_dst == 1) {
        if (fusion.cat_dst[0] != nullptr) {
            GGML_ASSERT(!has_fusion);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            if (fusion.cat2_k >= 0) {
                if constexpr (!small_k && !halve_iters &&
                              (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ4_XS)) {
                    if (fusion.cat2_type == GGML_TYPE_Q6_K) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit_cat2<type, GGML_TYPE_Q6_K, rows_per_block, long_k, small_m>, launch_params,
                             vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                             sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
                        return;
                    }
                }
                GGML_ABORT("mixed-type row concat: unsupported type pair");
            }
            ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit<type, c_ncols_dst, false, small_k, halve_iters, rows_per_block, long_k, small_m, true, false, q4_0_vdr4>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
            return;
        }
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit<type, c_ncols_dst, true, small_k, halve_iters, rows_per_block, long_k, small_m, false, false, q4_0_vdr4>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
            return;
        }
    }

    if (fusion.cat_dst[0] != nullptr) {
        // dense row concat at the verify width (RDNA3_0 Q8_0, RDNA4 Q6_K / Q8_0, 2..4 tokens, RDNA4 Q8_0 2..8; ggml_cuda_mul_mat_row_concat_try_fuse):
        // every segment has the launch's launch configuration, each row its own unchanged dot product
        if constexpr (((type == GGML_TYPE_Q8_0 && c_ncols_dst <= (long_k || small_m ? 4 : MMVQ_MAX_BATCH_SIZE)) || (type == GGML_TYPE_Q6_K && c_ncols_dst <= 4)) && c_ncols_dst >= 2 && !small_k && !halve_iters) {
            GGML_ASSERT(!has_fusion && fusion.cat2_k < 0);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit<type, c_ncols_dst, false, false, false, rows_per_block, long_k, small_m, true, false, q4_0_vdr4>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
            return;
        }
        GGML_ABORT("row concat: unsupported verify-width launch");
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    if constexpr ((type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_IQ4_NL) &&
                  c_ncols_dst >= 1 && c_ncols_dst <= 4 && !small_k && !halve_iters && (!small_m || type == GGML_TYPE_Q8_0)) {
        // the shexp down projection with the router + topk launch it precedes (ggml_cuda_router_shexp_down_try_fuse)
        static const bool shexp_down_ext = [] { const char * e = getenv("GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT"); return e == nullptr || atoi(e) != 0; }();
        const ggml_cuda_router_topk_launch * L = ggml_cuda_router_shexp_req.L;
        const bool down_nwarps_ok = block_dims.y == TOPK_MOE_ROWS_PER_BLOCK || (shexp_down_ext && block_dims.y == 1);
        const bool router_type_ok = L != nullptr && (L->x_type == GGML_TYPE_F32 || (shexp_down_ext && L->x_type == GGML_TYPE_BF16));
        // Gate 76 (gate-router-topk.sh) requires the co-launch to stay inert on 256-expert models.
        const bool n_experts_ok   = L != nullptr && L->n_experts == 512;
        if (L != nullptr && !ggml_cuda_router_shexp_req.consumed && dst == ggml_cuda_router_shexp_req.dst && ids == nullptr &&
                nbytes_shared == 0 && block_nums.y == 1 && block_nums.z == 1 && block_dims.x == WARP_SIZE &&
                down_nwarps_ok && block_dims.z == 1 &&
                n_experts_ok && router_type_ok && L->n_tokens == c_ncols_dst) {
            const dim3 co_block_dims(WARP_SIZE, TOPK_MOE_ROWS_PER_BLOCK, 1);
            const uint32_t down_blocks = block_nums.x;
            const uint32_t grid_down   = (block_dims.y == 1)
                ? (down_blocks + TOPK_MOE_ROWS_PER_BLOCK - 1) / TOPK_MOE_ROWS_PER_BLOCK
                : down_blocks;
            dim3 grid(L->grid_x + grid_down, 1, 1);
            if (ggml_cuda_grid_stall_pad(grid, co_block_dims, "router_shexp_down")) {
                grid.x++;
            }
            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid, co_block_dims, 0, stream);
            constexpr bool eff_long_k = (type == GGML_TYPE_Q8_0) ? long_k : false;
            const auto run_co = [&](auto ne_c, auto r_tag, auto ry_tag, auto bias_tag) {
                constexpr int NE = decltype(ne_c)::value;
                constexpr bool HAS_BIAS = decltype(bias_tag)::value;
                using r_T = typename decltype(r_tag)::type;
                using r_Ty = typename decltype(ry_tag)::type;
                ggml_cuda_kernel_launch(
                    mul_mat_vec_q_ksplit_router_topk<type, c_ncols_dst, small_k, halve_iters, rows_per_block, eff_long_k, small_m, NE, HAS_BIAS, r_T, r_Ty>, lp,
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop,
                    L->logits, L->weights, L->ids, L->bias, L->n_expert_used, L->clamp_val, L->scale_val, L->config,
                    (const r_T *) L->x, (const r_Ty *) L->y, L->ncols2, L->stride_row, L->cnt, L->grid_x, down_blocks, type_dst);
                if (ggml_cuda_router_shexp_check_on()) {
#if defined(GGML_USE_HIP)
                    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
                    CUDA_CHECK(hipStreamIsCapturing(stream, &cs));
                    const bool capturing = cs != hipStreamCaptureStatusNone;
#else
                    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                    CUDA_CHECK(cudaStreamIsCapturing(stream, &cs));
                    const bool capturing = cs != cudaStreamCaptureStatusNone;
#endif
                    if (capturing) {
                        GGML_ABORT("GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK needs GGML_CUDA_DISABLE_GRAPHS=1");
                    }
                    int dev = 0;
                    CUDA_CHECK(cudaGetDevice(&dev));
                    router_shexp_check_state & c = g_router_shexp_chk[dev];
                    const size_t b_dst = (size_t) stride_col_dst * c_ncols_dst * sizeof(float);
                    const size_t b_log = (size_t) L->n_experts * L->n_tokens * sizeof(float);
                    const size_t b_w   = (size_t) L->n_expert_used * L->n_tokens * sizeof(float);
                    const size_t b_ids = (size_t) L->n_experts * L->n_tokens * sizeof(int32_t);
                    const size_t need  = b_dst + b_log + b_w + b_ids;
                    if (c.snap_size < need) {
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (c.snap != nullptr) {
                            CUDA_CHECK(cudaFree(c.snap));
                        }
                        CUDA_CHECK(cudaMalloc(&c.snap, need));
                        c.snap_size = need;
                        if (c.bad == nullptr) {
                            CUDA_CHECK(cudaMalloc(&c.bad, sizeof(unsigned int)));
                        }
                    }
                    router_shexp_snapshot(c, 0, dst, b_dst, stream);
                    router_shexp_snapshot(c, b_dst, L->logits, b_log, stream);
                    router_shexp_snapshot(c, b_dst + b_log, L->weights, b_w, stream);
                    router_shexp_snapshot(c, b_dst + b_log + b_w, L->ids, b_ids, stream);
                    const ggml_cuda_kernel_launch_params lp1 = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
                    ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit<type, c_ncols_dst, false, small_k, halve_iters, rows_per_block, long_k, small_m, false, false, q4_0_vdr4>, lp1,
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
                    const ggml_cuda_kernel_launch_params lp2 = ggml_cuda_kernel_launch_params(dim3(L->grid_x, 1, 1),
                        dim3(WARP_SIZE, TOPK_MOE_ROWS_PER_BLOCK, 1), 0, stream);
                    ggml_cuda_kernel_launch(topk_moe_cuda<NE, false, true, r_T, c_ncols_dst, r_Ty>, lp2,
                        L->logits, L->weights, L->ids, (float *) nullptr, c_ncols_dst, L->n_expert_used, L->clamp_val, L->scale_val,
                        L->config, (const r_T *) L->x, (const r_Ty *) L->y, L->ncols2, L->stride_row, L->cnt);
                    const unsigned int bd = router_shexp_compare(c, 0, dst, b_dst, stream);
                    const unsigned int br = router_shexp_compare(c, b_dst, L->logits, b_log, stream) +
                                            router_shexp_compare(c, b_dst + b_log, L->weights, b_w, stream) +
                                            router_shexp_compare(c, b_dst + b_log + b_w, L->ids, b_ids, stream);
                    c.calls++; c.bad_down += bd; c.bad_router += br;
                    if (c.calls == 1 || c.calls % 1000 == 0 || bd || br) {
                        fprintf(stderr, "GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK dev %d: %lld calls, mismatched words: down %lld, router %lld%s\n",
                                dev, c.calls, c.bad_down, c.bad_router, (bd || br) ? "  <-- THIS CALL" : "");
                    }
                }
            };
            const auto run_co_y = [&](auto ne_c, auto r_tag) {
                if (L->y_type == GGML_TYPE_BF16) {
                    if (L->bias != nullptr) {
                        run_co(ne_c, r_tag, router_shexp_type_tag<nv_bfloat16>{}, std::true_type{});
                    } else {
                        run_co(ne_c, r_tag, router_shexp_type_tag<nv_bfloat16>{}, std::false_type{});
                    }
                } else {
                    GGML_ASSERT(L->y_type == GGML_TYPE_F32);
                    if (L->bias != nullptr) {
                        run_co(ne_c, r_tag, router_shexp_type_tag<float>{}, std::true_type{});
                    } else {
                        run_co(ne_c, r_tag, router_shexp_type_tag<float>{}, std::false_type{});
                    }
                }
            };
            if (L->x_type == GGML_TYPE_BF16) {
                run_co_y(std::integral_constant<int, 512>{}, router_shexp_type_tag<nv_bfloat16>{});
            } else {
                run_co_y(std::integral_constant<int, 512>{}, router_shexp_type_tag<float>{});
            }
            ggml_cuda_router_shexp_req.consumed = true;
            return;
        }
    }

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_ksplit<type, c_ncols_dst, false, small_k, halve_iters, rows_per_block, long_k, small_m, false, false, q4_0_vdr4>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows_loop, type_dst);
}


// GGML_MMVQ_RDNA3_TWO_ROWS=0: no two-row short-K Q8_0 GEMVs on RDNA3_0 (read by the launcher and by the row concat)
static bool ggml_mmvq_rdna3_two_rows_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_MMVQ_RDNA3_TWO_ROWS"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1 (presence-only): one line per process per (rows, nwarps, K) that takes the RDNA3_0
// two-row rule.  The rule moves a launch shape and fuses nothing (every row keeps its own dot product), so the rows are
// bit-identical in either arm and this line is the only observation that an arm ran it.
static void mmvq_rdna3_two_rows_trace(int64_t nrows, int nwarps, int ncols_x) {
    static const bool on = getenv("GGML_MMVQ_RDNA3_TWO_ROWS_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::map<std::string, int> seen;
    const std::string k = std::to_string((long long) nrows) + "/" + std::to_string(nwarps) + "/" + std::to_string(ncols_x);
    if (seen.emplace(k, 1).second) {
        GGML_LOG_INFO("MMVQ_RDNA3_TWO_ROWS nrows=%lld nwarps=%d K=%d (two rows per block)\n",
                (long long) nrows, nwarps, ncols_x);
    }
}

// The same knob's census for the *verify-band weight* rule (mmvq-rdna-params.cuh's RDNA3_0 rows for Q4_K / Q5_K /
// IQ4_XS / Q6_K and the three IQ types).  It moves a launch shape and leaves every row's arithmetic alone, so a build
// whose rule stopped firing reads the same text and only loses the win: this line is the observation that it ran.
static void mmvq_rdna3_weight_rpb_trace(ggml_type type, int64_t nrows, int ncols_dst, int ncols_x, int rpb) {
    static const bool on = getenv("GGML_MMVQ_RDNA3_TWO_ROWS_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::map<std::string, int> seen;
    const std::string k = std::string(ggml_type_name(type)) + "/" + std::to_string((long long) nrows) + "/" +
                          std::to_string(ncols_dst) + "/" + std::to_string(ncols_x) + "/" + std::to_string(rpb);
    if (seen.emplace(k, 1).second) {
        GGML_LOG_INFO("MMVQ_RDNA3_WEIGHT_RPB type=%s nrows=%lld cols=%d K=%d rpb=%d\n",
                ggml_type_name(type), (long long) nrows, ncols_dst, ncols_x, rpb);
    }
}

template <ggml_type type, bool q4_0_vdr4 = true>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, const ggml_type type_dst) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    // The MUL_MAT_ID routed-expert kernel is token-generic and covers the whole verify range; the
    // RDNA4 dense fallback-row band is extended to the same width (see ggml_cuda_mul_mat).
    GGML_ASSERT(ncols_dst <= MMVQ_MOE_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    const     int vdr                   = get_vdr_mmvq_dense<q4_0_vdr4>(type, table_id);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids) {
        // MUL_MAT_ID path - dedicated MoE kernel.  This must cover ncols_dst == 1
        // as well: the dense ksplit path below computes the same rows with a
        // different accumulation order, so a 1-token decode and a multi-token
        // verify batch of the same MoE matmul would not be bit-identical (the
        // decode == verify invariant).  The kernel is column-generic -- each
        // block column is one token (`if (token_idx >= ncols_dst) return;`,
        // `ids[channel_dst + token_idx*ids_stride]`) -- so ncols_dst == 1 is a
        // plain single-column launch.
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: case 2: case 3: case 4: case 5: case 6: case 7: case 8:
        case 9: case 10: case 11: case 12: case 13: case 14: case 15: case 16: {
            // dispatch per ncols with a compile-time tag
            const auto dispatch = [&](auto ncols_tag) {
                constexpr int c_ncols_dst = decltype(ncols_tag)::value;

                // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
                const auto launch = [&](auto small_k_tag, auto halve_iters_tag, auto rpb_tag) {
                    constexpr bool c_small_k = decltype(small_k_tag)::value;
                    // Types the table does not promote would compile a second, identical kernel.
                    constexpr bool c_promoted =
                        calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                        calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                    constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;
                    constexpr int  c_rpb         = decltype(rpb_tag)::value;

                    // rows_per_block > 0 (the short-K RDNA override) computes the grid
                    // from rpb directly; 0 keeps the table config via calc_launch_params.
                    std::pair<dim3, dim3> dims;
                    if constexpr (c_rpb > 0) {
                        dims = { dim3((nrows_x + c_rpb - 1) / c_rpb, nchannels_dst + (fusion.shared_up != nullptr), nsamples_dst),
                                 dim3(warp_size, calc_nwarps(type, c_ncols_dst, table_id), 1) };
                    } else {
                        dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                        nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                    }
                    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dims.first, dims.second, 0, stream);
                    const bool has_fusion = mmvq_has_fusion(fusion);
                    if constexpr (c_ncols_dst == 1) {
                        if (has_fusion) {
                            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, c_small_k, c_halve_iters, c_rpb, q4_0_vdr4>, launch_params,
                                 vx, vy, ids, fusion, dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, type_dst);
                            return;
                        }
                    }
                    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");
                    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, c_small_k, c_halve_iters, c_rpb, q4_0_vdr4>, launch_params,
                        vx, vy, ids, fusion, dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, type_dst);
                };

                // rows_per_block override for short-K GEMMs: the item-split loop in
                // mul_mat_vec_q spreads (row, kblock) items over the thread groups, so
                // pick rows_per_block to fill them on RDNA (the table returns rpb=1
                // there). The MoE down (K=512) and router (K=2048) previously left
                // ~3/4 of the issue slots idle on RDNA4.
                //
                // The j (token) offset of the item index is j*rpb*blocks; choose rpb
                // so that rpb*blocks is a multiple of the group count. That kills the
                // j-dependence and keeps the per-row chunk->group mapping identical
                // for every ncols_dst - the speculative verify batch (ncols 2..8)
                // must stay per-row bit-identical to single-token decode
                // (GREEDY-PURITY.md section 6, invariant 2).
                if (table_id >= MMVQ_PARAMETERS_RDNA2) {
                    const int blocks_per_row_x = ncols_x / ggml_cuda_type_traits<type>::qk;
                    const int qi_type = ggml_cuda_type_traits<type>::qi;
                    const int n_groups = qi_type > 0
                        ? calc_nwarps(type, c_ncols_dst, table_id) * warp_size * get_vdr_mmvq_dense<q4_0_vdr4>(type, table_id) / qi_type
                        : 0;
                    int rpb = 1;
                    if (blocks_per_row_x > 0 && n_groups > 0 && blocks_per_row_x < n_groups) {
                        // fill the groups (ceil) and kill the j-dependence (n_groups/gcd)
                        int fill = (n_groups + blocks_per_row_x - 1) / blocks_per_row_x;
                        int a = blocks_per_row_x, b = n_groups;
                        while (b) {
                            int t = a % b; a = b; b = t;
                        }
                        int inv = n_groups / a;
                        rpb = std::max(fill, inv);
                        int p = 1;
                        while (p < rpb) {
                            p <<= 1;
                        }
                        rpb = std::min(p, 16);
                    }
                    switch (rpb) {
                        case 1:  launch(std::false_type{}, std::false_type{}, std::integral_constant<int, 1>{});  break;
                        case 2:  launch(std::false_type{}, std::false_type{}, std::integral_constant<int, 2>{});  break;
                        case 4:  launch(std::false_type{}, std::false_type{}, std::integral_constant<int, 4>{});  break;
                        case 8:  launch(std::false_type{}, std::false_type{}, std::integral_constant<int, 8>{});  break;
                        case 16: launch(std::false_type{}, std::false_type{}, std::integral_constant<int, 16>{}); break;
                        default: GGML_ABORT("unreachable"); break;
                    }
                } else if (should_use_small_k(c_ncols_dst)) {
                    launch(std::true_type{},  std::false_type{}, std::integral_constant<int, 0>{});
                } else if (should_halve_iters()) {
                    launch(std::false_type{}, std::true_type{}, std::integral_constant<int, 0>{});
                } else {
                    launch(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
                }
            };

            // Dense rows always use the ksplit kernel.  Its nwarps is chosen per
            // (type, K): a Q8_0 weight with K < 4096 (the MoE attention qkv/gate and
            // the lm_head) takes the wider block, K >= 4096 (the dense hybrid
            // attn_v/ssm_out) stays at 1 -- band-uniform within each shape.
            //
            // wip/nwarps: on RDNA3_0 the *weight row count* M additionally selects the
            // narrow (1-warp) block for the small-M dense layers of a MoE
            // (GGML_CUDA_MMVQ_RDNA3_SMALL_M).  M is a weight dimension, so this scopes
            // to a tensor: every width of it -- and every launch of it, fused or not
            // -- must take the same branch, or decode and the verify batch take
            // different K-split orders.
            // A Q6_K weight with K <= 512 (mmvq_rdna3_0_q6k_short_k) takes the narrow block too: K is also a
            // weight dimension, and at that K both blocks compute every row identically.
            const bool long_k = ncols_x >= 4096;
            const bool small_m = table_id == MMVQ_PARAMETERS_RDNA3_0 &&
                (mmvq_rdna3_0_small_m_weight(type, nrows_x) || mmvq_rdna3_0_q6k_short_k(type, ncols_x));
            const auto launch_ksplit_rpb = [&](auto ncols_tag, auto rpb_tag, auto long_k_tag, auto small_m_tag) {
                constexpr int  c_ncols_dst = decltype(ncols_tag)::value;
                constexpr int  c_rpb       = decltype(rpb_tag)::value;
                constexpr bool c_long_k    = decltype(long_k_tag)::value;
                constexpr bool c_small_m   = decltype(small_m_tag)::value;
                std::pair<dim3, dim3> dims = calc_launch_params<type, true>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, false, false, c_long_k, c_small_m);
                if constexpr (c_rpb > 0) {
                    dims.first.x = nrows_x / c_rpb;
                }
                // RDNA4 single-token dense decode, one row and one warp per block: the time of this launch
                // depends chaotically on the grid size (gfx1201: 2048 rows of Q5_K K=2560 take 11.9 us,
                // 2032 rows 7.3 us, identical with the weights cache-hot, and moving the grid by one empty
                // block moves the slowdown). A balanced grid of at most GGML_MMVQ_RDNA4_DECODE_GRID blocks
                // walking the rows (or row pairs, see launch_ksplit) avoids it: up to -27 % at the bad sizes, and
                // no shape of an 83-shape sweep more than 1 % slower than two rows per block on the full grid. Only
                // for the types measured to gain (Q3_K loses 8-35 %: a wave now does its rows back to back) and for
                // 2048..16384 rows (17408-row FFN and lm_head weights lose 0-3 %).
                // Every row keeps its own one-warp dot product: bit-identical.
                uint32_t nrows_loop = 0;
                constexpr int c_rpb_eff = c_rpb > 0 ? c_rpb : 1;
                if (mmvq_decode_grid_loop_type(type) && table_id == MMVQ_PARAMETERS_RDNA4 && c_ncols_dst == 1 && ids == nullptr && fusion.cat2_k < 0 &&
                    c_rpb_eff <= 2 && dims.second.y == 1 && dims.first.x * c_rpb_eff == (unsigned) nrows_x &&
                    nrows_x >= 2048 && nrows_x <= 16384 && dims.first.x > GGML_MMVQ_RDNA4_DECODE_GRID) {
                    const int nblocks = dims.first.x;
                    const int iters   = (nblocks + GGML_MMVQ_RDNA4_DECODE_GRID - 1) / GGML_MMVQ_RDNA4_DECODE_GRID;
                    nrows_loop   = nrows_x;
                    dims.first.x = (nblocks + iters - 1) / iters;
                }
                if (ggml_cuda_grid_stall_pad(dims.first, dims.second, "mul_mat_vec_q_ksplit")) {
                    dims.first.x++;          // the kernel stops at nrows_loop
                    nrows_loop = nrows_x;
                }
                if (const int extra = ggml_cuda_rdna3_wave_stall_pad(dims.first, dims.second)) {
                    dims.first.x += extra;   // extra blocks: past the rows they exit at nrows_loop
                    nrows_loop = nrows_x;
                }
                mul_mat_vec_q_switch_fusion_ksplit<type, c_ncols_dst, false, false, c_rpb, c_long_k, c_small_m, q4_0_vdr4>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                    dims.first, dims.second, 0, ids_stride, stream, nrows_loop, type_dst);
            };
            // Dispatch a ksplit launch with the row-scoped nwarps: the small_m kernel
            // variant is only instantiated for the types the RDNA3_0 table widens.
            const auto launch_ksplit_sm = [&](auto ncols_tag, auto rpb_tag, auto long_k_tag) {
                constexpr int c_ncols_dst = decltype(ncols_tag)::value;
                // The RDNA3_0 band is ncols_dst <= MMVQ_MAX_BATCH_SIZE; the wider columns only
                // reach the ksplit kernel on RDNA4 builds, so no narrow variant is needed there.
                constexpr bool c_sm_type = mmvq_rdna3_0_small_m_type(type) && c_ncols_dst <= MMVQ_MAX_BATCH_SIZE;
                if constexpr (c_sm_type) {
                    if (small_m) {
                        launch_ksplit_rpb(ncols_tag, rpb_tag, long_k_tag, std::true_type{});
                    } else {
                        launch_ksplit_rpb(ncols_tag, rpb_tag, long_k_tag, std::false_type{});
                    }
                } else {
                    GGML_UNUSED(small_m);
                    launch_ksplit_rpb(ncols_tag, rpb_tag, long_k_tag, std::false_type{});
                }
            };
            const auto launch_ksplit = [&](auto ncols_tag) {
                constexpr int c_ncols_dst = decltype(ncols_tag)::value;
                // A multi-row block reads every row it owns, so a row count that is not a
                // multiple of the block height would read past the end of the weight; those
                // shapes keep one row per block, as do weights too short to fill the GPU.
                // (Only instantiated where a multi-row block exists: HIP builds, 2..8 columns.)
#if defined(GGML_USE_HIP)
                constexpr int c_rpb_weight = calc_rows_per_block_weight(type, c_ncols_dst, MMVQ_PARAMETERS_RDNA4, false, 1);
                if constexpr (c_rpb_weight > 1) {
                    // the rows the launch will actually use (Q8_0 short-K: 8-warp blocks take fewer rows;
                    // RDNA3_0 Q4_K: GGML_MMVQ_RDNA3_Q4K_WEIGHT_RPB, Q6_K: 2)
                    const int rpb_w = calc_rows_per_block_weight_host(type, c_ncols_dst, table_id, false,
                        calc_nwarps_weight(type, c_ncols_dst, table_id, long_k, small_m));
                    // gfx1100 Q8_0: two-row blocks pay from 256 blocks on (GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS)
                    const int min_blocks_w = table_id == MMVQ_PARAMETERS_RDNA3_0 && type == GGML_TYPE_Q8_0 ?
                        GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS : GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS;
                    if ((table_id == MMVQ_PARAMETERS_RDNA4 || table_id == MMVQ_PARAMETERS_RDNA3_0 || table_id == MMVQ_PARAMETERS_RDNA3_5) && rpb_w > 1 &&
                        (nrows_x % rpb_w != 0 || nrows_x < rpb_w * min_blocks_w)) {
                        if (long_k) {
                            launch_ksplit_sm(ncols_tag, std::integral_constant<int, 1>{}, std::true_type{});
                        } else {
                            launch_ksplit_sm(ncols_tag, std::integral_constant<int, 1>{}, std::false_type{});
                        }
                        return;
                    }
                    // The verify-band weight rule has no other observation: every row is bit-identical, so a build whose
                    // rule stopped firing reads the same text and the same timings as the one-row launch only differ by
                    // the win.  Same presence-only knob as the single-token Q8_0 item above.
                    if (table_id == MMVQ_PARAMETERS_RDNA3_0 && c_ncols_dst >= 2 && rpb_w > 1) {
                        mmvq_rdna3_weight_rpb_trace(type, nrows_x, c_ncols_dst, ncols_x, rpb_w);
                    }
                }
                // Single-token decode, two rows per block where a gfx1201 row sweep measured a steady win at every
                // row count (not a grid-size effect, see GGML_MMVQ_RDNA4_DECODE_GRID; above that many blocks the pairs
                // take the row loop): Q4_K / Q5_K (-1..-3 % against the one-row loop, more loads in flight per block;
                // not long-K weights above 16384 rows, e.g. 17408-row FFN up/gate, where one row is ~1 % faster),
                // IQ4_XS short-K from 6144 rows (below that the one-row loop is faster), Q8_0 short-K (8-warp blocks,
                // K 640 / 2560: -19..-37 % / -4..-6 %), Q6_K long-K at 2176..3584 rows (-6..-8 %; fewer rows lose up
                // to 4 %, 4096..5632 rows up to 12 %), Q3_K (0..-6 %; it loses 8..35 % in the row loop) and Q4_0
                // short-K (the Gemma4 26B-A4B all-Q4_0 dense weights). From 1024 rows, as in r28. Rows are
                // independent: bit-identical.
                if constexpr (c_ncols_dst == 1 && (type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                                                   type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_XS)) {
                    // RDNA3_0 (gfx1100): Q8_0 short-K up to 4096 rows, not for a dense GLU gate/up launch (fusion.gate),
                    // the shapes measured to gain there (Inkling-2 dense projections, 1024..3072 rows at K 2304 / 3072);
                    // the gemma-4 8192-row GEMV and its fused dense GLU gate/up lose on gfx1100 as two-row blocks.
                    const bool rdna3_q8 = ggml_mmvq_rdna3_two_rows_enabled() && table_id == MMVQ_PARAMETERS_RDNA3_0 &&
                        type == GGML_TYPE_Q8_0 && !long_k && nrows_x <= 4096 && fusion.gate == nullptr;
                    const bool two_rows = (table_id == MMVQ_PARAMETERS_RDNA4 || rdna3_q8) && ids == nullptr && nrows_x % 2 == 0 &&
                        nrows_x >= 2*GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS &&
                        (type == GGML_TYPE_Q8_0   ? !long_k :
                         type == GGML_TYPE_Q6_K   ? long_k && nrows_x >= 2176 && nrows_x <= 3584 :
                         type == GGML_TYPE_IQ4_XS ? !long_k && nrows_x >= 6144 :
                         type == GGML_TYPE_Q3_K   ? true : !long_k || nrows_x <= 16384);
                    if (two_rows) {
                        if (rdna3_q8) {
                            mmvq_rdna3_two_rows_trace(nrows_x, calc_nwarps(type, c_ncols_dst, table_id), ncols_x);
                        }
                        if constexpr (type == GGML_TYPE_Q4_0) {
                            // Large Q4_0 dense rows (the Gemma4 26B-A4B all-Q4_0 attn_q/k/v row concat,
                            // 8192+ rows): 8 rows per block measured +1.2 % decode over 2 rows, and
                            // the rows are independent so every row keeps its one-warp arithmetic.
                            if (nrows_x % 8 == 0 && nrows_x >= 8*GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS) {
                                if (long_k) {
                                    launch_ksplit_sm(ncols_tag, std::integral_constant<int, 8>{}, std::true_type{});
                                } else {
                                    launch_ksplit_sm(ncols_tag, std::integral_constant<int, 8>{}, std::false_type{});
                                }
                                return;
                            }
                        }
                        if (long_k) {
                            launch_ksplit_sm(ncols_tag, std::integral_constant<int, 2>{}, std::true_type{});
                        } else {
                            launch_ksplit_sm(ncols_tag, std::integral_constant<int, 2>{}, std::false_type{});
                        }
                        return;
                    }
                }
#endif // defined(GGML_USE_HIP)
                // RDNA3_5 with GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB=0: the device kernel reads a
                // template rows_per_block (0 = its constexpr policy), so pass 1 explicitly to
                // keep the launch grid and the kernel's rows per block in agreement.
                if (table_id == MMVQ_PARAMETERS_RDNA3_5 && !ggml_mmvq_rdna35_verify_rpb_enabled()) {
                    if (long_k) {
                        launch_ksplit_sm(ncols_tag, std::integral_constant<int, 1>{}, std::true_type{});
                    } else {
                        launch_ksplit_sm(ncols_tag, std::integral_constant<int, 1>{}, std::false_type{});
                    }
                } else if (long_k) {
                    launch_ksplit_sm(ncols_tag, std::integral_constant<int, 0>{}, std::true_type{});
                } else {
                    launch_ksplit_sm(ncols_tag, std::integral_constant<int, 0>{}, std::false_type{});
                }
            };

            switch (ncols_dst) {
                case 1: {
                    // Single-token decode. Block 13's item-split kernel + rpb
                    // override wins on short-K MoE rows (down/router, K < 4096),
                    // but its rpb=16 register fan-out loses on long-K dense
                    // projections (qkv/FFN K >= 4096); those use the ksplit kernel
                    // (pre-block-13 geometry) instead.
                    //
                    // Dense (non-MUL_MAT_ID) rows are ALWAYS ksplit, for every K:
                    // the multi-token dispatch below (ncols 2..8) uses ksplit
                    // unconditionally, so a dense ncols==1 row that stayed on the
                    // item-split kernel accumulated K in a different order than the
                    // verify batch and stopped being bit-identical row by row.  A
                    // ~1e-6 per-row difference is amplified by the recurrent GDN
                    // into greedy flips between --spec-type none and draft-mtp
                    // (and under --split-mode tensor, where the per-GPU K shard
                    // drops below 4096).  MoE rows keep the item-split: their
                    // multi-token path is the dedicated mul_mat_vec_q_moe kernel.
                    if (table_id >= MMVQ_PARAMETERS_RDNA2) {
                        if (!has_ids || ncols_x >= 4096) {
                            launch_ksplit(std::integral_constant<int, 1>{});
                            break;
                        }
                    }
                    dispatch(std::integral_constant<int, 1>{});
                } break;
        case 2: {
            // multi-token decode (ncols_dst = 2): MTP/NextN verify batches and
            // batched dense decode. Uses the ksplit kernel (see above): block 13's
            // item-split accumulator layout is register-bound at ncols_dst > 1.
            launch_ksplit(std::integral_constant<int, 2>{});
        } break;
        case 3: {
            // multi-token decode (ncols_dst = 3): MTP/NextN verify batches and
            // batched dense decode. Uses the ksplit kernel (see above): block 13's
            // item-split accumulator layout is register-bound at ncols_dst > 1.
            launch_ksplit(std::integral_constant<int, 3>{});
        } break;
        case 4: {
            // multi-token decode (ncols_dst = 4): MTP/NextN verify batches and
            // batched dense decode. Uses the ksplit kernel (see above): block 13's
            // item-split accumulator layout is register-bound at ncols_dst > 1.
            launch_ksplit(std::integral_constant<int, 4>{});
        } break;
        case 5: {
            // multi-token decode (ncols_dst = 5): MTP/NextN verify batches and
            // batched dense decode. Uses the ksplit kernel (see above): block 13's
            // item-split accumulator layout is register-bound at ncols_dst > 1.
            launch_ksplit(std::integral_constant<int, 5>{});
        } break;
        case 6: {
            // multi-token decode (ncols_dst = 6): MTP/NextN verify batches and
            // batched dense decode. Uses the ksplit kernel (see above): block 13's
            // item-split accumulator layout is register-bound at ncols_dst > 1.
            launch_ksplit(std::integral_constant<int, 6>{});
        } break;
        case 7: {
            // multi-token decode (ncols_dst = 7): MTP/NextN verify batches and
            // batched dense decode. Uses the ksplit kernel (see above): block 13's
            // item-split accumulator layout is register-bound at ncols_dst > 1.
            launch_ksplit(std::integral_constant<int, 7>{});
        } break;
        case 8: {
            // multi-token decode (ncols_dst = 8): MTP/NextN verify batches and
            // batched dense decode. Uses the ksplit kernel (see above): block 13's
            // item-split accumulator layout is register-bound at ncols_dst > 1.
            launch_ksplit(std::integral_constant<int, 8>{});
        } break;
        // Dense rows at ncols_dst 9..16 keep the same ksplit kernel as the 2..8 band.  The RDNA4
        // dense dispatch only reaches these when the MMQ path would take its slow non-128-row
        // "fallback" config (see ggml_cuda_mul_mat), so the reduction-order band 2..16 matches.
        case 9:  launch_ksplit(std::integral_constant<int, 9>{});  break;
        case 10: launch_ksplit(std::integral_constant<int, 10>{}); break;
        case 11: launch_ksplit(std::integral_constant<int, 11>{}); break;
        case 12: launch_ksplit(std::integral_constant<int, 12>{}); break;
        case 13: launch_ksplit(std::integral_constant<int, 13>{}); break;
        case 14: launch_ksplit(std::integral_constant<int, 14>{}); break;
        case 15: launch_ksplit(std::integral_constant<int, 15>{}); break;
        case 16: launch_ksplit(std::integral_constant<int, 16>{}); break;
                default: GGML_ABORT("fatal error"); break;
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, const ggml_type type_dst) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q4_0:
            if (!ggml_cuda_q4_0_vdr4_enabled()) {
                mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0, false>
                    (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                     nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                     nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
                break;
            }
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// The small_k and halve_iters flags of the ncols_dst == 1 kernel, halve_iters not yet masked by can_halve_iters.
template <ggml_type type>
static std::pair<bool, bool> mmvq_flags_ncols_dst_1(const int cc, const mmvq_parameter_table_id table_id, const int warp_size, const int ncols_x,
        const bool has_ids) {
    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    const     int vdr                   = get_vdr_mmvq_dense<true>(type, table_id);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&] {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, 1, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if (std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end() ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    const bool small_k = should_use_small_k();
    return {small_k, !small_k && should_halve_iters()};
}

// Grouped MMVQ is only used on NVIDIA GPUs, see ggml_cuda_mul_mat_vec_q_group_supported.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// [TAG_CONVERT_SCRATCH] the q8_1 rows of src1 for MMVQ: the ones its producer wrote, else src1 quantized into src1_q8_1
static const void * mmvq_get_src1_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_cuda_pool_alloc<char> & src1_q8_1, cudaStream_t stream) {
    if (const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1)) {
        return src1_q8_1_d;
    }
    const size_t  ts_src1     = ggml_type_size(src1->type);
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    src1_q8_1.alloc(src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1);
    quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), src1->ne[0], src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[3] / ts_src1,
        ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
    return src1_q8_1.get();
}

template <ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_group_launch(
        mmvq_group_args args, const void * vy, const int ncols_x, const int stride_col_y,
        const int warp_size, const mmvq_parameter_table_id table_id, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id, small_k);
    const int rpb    = calc_rows_per_block(type, c_ncols_dst, table_id, small_k, nwarps);
    uint32_t nblocks = 0;
    for (int m = 0; m < args.n; ++m) {
        nblocks += (args.stride_col_dst[m] + rpb - 1) / rpb;
        args.block_end[m] = nblocks;
    }

    const dim3 block_nums(nblocks, 1, 1);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    // x, dst and their strides come from args, a group has no ids, fusion, channels or samples
    const uint3 one = init_fastdiv_values(1);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, false, 0, true, mmvq_group_args>, launch_params,
        nullptr, vy, nullptr, ggml_cuda_mm_fusion_args_device{}, nullptr, (uint32_t) ncols_x, 0u, one, 0u, (uint32_t) stride_col_y, 0u,
        one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u, GGML_TYPE_F32, args);
}

template <ggml_type type>
static void mul_mat_vec_q_group_switch_ncols_dst(
        const mmvq_group_args & args, const void * vy, const int ncols_x, const int ncols_dst, const int stride_col_y,
        cudaStream_t stream) {
    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    const int                     device    = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int                     warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    static_assert(MMVQ_MAX_GROUP_BATCH_SIZE <= 4, "the switch below handles 1 to 4 src1 columns");
    switch (ncols_dst) {
        case 1:
            // small_k as each MUL_MAT alone gets it, so the outputs match the ungrouped launch; halve_iters needs the cc 12.1 table, which groups never get
            if (mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, /*has_ids =*/ false).first) {
                mul_mat_vec_q_group_launch<type, 1, true>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            } else {
                mul_mat_vec_q_group_launch<type, 1>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            }
            break;
        case 2: mul_mat_vec_q_group_launch<type, 2>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 3: mul_mat_vec_q_group_launch<type, 3>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 4: mul_mat_vec_q_group_launch<type, 4>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// Calls f with type as an std::integral_constant if MMVQ groups support it, returns whether they do.
template <typename F>
static bool mul_mat_vec_q_group_switch_type(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q4_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});    return true;
        case GGML_TYPE_Q8_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});    return true;
        case GGML_TYPE_MXFP4:   f(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});   return true;
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        case GGML_TYPE_Q4_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});    return true;
        case GGML_TYPE_Q5_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});    return true;
        case GGML_TYPE_Q6_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});    return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ4_NL:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});  return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        // a subset of weight types to limit compile time, the others run each MUL_MAT alone; not NVFP4: its MUL_MATs always carry a scale in src[2], which groups do not take
        default:                return false;
    }
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    return mul_mat_vec_q_group_switch_type(type, [](auto) {});
}

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= MMVQ_MAX_GROUP_SIZE);

    const ggml_tensor * src1 = dsts[0]->src[1];
    const int64_t       ne10 = src1->ne[0];
    const int64_t       ne11 = src1->ne[1];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1));
    GGML_ASSERT(ne11 <= MMVQ_MAX_GROUP_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1);

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * src0 = dsts[i]->src[0];
        GGML_ASSERT(dsts[i]->src[1] == src1 && ggml_is_matrix(src0) && src0->nb[0] == ggml_type_size(src0->type));
        // the weight padding is not cleared here, see ggml_cuda_mul_mat_vec_q
        GGML_ASSERT(ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        GGML_ASSERT(dsts[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[i]) && dsts[i]->ne[0] == src0->ne[1]);
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    // one launch per weight type, in the order of first appearance
    bool done[MMVQ_MAX_GROUP_SIZE] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        const ggml_type type = dsts[i]->src[0]->type;

        mmvq_group_args args = {};
        for (int j = i; j < n; ++j) {
            const ggml_tensor * src0 = dsts[j]->src[0];
            if (done[j] || src0->type != type) {
                continue;
            }
            args.x[args.n]              = src0->data;
            args.dst[args.n]            = (float *) dsts[j]->data;
            args.stride_row_x[args.n]   = src0->nb[1] / ggml_type_size(type);
            args.stride_col_dst[args.n] = dsts[j]->ne[0];
            args.n++;
            done[j] = true;
        }

        const bool supported = mul_mat_vec_q_group_switch_type(type, [&](auto type_tag) {
            mul_mat_vec_q_group_switch_ncols_dst<decltype(type_tag)::value>(args, src1_q8_1_d, ne10, ne11, ne10_padded/QK8_1, stream);
        });
        GGML_ASSERT(supported);
    }
}

#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_UNUSED_VARS(ctx, dsts, n);
    GGML_ABORT("MMVQ groups are not supported on HIP and MUSA");
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    GGML_UNUSED(type);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, bool allow_q8_1_cache) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<char> src1_q8_1_uncached(ctx.pool());

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    // Dense ncols_dst is ne1, MUL_MAT_ID ncols_dst is ne2 (== ne12); both now cover the full
    // verify band (MMVQ_MOE_MAX_BATCH_SIZE), so assert on whichever one is the column count.
    GGML_ASSERT((ids ? ne12 : ne1) <= MMVQ_MOE_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    int64_t nrows_launch = ne01;   // + the row-concat weights

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1 || (fusion->gdn_gate_seg >= 0 && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE) ||
                  // dense row concat at the verify width (ggml_cuda_mul_mat_row_concat_try_fuse)
                  (fusion->cat_x[0] != nullptr && fusion->gdn_gate_seg < 0 && dst->ne[1] <= (src0->type == GGML_TYPE_Q8_0 ? MMVQ_MAX_BATCH_SIZE : 4)));
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b. The per-token MoE scale is a second exception.
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4 || fusion->x_scale_channel_dst);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT((fusion->shared_dst->type == GGML_TYPE_F32 || fusion->shared_dst->type == GGML_TYPE_BF16) && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (void *) fusion->shared_dst->data;
            fusion_local.shared_dst_type = fusion->shared_dst->type;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ggml_type_size(fusion->shared_dst->type);
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                        (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
            if (ids) {
                const ggml_tensor * gate_ids = fusion->gate_ids != nullptr ? fusion->gate_ids : ids;
                GGML_ASSERT(gate_ids->type == GGML_TYPE_I32);
                GGML_ASSERT(gate_ids->nb[0] == sizeof(int32_t));
                GGML_ASSERT(gate_ids->ne[0] == ids->ne[0] && gate_ids->ne[1] == ids->ne[1]);
                fusion_local.gate_ids = gate_ids->data;
                fusion_local.gate_ids_stride = (uint32_t) (gate_ids->nb[1] / sizeof(int32_t));
            } else {
                GGML_ASSERT(fusion->gate_ids == nullptr);
            }
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            if (fusion->x_scale_channel_dst) {
                GGML_ASSERT(ids);
                GGML_ASSERT(ggml_nelements(fusion->x_scale) == dst->ne[1] * dst->ne[2]);
            } else {
                GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            }
            fusion_local.x_scale = fusion->x_scale->data;
        }
        fusion_local.x_scale_channel_dst = fusion->x_scale_channel_dst;
        if (fusion->conv_input) {
            GGML_ASSERT(fusion->conv_input->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->conv_states && fusion->conv_states->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->conv_kernel_size >= 2);
            fusion_local.conv_input       = fusion->conv_input->data;
            fusion_local.conv_states      = fusion->conv_states->data;
            fusion_local.conv_kernel_size = fusion->conv_kernel_size;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        // 1-token fused gate/up + GLU: publish the GLU output's Q8_1 (the down projection's input) from the kernel, so the
        // down MUL_MAT_ID finds it in the quantize cache and skips its quantize_q8_1 launch.  GGML_CUDA_MOE_GLU_Q8=0: off.
        static const bool glu_q8_on = [] { const char * e = getenv("GGML_CUDA_MOE_GLU_Q8"); return e == nullptr || atoi(e) != 0; }();
        if (allow_q8_1_cache && glu_q8_on && ids && fusion->gate && ggml_cuda_info().devices[ctx.device].warp_size == 32 &&
                dst->ne[2] == 1 && dst->ne[3] == 1 && dst->ne[0] % QK8_1 == 0 &&
                ggml_is_contiguous(dst) && dst->ne[1]*(dst->ne[0]/QK8_1) <= GGML_CUDA_MOE_GLU_Q8_CNT) {
            const int64_t ne0_padded = GGML_PAD(dst->ne[0], MATRIX_ROW_PADDING);
            bool found = false;
            void * q8 = ctx.q8_1_cache_get(dst, ctx.curr_stream_no, dst->ne[1]*ne0_padded/QK8_1*sizeof(block_q8_1),
                                           dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                                           dst->nb[1]/ts_dst, dst->nb[2]/ts_dst, dst->nb[3]/ts_dst, found);
            if (!found) {
                fusion_local.glu_q8 = (block_q8_1 *) q8;
                fusion_local.glu_q8_cnt = ctx.moe_glu_q8_counters();
                fusion_local.glu_q8_stride_channel = (uint32_t) (ne0_padded/QK8_1);
            }
            // the shared-expert lane too (its counters after the routed lanes'): the shared down projection then skips
            // its quantize_q8_1.  GGML_CUDA_MOE_SHARED_GLU_Q8=0: off.
            static const bool shared_q8_on = getenv("GGML_CUDA_MOE_SHARED_GLU_Q8") == nullptr ||
                                             atoi(getenv("GGML_CUDA_MOE_SHARED_GLU_Q8")) != 0;
            const ggml_tensor * sd = fusion->shared_dst;
            if (shared_q8_on && fusion->shared_up && sd != nullptr && sd->ne[0] == dst->ne[0] && sd->ne[1] == 1 &&
                    sd->ne[2] == 1 && sd->ne[3] == 1 && ggml_is_contiguous(sd) &&
                    (dst->ne[1] + 1)*(dst->ne[0]/QK8_1) <= GGML_CUDA_MOE_GLU_Q8_CNT) {
                const size_t ts_sd = ggml_type_size(sd->type);
                bool sfound = false;
                void * sq8 = ctx.q8_1_cache_get(sd, ctx.curr_stream_no, ne0_padded/QK8_1*sizeof(block_q8_1),
                                                sd->ne[0], sd->ne[1], sd->ne[2], sd->ne[3],
                                                sd->nb[1]/ts_sd, sd->nb[2]/ts_sd, sd->nb[3]/ts_sd, sfound);
                if (!sfound) {
                    fusion_local.shared_glu_q8 = (block_q8_1 *) sq8;
                    fusion_local.shared_glu_q8_stride = (uint32_t) (ne0_padded/QK8_1);
                    fusion_local.glu_q8_cnt = ctx.moe_glu_q8_counters();
                }
            }
        }
        // 1-token dense fused gate/up + GLU (the GLU node is elided by the pair fusion): publish the GLU
        // output's Q8_1 from the pair kernel so the dense down MUL_MAT finds it in the quantize cache and skips
        // its quantize_q8_1 launch.  Armed by ggml_cuda_glu_q8_1_mark(allow_decode) at the pair fusion site;
        // GGML_CUDA_FUSE_GLU_Q8_1=0 leaves it unarmed.  One lane: the counters are the MoE arm's, index 0.
        if (allow_q8_1_cache && !ids && fusion->gate && !fusion->dst_gate && !fusion->shared_up &&
                ctx.glu_q8_1_node == dst && ctx.glu_q8_1_mm != nullptr &&
                ggml_cuda_info().devices[ctx.device].warp_size == 32 &&
                dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
                dst->ne[0] % QK8_1 == 0 && dst->ne[1] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1) {
            const ggml_tensor * a = ctx.glu_q8_1_mm->src[1];
            const ggml_tensor * a_key = a;
            while (a_key->view_src != nullptr && a->data == a_key->view_src->data) {
                a_key = a_key->view_src;
            }
            const int64_t ne10_padded = GGML_PAD(dst->ne[0], MATRIX_ROW_PADDING);
            const int64_t nblk = dst->ne[0] / QK8_1;
            const int64_t ystr = ne10_padded / QK8_1;
            if (a->type == GGML_TYPE_F32 && a->ne[0] == dst->ne[0] && a->ne[1] == 1 && a->ne[2] == 1 && a->ne[3] == 1 &&
                    nblk > 0 && ystr <= GGML_CUDA_MOE_GLU_Q8_CNT) {
                bool found = false;
                void * q8 = ctx.q8_1_cache_get(a_key, ctx.curr_stream_no, (size_t) ystr*sizeof(block_q8_1),
                                               a->ne[0], a->ne[1], a->ne[2], a->ne[3],
                                               a->nb[1]/ts_src1, a->nb[2]/ts_src1, a->nb[3]/ts_src1, found);
                if (!found) {
                    fusion_local.glu_q8 = (block_q8_1 *) q8;
                    fusion_local.glu_q8_cnt = ctx.moe_glu_q8_counters();
                    fusion_local.glu_q8_stride_channel = (uint32_t) ystr;
                }
            }
        }
        ctx.glu_q8_1_node = nullptr;
        ctx.glu_q8_1_mm   = nullptr;
        if (fusion->dst_gate) {
            GGML_ASSERT(fusion->dst_gate->type == GGML_TYPE_F32 || fusion->dst_gate->type == GGML_TYPE_BF16);
            fusion_local.dst_gate = fusion->dst_gate->data;
            fusion_local.dst_gate_type = fusion->dst_gate->type;
        }
        for (int k = 0; k < 2 && fusion->cat_x[k] != nullptr; ++k) {
            const ggml_tensor * x = fusion->cat_x[k];
            if (x->type != src0->type) {
                GGML_ASSERT(!ids && fusion_local.cat2_k < 0 && ggml_cuda_mmvq_cat2_ok(src0->type, x->type, ggml_cuda_info().devices[ctx.device].cc) &&
                            x->ne[0] == ne00 && ggml_is_matrix(x) && x->nb[0] == ggml_type_size(x->type));
                fusion_local.cat2_k          = k;
                fusion_local.cat2_type       = x->type;
                fusion_local.cat2_stride_row = (uint32_t) (x->nb[1] / ggml_type_size(x->type));
                static const bool epi_log = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
                static bool seen = false;
                if (epi_log && !seen) {
                    seen = true;
                    fprintf(stderr, "row_concat_cat2: %s + %s tokens %d\n", ggml_type_name(src0->type),
                            ggml_type_name(x->type), (int) dst->ne[1]);
                }
            }
            GGML_ASSERT(!ids && x->ne[0] == ne00 && (x->type != src0->type || x->nb[1] == nb01) && ggml_is_matrix(x));
            GGML_ASSERT((fusion->cat_dst[k]->type == GGML_TYPE_F32 || fusion->cat_dst[k]->type == GGML_TYPE_BF16) && fusion->cat_dst[k]->ne[0] == x->ne[1]);
            // more than one token: every segment the launch's column count; its own column stride where the kernel reads
            // one (RDNA4 Q6_K / Q8_0: a contiguous or column-strided dst), else the launch's (the verify-band GDN epilogue's
            // segment)
            GGML_ASSERT(dst->ne[1] == 1 ||
                        (fusion->cat_dst[k]->ne[1] == dst->ne[1] && (fusion->cat_dst[k]->nb[1] == dst->nb[1] ||
                         ((src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q8_0) &&
                          (ggml_is_contiguous(fusion->cat_dst[k]) ||
                           (fusion->cat_dst[k]->nb[0] == ggml_type_size(fusion->cat_dst[k]->type) && fusion->cat_dst[k]->nb[1] >= fusion->cat_dst[k]->ne[0]*ggml_type_size(fusion->cat_dst[k]->type)))))));
            fusion_local.cat_x[k]   = x->data;
            fusion_local.cat_dst[k] = (void *) fusion->cat_dst[k]->data;
            fusion_local.cat_dst_type[k] = fusion->cat_dst[k]->type;
            fusion_local.cat_row[k] = nrows_launch;
            fusion_local.cat_stride_col_dst[k] = (uint32_t) (fusion->cat_dst[k]->nb[1] / ggml_type_size(fusion->cat_dst[k]->type));
            nrows_launch += x->ne[1];
        }
        if (fusion->gdn_gate_seg >= 0) {
            GGML_ASSERT(fusion->cat_x[0] != nullptr && fusion->gdn_beta_seg >= 0 && fusion->gdn_dt != nullptr && fusion->gdn_a != nullptr);
            fusion_local.gb_dt        = (const float *) fusion->gdn_dt->data;
            fusion_local.gb_a         = (const float *) fusion->gdn_a->data;
            fusion_local.gdn_gate_seg = fusion->gdn_gate_seg;
            fusion_local.gdn_beta_seg = fusion->gdn_beta_seg;
        }
    }

    // MoE down + weighted reduction fold, armed by ggml_cuda_mwr_fold_mark for this MUL_MAT_ID
    if (ids && ctx.mwr_fold_experts == dst && ggml_cuda_mwr_fold_serve_ok(ctx, dst) &&
            fusion_local.gate == nullptr && fusion_local.shared_up == nullptr &&
            fusion_local.x_bias == nullptr && fusion_local.x_scale == nullptr) {
        fusion_local.red_dst   = (float *) ctx.mwr_fold_dst->data;
        fusion_local.red_dst_type = ctx.mwr_fold_dst->type;
        fusion_local.red_bf16_add_fused = ctx.mwr_fold_bf16_add_fused;
        fusion_local.red_w     = (const float *) ctx.mwr_fold_weights->data;
        fusion_local.red_scale = ctx.mwr_fold_scale ? (const float *) ctx.mwr_fold_scale->data : nullptr;
        // the down matmul's own weight scale: this launch consumes the output in-register, so it must apply what the
        // graph's post-pass (ggml_cuda_op_mul_mat_scale) would have applied after this launch (issue #408).  It is the
        // RAW routing ids that index a per-expert scale -- the expert-cache remap would index it by slot.
        fusion_local.red_wscale = ctx.mwr_fold_wscale ? (const float *) ctx.mwr_fold_wscale->data : nullptr;
        fusion_local.red_wscale_per_expert = ctx.mwr_fold_wscale_per_expert;
        if (ctx.mwr_fold_wscale_per_expert) {
            GGML_ASSERT(ctx.mwr_fold_ids != nullptr);
            fusion_local.red_ids        = (const int32_t *) ctx.mwr_fold_ids->data;
            fusion_local.red_ids_stride = (uint32_t) (ctx.mwr_fold_ids->nb[0] / sizeof(int32_t));
        }
        fusion_local.red_cnt   = ctx.moe_red_counters();
        // the reduction's arithmetic is ONE knob, and both it and the census are decided by the family that owns
        // the reduction (moe-weighted-reduction.cu) when it arms the fold -- carried here in the context so this
        // launcher names no kernel-family symbol (patch-restructure T4, LAYER-MAP.md §5.2).
        fusion_local.red_contract = ctx.mwr_fold_contract;
        if (ctx.mwr_fold_log) GGML_LOG_INFO("MWR FOLD %s (weight scale: %s)\n", dst->name,
                ctx.mwr_fold_wscale == nullptr ? "none" : (ctx.mwr_fold_wscale_per_expert ? "per-expert" : "per-tensor"));
        ctx.mwr_done_graph = ctx.mwr_fold_graph;
        ctx.mwr_done_idx   = ctx.mwr_fold_idx;
    }
    ctx.mwr_fold_experts = nullptr;

    // If src0 is a temporary compute buffer, clear any potential padding.  A redirected expert
    // table (wip/moe-expert-cache) carries no buffer; its compact arena has no padding to clear,
    // and `ggml_nbytes(src0)` would describe the full expert count, so the memset below would run
    // far past the arena.
    if (src0->buffer != nullptr && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    // [TAG_CONVERT_SCRATCH] the producer of src1 may have written the q8_1 rows already
    void * src1_q8_1 = const_cast<void *>(ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1));
    if (src1_q8_1 == nullptr) {
        const size_t src1_q8_1_size = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;

        // Quantize src1 to Q8_1 once per graph; matmuls sharing the same src1 data
        // (views of the same tensor included) reuse the buffer.  The cache identity is the
        // root's data pointer, but the buffer is filled from this tensor's pointer, so only
        // offset-free views may take the root's entry.
        const ggml_tensor * src1_key = src1;
        while (src1_key->view_src != nullptr && src1->data == src1_key->view_src->data) {
            src1_key = src1_key->view_src;
        }
        const int64_t src1_s11 = src1->nb[1] / ts_src1;
        const int64_t src1_s12 = src1->nb[2] / ts_src1;
        const int64_t src1_s13 = src1->nb[3] / ts_src1;
        if (!allow_q8_1_cache) {
            src1_q8_1_uncached.alloc(src1_q8_1_size);
            src1_q8_1 = src1_q8_1_uncached.get();
            if (!ctx.q8_1_src_range_ok(src1, (const char *) src1->data)) {
                GGML_ABORT("fatal error");
            }
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1, ne10, src1_s11, src1_s12, src1_s13, ne10_padded, ne11, ne12, ne13, stream);
        } else {
            bool src1_q8_1_cached = false;
            src1_q8_1 = ctx.q8_1_cache_get(src1_key, ctx.curr_stream_no, src1_q8_1_size,
                                           ne10, ne11, ne12, ne13, src1_s11, src1_s12, src1_s13, src1_q8_1_cached);
            if (!src1_q8_1_cached) {
                if (!ctx.q8_1_src_range_ok(src1, (const char *) src1->data)) {
                    GGML_ABORT("fatal error");
                }
                quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1, ne10, src1_s11, src1_s12, src1_s13, ne10_padded, ne11, ne12, ne13, stream);
            }
        }
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    // 7 and 8 tokens, large Q4_K matrix on RDNA3_0: the activation in the order the kernel reads it, repacked once per graph
    if (allow_q8_1_cache && !ids && fusion == nullptr && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16) && dst->ne[1] == src1->ne[1] &&
            mmvq_use_x2_half(src0, src1, ggml_cuda_info().devices[ctx.device].cc)) {
        const ggml_tensor * src1_key = src1;
        while (src1_key->view_src != nullptr && src1->data == src1_key->view_src->data) {
            src1_key = src1_key->view_src;
        }
        const int64_t nblocks = ne11*s11;
        GGML_ASSERT(nblocks > 0 && (nblocks % 2) == 0);   // one record pair per two block_q8_1
        bool cached = false;
        void * y = ctx.q8_1_cache_get(src1_key, ctx.curr_stream_no, nblocks*sizeof(block_q8_1x2_half), ne10, ne11, ne12, ne13,
                                      src1->nb[1]/ts_src1, src1->nb[2]/ts_src1, src1->nb[3]/ts_src1, cached, /*layout=*/ 1);
        if (!cached) {
            const int npairs = (int) (nblocks/2);
            ggml_cuda_kernel_launch(mmvq_q8_1_to_x2_half, ggml_cuda_kernel_launch_params(dim3((npairs + 255)/256), dim3(256), 0, stream),
                (const block_q8_1 *) src1_q8_1, (block_q8_1x2_half *) y, npairs);
        }
        mmvq_launch_x2_half(src0, y, dst, s11, stream);
        return;
    }

    // Speculative verify (2..16 columns, dense matrix, no fusion, no ids): the WMMA iu8 family, whose cost
    // is nearly flat in the column count.  OPT-IN (`--wmma-verify N`, alias GGML_CUDA_WMMA_MMVQ=N, floor 0 =
    // off), RDNA4 only, and it declines every shape it does not cover so the K-split kernel takes it.  It is
    // width-split by design (1 column stays on this kernel), which is the documented GREEDY-PURITY.md
    // exception -- with the floor at its default of 0 nothing here is reached and the block's own contract
    // is unchanged.
    if (!ids && fusion == nullptr && dst->type == GGML_TYPE_F32 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            ggml_cuda_mmvq_wmma(src0->type, src0->data, src1_q8_1, (float *) dst_d, ne00, ne01, s01,
                                (int) ncols_dst, stride_col_y, stride_col_dst, stream)) {
        return;
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1, ids_d, fusion_local, dst_d, ne00,
        nrows_launch,      ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream, dst->type);
}

// Fused SSM gate/beta projections: two Q8_0 matmuls over the same input, plus
// the gating chain. gate = softplus(alpha*x + dt) * a; beta = sigmoid(beta*x).
// Grid: (nrows, 1), block: (warp_size, nwarps), nwarps per row. Each workgroup
// computes one row of both outputs for all ncols tokens; each token keeps the
// single-token accumulation order, so the verify band matches decode bit for bit.
template <int nwarps, int ncols>
static __global__ void ssm_gate_beta_fused_q8_0(
        const void * vx_alpha, const void * vx_beta, const block_q8_1 * y,
        const float * dt, const float * ssm_a,
        float * dst_gate, float * dst_beta,
        const int nrows, const int ncols_x, const int stride_col_y) {
    ssm_gate_beta_q8_0_row<nwarps, ncols>(blockIdx.x, threadIdx.y, threadIdx.x, vx_alpha, vx_beta, y, dt, ssm_a,
                                          dst_gate, dst_beta, nrows, ncols_x, stride_col_y);
}

void ggml_cuda_op_ssm_gate_beta(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_alpha, const ggml_tensor * src0_beta, const ggml_tensor * src1,
        const ggml_tensor * dt, const ggml_tensor * ssm_a,
        ggml_tensor * dst_gate, ggml_tensor * dst_beta, int64_t m_rows, ggml_cuda_gate_beta_q8_rows * defer) {
    GGML_ASSERT(src0_alpha->type == GGML_TYPE_Q8_0 && src0_beta->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst_gate->type == GGML_TYPE_F32 && dst_beta->type == GGML_TYPE_F32);
    GGML_ASSERT(src0_alpha->ne[0] == src0_beta->ne[0] && src0_alpha->ne[1] == src0_beta->ne[1]);
    GGML_ASSERT(ggml_nelements(dst_gate) == ggml_nelements(dst_beta));

    cudaStream_t stream = ctx.stream();
    const size_t ts_src1 = ggml_type_size(src1->type);

    // Quantize src1 to Q8_1 once per graph; reuse the same buffer as the other
    // matmuls over this input.  The cache identity is the root's data pointer, but the
    // buffer is filled from this tensor's pointer, so only offset-free views may take
    // the root's entry.
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const size_t src1_q8_1_size = src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    const ggml_tensor * src1_key = src1;
    while (src1_key->view_src != nullptr && src1->data == src1_key->view_src->data) {
        src1_key = src1_key->view_src;
    }
    const int64_t src1_s11 = src1->nb[1] / ts_src1;
    const int64_t src1_s12 = src1->nb[2] / ts_src1;
    const int64_t src1_s13 = src1->nb[3] / ts_src1;
    bool src1_q8_1_cached = false;
    void * src1_q8_1 = ctx.q8_1_cache_get(src1_key, ctx.curr_stream_no, src1_q8_1_size,
                                          src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                                          src1_s11, src1_s12, src1_s13, src1_q8_1_cached);
    if (!src1_q8_1_cached) {
        if (!ctx.q8_1_src_range_ok(src1, src1->data)) {
            GGML_ABORT("fatal error");
        }
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1,
                               src1->ne[0], src1_s11, src1_s12, src1_s13, ne10_padded,
                               src1->ne[1], src1->ne[2], src1->ne[3], stream);
    }

    const int nrows = src0_alpha->ne[1];
    const int ncols = src1->ne[1];
    GGML_ASSERT(ncols >= 1 && ncols <= MMVQ_MAX_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1);
    GGML_ASSERT(ggml_nelements(dst_gate) == nrows*ncols);
    GGML_ASSERT(ggml_is_contiguous(dst_gate) && ggml_is_contiguous(dst_beta));
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    // This fusion must reproduce the standalone dense mmvq *weight* launch it replaces, at every
    // width of the band (1..MMVQ_MAX_BATCH_SIZE tokens), so nwarps comes from the same selector.  calc_nwarps_weight() is that
    // launch's selector (Q8_0 with K < 4096 takes the wide block on RDNA4); pinning plain
    // calc_nwarps() here reduced K with a different warp count than the unfused chain the verify
    // batch runs, so W = 1 and W >= 2 disagreed by ULPs and a near-tie flipped after a few hundred
    // tokens -- a width-impurity that confounds every plain-vs-draft-mtp coherence check.  It is a
    // no-op for K >= 4096 (long_k), so the long-K models keep the pinned single-token order.
    const bool long_k = src1->ne[0] >= 4096;
    // wip/nwarps: this kernel replaces the standalone dense mmvq weight launch, so it takes
    // the same row-scoped nwarps (M = the weight's row count; the launch dims of the kernel
    // it replaces are chosen by calc_nwarps_weight(..., small_m) in mul_mat_vec_q_switch_ncols_dst).
    const bool small_m = get_device_table_id(cc) == MMVQ_PARAMETERS_RDNA3_0 &&
        mmvq_rdna3_0_small_m_weight(GGML_TYPE_Q8_0, m_rows > 0 ? m_rows : nrows);
    const int nwarps = calc_nwarps_weight(GGML_TYPE_Q8_0, ncols, get_device_table_id(cc), long_k, small_m);
    const dim3 block_nums(nrows);
    const dim3 block_dims(32, nwarps);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    const int stride_col_y = ne10_padded / QK8_1;
    if (defer != nullptr) {
        // the rows another launch computes (the caller checked the matching block): the Q8_1 input is ready from here on
        GGML_ASSERT(nwarps == 8 || nwarps == 2);
        defer->x_alpha      = src0_alpha->data;
        defer->x_beta       = src0_beta->data;
        defer->y            = (const block_q8_1 *) src1_q8_1;
        defer->dt           = (const float *) dt->data;
        defer->a            = (const float *) ssm_a->data;
        defer->dst_gate     = (float *) dst_gate->data;
        defer->dst_beta     = (float *) dst_beta->data;
        defer->nrows        = nrows;
        defer->ncols_x      = (int) src1->ne[0];
        defer->stride_col_y = stride_col_y;
        defer->ncols        = ncols;
        return;
    }
    const auto launch = [&](auto nwarps_c, auto ncols_c) {
        constexpr int NW = decltype(nwarps_c)::value;
        constexpr int NC = decltype(ncols_c)::value;
        ggml_cuda_kernel_launch(ssm_gate_beta_fused_q8_0<NW, NC>, launch_params,
            src0_alpha->data, src0_beta->data, (const block_q8_1 *) src1_q8_1, (const float *) dt->data, (const float *) ssm_a->data,
            (float *) dst_gate->data, (float *) dst_beta->data, nrows, src1->ne[0], stride_col_y);
    };
    const auto launch_nw = [&](auto nwarps_c) {
        switch (ncols) {
            case 1:  launch(nwarps_c, std::integral_constant<int, 1>{}); break;
            case 2:  launch(nwarps_c, std::integral_constant<int, 2>{}); break;
            case 3:  launch(nwarps_c, std::integral_constant<int, 3>{}); break;
            case 4:  launch(nwarps_c, std::integral_constant<int, 4>{}); break;
            case 5:  launch(nwarps_c, std::integral_constant<int, 5>{}); break;
            case 6:  launch(nwarps_c, std::integral_constant<int, 6>{}); break;
            case 7:  launch(nwarps_c, std::integral_constant<int, 7>{}); break;
            case 8:  launch(nwarps_c, std::integral_constant<int, 8>{}); break;
            default: GGML_ASSERT(false); break;
        }
    };
    switch (nwarps) {
        case 1:  launch_nw(std::integral_constant<int, 1>{}); break;
        case 2:  launch_nw(std::integral_constant<int, 2>{}); break;
        case 4:  launch_nw(std::integral_constant<int, 4>{}); break;
        case 8:  launch_nw(std::integral_constant<int, 8>{}); break;
        default: GGML_ASSERT(false); break;
    }

}

// Fused SSM pre-scan chain: conv + silu, l2_norm(q, k) and the gate/beta
// projections in one kernel. Replaces ssm_conv (+silu), l2_norm_pair and
// ssm_gate_beta. Grid: (n_qk_heads + n_v_heads + ceil(n_v_heads/4), 1),
// block: (128, 1).
//   [0, n_qk_heads): q head b (threads 0..31) + k head b (threads 32..63);
//                    threads 0..63 each handle 4 channels, accumulating the L2
//                    sum in the same order as l2_norm_pair (cols tid, tid+32,
//                    tid+64, tid+96). Threads 64..127 idle.
//   [n_qk_heads, +n_v_heads): v head, one channel per thread.
//   remainder: gate/beta, one head per warp.
template <int nwarps>
static __global__ void ssm_conv_l2_gatebeta_fused(
        const float * conv_input, const float * conv_w,
        const block_q8_0 * w_alpha, const block_q8_0 * w_beta, const block_q8_1 * y,
        const float * dt, const float * ssm_a,
        float * q_norm, float * k_norm, float * v_raw,
        float * dst_gate, float * dst_beta,
        const int d_conv, const int head_k_dim, const int n_qk_heads,
        const int head_v_dim, const int n_v_heads,
        const float eps, const int ncols_x) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int n_qk_ch = head_k_dim * n_qk_heads;

    if (bidx >= n_qk_heads + n_v_heads) {
        // gate/beta: nwarps per head, heads_per_block heads per block. The
        // per-lane loop and the cross-warp reduction replicate mul_mat_vec_q
        // (nwarps) so the sums are bit-identical to the unfused mmvq path used
        // by verify batches.
        constexpr int warp_size = 32;
        constexpr int threads_per_head = nwarps * warp_size;
        constexpr int heads_per_block = (128 / threads_per_head) > 0 ? 128 / threads_per_head : 1;
        const int head = (bidx - n_qk_heads - n_v_heads) * heads_per_block + tid / threads_per_head;
        const bool valid = head < n_v_heads;
        const int tid_in_head = tid % threads_per_head;
        const int lane = tid_in_head % 32;
        const int warp_in_head = tid_in_head / 32;
        constexpr int qk = 32;
        constexpr int qi = QI8_0;
        constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
        const int blocks_per_row_x = ncols_x / qk;
        const block_q8_0 * w_a = w_alpha + (int64_t) head * blocks_per_row_x;
        const block_q8_0 * w_b = w_beta  + (int64_t) head * blocks_per_row_x;
        float sum_alpha = 0.0f;
        float sum_beta  = 0.0f;
        const int blocks_per_iter = vdr * nwarps * warp_size / qi;
        if (valid) {
            for (int kbx = tid_in_head / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx; // qk == QK8_1
                const int kqs = vdr * (tid_in_head % (qi/vdr));
                sum_alpha += vec_dot_q8_0_q8_1(w_a, &y[kby], kbx, kqs);
                sum_beta  += vec_dot_q8_0_q8_1(w_b, &y[kby], kbx, kqs);
            }
        }
        __shared__ float sh_alpha[heads_per_block][nwarps > 1 ? nwarps-1 : 1][warp_size];
        __shared__ float sh_beta[heads_per_block][nwarps > 1 ? nwarps-1 : 1][warp_size];
        if (valid && warp_in_head > 0) {
            sh_alpha[head % heads_per_block][warp_in_head-1][lane] = sum_alpha;
            sh_beta[head % heads_per_block][warp_in_head-1][lane] = sum_beta;
        }
        __syncthreads();
        if (warp_in_head > 0 || !valid) {
            return;
        }
        for (int l = 0; l < nwarps-1; ++l) {
            sum_alpha += sh_alpha[head % heads_per_block][l][lane];
            sum_beta  += sh_beta[head % heads_per_block][l][lane];
        }
        sum_alpha = warp_reduce_sum<warp_size>(sum_alpha);
        sum_beta  = warp_reduce_sum<warp_size>(sum_beta);
        if (lane == 0) {
            dst_gate[head] = ssm_op_softplus(sum_alpha + dt[head]) * ssm_a[head];
            dst_beta[head] = ssm_op_sigmoid(sum_beta);
        }
        return;
    }

    if (bidx >= n_qk_heads) {
        // v head: one channel per thread
        if (tid >= head_v_dim) {
            return;
        }
        const int c = 2*n_qk_ch + (bidx - n_qk_heads)*head_v_dim + tid;
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sumf += conv_input[c*d_conv + j] * conv_w[c*d_conv + j];
        }
        v_raw[c] = ggml_cuda_op_silu_single(sumf);
        return;
    }

    // q head (warp 0) / k head (warp 1): conv + silu, 4 channels per thread
    if (tid >= 64) {
        return;
    }
    const bool is_k = tid >= 32;
    const int  lane = tid % 32;
    const int  base = is_k ? n_qk_ch : 0;
    float *    dst_qk = is_k ? k_norm : q_norm;
    float      xv[4];
    float      tmp = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = lane + 32*r;
        const int c   = base + bidx*head_k_dim + col;
        // same arithmetic as ssm_conv_f32: load into registers, then
        // accumulate the weighted sum (identical rounding)
        float sumf = 0.0f;
        float x4[15] = { 0.0f };
        float w4[15] = { 0.0f };
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            x4[j] = conv_input[c*d_conv + j];
            w4[j] = conv_w[c*d_conv + j];
        }
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sumf += x4[j] * w4[j];
        }
        xv[r] = ggml_cuda_op_silu_single(sumf);
        tmp  = __fmaf_rn(xv[r], xv[r], tmp);
    }
    tmp = warp_reduce_sum<32>(tmp);
    const float scale = rsqrtf(fmaxf(tmp, eps * eps));
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        dst_qk[bidx*head_k_dim + lane + 32*r] = scale * xv[r];
    }
}

void ggml_cuda_op_ssm_conv_l2_gatebeta(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * conv_input, const ggml_tensor * conv_w,
        const ggml_tensor * src0_alpha, const ggml_tensor * src0_beta, const ggml_tensor * src1,
        const ggml_tensor * dt, const ggml_tensor * ssm_a,
        ggml_tensor * q_norm, ggml_tensor * k_norm, ggml_tensor * v_raw,
        ggml_tensor * dst_gate, ggml_tensor * dst_beta,
        const int head_k_dim, const int n_qk_heads,
        const int head_v_dim, const int n_v_heads, const float eps) {
    GGML_ASSERT(conv_input->type == GGML_TYPE_F32 && conv_w->type == GGML_TYPE_F32);
    GGML_ASSERT(src0_alpha->type == GGML_TYPE_Q8_0 && src0_beta->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && q_norm->type == GGML_TYPE_F32);
    GGML_ASSERT(k_norm->type == GGML_TYPE_F32 && v_raw->type == GGML_TYPE_F32);
    GGML_ASSERT(dst_gate->type == GGML_TYPE_F32 && dst_beta->type == GGML_TYPE_F32);
    GGML_ASSERT(src0_alpha->ne[0] == src0_beta->ne[0] && src0_alpha->ne[1] == src0_beta->ne[1]);
    GGML_ASSERT(ggml_nelements(dst_gate) == ggml_nelements(dst_beta));

    cudaStream_t stream = ctx.stream();
    const size_t ts_src1 = ggml_type_size(src1->type);

    // Quantize src1 to Q8_1 once per graph; reuse the same buffer as the other
    // matmuls over this input.  The cache identity is the root's data pointer, but the
    // buffer is filled from this tensor's pointer, so only offset-free views may take
    // the root's entry.
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const size_t src1_q8_1_size = src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    const ggml_tensor * src1_key = src1;
    while (src1_key->view_src != nullptr && src1->data == src1_key->view_src->data) {
        src1_key = src1_key->view_src;
    }
    const int64_t src1_s11 = src1->nb[1] / ts_src1;
    const int64_t src1_s12 = src1->nb[2] / ts_src1;
    const int64_t src1_s13 = src1->nb[3] / ts_src1;
    bool src1_q8_1_cached = false;
    void * src1_q8_1 = ctx.q8_1_cache_get(src1_key, ctx.curr_stream_no, src1_q8_1_size,
                                          src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                                          src1_s11, src1_s12, src1_s13, src1_q8_1_cached);
    if (!src1_q8_1_cached) {
        if (!ctx.q8_1_src_range_ok(src1, src1->data)) {
            GGML_ABORT("fatal error");
        }
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1,
                               src1->ne[0], src1_s11, src1_s12, src1_s13, ne10_padded,
                               src1->ne[1], src1->ne[2], src1->ne[3], stream);
    }

    const int d_conv  = conv_w->ne[0];
    const int ncols_x = src1->ne[0];

    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    // wip/nwarps: the alpha/beta dot products here replace the dense mmvq weight launches the
    // verify band runs, so they take the same row-scoped nwarps (M = the weight's row count).
    const int nwarps = get_device_table_id(cc) == MMVQ_PARAMETERS_RDNA3_0
                     ? calc_nwarps_weight(GGML_TYPE_Q8_0, 1, get_device_table_id(cc), false,
                                          mmvq_rdna3_0_small_m_weight(GGML_TYPE_Q8_0, src0_alpha->ne[1]))
                     : calc_nwarps(GGML_TYPE_Q8_0, 1, get_device_table_id(cc));
    const int threads_per_head = nwarps * 32;
    const int heads_per_block = (128 / threads_per_head) > 0 ? 128 / threads_per_head : 1;
    const dim3 block_nums(n_qk_heads + n_v_heads + (n_v_heads + heads_per_block - 1) / heads_per_block);
    const dim3 block_dims(heads_per_block * threads_per_head);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    const auto launch = [&](auto nwarps_c) {
        constexpr int NW = decltype(nwarps_c)::value;
        ggml_cuda_kernel_launch(ssm_conv_l2_gatebeta_fused<NW>, launch_params,
            (const float *) conv_input->data, (const float *) conv_w->data,
            (const block_q8_0 *) src0_alpha->data, (const block_q8_0 *) src0_beta->data, (const block_q8_1 *) src1_q8_1,
            (const float *) dt->data, (const float *) ssm_a->data,
            (float *) q_norm->data, (float *) k_norm->data, (float *) v_raw->data,
            (float *) dst_gate->data, (float *) dst_beta->data,
            d_conv, head_k_dim, n_qk_heads, head_v_dim, n_v_heads, eps, ncols_x);
    };
    switch (nwarps) {
        case 1:  launch(std::integral_constant<int, 1>{}); break;
        case 2:  launch(std::integral_constant<int, 2>{}); break;
        case 4:  launch(std::integral_constant<int, 4>{}); break;
        case 8:  launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ASSERT(false); break;
    }
}


// Fused shared-expert output: down projection plus the gate and residual adds.
// dst = down(swiglu) * sigmoid(gate(x)) + moe_out + ffn_residual.
// Two kernels: the gate is a per-token scalar dot over the shared input, computed by a tiny
// kernel (grid: (ncols), block: (warp_size)); the down projection then reads it (grid:
// (nrows, ncols), block: (warp_size, nwarps), nwarps per row).  Both serve the whole
// decode/verify band and pin their reduction orders to the single-token ones, so every width
// computes each (row, token) bit-identically.
static __global__ void shexp_gate_sigmoid(
        const float * vx_gate, const float * x_gate, float * dst, const int k_gate, const int64_t sx_gate) {
    const int tid = threadIdx.x;
    constexpr int warp_size = 32;
    const int t = blockIdx.x;
    const float * x_gate_t = x_gate + (int64_t) t * sx_gate;

    float sum_gate = 0.0f;
#pragma unroll 8
    for (int i = tid; i < k_gate; i += warp_size) {
        sum_gate += vx_gate[i] * x_gate_t[i];
    }
    sum_gate = warp_reduce_sum<warp_size>(sum_gate);
    if (tid == 0) {
        dst[t] = ssm_op_sigmoid(sum_gate);
    }
}

// One block per output row, the whole decode/verify band in registers: the weight row is read once
// per (row, k-block) and reused for every token, instead of once per (row, token).  The token only
// selects the input/output columns, so each token keeps the single-token kernel's per-thread
// accumulation order and the same cross-warp reduction order -- every (row, token) result is
// bit-identical at every width (the decode == verify invariant, GREEDY-PURITY.md §19).
template <int nwarps, int ncols_dst>
static __global__ void shexp_down_gated_q8_0(
        const void * vx_down, const block_q8_1 * y_swiglu, const float * gate_sig,
        const float * moe_out, const float * ffn_residual,
        float * dst, const int k_down, const int stride_col_y, const int nrows_dst) {
    const int row = blockIdx.x;
    constexpr int warp_size = 32;
    const int tid = warp_size*threadIdx.y + threadIdx.x;
    constexpr int qk = 32; // Q8_0 block size
    constexpr int qi = QI8_0; // int32 per Q8_0 block
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;

    const int blocks_per_row_x = k_down / qk;
    const block_q8_0 * wd = (const block_q8_0 *) vx_down + (int64_t) row * blocks_per_row_x;

    float sum_down[ncols_dst];
#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
        sum_down[t] = 0.0f;
    }

    const int blocks_per_iter = vdr * nwarps*warp_size / qi;
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kqs = vdr * (tid % (qi/vdr));
        // the weight block is read once and reused by every token of the band
#pragma unroll
        for (int t = 0; t < ncols_dst; ++t) {
            sum_down[t] += vec_dot_q8_0_q8_1(wd, &y_swiglu[(int64_t) t*stride_col_y + kbx], kbx, kqs);
        }
    }

    // cross-warp reduction, same order as mul_mat_vec_q (and per token, as the single-token kernel)
    __shared__ float sh_down[nwarps > 1 ? nwarps-1 : 1][ncols_dst][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int t = 0; t < ncols_dst; ++t) {
            sh_down[threadIdx.y-1][t][threadIdx.x] = sum_down[t];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int t = 0; t < ncols_dst; ++t) {
#pragma unroll
        for (int l = 0; l < nwarps-1; ++l) {
            sum_down[t] += sh_down[l][t][threadIdx.x];
        }
        sum_down[t] = warp_reduce_sum<warp_size>(sum_down[t]);
    }

    if (threadIdx.x == 0) {
        // The chain this replaces rounds each of its three nodes on its own
        //   gated   = down * gate_sig   (separate MUL kernel, rounded)
        //   ffn_out = gated + moe_out   (separate ADD kernel, rounded)
        //   dst     = ffn_out + ffn_residual
        // so the epilogue owes the same three roundings, and it owed them by MECHANISM, not by comment:
        // the previous `__fmul_rn(a, b) + c + d` was contracted into v_fma_f32 / v_fmac_f32 on HIP (issue
        // #377), i.e. one rounding where the chain has two.  mmvq_mul_rn/mmvq_add_rn pin it (inline asm on
        // HIP, the same terms as before on CUDA).  The fused path still differs from the chain through the
        // GATE's reduction order (shexp_gate_sigmoid, see `ggml_cuda_shexp_down_gate_try_fuse`), which is a
        // separate, documented difference and not this epilogue's.  Every instantiation now rounds the same
        // way at every width, so decode == verify holds by construction (GREEDY-PURITY.md §19, §102).
#pragma unroll
        for (int t = 0; t < ncols_dst; ++t) {
            const int64_t o       = (int64_t) t * nrows_dst + row;
            const float   gated   = mmvq_mul_rn(sum_down[t], gate_sig[t]);
            const float   ffn_out = mmvq_add_rn(gated, moe_out[o]);
            dst[o] = mmvq_add_rn(ffn_out, ffn_residual[o]);
        }
    }
}

void ggml_cuda_op_shexp_down_gate(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_down, const ggml_tensor * swiglu,
        const ggml_tensor * w_gate, const ggml_tensor * x_gate,
        const ggml_tensor * moe_out, const ggml_tensor * ffn_residual,
        ggml_tensor * dst) {
    GGML_ASSERT(w_down->type == GGML_TYPE_Q8_0 && w_gate->type == GGML_TYPE_F32);
    GGML_ASSERT(swiglu->type == GGML_TYPE_F32 && x_gate->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    // GGML_CUDA_SHEXP_GATE_DEBUG=1: one line per fused launch (issue #377).  The census is not optional for
    // a change here -- the fused and the unfused arm can read the SAME greedy text, and the prefill KLD prints
    // 0.000000 (the epilogue's rounding moves the output by ~1e-7), so a text or KLD arm alone cannot say
    // whether this kernel ran at all (GREEDY-PURITY.md §102.5).  The kill switch
    // GGML_CUDA_DISABLE_SHEXP_DOWN_GATE=1 (the matcher's) is the non-vacuity arm: it must print nothing.
    static const bool shexp_gate_debug = getenv("GGML_CUDA_SHEXP_GATE_DEBUG") != nullptr;
    if (shexp_gate_debug) {
        GGML_LOG_INFO("SHEXP DOWN GATE %s ncols=%d exact=1\n", dst->name, (int) dst->ne[1]);
    }

    cudaStream_t stream = ctx.stream();
    const size_t ts_src1 = ggml_type_size(swiglu->type);

    // Quantize the swiglu to Q8_1 once per graph.  The cache identity is the root's data
    // pointer, but the buffer is filled from this tensor's pointer, so only offset-free
    // views may take the root's entry.
    const int64_t ne10_padded = GGML_PAD(swiglu->ne[0], MATRIX_ROW_PADDING);
    const size_t q8_1_size = swiglu->ne[3]*swiglu->ne[2] * swiglu->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    const ggml_tensor * src1_key = swiglu;
    while (src1_key->view_src != nullptr && swiglu->data == src1_key->view_src->data) {
        src1_key = src1_key->view_src;
    }
    const int64_t s11 = swiglu->nb[1] / ts_src1;
    const int64_t s12 = swiglu->nb[2] / ts_src1;
    const int64_t s13 = swiglu->nb[3] / ts_src1;
    bool cached = false;
    void * y_swiglu = ctx.q8_1_cache_get(src1_key, ctx.curr_stream_no, q8_1_size,
                                         swiglu->ne[0], swiglu->ne[1], swiglu->ne[2], swiglu->ne[3],
                                         s11, s12, s13, cached);
    if (!cached) {
        if (!ctx.q8_1_src_range_ok(swiglu, swiglu->data)) {
            GGML_ABORT("fatal error");
        }
        quantize_row_q8_1_cuda(swiglu->data, swiglu->type, y_swiglu,
                               swiglu->ne[0], s11, s12, s13, ne10_padded,
                               swiglu->ne[1], swiglu->ne[2], swiglu->ne[3], stream);
    }

    // The gate is a per-token scalar dot over the shared input (ncols = the decode/verify band).
    // Compute it in a tiny kernel, then the down projection reads it.  The scratch is a pool
    // allocation: stream ordering keeps it valid for both launches.
    const int64_t ncols = dst->ne[1];
    GGML_ASSERT(ncols >= 1 && ncols <= MMVQ_MAX_BATCH_SIZE && swiglu->ne[1] == ncols && x_gate->ne[1] == ncols &&
                moe_out->ne[1] == ncols && ffn_residual->ne[1] == ncols);
    GGML_ASSERT(moe_out->nb[1] == moe_out->nb[0]*moe_out->ne[0] &&
                ffn_residual->nb[1] == ffn_residual->nb[0]*ffn_residual->ne[0] &&
                dst->nb[1] == dst->nb[0]*dst->ne[0]);
    ggml_cuda_pool_alloc<float> gate_scratch(ctx.pool(), ncols);
    {
        const dim3 block_nums(ncols);
        const dim3 block_dims(32);
        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(shexp_gate_sigmoid, lp,
            (const float *) w_gate->data, (const float *) x_gate->data, gate_scratch.get(), w_gate->ne[0],
            x_gate->nb[1] / (int64_t) sizeof(float));
    }

    const int nrows = dst->ne[0];
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    // nwarps is pinned to the single-token value: it sets blocks_per_iter and hence the
    // reduction order of the down projection, so a width-dependent nwarps would make the
    // verify batch arithmetically different from the decode (the decode == verify invariant).
    // wip/nwarps: it also has to be the row-scoped value of the launch it replaces.
    const bool small_m = get_device_table_id(cc) == MMVQ_PARAMETERS_RDNA3_0 && mmvq_rdna3_0_small_m_weight(GGML_TYPE_Q8_0, nrows);
    const int nwarps = calc_nwarps_weight(GGML_TYPE_Q8_0, 1, get_device_table_id(cc), false, small_m);
    const int stride_col_y = (int) (ne10_padded / QK8_1);
    // One block per row: the band is block-internal (ncols_dst), so the weight row is read once for
    // all tokens.  This keeps grid.x at nrows regardless of the batch width (the per-token grid
    // duplicated the whole block -- its two barriers, the reduction and the epilogue -- per token).
    const dim3 block_nums(nrows);
    const dim3 block_dims(32, nwarps);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    const auto launch = [&](auto nwarps_c, auto ncols_c) {
        constexpr int NW = decltype(nwarps_c)::value;
        constexpr int NC = decltype(ncols_c)::value;
        ggml_cuda_kernel_launch(shexp_down_gated_q8_0<NW, NC>, launch_params,
            w_down->data, (const block_q8_1 *) y_swiglu, gate_scratch.get(),
            (const float *) moe_out->data, (const float *) ffn_residual->data,
            (float *) dst->data, w_down->ne[0], stride_col_y, nrows);
    };
    const auto launch_ncols = [&](auto nwarps_c) {
        switch (ncols) {
            case 1:  launch(nwarps_c, std::integral_constant<int, 1>{}); break;
            case 2:  launch(nwarps_c, std::integral_constant<int, 2>{}); break;
            case 3:  launch(nwarps_c, std::integral_constant<int, 3>{}); break;
            case 4:  launch(nwarps_c, std::integral_constant<int, 4>{}); break;
            case 5:  launch(nwarps_c, std::integral_constant<int, 5>{}); break;
            case 6:  launch(nwarps_c, std::integral_constant<int, 6>{}); break;
            case 7:  launch(nwarps_c, std::integral_constant<int, 7>{}); break;
            case 8:  launch(nwarps_c, std::integral_constant<int, 8>{}); break;
            default: GGML_ASSERT(false); break;
        }
    };
    switch (nwarps) {
        case 1:  launch_ncols(std::integral_constant<int, 1>{}); break;
        case 2:  launch_ncols(std::integral_constant<int, 2>{}); break;
        case 4:  launch_ncols(std::integral_constant<int, 4>{}); break;
        case 8:  launch_ncols(std::integral_constant<int, 8>{}); break;
        default: GGML_ASSERT(false); break;
    }
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream, (dst->type == GGML_TYPE_BF16 ? GGML_TYPE_BF16 : GGML_TYPE_F32));

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

// qwen4exp IQ4_NL/Q8_0 routed down projection fused with the 10-expert weighted sum (ported from
// halo-box/strix-llama.cpp, ggml_cuda_mul_mat_id_weighted_rdna3_5): compute all selected experts
// for one output row in a wave and apply their routing weights immediately, avoiding the
// [n_embd, n_used] intermediate and its separate reduction launch. Single-token (n_tokens == 1)
// only - gated by the _ok() shape checks. RDNA3.5 only (B parity).
template <int n_expert_used>
__launch_bounds__(32, 8)
static __global__ void mul_mat_id_iq4_nl_weighted_rdna3_5(
        const void * vx_ptr, const block_q8_1 * y, const int32_t * ids, const float * weights, float * dst,
        const int nrows, const int blocks_per_row, const int stride_row_x, const int stride_channel_x,
        const int stride_y) {
    constexpr int qi        = ggml_cuda_type_traits<GGML_TYPE_IQ4_NL>::qi;
    constexpr int vdr       = VDR_Q4_0_Q8_1_MMVQ;
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int lane = threadIdx.x;
    const int row  = blockIdx.x;
    if (row >= nrows) {
        return;
    }

    float result = 0.0f;
#pragma unroll
    for (int ex = 0; ex < n_expert_used; ++ex) {
        const int channel = ids[ex];
        const int x_off = channel * stride_channel_x + row * stride_row_x;
        float sum = 0.0f;
        for (int kbx = lane / (qi/vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
            const int kqs = vdr * (lane % (qi/vdr));
            sum += vec_dot_iq4_nl_q8_1(vx_ptr, y + ex * stride_y + kbx, x_off + kbx, kqs);
        }
        sum = warp_reduce_sum<warp_size>(sum);
        const float term = mmvq_mul_rn(sum, weights[ex]);
        result = ex == 0 ? term : mmvq_add_rn(result, term);
    }

    if (lane == 0) {
        dst[row] = result;
    }
}

template <int n_expert_used>
__launch_bounds__(32, 8)
static __global__ void mul_mat_id_q8_0_weighted_rdna3_5(
        const void * vx_ptr, const block_q8_1 * y, const int32_t * ids, const float * weights, float * dst,
        const int nrows, const int blocks_per_row, const int stride_row_x, const int stride_channel_x,
        const int stride_y) {
    constexpr int qi        = QI8_0;
    constexpr int vdr       = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int lane = threadIdx.x;
    const int row  = blockIdx.x;
    if (row >= nrows) {
        return;
    }

    float result = 0.0f;
#pragma unroll
    for (int ex = 0; ex < n_expert_used; ++ex) {
        const int channel = ids[ex];
        const int x_off = channel * stride_channel_x + row * stride_row_x;
        float sum = 0.0f;
        for (int kbx = lane / (qi/vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
            const int kqs = vdr * (lane % (qi/vdr));
            sum += vec_dot_q8_0_q8_1(vx_ptr, y + ex * stride_y + kbx, x_off + kbx, kqs);
        }
        sum = warp_reduce_sum<warp_size>(sum);
        const float term = mmvq_mul_rn(sum, weights[ex]);
        result = ex == 0 ? term : mmvq_add_rn(result, term);
    }

    if (lane == 0) {
        dst[row] = result;
    }
}

bool ggml_cuda_mul_mat_id_weighted_rdna3_5_ok(
        const ggml_tensor * experts, const ggml_tensor * weights, const ggml_tensor * dst) {
    if (experts->op != GGML_OP_MUL_MAT_ID ||
            (experts->src[0]->type != GGML_TYPE_IQ4_NL && experts->src[0]->type != GGML_TYPE_Q8_0) ||
            experts->src[1]->type != GGML_TYPE_F32 || experts->src[2]->type != GGML_TYPE_I32 ||
            experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * w   = experts->src[0];
    const ggml_tensor * y   = experts->src[1];
    const ggml_tensor * ids = experts->src[2];
    const int64_t n_used = ids->ne[0];
    // RDNA3_5: see ggml_cuda_rdna3_5_dense_glu_disabled (ggml-cuda.cu).  This weighted-down
    // tail is single-token-only too, so keep it opt-in on that arch as well - otherwise a
    // 1-token decode and an n-token verify of the same MoE layer are not bit-identical.
    static const bool enable = [] {
        const char * env = getenv("GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return enable && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
        n_used == 10 && w->ne[0] == 640 && w->ne[1] == 2560 && w->ne[2] == 512 && w->ne[3] == 1 &&
        y->ne[0] == 640 && ggml_nelements(y) == 640 * n_used && ggml_is_contiguous(y) &&
        ggml_nelements(ids) == n_used && ggml_is_contiguous(ids) &&
        weights->ne[0] == 1 && weights->ne[1] == n_used && ggml_nelements(weights) == n_used && ggml_is_contiguous(weights) &&
        ggml_nelements(experts) == 2560 * n_used && ggml_is_contiguous(experts) &&
        ggml_nelements(dst) == 2560 && ggml_is_contiguous(dst);
}

void ggml_cuda_mul_mat_id_weighted_rdna3_5(
        ggml_backend_cuda_context & ctx, const ggml_tensor * experts, const ggml_tensor * weights, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_mul_mat_id_weighted_rdna3_5_ok(experts, weights, dst));
    const ggml_tensor * w   = experts->src[0];
    const ggml_tensor * y   = experts->src[1];
    const ggml_tensor * ids = experts->src[2];
    constexpr int n_used = 10;
    constexpr int ncols  = 640;
    constexpr int nrows  = 2560;
    constexpr int nblocks = ncols / QK8_1;

    ggml_cuda_pool_alloc<block_q8_1> y_q8(ctx.pool(), n_used * nblocks);
    quantize_row_q8_1_cuda(
        y->data, y->type, y_q8.get(),
        ncols,
        y->nb[1] / sizeof(float), y->nb[2] / sizeof(float), y->nb[3] / sizeof(float),
        y->ne[0], y->ne[1], y->ne[2], y->ne[3], ctx.stream());

    const ggml_cuda_kernel_launch_params params(nrows, 32, 0, ctx.stream());
    if (w->type == GGML_TYPE_IQ4_NL) {
        ggml_cuda_kernel_launch(mul_mat_id_iq4_nl_weighted_rdna3_5<n_used>, params,
            w->data, y_q8.get(), (const int32_t *) ids->data, (const float *) weights->data, (float *) dst->data,
            nrows, nblocks, (int) (w->nb[1] / ggml_type_size(w->type)),
            (int) (w->nb[2] / ggml_type_size(w->type)), nblocks);
    } else {
        ggml_cuda_kernel_launch(mul_mat_id_q8_0_weighted_rdna3_5<n_used>, params,
            w->data, y_q8.get(), (const int32_t *) ids->data, (const float *) weights->data, (float *) dst->data,
            nrows, nblocks, (int) (w->nb[1] / ggml_type_size(w->type)),
            (int) (w->nb[2] / ggml_type_size(w->type)), nblocks);
    }
}


// qwen4exp IQ4_NL/Q8_0 routed down projection followed by the 10-expert weighted sum: compute all
// selected experts for one output row in a wave and apply their routing weights immediately,
// avoiding the [n_embd, n_used] intermediate and its separate reduction launch.  Single-token only
// (n_tokens == 1, gate in ggml_cuda_mul_mat_id_weighted_rdna3_5_ok).  GGML_CUDA_DISABLE_WEIGHTED_DOWN=1
// turns it off.  Not redirect-safe while the MoE expert cache is active, so it stands down then.
int ggml_cuda_mul_mat_id_weighted_down_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_weighted_down = [] { const char * e = getenv("GGML_CUDA_DISABLE_WEIGHTED_DOWN"); return e != nullptr && std::atoi(e); }();
    ggml_tensor * node = cgraph->nodes[i];
    if (disable_weighted_down || moe_cache_enabled() || moe_cache_has_pending_promises() ||
            node->op != GGML_OP_MUL_MAT_ID ||
            i + 20 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_MUL) {
        return 0;
    }
    constexpr int n_used = 10;
    constexpr int n_ops  = 2 + n_used + (n_used - 1);
    ggml_tensor * mul = cgraph->nodes[i + 1];
    const ggml_tensor * experts = ggml_are_same_shape(mul, mul->src[0]) ? mul->src[0] : mul->src[1];
    const ggml_tensor * weights = experts == mul->src[0] ? mul->src[1] : mul->src[0];
    const int output_idx = i + n_ops - 1;
    ggml_tensor * output = cgraph->nodes[output_idx];
    bool valid = experts == node && node->ne[1] == n_used &&
        ggml_cuda_mul_mat_id_weighted_rdna3_5_ok(experts, weights, output);

    for (int j = 0; valid && j < n_used; ++j) {
        const ggml_tensor * view = cgraph->nodes[i + 2 + j];
        valid = view->op == GGML_OP_VIEW && view->src[0] == mul &&
            view->ne[0] == mul->ne[0] && view->ne[1] == mul->ne[2] && view->ne[2] == 1 && view->ne[3] == 1 &&
            view->nb[0] == sizeof(float) && view->nb[1] == mul->nb[2] && view->view_offs == size_t(j) * mul->nb[1];
    }
    const int add_start = i + 2 + n_used;
    if (valid) {
        const ggml_tensor * first = cgraph->nodes[add_start];
        valid = first->op == GGML_OP_ADD && first->src[0] == cgraph->nodes[i + 2] && first->src[1] == cgraph->nodes[i + 3];
    }
    for (int j = 2; valid && j < n_used; ++j) {
        const ggml_tensor * add = cgraph->nodes[add_start + j - 1];
        valid = add->op == GGML_OP_ADD && add->src[0] == cgraph->nodes[add_start + j - 2] && add->src[1] == cgraph->nodes[i + 2 + j];
    }
    if (valid) {
        std::vector<ggml_op> ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL };
        ops.insert(ops.end(), n_used, GGML_OP_VIEW);
        ops.insert(ops.end(), n_used - 1, GGML_OP_ADD);
        const int out_nodes[] = { output_idx };
        if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops.data(), out_nodes, 1) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
            ggml_cuda_mul_mat_id_weighted_rdna3_5(ctx, experts, weights, output);
            return n_ops - 1;
        }
    }
    return 0;
}


// Dual-output mmvq fusion: two matmuls over the same activation with the same output shape (e.g. the
// K and V projections of an attention layer).  The first matmul computes both results; the gate
// result is written to the second matmul's destination.  Returns j - i when fused.
int ggml_cuda_mul_mat_dual_output_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    // Same concurrent-branch rule as the row concat: the pair may straddle two branch streams.
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * mm_a = cgraph->nodes[i];
    if (!(mm_a->flags & GGML_TENSOR_FLAG_COMPUTE) || !ggml_cuda_should_fuse_mul_mat_vec_q(mm_a)) {
        return 0;
    }
    for (int j = i + 1; j < std::min(cgraph->n_nodes, i + 8); ++j) {
        ggml_tensor * mid = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(mid)) {
            continue;
        }
        if (mid->op != GGML_OP_MUL_MAT || !(mid->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                mid->src[1] != mm_a->src[1] || mid->ne[0] != mm_a->ne[0] ||
                mid->ne[1] != mm_a->ne[1] || mid->ne[2] != mm_a->ne[2] ||
                mid->src[0] == mm_a->src[0] || mid->src[0]->type != mm_a->src[0]->type ||
                !ggml_cuda_should_fuse_mul_mat_vec_q(mid)) {
            break;
        }
        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.gate     = mid->src[0];
        fusion_data.dst_gate = mid;
        const ggml_tensor * mm_a_ids = mm_a->op == GGML_OP_MUL_MAT_ID ? mm_a->src[2] : nullptr;
        ggml_cuda_mul_mat_vec_q(ctx, mm_a->src[0], mm_a->src[1], mm_a_ids, mm_a, &fusion_data);
        return j - i;
    }
    return 0;
}

// GDN gate / beta epilogue (Qwen3.5 / 3.6 / 3.8 ssm_alpha and ssm_beta of a type mmvq_gdn_epi_type takes; Q8_0 has the
// prescan and gate/beta kernels): the chains after the two matmuls,
//   alpha: RESHAPE -> ADD(dt) -> SOFTPLUS -> MUL(ssm_a),   beta: RESHAPE -> SIGMOID,
// as the nodes directly after node `last` (any interleaving, nothing else in between) run as the epilogue of their
// launch, which writes the MUL and SIGMOID outputs.  Returns the index of the last chain node, 0 when there is no match.
// The ADD / MUL operand order does not matter (one IEEE add / multiply).  GGML_CUDA_FUSE_GDN_EPI=0: off.
// Direct form (NemoChonk, one token; it also takes Q8_0, mmvq_gdn_epi_direct_type -- the Q8_0 pair of the RESHAPE form
// stays with the prescan kernels): both chains read their matmul itself (no RESHAPE) and beta may have more rows
// than alpha (r steps per head); the epilogue indexes dt / a by the row within the alpha segment only, so nothing else
// changes.  Both chains take the same form.  GGML_CUDA_GDN_EPI_DIRECT=0: off.


int mmvq_gdn_epi_find(const ggml_cgraph * cgraph, const int first, const int last, ggml_tensor * const * mm,
                             const int n_mm, const int * mm_idx, mmvq_gdn_epi_m & m, const int max_cols) {
    if (!ggml_cuda_gdn_epi_enabled()) {
        return 0;
    }
    const ggml_tensor * view[3] = { nullptr, nullptr, nullptr };   // the RESHAPE of mm[k]
    int view_idx[3] = { -1, -1, -1 };
    const ggml_tensor * add = nullptr;
    const ggml_tensor * sp  = nullptr;
    int add_idx = -1, sp_idx = -1, gate_idx = -1, beta_idx = -1;
    static const bool direct_env = [] { const char * e = getenv("GGML_CUDA_GDN_EPI_DIRECT"); return e == nullptr || atoi(e) != 0; }();
    // the direct form (NemoChonk, one token) is RDNA3/RDNA4; the RESHAPE form keeps its existing table policy
    const int  cc_direct = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool direct_on = direct_env && (GGML_CUDA_CC_IS_RDNA3(cc_direct) || GGML_CUDA_CC_IS_RDNA4(cc_direct));
    const auto view_of = [&](const ggml_tensor * t) {
        for (int k = 0; k < n_mm; ++k) {
            if (view[k] != nullptr && t == view[k]) {
                return k;
            }
            if (direct_on && view[k] == nullptr && t == mm[k]) {
                return k;
            }
        }
        return -1;
    };
    int end = 0;
    for (int k = last + 1; k < std::min(cgraph->n_nodes, last + 12) && end == 0; ++k) {
        ggml_tensor * t = cgraph->nodes[k];
        int v = -1;
        if (t->op == GGML_OP_RESHAPE && m.gate != nullptr && t->src[0] == m.gate) {
            // the gate's own RESHAPE (a view, nothing to run)
        } else if (t->op == GGML_OP_RESHAPE) {
            for (int q = 0; q < n_mm; ++q) {
                if (t->src[0] == mm[q] && view[q] == nullptr) {
                    v = q;
                }
            }
            if (v < 0) {
                return 0;
            }
            view[v] = t;
            view_idx[v] = k;
        } else if (t->op == GGML_OP_ADD && add == nullptr && (view_of(t->src[0]) >= 0 || view_of(t->src[1]) >= 0)) {
            const bool s0 = view_of(t->src[0]) >= 0;
            m.ia = view_of(s0 ? t->src[0] : t->src[1]);
            m.dt = s0 ? t->src[1] : t->src[0];
            add = t;
            add_idx = k;
        } else if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SOFTPLUS && add != nullptr && t->src[0] == add) {
            sp = t;
            sp_idx = k;
        } else if (t->op == GGML_OP_MUL && sp != nullptr && (t->src[0] == sp || t->src[1] == sp) && m.gate == nullptr) {
            m.gate = t;
            m.a = t->src[0] == sp ? t->src[1] : t->src[0];
            gate_idx = k;
        } else if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID && m.beta == nullptr && view_of(t->src[0]) >= 0) {
            m.ib = view_of(t->src[0]);
            m.beta = t;
            beta_idx = k;
        } else {
            return 0;
        }
        if (m.gate != nullptr && m.beta != nullptr) {
            end = k;
        }
    }
    if (end == 0 || m.ia < 0 || m.ib < 0 || m.ia == m.ib) {
        return 0;
    }
    const ggml_tensor * x_a = mm[m.ia];
    const ggml_tensor * x_b = mm[m.ib];
    const int64_t nvh = x_a->ne[0];
    const auto f32c = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); };
    const bool direct = view_idx[m.ia] < 0 && view_idx[m.ib] < 0;
    // max_cols > 1 (the RDNA4 verify row concat only): the direct form at 2..max_cols columns, each column a token; dt / ssm_a
    // are per head (broadcast over the tokens) and the epilogue indexes them by the row alone, so every column takes the
    // one-token expression.  The RESHAPE form stays one-token here (the verify band has ggml_cuda_gdn_epi_verify_try_fuse).
    const int64_t ncols = x_a->ne[1];
    if (direct && !(direct_on && ncols >= 1 && ncols <= max_cols && x_b->ne[1] == ncols && x_a->ne[2] == 1 && x_b->ne[2] == 1 &&
                    x_a->ne[3] == 1 && x_b->ne[3] == 1 && (add->src[0] == x_a || add->src[1] == x_a) && m.beta->src[0] == x_b &&
                    (ncols == 1 || (ggml_are_same_shape(m.gate, x_a) && ggml_are_same_shape(m.beta, x_b))))) {
        return 0;
    }
    if (!direct && x_a->ne[1] != 1 && max_cols > 1) {
        return 0;
    }
    if (x_a->src[0]->type != x_b->src[0]->type ||
            !(direct ? mmvq_gdn_epi_direct_type(x_a->src[0]->type) : mmvq_gdn_epi_type(x_a->src[0]->type)) ||
            (!direct && (x_b->ne[0] != nvh || !ggml_are_same_shape(x_a, x_b))) || !f32c(x_a) || !f32c(x_b) || !f32c(add) || !f32c(sp) || !f32c(m.gate) || !f32c(m.beta) ||
            !f32c(m.dt) || !f32c(m.a) || m.dt->ne[0] != nvh || ggml_nelements(m.dt) != nvh || m.a->ne[0] != nvh || ggml_nelements(m.a) != nvh ||
            ggml_nelements(add) != ggml_nelements(x_a) || ggml_nelements(m.gate) != ggml_nelements(x_a) ||
            ggml_nelements(m.beta) != ggml_nelements(x_b) || (!direct && (view_idx[m.ia] < 0 || view_idx[m.ib] < 0))) {
        return 0;
    }
    // the intermediates have no consumer outside the chain
    const int idxs[8] = { mm_idx[m.ia], mm_idx[m.ib], view_idx[m.ia], add_idx, sp_idx, gate_idx, view_idx[m.ib], beta_idx };
    const ggml_op ops[8] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
                             GGML_OP_RESHAPE, GGML_OP_UNARY };
    const int idxs_d[6] = { mm_idx[m.ia], mm_idx[m.ib], add_idx, sp_idx, gate_idx, beta_idx };
    const ggml_op ops_d[6] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_UNARY };
    const int outs[2] = { gate_idx, beta_idx };
    if (direct ? !ggml_can_fuse_subgraph_ext(cgraph, idxs_d, 6, ops_d, outs, 2) : !ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops, outs, 2)) {
        return 0;
    }
    // Memory: the launch reads only the weights, the activation's Q8_1 copy (quantized by an earlier launch), dt and ssm_a,
    // and writes the MUL and SIGMOID outputs and any other matmul of the group.  The chain's intermediates are never
    // materialized, so the allocator placing the MUL / SIGMOID in place over them (it does, in most layers) is harmless;
    // the generic window check (ggml_cuda_check_fusion_memory_ranges) counts those reads and declined ~29 of 30 layers.
    // What must hold: dt / ssm_a are weights (not compute-buffer copies) and no written tensor overlaps them -- plus,
    // when the activation is ALREADY Q8_1, the activation itself: there is no quantize launch then, so the kernel
    // reads it in place and the allocator handing a written output its block would corrupt rows still to be read.
    // (With an F32/F16/BF16 activation the copy above is what is read, which is why the overlap is harmless there.)
    const auto weight = [](const ggml_tensor * t) {
        return t->buffer != nullptr && ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    };
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a), b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    if (!weight(m.dt) || !weight(m.a)) {
        return 0;
    }
    const ggml_tensor * act      = mm[0]->src[1];
    const bool          act_copy = act->type != GGML_TYPE_Q8_1;
    for (int k = -2; k < n_mm; ++k) {
        const ggml_tensor * w = k == -2 ? m.gate : k == -1 ? m.beta : (k != m.ia && k != m.ib) ? mm[k] : nullptr;
        if (w != nullptr && (overlap(w, m.dt) || overlap(w, m.a) || (!act_copy && overlap(w, act)))) {
            return 0;
        }
    }
    GGML_UNUSED(first);
    return end;
}

// GGML_CUDA_GDN_EPI_LOG=1: one line the first time each epilogue launch runs at each token width (proves the fusion
// fires, and shows the 5..8-token verify band separately from the 2..4 band).
void mmvq_gdn_epi_log(const char * what, const ggml_tensor * x, const int ncols) {
    static const bool on = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
    static bool seen[3][MMVQ_MAX_BATCH_SIZE + 1] = {};
    const int w = ncols == 1 ? 0 : strcmp(what, "verify concat") == 0 ? 2 : 1;   // the row-concat verify fold has its own line
    const int k = ncols >= 1 && ncols <= MMVQ_MAX_BATCH_SIZE ? ncols : MMVQ_MAX_BATCH_SIZE;
    if (on && !seen[w][k]) {
        seen[w][k] = true;
        fprintf(stderr, "gdn_epi: %s %s rows %d K %d tokens %d\n", what, ggml_type_name(x->src[0]->type), (int) x->ne[0],
                (int) x->src[0]->ne[0], ncols);
    }
}

// Dense row concat: two or three 1-token matmuls over the same activation with the same weight type and K (e.g. the
// V, K and Q projections of an attention layer) run as one ksplit launch, the rows of the others appended after the
// largest weight.  Every row keeps its own unchanged dot product.  RDNA3_0: the launch config depends on the row count
// only through small_m and the rows per block, which must agree for each weight and the total.  RDNA4: a row's dot
// product does not depend on the row count at all (one warp, no small_m); the total may take two rows per block, so
// every segment must have an even row count (Qwen3-30B-A3B -1 launch per layer).
// Returns the index offset of the last fused matmul.  GGML_CUDA_MMVQ_ROW_CONCAT=0: off; GGML_CUDA_MMVQ_ROW_CONCAT_RDNA4=0:
// off on RDNA4 only.
int ggml_cuda_mul_mat_row_concat_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVQ_ROW_CONCAT"); return e == nullptr || atoi(e) != 0; }();
    static const bool on_rdna4 = [] { const char * e = getenv("GGML_CUDA_MMVQ_ROW_CONCAT_RDNA4"); return e == nullptr || atoi(e) != 0; }();
    ggml_tensor * node = cgraph->nodes[i];
    const mmvq_parameter_table_id table_id = get_device_table_id(ggml_cuda_info().devices[ctx.device].cc);
    // Members on different concurrent-branch streams would all run on node i's stream (as cpy-batch,
    // decline then -- the branch streams are event-ordered, not stream-ordered, against each other).
    const bool rdna3_table = table_id == MMVQ_PARAMETERS_RDNA3_0 || table_id == MMVQ_PARAMETERS_RDNA3_5;
    if (!on || node->op != GGML_OP_MUL_MAT || !ctx.stream_context().concurrent_events.empty() ||
            (!rdna3_table && !(table_id == MMVQ_PARAMETERS_RDNA4 && on_rdna4))) {
        return 0;
    }
    const int cc_cat = ggml_cuda_info().devices[ctx.device].cc;
    // the verify width (2..4 tokens), RDNA4, Q6_K and Q8_0 (GDN attn_qkv + attn_gate, attention q / k / v; NemoChonk GDN
    // q / k / v and wg / alpha / beta): the segments' row counts may differ (own column strides); a row's dot product does
    // not depend on the launch's rows per block or row count (nwarps from the type and K only, no small_m), so every
    // segment only has to be a multiple of the largest rows per block (4).
    // GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0: one token only, as before.
    static const bool on_verify = [] { const char * e = getenv("GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY"); return e == nullptr || atoi(e) != 0; }();
    const int64_t T = node->ne[1];
    // Q8_0 too (NemoChonk GDN q / k / v and wg / alpha / beta; RDNA3_0 Q8_0 verify row concat): GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8=0:
    // Q6_K only on RDNA4, and no verify row concat on RDNA3_0.
    static const bool on_verify_q8 = [] { const char * e = getenv("GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8"); return e == nullptr || atoi(e) != 0; }();
    // 5..8 tokens (two sequences' verify batches in one pass): Q8_0 at short K only, see ggml_cuda_verify_folds_wide
    const bool wide_ok = T <= MMVQ_MAX_BATCH_SIZE && node->src[0]->type == GGML_TYPE_Q8_0 && node->src[0]->ne[0] < 4096 &&
        ggml_cuda_verify_folds_wide(cc_cat);
    const bool verify_rdna4 = T > 1 && (T <= 4 || wide_ok) && on_verify && table_id == MMVQ_PARAMETERS_RDNA4 &&
        (node->src[0]->type == GGML_TYPE_Q6_K || (on_verify_q8 && node->src[0]->type == GGML_TYPE_Q8_0));
    // RDNA3_0/RDNA3_5: Q8_0 only, every matmul of the group the same type, K, row stride and output shape (one column
    // stride for the launch)
    const bool verify_rdna3 = T > 1 && T <= 4 && on_verify && on_verify_q8 && rdna3_table &&
        node->src[0]->type == GGML_TYPE_Q8_0;
    if (T > 1 && !verify_rdna4 && !verify_rdna3) {
        return 0;
    }
    const auto ok = [&](const ggml_tensor * t) {
        if (t->op != GGML_OP_MUL_MAT) {
            return false;
        }
        if (T > 1 && (t->src[0]->type != node->src[0]->type || (verify_rdna3 && (t->ne[0] != node->ne[0] || t->nb[1] != node->nb[1])))) {
            return false;
        }
        const bool same  = t->src[0]->type == node->src[0]->type;
        const bool other = !same && t != node && (ggml_cuda_mmvq_cat2_ok(node->src[0]->type, t->src[0]->type, cc_cat) ||
                                                  ggml_cuda_mmvq_cat2_ok(t->src[0]->type, node->src[0]->type, cc_cat));
        return t->op == GGML_OP_MUL_MAT && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && t->src[1] == node->src[1] &&
               (same || other) && t->src[0]->ne[0] == node->src[0]->ne[0] &&
               (!same || t->src[0]->nb[1] == node->src[0]->nb[1]) && ggml_is_matrix(t->src[0]) && t->src[0]->buffer != nullptr &&
               ggml_backend_buffer_get_usage(t->src[0]->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
               t->ne[1] == T && t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t) &&
               ggml_cuda_should_fuse_mul_mat_vec_q(t, T > 1);
    };
    if (!ok(node)) {
        return 0;
    }
    ggml_tensor * mm[3] = { node, nullptr, nullptr };
    int mm_idx[3] = { i, -1, -1 };
    int n_mm = 1;
    int last = i;
    for (int j = i + 1; j < std::min(cgraph->n_nodes, i + 8) && n_mm < 3; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (!ok(t) || t->src[0] == node->src[0]) {
            break;
        }
        mm_idx[n_mm] = j;
        mm[n_mm++] = t;
        last = j;
    }
    if (n_mm < 2) {
        return 0;
    }
    // mixed types: the launch takes the K-quant type (the largest such tensor), and exactly one tensor is the Q6_K one
    ggml_type main_type = node->src[0]->type;
    int n_b = 0;
    for (int k = 0; k < n_mm; ++k) {
        if (mm[k]->src[0]->type != node->src[0]->type) {
            main_type = ggml_cuda_mmvq_cat2_ok(mm[k]->src[0]->type, node->src[0]->type, cc_cat) ? mm[k]->src[0]->type : main_type;
        }
    }
    for (int k = 0; k < n_mm; ++k) {
        n_b += mm[k]->src[0]->type != main_type;
    }
    if (n_b > 1) {
        // keep the same-type prefix only (the previous behaviour)
        int keep = 1;
        while (keep < n_mm && mm[keep]->src[0]->type == node->src[0]->type) {
            ++keep;
        }
        n_mm = keep;
        main_type = node->src[0]->type;
        if (n_mm < 2) {
            return 0;
        }
        last = i;
        for (int j = i + 1, c = 1; j < cgraph->n_nodes && c < n_mm; ++j) {
            if (cgraph->nodes[j] == mm[c]) {
                last = j;
                ++c;
            }
        }
    }
    int main_k = -1;
    for (int k = 0; k < n_mm; ++k) {
        if (mm[k]->src[0]->type == main_type && (main_k < 0 || mm[k]->ne[0] > mm[main_k]->ne[0])) {
            main_k = k;
        }
    }
    // the kernel's row guards use the launch tensor's row count, so no segment may be larger than it, and a
    // segment that runs the launch type's body must share its row stride (one stride is passed for every
    // same-type row block; a padded view would otherwise be read at the wrong offset)
    for (int k = 0; k < n_mm; ++k) {
        if (mm[k]->ne[0] > mm[main_k]->ne[0]) {
            return 0;
        }
        if (mm[k]->src[0]->type == main_type && mm[k]->src[0]->nb[1] != mm[main_k]->src[0]->nb[1]) {
            return 0;
        }
    }
    const ggml_type type = main_type;
    const bool long_k = node->src[0]->ne[0] >= 4096;
    int64_t total = 0;
    for (int k = 0; k < n_mm; ++k) {
        total += mm[k]->ne[0];
    }
    if (verify_rdna4) {
        // the launcher picks 1, 2 or GGML_MMVQ_RDNA4_WEIGHT_RPB (4) rows per block for Q6_K and Q8_0 at 2..8 columns
        constexpr int rpb = 4;
        bool all_small = true;
        for (int k = 0; k < n_mm; ++k) {
            if (mm[k]->ne[0] % rpb != 0) {
                return 0;
            }
            all_small = all_small && mm[k]->ne[0] <= 256;
        }
        // small projections only (GDN ssm_beta / ssm_alpha): the verify-band GDN gate / beta epilogue takes those
        if (all_small) {
            return 0;
        }
    } else if (T > 1) {
        // the verify-width launch configuration of the launcher (ksplit dispatch): nwarps and small_m from the row count,
        // rows per block from nwarps, one row per block when the rows are not a multiple of it or too few blocks; every
        // segment's own launch must take what the concatenated launch takes
        const bool is_30 = table_id == MMVQ_PARAMETERS_RDNA3_0;
        const auto small_m_of = [&](int64_t n) { return is_30 && mmvq_rdna3_0_small_m_weight(type, n); };
        const auto rpb_of = [&](int64_t n) {
            const int rpb_w = calc_rows_per_block_weight_host(type, (int) T, table_id, false,
                                                              calc_nwarps_weight(type, (int) T, table_id, long_k, small_m_of(n)));
            const int64_t min_blocks = is_30 ? GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS : GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS;
            return rpb_w > 1 && (n % rpb_w != 0 || n < (int64_t) rpb_w * min_blocks) ? 1 : rpb_w;
        };
        // the launcher's one-row fallback above is compiled only where a multi-row Q8_0 block exists at these widths
        static_assert(calc_rows_per_block_weight(GGML_TYPE_Q8_0, 2, MMVQ_PARAMETERS_RDNA4, false, 1) > 1 &&
                      calc_rows_per_block_weight(GGML_TYPE_Q8_0, 4, MMVQ_PARAMETERS_RDNA4, false, 1) > 1,
                      "verify row concat: the launcher's rows-per-block fallback must be compiled for Q8_0 at 2..4 columns");
        const bool sm  = small_m_of(total);
        const int  rpb = rpb_of(total);
        for (int k = 0; k < n_mm; ++k) {
            const int64_t n = mm[k]->ne[0];
            if (small_m_of(n) != sm || rpb_of(n) != rpb) {
                return 0;
            }
        }
        // a concatenated grid in gfx1100's second dispatch-stall band (ggml_cuda_rdna3_wave_stall_pad: the last 32 waves
        // below two full loads, not padded) would stall where the two launches did not: keep them apart
        if (is_30) {
            const int64_t slots = (int64_t) ggml_cuda_info().devices[ctx.device].nsm * 64;
            const int64_t waves = (total / rpb) * calc_nwarps_weight(type, (int) T, table_id, long_k, sm);
            if (waves >= 2*slots - 32 && waves <= 2*slots) {
                return 0;
            }
        }
    } else if (table_id == MMVQ_PARAMETERS_RDNA4) {
        for (int k = 0; k < n_mm; ++k) {
            if (mm[k]->ne[0] % 2 != 0) {
                return 0;
            }
        }
    } else {
        // the launcher may take two rows per block for a short-K Q8_0 GEMV on RDNA3_0 too (GGML_MMVQ_RDNA3_TWO_ROWS),
        // chosen from the concatenated row count (even, 2*GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS..4096): every segment
        // boundary must then be even
        const bool is_30 = table_id == MMVQ_PARAMETERS_RDNA3_0;
        if (is_30 && type == GGML_TYPE_Q8_0 && !long_k && ggml_mmvq_rdna3_two_rows_enabled() && total % 2 == 0 &&
                total >= 2*GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS && total <= 4096) {
            for (int k = 0; k < n_mm; ++k) {
                if (mm[k]->ne[0] % 2 != 0) {
                    return 0;
                }
            }
        }
        const auto small_m_of = [&](int64_t n) { return is_30 && mmvq_rdna3_0_small_m_weight(type, n); };
        const bool small_m = small_m_of(total);
        const int rpb = calc_rows_per_block_weight_host(type, 1, table_id, false,
                                                        calc_nwarps_weight(type, 1, table_id, long_k, small_m));
        const int min_blocks = is_30 && type == GGML_TYPE_Q8_0 ? GGML_MMVQ_RDNA3_Q8_0_MIN_BLOCKS :
                               GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS;
        for (int k = 0; k < n_mm; ++k) {
            const int64_t n = mm[k]->ne[0];
            if (small_m_of(n) != small_m ||
                    (rpb > 1 && (n % rpb != 0 || n < rpb * min_blocks))) {
                return 0;
            }
        }
    }
    ggml_cuda_mm_fusion_args_host fusion_data{};
    // GDN gate / beta epilogue: alpha and beta write their chains' MUL / SIGMOID outputs (same layout, the matmul
    // node keeps the shape), the launch skips to the end of the chains
    bool same_type = true;
    for (int k = 0; k < n_mm; ++k) {
        same_type = same_type && mm[k]->src[0]->type == type;
    }
    // RDNA4 verify width (2..8 tokens, Q8_0, short K: the kernels the launch switch instantiates): the direct-form epilogue and
    // the concat elision below also run at T > 1.  GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS=0: one token only, as before.
    static const bool verify_folds_on = [] { const char * e = getenv("GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS"); return e == nullptr || atoi(e) != 0; }();
    const bool verify_folds = T > 1 && verify_rdna4 && verify_folds_on && type == GGML_TYPE_Q8_0 && !long_k;
    mmvq_gdn_epi_m gm;
    const int gdn_end = same_type && (T == 1 || verify_folds) ? mmvq_gdn_epi_find(cgraph, i, last, mm, n_mm, mm_idx, gm, (int) T) : 0;
    ggml_tensor out_c[2];
    ggml_tensor * out[3] = { mm[0], mm[1], mm[2] };
    if (gdn_end > 0) {
        out_c[0] = *mm[gm.ia];
        out_c[0].data = gm.gate->data;
        out_c[1] = *mm[gm.ib];
        out_c[1].data = gm.beta->data;
        out[gm.ia] = &out_c[0];
        out[gm.ib] = &out_c[1];
        fusion_data.gdn_dt = gm.dt;
        fusion_data.gdn_a  = gm.a;
    }
    for (int k = 0, c = 0; k < n_mm; ++k) {
        if (k != main_k) {
            fusion_data.cat_x[c]   = mm[k]->src[0];
            fusion_data.cat_dst[c] = out[k];
            ++c;
            if (gdn_end > 0 && k == gm.ia) {
                fusion_data.gdn_gate_seg = c;
            } else if (gdn_end > 0 && k == gm.ib) {
                fusion_data.gdn_beta_seg = c;
            }
        } else if (gdn_end > 0 && k == gm.ia) {
            fusion_data.gdn_gate_seg = 0;
        } else if (gdn_end > 0 && k == gm.ib) {
            fusion_data.gdn_beta_seg = 0;
        }
    }
    if (gdn_end > 0) {
        mmvq_gdn_epi_log(T == 1 ? "decode" : "verify concat", mm[gm.ia], (int) T);
    }
    if (T > 1) {
        static const bool log = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
        static bool seen[2][MMVQ_MAX_BATCH_SIZE + 1] = {};
        const int li = type == GGML_TYPE_Q6_K ? 0 : type == GGML_TYPE_Q8_0 ? 1 : -1;
        const int tk = T <= MMVQ_MAX_BATCH_SIZE ? (int) T : MMVQ_MAX_BATCH_SIZE;
        if (log && li >= 0 && !seen[li][tk]) {
            seen[li][tk] = true;
            fprintf(stderr, "row_concat_verify: %s rows", ggml_type_name(type));
            for (int k = 0; k < n_mm; ++k) {
                fprintf(stderr, " %d", (int) mm[k]->ne[0]);
            }
            fprintf(stderr, " tokens %d\n", (int) T);
        }
    }
    // Concat elision (one token, and 2..8 tokens with verify_folds; GGML_CUDA_MMVQ_ROW_CONCAT_CAT=0: off): a same-type group of three followed directly by
    // CONCAT(mm0, mm1, dim 0) and CONCAT(that, mm2, dim 0), with nothing else reading the matmuls or the first concat
    // (NemoChonk's GDN q | k | v), writes its rows straight into the second concat's buffer at their offsets; the two
    // concats do not run.  Only the nodes of the group and views / no-ops lie between the launch and the second concat, so
    // the allocator cannot have given that buffer to anything written or read in between except the group's own
    // (unwritten) outputs -- and the activation the launch reads: its Q8_1 copy (a compute-buffer scratch when the producer
    // wrote it, [TAG_CONVERT_SCRATCH]) or, when the activation is Q8_1 already, the activation itself.  Both are checked.
    static const bool cat_on = [] { const char * e = getenv("GGML_CUDA_MMVQ_ROW_CONCAT_CAT"); return e == nullptr || atoi(e) != 0; }();
    ggml_tensor out_cat[3];
    int cat_end = 0;
    int ci[2] = { -1, -1 };
    const int cc_cat_on = ggml_cuda_info().devices[ctx.device].cc;
    if (cat_on && (GGML_CUDA_CC_IS_RDNA3(cc_cat_on) || GGML_CUDA_CC_IS_RDNA4(cc_cat_on)) && gdn_end == 0 && same_type && (T == 1 || verify_folds) && n_mm == 3 && mm_idx[2] == last) {
        for (int j = last + 1, c = 0; j < std::min(cgraph->n_nodes, last + 12) && c < 2; ++j) {
            if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                ci[c++] = j;
                if (cgraph->nodes[j]->op != GGML_OP_CONCAT) {
                    break;
                }
            }
        }
    }
    if (ci[1] >= 0) {
        const ggml_tensor * c1 = cgraph->nodes[ci[0]];
        const ggml_tensor * c2 = cgraph->nodes[ci[1]];
        const auto f32c = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); };
        const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
            const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a), b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
            return a0 < b1 && b0 < a1;
        };
        if (c1->op == GGML_OP_CONCAT && c2->op == GGML_OP_CONCAT && ggml_get_op_params_i32(c1, 0) == 0 &&
                ggml_get_op_params_i32(c2, 0) == 0 && c1->src[0] == mm[0] && c1->src[1] == mm[1] && c2->src[0] == c1 &&
                c2->src[1] == mm[2] && f32c(mm[0]) && f32c(mm[1]) && f32c(mm[2]) && f32c(c1) && f32c(c2) &&
                c2->ne[1] == T && c1->ne[1] == T && c2->ne[2] == 1 && c2->ne[3] == 1 && c2->data != nullptr &&
                c2->ne[0] == mm[0]->ne[0] + mm[1]->ne[0] + mm[2]->ne[0] &&
                (mm[0]->src[1]->type != GGML_TYPE_Q8_1 || !overlap(c2, mm[0]->src[1])) && [&] {
                    // the producer-written Q8_1 rows of the activation (same size formula as the launcher's)
                    const void * q = ggml_cuda_convert_lookup(ctx, mm[main_k]->src[1], GGML_TYPE_Q8_1);
                    if (q == nullptr) {
                        return true;
                    }
                    const ggml_tensor * a = mm[main_k]->src[1];
                    const uintptr_t q0 = (uintptr_t) q;
                    const uintptr_t q1 = q0 + a->ne[3]*a->ne[2]*a->ne[1]*GGML_PAD(a->ne[0], MATRIX_ROW_PADDING)*sizeof(block_q8_1)/QK8_1;
                    const uintptr_t c0 = (uintptr_t) c2->data, c1e = c0 + ggml_nbytes(c2);
                    return !(c0 < q1 && q0 < c1e);
                }()) {
            const int idxs[5] = { mm_idx[0], mm_idx[1], mm_idx[2], ci[0], ci[1] };
            const ggml_op ops[5] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_CONCAT, GGML_OP_CONCAT };
            const int outs[1] = { ci[1] };
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops, outs, 1)) {
                int64_t off = 0;
                for (int k = 0; k < 3; ++k) {
                    out_cat[k] = *mm[k];
                    out_cat[k].data = (char *) c2->data + off*sizeof(float);
                    if (T > 1) {
                        // column t of segment k at c2 + t * c2's row length + off: the concat's column stride
                        out_cat[k].nb[1] = c2->nb[1];
                        out_cat[k].nb[2] = c2->nb[2];
                        out_cat[k].nb[3] = c2->nb[3];
                    }
                    off += mm[k]->ne[0];
                    out[k] = &out_cat[k];
                }
                for (int k = 0, c = 0; k < n_mm; ++k) {
                    if (k != main_k) {
                        fusion_data.cat_dst[c++] = out[k];
                    }
                }
                cat_end = ci[1];
                static const bool log = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
                static bool seen[MMVQ_MAX_BATCH_SIZE + 1] = { false };
                const int tk = T <= MMVQ_MAX_BATCH_SIZE ? (int) T : MMVQ_MAX_BATCH_SIZE;
                if (log && !seen[tk]) {
                    seen[tk] = true;
                    fprintf(stderr, "row_concat_cat: rows %d %d %d into one concat, tokens %d\n", (int) mm[0]->ne[0], (int) mm[1]->ne[0],
                            (int) mm[2]->ne[0], (int) T);
                }
            }
        }
    }
    ggml_cuda_mul_mat_vec_q(ctx, mm[main_k]->src[0], mm[main_k]->src[1], nullptr, out[main_k], &fusion_data);
    return (gdn_end > 0 ? gdn_end : cat_end > 0 ? cat_end : last) - i;
}


// MoE down fold: ffn_moe_weighted = moe_down * topk_weights.  Fold the MUL into the matmul epilogue
// via the x_scale_channel_dst path.  Returns 1 when fused.  GGML_CUDA_DISABLE_MOE_DOWN_FOLD=1 off.
bool ggml_cuda_mwr_fold_serve_ok(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    return ggml_cuda_info().devices[ctx.device].warp_size == 32 &&
           dst->ne[2] == 1 && dst->ne[3] == 1 &&
           ggml_is_contiguous(dst) &&
           dst->ne[0] <= 2*GGML_CUDA_MOE_RED_CNT - 2;
}

int ggml_cuda_moe_down_fold_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_moe_down_fold = [] { const char * e = getenv("GGML_CUDA_DISABLE_MOE_DOWN_FOLD"); return e != nullptr && std::atoi(e); }();
    if (disable_moe_down_fold || i + 1 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
        return 0;
    }
    ggml_tensor * mm_node  = cgraph->nodes[i];
    ggml_tensor * mul_node = cgraph->nodes[i + 1];

    // BF16 activation stream: the fold epilogue rounds the down matmul result to BF16 before applying the
    // router weight (matching the MUL_MAT_ID BF16 store -> BF16 MUL chain), so the fast MUL fold is
    // chain-exact.  GGML_CUDA_MWR_BF16_DECLINE=1 stands down for the standalone BF16 weighted-reduction
    // fusion (ggml_cuda_moe_weighted_reduction_try_fuse) for A/B.
    static const bool bf16_mwr_decline = [] { const char * e = getenv("GGML_CUDA_MWR_BF16_DECLINE"); return e != nullptr && atoi(e) != 0; }();
    if (bf16_mwr_decline && mm_node->type == GGML_TYPE_BF16) {
        ggml_moe_weighted_reduction_match match;
        if (ggml_match_moe_weighted_reduction(cgraph, i + 1, match) && match.experts == mm_node) {
            return 0;
        }
    }

    // The down + weighted-reduction fold covers this MUL and the reduction's ADDs in one launch; folding only the
    // MUL here sets x_scale, which disqualifies that fold and leaves the reduction to a second launch per MoE
    // layer.  ggml_cuda_mwr_fold_mark only ARMS a node ggml_cuda_mwr_fold_serve_ok() answers yes for, so an armed
    // node really is one the reduction fold can serve -- standing aside here can never trade a fold for nothing.
    // GGML_CUDA_MWR_FOLD_FIRST=0: the old precedence (default off outside HIP: nvcc ignores the fold sum's
    // `#pragma clang fp contract(off)`, so there the fold would be the LESS exact of the two; =1 turns it on).
#if defined(GGML_USE_HIP)
    static const bool mwr_fold_first = [] { const char * e = getenv("GGML_CUDA_MWR_FOLD_FIRST"); return e == nullptr || atoi(e) != 0; }();
#else
    static const bool mwr_fold_first = [] { const char * e = getenv("GGML_CUDA_MWR_FOLD_FIRST"); return e != nullptr && atoi(e) != 0; }();
#endif
    if (mwr_fold_first && ctx.mwr_fold_experts == mm_node) {
        // an armed node carries the census decision from its arming site (the reduction's owner)
        if (ctx.mwr_fold_log) GGML_LOG_INFO("MWR FOLD ASIDE %s\n", mm_node->name);
        return 0;
    }

    const int out_nodes[] = { i + 1 };
    if (mul_node->op == GGML_OP_MUL &&
            mul_node->src[0] == mm_node &&
            (mm_node->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            (mul_node->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
        const ggml_tensor * weights = mul_node->src[1];
        if (weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights) &&
                weights->ne[0] == 1 && weights->ne[1] == mm_node->ne[1] &&
                weights->ne[2] == mm_node->ne[2] &&
                ggml_are_same_shape(mm_node, mul_node) &&
                ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_scale             = weights;
            fusion_data.x_scale_channel_dst = true;
            // the down table may be cache-managed; resolve the weight table and the routing onto the
            // compact arena/remap exactly as the gate+up+GLU site does (a single lane, so there is no
            // MIXED state to stand down for, and the STAGED answer has already re-filled a copy a broken
            // take-over promise left empty -- `moe_cache_fusion_serve` owns that repair for every fusion).
            ggml_tensor src0_c, ids_c, gate_c;
            const ggml_tensor * mm_ids = mm_node->op == GGML_OP_MUL_MAT_ID ? mm_node->src[2] : nullptr;
            const moe_cache_serve_status serve = moe_cache_fusion_serve(mm_node, mm_node->src[0], nullptr,
                                                                       mm_ids, ctx.device, ctx.stream(),
                                                                       &src0_c, &ids_c, &gate_c);
            moe_cache_fusion_launched(serve, 5);
            if (serve == MOE_CACHE_SERVE_MIXED) {
                return 0;   // stand down: the lane is neither served nor a scheduler copy (P7b uncopied host master)
            }
            if (serve == MOE_CACHE_SERVE_IN_PLACE) {
                ggml_cuda_mul_mat_vec_q(ctx, &src0_c, mm_node->src[1], &ids_c, mul_node, &fusion_data);
            } else {
                const ggml_tensor * mm_ids2 = mm_node->op == GGML_OP_MUL_MAT_ID ? mm_node->src[2] : nullptr;
                ggml_cuda_mul_mat_vec_q(ctx, mm_node->src[0], mm_node->src[1], mm_ids2, mul_node, &fusion_data);
            }
            return 1;
        }
    }
    return 0;
}
// The GDN gate / beta of a MERGED projection (qwen4exp ssm_beta_alpha [K, 2H]: the beta rows, then the alpha rows) --
//   MUL_MAT(ba) -> VIEW(alpha) -> ADD(dt) -> SOFTPLUS -> MUL(ssm_a) -> RESHAPE,   VIEW(beta) -> SIGMOID
// -- which the separate-weight folds below (Q8_0: ggml_cuda_op_ssm_gate_beta; BF16 / F32: the mul_mat_vec_f gate_beta arm)
// cannot see.  The same launches over the two row halves of the merged weight: each row is the row the plain [K, 2H]
// launch computes (one row per block, the block shape from K, the weight's row-scoped choices from the merged M, the
// plain dispatch's MMVF rule for the band), the gate written into the MUL's tensor and sigmoid(beta) into the SIGMOID's
// (op_sigmoid's expression), both contiguous [H, T].  Both stay materialized for the rs_replay store of g and b.
// Bit-identical.  GGML_CUDA_FUSE_GATE_BETA_MERGED=0: off; GGML_CUDA_GDN_EPI_LOG=1 prints the first launch per band.
bool ggml_cuda_gate_beta_merged_pattern(const ggml_cgraph * cgraph, int i) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_FUSE_GATE_BETA_MERGED"); return e == nullptr || atoi(e) != 0; }();
    if (!fuse || i + 7 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * ba  = cgraph->nodes[i];
    const ggml_tensor * av  = cgraph->nodes[i + 1];
    const ggml_tensor * add = cgraph->nodes[i + 2];
    const ggml_tensor * sp  = cgraph->nodes[i + 3];
    const ggml_tensor * mul = cgraph->nodes[i + 4];
    const ggml_tensor * rs  = cgraph->nodes[i + 5];
    const ggml_tensor * bv  = cgraph->nodes[i + 6];
    const ggml_tensor * sg  = cgraph->nodes[i + 7];
    return ba->op == GGML_OP_MUL_MAT && av->op == GGML_OP_VIEW && av->src[0] == ba &&
        add->op == GGML_OP_ADD && (add->src[0] == av || add->src[1] == av) &&
        sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS && sp->src[0] == add &&
        mul->op == GGML_OP_MUL && (mul->src[0] == sp || mul->src[1] == sp) &&
        rs->op == GGML_OP_RESHAPE && rs->src[0] == mul &&
        bv->op == GGML_OP_VIEW && bv->src[0] == ba &&
        sg->op == GGML_OP_UNARY && ggml_get_unary_op(sg) == GGML_UNARY_OP_SIGMOID && sg->src[0] == bv;
}

int ggml_cuda_gate_beta_merged_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                        ggml_cuda_gate_beta_bf16_rows * defer, ggml_cuda_gate_beta_q8_rows * defer_q8) {
    static const bool fuse_verify = [] { const char * e = getenv("GGML_CUDA_FUSE_GATE_BETA_VERIFY"); return e == nullptr || atoi(e) != 0; }();
    // The pair can span two concurrent branch streams (GGML_CUDA_GRAPH_OPT=1): decline until they join.
    if (!ctx.stream_context().concurrent_events.empty() || !ggml_cuda_gate_beta_merged_pattern(cgraph, i)) {
        return 0;
    }
    const ggml_op ops[8] = {
        GGML_OP_MUL_MAT, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_UNARY
    };
    const int out_nodes[] = { i + 5, i + 7 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 8, ops, out_nodes, 2)) {
        return 0;
    }
    ggml_tensor * ba  = cgraph->nodes[i];
    ggml_tensor * av  = cgraph->nodes[i + 1];
    ggml_tensor * add = cgraph->nodes[i + 2];
    ggml_tensor * sp  = cgraph->nodes[i + 3];
    ggml_tensor * mul = cgraph->nodes[i + 4];
    ggml_tensor * bv  = cgraph->nodes[i + 6];
    ggml_tensor * sg  = cgraph->nodes[i + 7];
    const ggml_tensor * W     = ba->src[0];
    const ggml_tensor * y     = ba->src[1];
    const ggml_tensor * dt    = add->src[0] == av ? add->src[1] : add->src[0];
    const ggml_tensor * ssm_a = mul->src[0] == sp ? mul->src[1] : mul->src[0];
    const int64_t H = dt->ne[0];
    const int64_t T = y->ne[1];
    const auto f32c = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); };
    // ba = [beta rows | alpha rows] per token; the alpha view starts H elements in, the beta view at 0, both [H] per token
    const bool y_bf16 = y->type == GGML_TYPE_BF16 && W->type == GGML_TYPE_BF16;
    if (W->view_src || !ggml_is_contiguous(W) || W->ne[1] != 2*H || W->ne[2] != 1 || W->ne[3] != 1 || H < 1 ||
            (y->type != GGML_TYPE_F32 && !y_bf16) || y->ne[2] != 1 || y->ne[3] != 1 || T < 1 ||
            !f32c(ba) || ba->ne[0] != 2*H || ba->ne[1] != T ||
            av->view_offs != (size_t) H*sizeof(float) || av->ne[0] != H || av->nb[1] != ba->nb[1] || ggml_nelements(av) != H*T ||
            bv->view_offs != 0 || ggml_nelements(bv) != H*T || bv->nb[0] != sizeof(float) ||
            !(bv->ne[0] == H || (bv->ne[0] == 1 && bv->ne[1] == H && bv->nb[1] == sizeof(float))) ||
            // token j of either view at j * ba->nb[1] (the flat [H, T] the launch writes), sequences included
            av->nb[2] != ba->nb[1]*av->ne[1] || av->nb[3] != av->nb[2]*av->ne[2] ||
            (bv->ne[0] == H ? (bv->nb[1] != ba->nb[1] || bv->nb[2] != ba->nb[1]*bv->ne[1] || bv->nb[3] != bv->nb[2]*bv->ne[2])
                            : (bv->nb[2] != ba->nb[1] || bv->nb[3] != ba->nb[1]*bv->ne[2])) ||
            !f32c(dt) || !f32c(ssm_a) || ggml_nelements(dt) != H || ggml_nelements(ssm_a) != H ||
            add->type != GGML_TYPE_F32 || sp->type != GGML_TYPE_F32 ||
            !f32c(mul) || !f32c(sg) || ggml_nelements(mul) != H*T || ggml_nelements(sg) != H*T ||
            ggml_cuda_op_mul_mat_use_fwht(ba)) {
        return 0;
    }
    // the two row halves of the merged weight, as the separate projections the folds take
    ggml_tensor w_beta  = *W;
    ggml_tensor w_alpha = *W;
    w_beta.ne[1]  = w_alpha.ne[1] = H;
    w_beta.nb[2]  = w_alpha.nb[2] = W->nb[1]*H;
    w_beta.nb[3]  = w_alpha.nb[3] = W->nb[1]*H;
    w_alpha.data  = (char *) W->data + W->nb[1]*H;
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const bool verify   = T > 1;
    const char * what   = nullptr;

    if (defer != nullptr && (W->type != GGML_TYPE_BF16 || y->type != GGML_TYPE_F32 || T != 1 || warp_size != 32 || W->ne[0] % 2 != 0 ||
                             ggml_cuda_mmvf_block_size(W->ne[0], cc, warp_size) != 256)) {
        return 0;
    }
    if (defer_q8 != nullptr && W->type != GGML_TYPE_Q8_0) {
        return 0;   // the Q8_0 rows only
    }
    if (W->type == GGML_TYPE_Q8_0) {
        // the plain merged MUL_MAT's mmvq launch: decode, and the verify band unless GGML_CUDA_FUSE_GATE_BETA_VERIFY=0;
        // a batch the few-row MMQ would take is not that launch
        if (!(T == 1 || (fuse_verify && T <= MMVQ_MAX_BATCH_SIZE)) || ggml_cuda_should_use_mmq_few(W, y, nullptr, ba, cc) ||
                !ggml_cuda_should_use_mmvq(W->type, cc, T)) {
            return 0;
        }
        if (defer_q8 != nullptr) {
            // the conv launch's rows: 2..4 tokens, RDNA3 or RDNA4, 32-wide warps, and the block the plain launch
            // would take (ggml_cuda_op_ssm_gate_beta's selector: one row per block on all three, 8 warps for Q8_0
            // below K 4096 on RDNA3_0/RDNA4, 2 warps on RDNA3_5), decided before anything is quantized
            const auto table   = get_device_table_id(cc);
            const bool small_m = table == MMVQ_PARAMETERS_RDNA3_0 && mmvq_rdna3_0_small_m_weight(GGML_TYPE_Q8_0, W->ne[1]);
            const int  nw      = calc_nwarps_weight(GGML_TYPE_Q8_0, (int) T, table, y->ne[0] >= 4096, small_m);
            const bool table_ok = (table == MMVQ_PARAMETERS_RDNA3_0 || table == MMVQ_PARAMETERS_RDNA4) ? nw == 8 :
                                  (table == MMVQ_PARAMETERS_RDNA3_5 && nw == 2);
            if (T < 2 || T > 4 || !(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) || !table_ok || warp_size != 32) {
                return 0;
            }
            ggml_cuda_op_ssm_gate_beta(ctx, &w_alpha, &w_beta, y, dt, ssm_a, mul, sg, /*m_rows =*/ W->ne[1], defer_q8);
            return 7;
        }
        ggml_cuda_op_ssm_gate_beta(ctx, &w_alpha, &w_beta, y, dt, ssm_a, mul, sg, /*m_rows =*/ W->ne[1]);
        what = "q8_0";
    } else if (W->type == GGML_TYPE_BF16 || W->type == GGML_TYPE_F32) {
        // the plain dispatch's MMVF rule (the whole band takes the decode family, ggml_cuda_mul_mat)
        const int64_t ne11_mmvf = T <= MMVF_MAX_BATCH_SIZE_FLAT ? 1 : T;
        if (T > MMVF_MAX_BATCH_SIZE || W->ne[1] >= 3072 || ggml_cuda_mmb_supported_mm(W, y, ba) ||
                !ggml_cuda_should_use_mmvf(W, y, cc, warp_size, ne11_mmvf, /*mul_mat_id =*/ false)) {
            return 0;
        }
        // mul_mat_vec_f reads y as F32 while it writes: the outputs must not overlap it (y's last reader may be ba)
        const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
            const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a), b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
            return a0 < b1 && b0 < a1;
        };
        if (overlap(mul, y) || overlap(sg, y) || overlap(mul, sg)) {
            return 0;
        }
        if (defer != nullptr) {
            defer->x_alpha    = w_alpha.data;
            defer->x_beta     = w_beta.data;
            defer->y          = (const float *) y->data;
            defer->dst_alpha  = (float *) mul->data;
            defer->dst_beta   = (float *) sg->data;
            defer->dt         = (const float *) dt->data;
            defer->a          = (const float *) ssm_a->data;
            defer->H          = (int) H;
            defer->ncols2     = (int) (W->ne[0] / 2);
            defer->stride_row = W->nb[1] / ggml_type_size(W->type);
            return 7;
        }
        ggml_cuda_mm_fusion_args_device gb{};
        gb.gb_x2       = w_beta.data;
        gb.gb_dst2     = (float *) sg->data;
        gb.gb_dt       = (const float *) dt->data;
        gb.gb_a        = (const float *) ssm_a->data;
        gb.gb_nrows    = (int) H;
        gb.gb_beta_sig = 1;
        // launch with the projection's flat shape [H, T] (see ggml_cuda_gate_beta_bf16_try_fuse, issue #204)
        ggml_tensor dst_flat = *ba;
        dst_flat.ne[0] = H;
        dst_flat.nb[1] = H*sizeof(float);
        dst_flat.nb[2] = dst_flat.nb[1]*T;
        dst_flat.nb[3] = dst_flat.nb[2];
        dst_flat.data  = mul->data;
        ggml_cuda_mul_mat_vec_f(ctx, &w_alpha, y, nullptr, &dst_flat, nullptr, &gb);
        what = ggml_type_name(W->type);
    } else {
        return 0;
    }
    {
        static const bool on = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
        static bool       seen[2] = { false, false };
        if (on && !seen[verify]) {
            seen[verify] = true;
            fprintf(stderr, "gdn_epi: gate_beta_merged %s %s rows %d K %d tokens %d\n", verify ? "verify" : "decode", what,
                    (int) W->ne[1], (int) W->ne[0], (int) T);
        }
    }
    return 7;
}

// SSM gated delta net: gate = softplus(alpha*x + dt) * a, beta = sigmoid(beta*x).  Two Q8_0
// projections plus the gating chain into one kernel.  Returns 8 when fused.
// GGML_CUDA_FUSE_GATE_BETA_VERIFY=0 turns the verify band off.
int ggml_cuda_gate_beta_verify_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse_gate_beta_verify = [] { const char * e = getenv("GGML_CUDA_FUSE_GATE_BETA_VERIFY"); return e == nullptr || atoi(e) != 0; }();
    // The pair can span two concurrent branch streams (GGML_CUDA_GRAPH_OPT=1): decline until they join.
    if (!ctx.stream_context().concurrent_events.empty() || i + 8 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_op ops[9] = {
        GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY
    };
    const int out_nodes[] = { i + 5, i + 8 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 9, ops, out_nodes, 2)) {
        return 0;
    }
    ggml_tensor * alpha_w  = cgraph->nodes[i];
    ggml_tensor * alpha_v  = cgraph->nodes[i + 1];
    ggml_tensor * bias     = cgraph->nodes[i + 2];
    ggml_tensor * softplus = cgraph->nodes[i + 3];
    ggml_tensor * gate_mul = cgraph->nodes[i + 4];
    ggml_tensor * beta_w   = cgraph->nodes[i + 6];
    ggml_tensor * beta_v   = cgraph->nodes[i + 7];
    ggml_tensor * beta_sig = cgraph->nodes[i + 8];

    const bool wiring_ok =
        alpha_v->src[0] == alpha_w &&
        softplus->src[0] == bias &&
        cgraph->nodes[i + 5]->src[0] == gate_mul &&
        beta_v->src[0] == beta_w &&
        beta_sig->src[0] == beta_v &&
        alpha_w->src[1] == beta_w->src[1];

    const ggml_tensor * dt    = nullptr;
    const ggml_tensor * ssm_a = nullptr;
    if (wiring_ok) {
        if (bias->src[0] == alpha_v) {
            dt = bias->src[1];
        } else if (bias->src[1] == alpha_v) {
            dt = bias->src[0];
        }
        if (gate_mul->src[0] == softplus) {
            ssm_a = gate_mul->src[1];
        } else if (gate_mul->src[1] == softplus) {
            ssm_a = gate_mul->src[0];
        }
    }

    const bool type_ok =
        dt && ssm_a &&
        dt->type == GGML_TYPE_F32 && ssm_a->type == GGML_TYPE_F32 &&
        ggml_get_unary_op(softplus) == GGML_UNARY_OP_SOFTPLUS &&
        ggml_get_unary_op(beta_sig)  == GGML_UNARY_OP_SIGMOID &&
        alpha_w->src[0]->type == GGML_TYPE_Q8_0 && beta_w->src[0]->type == GGML_TYPE_Q8_0 &&
        alpha_w->src[1]->type == GGML_TYPE_F32 &&
        alpha_w->src[0]->ne[0] == beta_w->src[0]->ne[0] &&
        alpha_w->src[0]->ne[1] == beta_w->src[0]->ne[1] &&
        // decode, and the verify band unless GGML_CUDA_FUSE_GATE_BETA_VERIFY=0
        alpha_w->src[1]->ne[2] == 1 && alpha_w->src[1]->ne[3] == 1 &&
        (alpha_w->src[1]->ne[1] == 1 || (fuse_gate_beta_verify && alpha_w->src[1]->ne[1] <= MMVQ_MAX_BATCH_SIZE)) &&
        ggml_is_contiguous(gate_mul) && ggml_is_contiguous(beta_sig) &&
        ggml_nelements(gate_mul) == alpha_w->src[0]->ne[1]*alpha_w->src[1]->ne[1] &&
        ggml_nelements(beta_sig) == alpha_w->src[0]->ne[1]*alpha_w->src[1]->ne[1];

    if (wiring_ok && type_ok) {
        ggml_cuda_op_ssm_gate_beta(ctx, alpha_w->src[0], beta_w->src[0], alpha_w->src[1], dt, ssm_a, gate_mul, beta_sig);
        return 8;
    }
    return 0;
}

// Shared-expert output chain: down + gate + gating + residual adds.  Returns 5 when fused.
// GGML_CUDA_DISABLE_SHEXP_DOWN_GATE=1 turns it off.
int ggml_cuda_shexp_down_gate_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_shexp_down_gate = [] {
        const char * e = getenv("GGML_CUDA_DISABLE_SHEXP_DOWN_GATE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (disable_shexp_down_gate || i + 5 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_op ops[6] = {
        GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD
    };
    const int out_nodes[] = { i + 5 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 6, ops, out_nodes, 1)) {
        return 0;
    }
    ggml_tensor * down_mm = cgraph->nodes[i];
    ggml_tensor * gate_mm = cgraph->nodes[i + 1];
    ggml_tensor * sigmoid = cgraph->nodes[i + 2];
    ggml_tensor * gated   = cgraph->nodes[i + 3];
    ggml_tensor * ffn_out = cgraph->nodes[i + 4];
    ggml_tensor * l_out   = cgraph->nodes[i + 5];

    const bool wiring_ok =
        sigmoid->src[0] == gate_mm &&
        ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
        ((gated->src[0] == down_mm && gated->src[1] == sigmoid) ||
         (gated->src[0] == sigmoid && gated->src[1] == down_mm)) &&
        ((ffn_out->src[0] == gated && ffn_out->src[1] != gated) ||
         (ffn_out->src[1] == gated && ffn_out->src[0] != gated)) &&
        l_out->src[0] == ffn_out && l_out->src[1] != ffn_out;

    const ggml_tensor * moe_out = nullptr;
    const ggml_tensor * ffn_residual = nullptr;
    if (wiring_ok) {
        moe_out = ffn_out->src[0] == gated ? ffn_out->src[1] : ffn_out->src[0];
        ffn_residual = l_out->src[1];
    }

    const bool type_ok =
        wiring_ok && moe_out && ffn_residual &&
        down_mm->src[0]->type == GGML_TYPE_Q8_0 &&
        down_mm->src[1]->type == GGML_TYPE_F32 &&
        gate_mm->src[0]->type == GGML_TYPE_F32 &&
        gate_mm->src[1]->type == GGML_TYPE_F32 &&
        down_mm->src[1]->ne[1] >= 1 && down_mm->src[1]->ne[1] <= MMVQ_MAX_BATCH_SIZE &&
        down_mm->src[1]->ne[1] == gate_mm->src[1]->ne[1] &&
        ggml_is_contiguous(moe_out) && ggml_is_contiguous(ffn_residual) && ggml_is_contiguous(l_out);

    if (wiring_ok && type_ok) {
        ggml_cuda_op_shexp_down_gate(ctx,
            down_mm->src[0], down_mm->src[1], gate_mm->src[0], gate_mm->src[1],
            moe_out, ffn_residual, l_out);
        return 5;
    }
    return 0;
}


bool ggml_cuda_verify_folds_wide(const int cc) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_VERIFY_FOLDS_WIDE"); return e == nullptr || atoi(e) != 0; }();
    return on && GGML_CUDA_CC_IS_RDNA4(cc);
}

// moved out of ggml-cuda.cu (Phase-2 self-contained extraction)
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, const bool verify_band, const bool scale_arm) {
    // the weight scale is a matmul operand now, and the MUL / gate / GLU / bias arms do not apply it (#405); the
    // NVFP4 scale fold arm does (result *= x_scale[channel_x] on the reduced row, as ggml_cuda_op_mul_mat_scale's
    // post-multiply), so the plain scaled matmul may still take it. GGML_CUDA_MMVQ_SCALE_FOLD=0: separate pass again.
    static const bool scale_fold_on = [] { const char * e = getenv("GGML_CUDA_MMVQ_SCALE_FOLD"); return e == nullptr || atoi(e) != 0; }();
    if (ggml_cuda_mm_scaled(tensor) && !(scale_arm && scale_fold_on)) {
        return false;
    }
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // BF16 activations: the delivery's fused MMVQ arms write F32 or BF16 results and read F32 or BF16
    // biases (the epilogue applied in registers before the store converts once); a BF16 src1 is quantized
    // to Q8_1 by the shared host path exactly as the plain launch does.
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) &&
                             (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    // fusion is not universally faster on Pascal (and older)
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1 (the RDNA4/RDNA3_0 verify band too for verify_band callers)
    static const bool q8_1_verify = getenv("GGML_CUDA_FUSE_Q8_1_VERIFY") == nullptr || atoi(getenv("GGML_CUDA_FUSE_Q8_1_VERIFY")) != 0;
    const bool verify_band_arch = GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1 &&
            !(verify_band && q8_1_verify && verify_band_arch && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE)) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat or ggml_cuda_mul_mat_id: the fold
    // elides a src1 producer (the GLU / gate / pair) that only the MMVQ kernel it was matched for would consume
    // in-kernel, and the few-row kernel reads that tensor from memory instead.
    if (ggml_cuda_should_use_mmq_few(src0, src1, tensor->op == GGML_OP_MUL_MAT_ID ? tensor->src[2] : nullptr, tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

// Match the upstream fused shared-expert subgraph (routed pair + shared pair).  Structure-only
// (graph_optimize must produce the same topology for every ubatch size); the MMVQ batch-size check
// is done in the fusion site.
bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE || routed->type != shared->type ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Upstream fused shared-expert MMVQ: the routed gate/up pair + the shared gate/up pair in one launch.
// Returns 5 when fused, 0 otherwise.
int ggml_cuda_match_shared_expert_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID || !ctx.stream_context().concurrent_events.empty() ||
            !ggml_cuda_match_shared_expert(cgraph, i, i + 3) ||
            !ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        return 0;
    }
    const int outputs[] = { i + 2, i + 5 };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
        return 0;
    }
    ggml_tensor * routed = cgraph->nodes[i + 2];
    ggml_tensor * shared = cgraph->nodes[i + 5];
    const ggml_tensor * up = routed->src[1];
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.gate = routed->src[0]->src[0];
    fusion.glu_op = ggml_get_glu_op(routed);
    fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
    fusion.shared_up = shared->src[1]->src[0];
    fusion.shared_gate = shared->src[0]->src[0];
    fusion.shared_dst = shared;
    // issue #294: the ROUTED pair is read directly (the shared pair is a dense weight), so resolve both
    // routed lanes through the cache exactly as the per-op chain would.  One lane served and one staged
    // (MIXED) means the scheduler filled only one copy: stand the fusion down.
    ggml_tensor src0_c, ids_c, gate_c, gate_ids_c;
    const ggml_tensor * up_ids = up->op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;
    const moe_cache_serve_status serve = moe_cache_fusion_serve(routed, up->src[0], fusion.gate, up_ids,
                                                               ctx.device, ctx.stream(), &src0_c, &ids_c, &gate_c,
                                                               false, &gate_ids_c);
    moe_cache_fusion_launched(serve, 5);
    if (serve == MOE_CACHE_SERVE_MIXED) {
        return 0;
    }
    if (serve == MOE_CACHE_SERVE_IN_PLACE) {
        fusion.gate = &gate_c;
        fusion.gate_ids = &gate_ids_c;
        ggml_cuda_mul_mat_vec_q(ctx, &src0_c, up->src[1], &ids_c, routed, &fusion);
    } else {
        // STAGED: the lanes the scheduler copied (the serve query re-filled any a broken take-over promise
        // left empty).  src[2] is ids only for MUL_MAT_ID; on a dense MUL_MAT it is the weight scale
        // (upstream a38695013), so never hand it over as ids.
        const ggml_tensor * ids = up->op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;
        ggml_cuda_mul_mat_vec_q(ctx, up->src[0], up->src[1], ids, routed, &fusion);
    }
    return 5;
}

// a MUL_MAT_ID consumer of an RDNA4 Q8_1 producer: the conditions under which ggml_cuda_mul_mat_id hands it to the MoE MMVQ
// path (which quantizes src1 through the Q8_1 cache).  src1->ne[1] is the expert count here, not the batch, so the dense
// MMVQ band check does not apply.
bool ggml_cuda_glu_q8_1_mmid_ok(const ggml_tensor * mm) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) && mm->src[1]->type == GGML_TYPE_F32 &&
           mm->type == GGML_TYPE_F32 && mm->ne[2] <= ggml_cuda_mmvq_get_mmid_max_batch(mm->src[0]->type, cc);
}

// GLU -> Q8_1: mark an F32 GLU whose consumer is a verify-band mmvq matmul so the GLU launcher also
// writes the matmul's Q8_1 blocks into the quantize cache.  GGML_CUDA_FUSE_GLU_Q8_1=0 turns it off.
// Always runs (it clears the marking on the context).
void ggml_cuda_glu_q8_1_mark(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool allow_decode) {
    static const bool fuse_glu_q8_1 = [] { const char * e = getenv("GGML_CUDA_FUSE_GLU_Q8_1"); return e == nullptr || atoi(e) != 0; }();
    ggml_tensor * node = cgraph->nodes[i];
    ctx.glu_q8_1_node = nullptr;
    ctx.glu_q8_1_mm   = nullptr;
    if (node->op != GGML_OP_GLU || !fuse_glu_q8_1 || node->type != GGML_TYPE_F32 ||
            node->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->ne[0] % QK8_1 != 0) {
        return;
    }
    const ggml_tensor * mm = nullptr;
    if (i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT) {
        mm = cgraph->nodes[i + 1];
    } else if (i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID) {
        // MoE down projection: the GLU output is the routed matmul's activation; the MMVQ MoE launch reads
        // its Q8_1 rows through the same cache, so the GLU kernel can publish them (gemma4 GEGLU -> down).
        mm = cgraph->nodes[i + 1];
    } else if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
               (cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT || cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT_ID)) {
        mm = cgraph->nodes[i + 2];
    }
    if (mm == nullptr) {
        return;
    }
    const bool mm_ok = mm->op == GGML_OP_MUL_MAT_ID ? ggml_cuda_glu_q8_1_mmid_ok(mm)
                                                    : ggml_cuda_should_fuse_mul_mat_vec_q(mm, true);
    const ggml_tensor * a = mm->src[1];
    const ggml_tensor * a_root = a;
    while (a_root->view_src != nullptr) {
        a_root = a_root->view_src;
    }
    // The dense fused gate/up+GLU pair (allow_decode) is the one call site that arms the Q8_1 publish for a
    // single-token decode row: the pair kernel itself (mmvq.cu) writes the GLU output as Q8_1.
    const bool width_ok = a->ne[1] >= 2 || (allow_decode && mm->op == GGML_OP_MUL_MAT && a->ne[1] == 1);
    if (a_root == node && ggml_is_contiguous(a) && a->ne[0] % QK8_1 == 0 && ggml_nelements(a) == ggml_nelements(node) &&
            width_ok && ggml_is_quantized(mm->src[0]->type) && (mm_ok || ggml_cuda_q4k_strips_reads_q8_1(mm))) {
        ctx.glu_q8_1_node = node;
        ctx.glu_q8_1_mm   = mm;
        static const bool epi_log = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
        static bool seen = false;
        if (epi_log && !seen) {
            seen = true;
            fprintf(stderr, "glu_q8_1_mark: %s %s tokens %d\n", mm->op == GGML_OP_MUL_MAT_ID ? "mmid" : "mm",
                    ggml_type_name(mm->src[0]->type), (int) a->ne[1]);
        }
    }
}

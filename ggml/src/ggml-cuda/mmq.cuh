#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"


#include "convert.cuh"
#include "mmq-config.cuh"
#include "mmid.cuh"
#include "moe-expert-cache.h"
#include "unary.cuh"
#include "mmq-moe-kq.cuh"

#include <climits>
#include <cstdint>

typedef void (*ggml_cuda_mmq_load_tiles_t)(const char * __restrict__ x, const char * __restrict__ x_gate, int * x_tile,
    const int kbx0, const int i_max, const int stride);
typedef void (*ggml_cuda_mmq_vec_dot_t)(const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00);
typedef void (*ggml_cuda_mmq_write_back_t)(const float * __restrict__ sum, const int32_t * __restrict__ ids_dst,
    float * __restrict__ dst, const float * __restrict__ y_scale, const int stride, const int i_max, const int j_sup,
    const ggml_glu_op glu_op, const float glu_limit, const float * __restrict__ x_scale, const float * __restrict__ gate_scale);

#include "mmq-load-tiles.cuh"
#include "mmq-vec-dot.cuh"

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1> static __device__ __forceinline__ void ggml_cuda_mmq_write_back_dp4a(
        const float * __restrict__ sum, const int32_t * __restrict__ ids_dst, float * __restrict__ dst,
        const float * __restrict__ y_scale, const int stride, const int i_max, const int j_sup,
        const ggml_glu_op glu_op, const float glu_limit, const float * __restrict__ x_scale, const float * __restrict__ gate_scale) {
    GGML_UNUSED_VARS(glu_op, glu_limit, gate_scale);

    // NVFP4 weight scale (per tensor, or of the expert of this tile), 1 without.
    const float scale = type == GGML_TYPE_NVFP4 && x_scale ? *x_scale : 1.0f;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    static_assert(I % warp_size == 0, "DP4A MMQ tile height must be a multiple of the physical warp size");

    const bool y_scale_used = type == GGML_TYPE_NVFP4 && y_scale != nullptr;

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps) {
        const int j = j0 + threadIdx.y;

        if (j >= j_sup) {
            return;
        }

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += warp_size) {
            const int i = i0 + threadIdx.x;

            if (fallback && i > i_max) {
                continue;
            }

            float value = sum[(j0/nwarps) * (I/warp_size) + i0/warp_size];
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (y_scale_used) {
                    value *= y_scale[j];
                }
            } else {
                GGML_UNUSED(y_scale_used);
            }
            dst[ids_dst[j]*stride + i] = value * scale;
        }
    }
}

// has_fusion: accumulators l and l + ne/2 hold the up and gate values of one output element, the GLU of the two is written.
// x_scale/gate_scale: optional NVFP4 scales of the up and gate weights (per tensor, or of the expert of this tile).
template<ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static __device__ __forceinline__ void ggml_cuda_mmq_write_back_mma(
            const float * __restrict__ sum, const int * __restrict__ ids_dst, float * __restrict__ dst,
            const float * __restrict__ y_scale, const int stride, const int i_max, const int j_sup,
            const ggml_glu_op glu_op, const float glu_limit, const float * __restrict__ x_scale, const float * __restrict__ gate_scale) {

#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;
#else
    typedef tile<16,  8, int> tile_C;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    static_assert(!has_fusion || tile_C::I == 2*GGML_CUDA_MMQ_FUSION_ROWS, "each C tile must hold one chunk of up rows and one of gate rows");

    constexpr int warp_size     = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps        = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I             = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.
    constexpr bool split_j      = type == GGML_TYPE_Q8_0 && J == 128 && !fallback && I == 64 && nwarps == 8;
    constexpr int j_group       = split_j ? J/2 : J;

    const int warp_i = split_j ? threadIdx.y % 4 : threadIdx.y;
    const int warp_j = split_j ? threadIdx.y / 4 : 0;
    const int i0 = (warp_i / ntx) * (ntx*tile_C::I);

    const bool y_scale_used = type == GGML_TYPE_NVFP4 && y_scale != nullptr;

    // NVFP4: load the weight scales once, 1 without scales. Without fusion x_scale is the weight scale attached to the MUL_MAT.
    constexpr bool fused_nvfp4 = has_fusion && type == GGML_TYPE_NVFP4;
    const float scale_up   = type == GGML_TYPE_NVFP4 && x_scale ? *x_scale : 1.0f;
    const float scale_gate = fused_nvfp4 && gate_scale ? *gate_scale : 1.0f;

#pragma unroll
    for (int j0 = 0; j0 < j_group; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < (has_fusion ? tile_C::ne/2 : tile_C::ne); ++l) {
                const int j = warp_j*j_group + j0 + (warp_i % ntx) * tile_C::J + tile_C::get_j(l);

                if (j >= j_sup) {
                    continue;
                }

                const int i = (i0 + n*tile_C::I)/(has_fusion ? 2 : 1) + tile_C::get_i(l);

                if (fallback && i > i_max) {
                    continue;
                }

                if (has_fusion) {
                    const int sum_index = (j0/tile_C::J + n)*tile_C::ne + l;
                    float up   = sum[sum_index];
                    float gate = sum[sum_index + tile_C::ne/2];
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (y_scale_used) {
                            up   *= y_scale[j];
                            gate *= y_scale[j];
                        }
                        up   *= scale_up;
                        gate *= scale_gate;
                    }
                    dst[ids_dst[j]*stride + i] = ggml_cuda_op_glu_single(glu_op, gate, up, glu_limit);
                } else {
                    float value = sum[(j0/tile_C::J + n)*tile_C::ne + l];
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (y_scale_used) {
                            value *= y_scale[j];
                        }
                    } else {
                        GGML_UNUSED(y_scale_used);
                    }
                    dst[ids_dst[j]*stride + i] = value * scale_up;
                }
            }
        }
    }

    GGML_UNUSED_VARS(y_scale_used, glu_op, glu_limit, x_scale, gate_scale, scale_up, scale_gate);
}

// -------------------------------------------------------------------------------------------------------------------------------------

// TODO remove this struct and use ggml_cuda_mmq_sram_layout instead.
struct ggml_cuda_mmq_util_funcs {
    int              vdr;
    ggml_cuda_mmq_load_tiles_t load_tiles;
    ggml_cuda_mmq_vec_dot_t    vec_dot;
    ggml_cuda_mmq_write_back_t write_back;

    constexpr __host__ __device__ ggml_cuda_mmq_util_funcs(
            int vdr, ggml_cuda_mmq_load_tiles_t load_tiles, ggml_cuda_mmq_vec_dot_t vec_dot, ggml_cuda_mmq_write_back_t write_back) :
        vdr(vdr), load_tiles(load_tiles), vec_dot(vec_dot), write_back(write_back) {}
};

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static constexpr __device__ ggml_cuda_mmq_util_funcs ggml_cuda_mmq_get_util_funcs() {
    static_assert(!has_fusion || ggml_cuda_mmq_fusion_supported(type), "no fused loader for this type");
    if (!ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).use_mma_data_layout()) {
        switch (type) {
            case GGML_TYPE_Q1_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q1_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q1_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_Q2_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q2_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q2_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_Q4_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q4_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q4_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q4_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_Q4_1:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q4_1_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q4_1<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q4_1_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_Q5_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q5_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q5_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_Q5_1:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q5_1_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q5_1<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_1_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_Q8_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q8_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q8_0<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_TQ1_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_TQ1_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_tq1_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_TQ2_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_TQ2_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_tq2_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_Q2_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q2_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q2_K<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q2_K_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_Q3_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q3_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q3_K<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q3_K_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_Q4_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q4_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q4_K<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q4_K_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_Q5_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q5_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q5_K<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q5_K_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_Q6_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q6_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q6_K<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q6_K_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_IQ1_S:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ1_S_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq1_s<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_1_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_IQ2_XXS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ2_XXS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq2_xxs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_IQ2_XS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ2_XS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq2_xs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_IQ2_S:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ2_S_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq2_s<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_IQ3_XXS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ3_XXS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_IQ3_S:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ3_S_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq3_s<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_IQ4_XS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ4_XS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq4_xs<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_IQ4_NL:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ4_NL_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq4_nl<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_MXFP4:
                return ggml_cuda_mmq_util_funcs(
                    VDR_MXFP4_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_mxfp4<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            case GGML_TYPE_NVFP4:
                return ggml_cuda_mmq_util_funcs(
                    VDR_NVFP4_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_nvfp4<type, J, fallback, prec_src1, false>,
                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>,
                    ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1>);
            default:
                return ggml_cuda_mmq_util_funcs(1, nullptr, nullptr, nullptr);
        }
    }

// ---------------------------------------------------------------------------------------------

#ifdef BLACKWELL_MMA_AVAILABLE
    switch (type) {
        case GGML_TYPE_MXFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                return ggml_cuda_mmq_util_funcs(
                    -1,
                    ggml_cuda_mmq_load_tiles_mxfp4_fp4<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_fp4_fp4_mma<type, J, fallback>,
                    ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
            }
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                return ggml_cuda_mmq_util_funcs(
                    -1,
                    ggml_cuda_mmq_load_tiles_nvfp4_nvfp4<type, J, fallback, has_fusion>,
                    ggml_cuda_mmq_vec_dot_fp4_fp4_mma<type, J, fallback>,
                    ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, has_fusion>);
            }
            break;
        default:
            break;
    }
#endif // BLACKWELL_MMA_AVAILABLE

// ---------------------------------------------------------------------------------------------

    switch (type) {
        case GGML_TYPE_Q1_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q1_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_Q2_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q2_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_Q4_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q4_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_DS4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_Q4_1:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q4_1<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_Q5_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q5_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_Q5_1:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q5_1<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_Q8_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q8_0<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, has_fusion>);
        case GGML_TYPE_TQ1_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_tq1_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_TQ2_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_tq2_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q2_K<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_Q3_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q3_K<type, J, fallback>,
#if defined(AMD_WMMA_AVAILABLE)
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback, prec_src1>,
#else
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
#endif // defined(AMD_WMMA_AVAILABLE)
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_Q4_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q4_K<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, has_fusion>);
        case GGML_TYPE_Q5_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q5_K<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, has_fusion>);
        case GGML_TYPE_Q6_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q6_K<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q6_K_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, has_fusion>);
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq1_s<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_IQ2_XXS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq2_xxs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_IQ2_XS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq2_xs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_IQ2_S:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq2_s<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_IQ3_XXS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_IQ3_S:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq3_s<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_IQ4_XS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq4_xs<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, has_fusion>);
        case GGML_TYPE_IQ4_NL:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq4_nl<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_mxfp4<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, false>);
        case GGML_TYPE_NVFP4:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_nvfp4<type, J, fallback, prec_src1, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback, prec_src1>,
                ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, has_fusion>);
        default:
            return ggml_cuda_mmq_util_funcs(1, nullptr, nullptr, nullptr);
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
static constexpr __device__ int ggml_cuda_mmq_get_vdr() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, false>().vdr;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static constexpr __device__ ggml_cuda_mmq_load_tiles_t ggml_cuda_mmq_get_load_tiles() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, has_fusion>().load_tiles;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
static constexpr __device__ ggml_cuda_mmq_vec_dot_t ggml_cuda_mmq_get_vec_dot() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, false>().vec_dot;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static constexpr __device__ ggml_cuda_mmq_write_back_t ggml_cuda_mmq_get_write_back() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, has_fusion>().write_back;
}

// ---------------------------------------------------------------------------------------------

// has_fusion: x and x_gate are the up and gate weights (upstream #29948: one interleaved pass, MMA layouts).
// has_gate:   the delivery's two-pass fused arm (RDNA), same accumulators, GLU applied in registers.
template <ggml_type type, int J, bool fallback, bool fixup, ggml_prec prec_src1, bool has_fusion, bool has_gate = false>
static __device__ __forceinline__ void mul_mat_q_process_tile(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int offset_x, const int * __restrict__ y,
        const int * __restrict__ ids_dst, float * __restrict__ dst, float * __restrict__ tmp_fixup,
        const float * __restrict__ y_scale, const ggml_glu_op glu_op, const float glu_limit,
        const float * __restrict__ x_scale, const float * __restrict__ gate_scale,
        const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int tile_x_i_max, const int tile_y_j_sup, const int kb0_start, const int kb0_stop) {
    static_assert(!(fixup && has_fusion), "the fused gate/up path does not split K");
    static_assert(!(fallback && has_fusion), "the fused gate/up path needs nrows_x % 128 == 0");
    static_assert(!(has_fusion && has_gate), "one fused gate/up path at a time");

    constexpr int              warp_size  = ggml_cuda_get_physical_warp_size();
    constexpr int              nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int              qk         = ggml_cuda_type_traits<type>::qk;
    constexpr int              I          = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr ggml_cuda_mmq_load_tiles_t load_tiles = ggml_cuda_mmq_get_load_tiles<type, J, fallback, prec_src1, has_fusion>();
    constexpr ggml_cuda_mmq_vec_dot_t    vec_dot    = ggml_cuda_mmq_get_vec_dot<type, J, fallback, prec_src1>();
    constexpr ggml_cuda_mmq_write_back_t write_back = ggml_cuda_mmq_get_write_back<type, J, fallback, prec_src1, has_fusion>();

    extern __shared__ int data_mul_mat_q[];
    int * tile_y = data_mul_mat_q + J;
    int * tile_x = tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size);

#if defined(BLACKWELL_MMA_AVAILABLE)
    // FP4 tile stores 8 blocks. src1 above Q4 uses the generic
    // Q8_1 tile layout instead of the packed FP4 tile.
    constexpr int ne_block = ((type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4) && prec_src1 == GGML_PREC_Q4) ?
        QK_FP4_MMQ : QK8_1_MMQ;
#else
    constexpr int ne_block = QK8_1_MMQ;
#endif  // defined(BLACKWELL_MMA_AVAILABLE)

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    float sum[J*I / (nwarps*warp_size)] = {0.0f};
    float sum_gate[J*I / (nwarps*warp_size)] = {0.0f};

    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);

    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
        {
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        vec_dot(tile_x, tile_y, sum, 0);

        __syncthreads();

        {
            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K);

        __syncthreads();
    }

    if constexpr (has_gate) {
        // fused gate+up: second weight stream, same activations. The gate
        // accumulation order per K-block is identical to the unfused gate
        // run, so the GLU result is bit-identical to the separate path.
        for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
            load_tiles(x_gate, nullptr, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
            {
                const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
                for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                    int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                    tile_y[l] = by0[l];
                }
            }

            __syncthreads();

            vec_dot(tile_x, tile_y, sum_gate, 0);

            __syncthreads();

            {
                const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
                for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                    int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                    tile_y[l] = by0[l];
                }
            }

            __syncthreads();

            vec_dot(tile_x, tile_y, sum_gate, MMQ_TILE_NE_K);

            __syncthreads();
        }

        // GLU epilogue: out = glu(gate, up), elementwise per thread-owned slot.
#pragma unroll
        for (int l = 0; l < J*I / (nwarps*warp_size); ++l) {
            const float gate_val = sum_gate[l];
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    sum[l] = ggml_cuda_op_silu_single(gate_val) * sum[l];
                    break;
                case GGML_GLU_OP_GEGLU:
                    sum[l] = ggml_cuda_op_gelu_single(gate_val) * sum[l];
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    sum[l] = ggml_cuda_op_swiglu_oai_single(gate_val, sum[l]);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    sum[l] = ggml_cuda_op_swiglu_clamp_single(gate_val, sum[l], glu_limit);
                    break;
                default:
                    sum[l] = sum[l] * gate_val;
                    break;
            }
        }
    }

    if (fixup) {
        write_back(sum, ids_dst, tmp_fixup + blockIdx.x*(J*I), y_scale, I, I, J, glu_op, glu_limit, x_scale, gate_scale);
    } else {
        write_back(sum, ids_dst, dst, y_scale, stride_col_dst, tile_x_i_max, tile_y_j_sup, glu_op, glu_limit, x_scale, gate_scale);
    }
}


// Output tile index t -> tile indices it, wt, zt, jt.
enum mmq_iter_order {
    MMQ_ITER_ORDER_IWZJ = 0,
    MMQ_ITER_ORDER_JIWZ = 1,
};

template <mmq_iter_order iter_order>
static __device__ __forceinline__ void mmq_get_tile_indices(
        const int t, const uint3 ntj, const uint3 nchannels_y, const uint3 nsamples_y, const uint3 ntizw, int & it, int & wt, int & zt, int & jt) {
    uint2 tmp2;
    if constexpr (iter_order == MMQ_ITER_ORDER_JIWZ) {
        tmp2 = fast_div_modulo(t, ntizw);
        jt   = tmp2.x;
        tmp2 = fast_div_modulo(tmp2.y, nchannels_y);
    } else {
        static_assert(iter_order == MMQ_ITER_ORDER_IWZJ, "unsupported iteration order");
        tmp2 = fast_div_modulo(t, ntj);
        jt   = tmp2.y;
        tmp2 = fast_div_modulo(tmp2.x, nchannels_y);
    }
    zt   = tmp2.y;
    tmp2 = fast_div_modulo(tmp2.x, nsamples_y);
    wt   = tmp2.y;
    it   = tmp2.x;
}

// The mul_mat_q kernel implements "stream-k" work partitioning as described in https://arxiv.org/abs/2301.03598
// force_tiling lets the host use the native tiled path for configs that normally use Stream-K.

// Two independent switches: has_gate is the delivery's RDNA fused gate/up arm (block 08), force_tiling is
// upstream's "use the native tiled launch instead of Stream-K" case.  They compose (a gated launch never
// takes Stream-K, so has_gate implies the tiling path).  iter_order selects the stream-k tile walk order
// (upstream 7ec7912a9: column tiles outermost on GB10).
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, bool has_gate = false, bool force_tiling = false, mmq_iter_order iter_order = MMQ_ITER_ORDER_IWZJ>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1), ggml_cuda_mmq_get_occupancy(type, J, fallback, prec_src1))
static __global__ void mul_mat_q(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, float * __restrict__ dst, float * __restrict__ tmp_fixup,
        const float * __restrict__ y_scale, const ggml_glu_op glu_op, const float glu_limit,
        const float * __restrict__ x_scale, const float * __restrict__ gate_scale,
        const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const uint3 channel_ratio, const uint3 nchannels_y, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const uint3 nsamples_y, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const uint3 ntj, const uint3 ntizw) {

#ifdef TURING_MMA_AVAILABLE
    constexpr bool fusion_available = true;
#else
    constexpr bool fusion_available = false;
#endif // TURING_MMA_AVAILABLE
#ifdef BLACKWELL_MMA_AVAILABLE
    constexpr bool native_fp4_available = true;
#else
    constexpr bool native_fp4_available = false;
#endif // BLACKWELL_MMA_AVAILABLE

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    constexpr bool jiwz_available = true;
#else
    constexpr bool jiwz_available = false;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10

    // Skip unused template specializations for faster compilation (the host only uses 4-bit src1 with native FP4
    // and the JIWZ order on GB10):
    if (ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).type == GGML_TYPE_COUNT ||
            (has_fusion && (!fusion_available || (prec_src1 == GGML_PREC_Q4 && !native_fp4_available))) ||
            (iter_order == MMQ_ITER_ORDER_JIWZ && !jiwz_available)) {
        NO_DEVICE_CODE;
        return;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);

    const uint32_t nti = (nrows_x + I - 1) / I; // Number of tiles in I direction

    // Initialize the ids for writing back data with just the index.
    // For regular matrix multiplications this is never changed.
    // For MoE the correct indices are loaded from ids_dst.
    extern __shared__ int ids_dst_shared[]; // Stored at beginning of shared memory.
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
        const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

        if (j0 + nwarps*warp_size > J && j >= J) {
            break;
        }

        ids_dst_shared[j] = j;
    }
    __syncthreads();

    // The fused kernel needs the whole K range of a tile in one block, so it always uses tiling.
    if constexpr (has_fusion || force_tiling || !ggml_cuda_mmq_get_stream_k(type, J, fallback, prec_src1)) {
        // The fused kernel writes the GLU of I/2 up rows and I/2 gate rows per tile.
        constexpr int I_dst = has_fusion ? I/2 : I;

        const uint2 tmp2 = fast_div_modulo(blockIdx.z, nchannels_y);
        const int wt = tmp2.x;
        int       zt = tmp2.y;
#if defined(GGML_USE_HIP)
        // Row tiles innermost for MoE, see launch_mul_mat_q.
        const int jt = ids_dst ? blockIdx.y : blockIdx.x;
        const int it = ids_dst ? blockIdx.x : blockIdx.y;
#else
        const int jt = blockIdx.x;
        const int it = blockIdx.y;
#endif // defined(GGML_USE_HIP)

        // Defaults for regular matrix multiplication:
        int col_low        = jt*J;
        int col_high       = min(col_low + J, ncols_dst);
        int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
        int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
        int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

        if (ids_dst) {
            const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
            zt       = tsj.expert;
            col_low  = tsj.col_low;
            col_high = tsj.col_high;

            offset_y       = 0;
            offset_y_scale = 0;
            offset_dst     = 0;

            if (col_low == col_high) {
                return;
            }

            // __syncthreads(); // There is no previous tile that could cause a race condition.
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
                const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

                if (j0 + nwarps*warp_size > J && j >= J) {
                    break;
                }

                ids_dst_shared[j] = ids_dst[col_low + j];
            }
            __syncthreads();
        }

        offset_y       += col_low * (sizeof(block_q8_1_mmq)/sizeof(int));
        offset_y_scale += col_low;
        offset_dst     += it*I_dst;

        const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

        const int tile_x_i_max = nrows_x - it*I_dst - 1;

        const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x + it*I_dst*stride_row_x;

        // With ids the NVFP4 weight scales are per expert.
        const float * x_scale_tile    = x_scale    && ids_dst ? x_scale    + zt : x_scale;
        const float * gate_scale_tile = gate_scale && ids_dst ? gate_scale + zt : gate_scale;

        constexpr bool fixup = false;
        mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, has_fusion, has_gate>
            (x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst + offset_dst, tmp_fixup, y_scale_tile,
             glu_op, glu_limit, x_scale_tile, gate_scale_tile, stride_row_x, ncols_y, stride_col_dst,
             tile_x_i_max, col_high - col_low, 0, blocks_per_ne00.z);
        return;
    }

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    // kbc == k block continuous, current index in continuous ijk space.
    int kbc      = int64_t(blockIdx.x)    *(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;
    int kbc_stop = int64_t(blockIdx.x + 1)*(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;

    kbc      -= fastmodulo(kbc,      blocks_per_ne00) % blocks_per_iter;
    kbc_stop -= fastmodulo(kbc_stop, blocks_per_ne00) % blocks_per_iter;

    // kb0 == k index when doing the matrix multiplication for an output tile.
    int kb0_start = fastmodulo(kbc, blocks_per_ne00);
    int kb0_stop  = min(blocks_per_ne00.z, uint32_t(kb0_start + kbc_stop - kbc));
    while (kbc < kbc_stop && kb0_stop == int(blocks_per_ne00.z)) {
        int it, wt, zt, jt;
        mmq_get_tile_indices<iter_order>(fastdiv(kbc, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);

        // Defaults for regular matrix multiplication:
        int col_low        = jt*J;
        int col_high       = min(col_low + J, ncols_dst);
        int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
        int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
        int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

        if (ids_dst) {
            const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
            zt       = tsj.expert;
            col_low  = tsj.col_low;
            col_high = tsj.col_high;

            offset_y       = 0;
            offset_y_scale = 0;
            offset_dst     = 0;

            if (col_low == col_high) {
                kbc += blocks_per_ne00.z;
                kbc -= fastmodulo(kbc, blocks_per_ne00);

                kb0_start = 0;
                kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));

                continue;
            }

            __syncthreads();
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
                const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

                if (j0 + nwarps*warp_size > J && j >= J) {
                    break;
                }

                ids_dst_shared[j] = ids_dst[col_low + j];
            }
            __syncthreads();
        }

        offset_y       += col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
        offset_y_scale += col_low;
        offset_dst     += it*I;

        const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

        const int tile_x_i_max = nrows_x - it*I - 1;

        const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x + it*I*stride_row_x;

        const float * x_scale_tile = x_scale && ids_dst ? x_scale + zt : x_scale;

        constexpr bool fixup = false; // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
        mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, false>
            (x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst + offset_dst, tmp_fixup, y_scale_tile,
             glu_op, glu_limit, x_scale_tile, gate_scale, stride_row_x, ncols_y, stride_col_dst,
             tile_x_i_max, col_high - col_low, kb0_start, kb0_stop);

        kbc += blocks_per_ne00.z;
        kbc -= fastmodulo(kbc, blocks_per_ne00);

        kb0_start = 0;
        kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));    }

    if (kbc >= kbc_stop) {
        return;
    }

    int it, wt, zt, jt;
    mmq_get_tile_indices<iter_order>(fastdiv(kbc, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);

    // Defaults for regular matrix multiplication:
    int col_low        = jt*J;
    int col_high       = min(col_low + J, ncols_dst);
    int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
    int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
    int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

    if (ids_dst) {
        const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
        zt       = tsj.expert;
        col_low  = tsj.col_low;
        col_high = tsj.col_high;

        offset_y       = 0;
        offset_y_scale = 0;
        offset_dst     = 0;

        if (col_low == col_high) {
            return;
        }

        // The memory layout for the fixup buffer is always contiguous, therefore reset ids:
        __syncthreads();
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
            const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

            if (j0 + nwarps*warp_size > J && j >= J) {
                break;
            }

            ids_dst_shared[j] = j;
        }
        __syncthreads();
    }

    offset_y       += col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
    offset_y_scale += col_low;
    offset_dst     += it*I;

    const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

    const int tile_x_i_max = nrows_x - it*I - 1;

    const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x + it*I*stride_row_x;

    const float * x_scale_tile = x_scale && ids_dst ? x_scale + zt : x_scale;

    constexpr bool fixup = true; // Last index writes its data to fixup buffer to avoid data races with other blocks.
    mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, false>
        (x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst + offset_dst, tmp_fixup, y_scale_tile,
         glu_op, glu_limit, x_scale_tile, gate_scale, stride_row_x, ncols_y, stride_col_dst,
         tile_x_i_max, col_high - col_low, kb0_start, kb0_stop);
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
static constexpr __device__ int mul_mat_q_stream_k_fixup_nthreads() {
#ifdef GCN
    // With NVIDIA warp32, the half-sized fixup launch has nthreads/64 warps.
    // GCN wave64 needs the full MMQ thread count to keep the same nthreads/64 wavefronts.
    return ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1);
#else
    return ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / 2;
#endif // GCN
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
__launch_bounds__((mul_mat_q_stream_k_fixup_nthreads<type, J, fallback, prec_src1>()), 1)
static __global__ void mul_mat_q_stream_k_fixup(
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, float * __restrict__ dst,
        float * __restrict__ tmp_last_tile, const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,
        const int stride_col_dst, const uint3 nchannels_y, const int stride_channel_dst, const uint3 nsamples_y,
        const int stride_sample_dst, const uint3 ntj, const uint3 ntizw) {
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = mul_mat_q_stream_k_fixup_nthreads<type, J, fallback, prec_src1>() / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr int qk              = ggml_cuda_type_traits<type>::qk;
    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    float sum[J / nwarps] = {0.0f};
    const int i = blockIdx.y*warp_size + threadIdx.x;

    const int nti = (nrows_x + I - 1) / I;

    const int bidx0 = blockIdx.x;

    // kbc == k block continuous, current index in continuous ijk space.
    int kbc0      = int64_t(blockIdx.x)    *(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;
    int kbc0_stop = int64_t(blockIdx.x + 1)*(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;

    kbc0      -= fastmodulo(kbc0,      blocks_per_ne00) % blocks_per_iter;
    kbc0_stop -= fastmodulo(kbc0_stop, blocks_per_ne00) % blocks_per_iter;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, blocks_per_ne00) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, blocks_per_ne00) == fastdiv(kbc0_stop, blocks_per_ne00) && fastmodulo(kbc0_stop, blocks_per_ne00) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    bool any_fixup = false;

    // Iterate over previous blocks and sum up partial sums written to fixup buffer.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        int kbc = int64_t(bidx)*(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;
        kbc -= fastmodulo(kbc, blocks_per_ne00) % blocks_per_iter;

        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        any_fixup = true;


#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            sum[j0/nwarps] += tmp_last_tile[bidx*(J*I) + j*I + i];
        }

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, blocks_per_ne00) == 0 || fastdiv(kbc, blocks_per_ne00) < fastdiv(kbc0, blocks_per_ne00)) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    if (!any_fixup) {
        return;
    }

    // Only GB10 with J == 128 selects the tile order at runtime.
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    constexpr bool jiwz_available = J == 128;
#else
    constexpr bool jiwz_available = false;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10

    int it, wt, zt, jt;
    if (jiwz_available && ntizw.z != 0) {
        mmq_get_tile_indices<MMQ_ITER_ORDER_JIWZ>(fastdiv(kbc0, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);
    } else {
        mmq_get_tile_indices<MMQ_ITER_ORDER_IWZJ>(fastdiv(kbc0, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);
    }

    if (!ids_dst) {
        const int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst + it*I;
        dst += offset_dst;

        const int i_max = nrows_x   - it*I - 1;
        const int j_sup = ncols_dst - jt*J;
        if (fallback && i > i_max) {
            return;
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j >= j_sup) {
                return;
            }

            dst[j*stride_col_dst + i] += sum[j0/nwarps];
        }
        return;
    }

    __shared__ int ids_dst_shared[J];
    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    zt                 = tsj.expert;
    const int col_low  = tsj.col_low;
    const int col_high = tsj.col_high;
    const int j_sup    = col_high - col_low;

    if (j_sup <= 0) {
        return;
    }

    for (int j = threadIdx.y*warp_size + threadIdx.x; j < J; j += nwarps*warp_size) {
        ids_dst_shared[j] = ids_dst[col_low + j];
    }
    __syncthreads();

    const int offset_dst = it*I;
    dst += offset_dst;

    const int i_max = nrows_x  - it*I - 1;
    if (fallback && i > i_max) {
        return;
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps) {
        const int j = j0 + threadIdx.y;

        if (j >= j_sup) {
            return;
        }

        dst[ids_dst_shared[j]*stride_col_dst + i] += sum[j0/nwarps];
    }
}

// ---- RDNA3.5/RDNA4 routed-compact MoE MMQ (port of halo-box/strix-llama.cpp) ----
// mul_mat_id tiles are enumerated per real (expert, J-tile) pair via a descriptor list built by a
// single block (one thread per expert), instead of a (x-tile, expert) block grid whose J-tiling is
// sized to the total row count: for MoE every block used to enumerate ceil(ncols_max/J) mostly-empty
// tiles per expert. The compact kernel runs only the real tiles, with the J width chosen per
// rows-per-expert range (mmq_rdna3_5_id_get_J), measured on gfx1151 for the 2048x512 and 3072x1024
// expert shapes. Numerics are bit-identical to the plain mul_mat_q path (same mul_mat_q_process_tile,
// same per-tile accumulation order; only the tile enumeration differs). Gate: RDNA3_5 only, matching
// the source-of-record B; enabled on RDNA4 after the 2026-09-06 gfx1201 validation (delivery flow,
// wip/archive/qwen4exp/discovery/2026-09-06-gfx1201-rdna4-routed-moe-mmq.md): ub2048 tensor-split
// prefill +4-8% (pp512 +8% / pp2048 +5.7% / pp8192 +5% / pp16384 +5%), tg unchanged, same-seed text
// byte-identical compact vs plain, 846 compact launches/pp2048-ubatch on the IQ4_XS experts; the
// gfx1151 J bands transfer (40-rpe: J48 == J64, J128 marginally behind, plain-at-J32 behind; the
// >64-rpe band is unreachable at ub2048 for this model and keeps J=128). Opt-out for A/B
// validation: GGML_CUDA_DISABLE_MMQ_ROUTED=1.
#define MMQ_ROUTED_MAX_EXPERTS 1024
#ifndef MMQ_IQ_ID_J_MID
#define MMQ_IQ_ID_J_MID 64
#endif

static constexpr bool mmq_rdna3_5_id_n_experts_ok(const int64_t n_experts) {
    return n_experts >= 8 && n_experts <= MMQ_ROUTED_MAX_EXPERTS;
}

// Routed-compact arch set: RDNA3_5 (source-of-record B) + RDNA4 (2026-09-06 gfx1201 validation,
// see the section comment above for numbers/coherence).  Arch-gated per-kernel; other archs keep
// the plain path.
static inline bool mmq_routed_compact_arch_ok(const int cc) {
    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

static constexpr int mmq_rdna3_5_id_get_J(const ggml_type type, const int64_t rows_per_expert, const bool rdna4 = true) {
    switch (type) {
        case GGML_TYPE_Q8_0:
            return rows_per_expert <= 12 ? 16 : rows_per_expert <= 64 ? 48 : 128;
        // the IQ expert types of the Unsloth qwen4exp mixes (512 experts, 10 active: 40 rows per expert at ubatch 2048)
        case GGML_TYPE_IQ2_XS: // Qwen3.8-Flash-Next UD-Q2_K_XL gate/up experts
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_XXS: // Qwen3.8-Flash-Next GSQ-RCO gate/up (IQ2_XXS, IQ2_S) and down (Q2_0) experts
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q2_0:
            // the bands came from the gfx1151 source of record, which keeps the plain path for these:
            // RDNA4 measured the routed-compact path faster there (bit-identical), RDNA3_5 was not re-measured
            if (!rdna4) {
                return 0;
            }
            [[fallthrough]];
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return rows_per_expert <= 12 ? 16 : rows_per_expert <= 32 ? 48 : rows_per_expert <= 64 ? MMQ_IQ_ID_J_MID : 128;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return rows_per_expert <= 12 ? 16 : rows_per_expert <= 24 ? 32 : rows_per_expert <= 48 ? 48 :
                rows_per_expert <= 64 ? 32 : 128;
        default:
            return 0;
    }
}

static constexpr bool mmq_rdna3_5_id_use_compact(const ggml_type type, const int J, const bool rdna4 = true) {
    switch (type) {
        case GGML_TYPE_Q8_0:
            return J == 16 || J == 48 || J == 128;
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q2_0:
            // see mmq_rdna3_5_id_get_J: RDNA4-only enablement, gfx1151 keeps its measured plain path
            if (!rdna4) {
                return false;
            }
            [[fallthrough]];
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return J == 16 || J == 48 || J == MMQ_IQ_ID_J_MID || J == 128;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return J == 16 || J == 32 || J == 48 || J == 64 || J == 96 || J == 128;
        default:
            return false;
    }
}

static constexpr bool mmq_rdna3_5_id_use_j48_128e(const ggml_type type, const int64_t n_experts, const int64_t rows_per_expert) {
    return n_experts == 128 && rows_per_expert >= 96 && rows_per_expert <= 160 &&
        (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0);
}

static_assert(mmq_rdna3_5_id_get_J(GGML_TYPE_Q8_0,   4) ==  16);
static_assert(mmq_rdna3_5_id_get_J(GGML_TYPE_Q8_0,  16) ==  48);
static_assert(mmq_rdna3_5_id_get_J(GGML_TYPE_Q8_0,  64) ==  48);
static_assert(mmq_rdna3_5_id_get_J(GGML_TYPE_Q8_0, 128) == 128);
static_assert(mmq_rdna3_5_id_get_J(GGML_TYPE_Q6_K,  16) ==  32);
static_assert(mmq_rdna3_5_id_get_J(GGML_TYPE_Q4_K,  32) ==  48);
static_assert(mmq_rdna3_5_id_get_J(GGML_TYPE_Q5_K,  64) ==  32);
static_assert(mmq_rdna3_5_id_get_J(GGML_TYPE_Q4_0,  16) ==   0);
static_assert(mmq_rdna3_5_id_use_compact(GGML_TYPE_Q8_0, 48));
static_assert(!mmq_rdna3_5_id_use_compact(GGML_TYPE_Q8_0, 32));
static_assert(mmq_rdna3_5_id_use_compact(GGML_TYPE_Q6_K, 32));
static_assert(mmq_rdna3_5_id_use_compact(GGML_TYPE_IQ2_XS, 48, true)); // gfx1201: IQ2_XS experts take the routed-compact path too
static_assert(!mmq_rdna3_5_id_use_compact(GGML_TYPE_IQ2_XS, 48, false)); // gfx1151 keeps the plain path (source of record)
static_assert(mmq_rdna3_5_id_use_compact(GGML_TYPE_IQ4_XS, MMQ_IQ_ID_J_MID));
static_assert(mmq_rdna3_5_id_use_compact(GGML_TYPE_IQ4_NL, MMQ_IQ_ID_J_MID));

// one descriptor per real (expert, J-tile) pair; the builder runs as a single block with one thread per expert
template <int J>
static __global__ void build_mmq_routed_descriptors(
        const int32_t * expert_bounds, uint32_t * descriptors, int n_experts, int max_descriptors) {
    __shared__ int tile_counts[MMQ_ROUTED_MAX_EXPERTS];
    const int expert = threadIdx.x;

    for (int i = expert; i < max_descriptors; i += blockDim.x) {
        descriptors[i] = UINT32_MAX;
    }

    if (expert < n_experts) {
        const int count = expert_bounds[expert + 1] - expert_bounds[expert];
        tile_counts[expert] = (count + J - 1) / J;
    }
    __syncthreads();

    if (expert < n_experts) {
        int descriptor = 0;
        for (int i = 0; i < expert; ++i) {
            descriptor += tile_counts[i];
        }
        for (int jt = 0; jt < tile_counts[expert]; ++jt) {
            descriptors[descriptor + jt] = uint32_t(expert) | (uint32_t(jt) << 16);
        }
    }
}

// In-place expert source for the routed-compact kernel (MoE expert cache, prefill): `on` reads expert `e` from its
// arena slot when resident and from the pinned host alias otherwise, instead of from the staged table `x`.  Byte
// offsets are 64-bit; row strides are in type blocks (0 = the staged table's own).
struct mmq_routed_src {
    const char *    arena;
    const char *    cold;
    int64_t         arena_bytes;
    int64_t         cold_bytes;
    int             cold_row_stride;
    int             slots;
    int             identity;
    int             on;
    const char *    tail;        // the last expert's zero-padded copy, read when it is cold (nullptr: none needed)
    int             last;        // n_experts - 1
};

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1), ggml_cuda_mmq_get_occupancy(type, J, fallback, prec_src1))
static __global__ void mul_mat_q_routed_compact(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const uint32_t * __restrict__ descriptors,
        const int max_descriptors, float * __restrict__ dst, const float * __restrict__ y_scale,
        const uint3 blocks_per_ne00, const int nrows_x, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x,
        const uint3 sample_ratio, const int stride_sample_x, const mmq_routed_src src) {
    // Skip unused template specializations for faster compilation:
    if (ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).type == GGML_TYPE_COUNT) {
        NO_DEVICE_CODE;
        return;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);

    const int wt = blockIdx.z;
    const int it = blockIdx.x;

    extern __shared__ int ids_dst_shared[]; // Stored at beginning of shared memory.
    for (int descriptor_idx = blockIdx.y; descriptor_idx < max_descriptors; descriptor_idx += gridDim.y) {
        const uint32_t descriptor = descriptors[descriptor_idx];
        if (descriptor == UINT32_MAX) {
            return;
        }

        const int zt = descriptor & 0xFFFF;
        const int jt = descriptor >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_high = expert_bounds[zt + 1];
        const int col_diff = col_high - col_low;

        if (descriptor_idx != int(blockIdx.y)) {
            __syncthreads();
        }
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
            const int j = j0 + threadIdx.y * warp_size + threadIdx.x;
            if (j0 + nwarps * warp_size > J && j >= J) {
                break;
            }
            ids_dst_shared[j] = jt * J + j < col_diff ? ids_dst[col_low + jt * J + j] : 0;
        }
        __syncthreads();

        const char * x_use = x;
        int stride_row_use = stride_row_x;
        int offset_x = fastdiv(wt, sample_ratio) * stride_sample_x +
            fastdiv(zt, channel_ratio) * stride_channel_x + it * I * stride_row_x;
        if (src.on) {
            const int slot = src.identity ? zt : -1;
            if (slot >= 0 && slot < src.slots) {
                x_use = src.arena + (int64_t) slot * src.arena_bytes;
            } else if (zt == src.last && src.tail != nullptr) {
                x_use = src.tail;   // arena layout, so the staged row stride
            } else {
                x_use = src.cold + (int64_t) zt * src.cold_bytes;
                if (src.cold_row_stride != 0) {
                    stride_row_use = src.cold_row_stride;
                }
            }
            offset_x = it * I * stride_row_use;
        }
        const int offset_y = (col_low + jt * J) * (sizeof(block_q8_1_mmq) / sizeof(int));
        const int tile_x_max_i = nrows_x - it * I - 1;
        // Upstream #31047 renamed this parameter from `tile_y_max_j` (inclusive max index) to `tile_y_j_sup`
        // (exclusive count) and changed the plain path to pass `col_high - col_low`; passing the old
        // max-index value here dropped the last column of every tile.  It went unnoticed only because the
        // compact dispatch was unreachable (see the nchannels_x gate in launch_mul_mat_q).
        const int tile_y_j_sup = col_diff - jt * J;
        const float * y_scale_tile = y_scale ? y_scale + col_low + jt * J : nullptr;

        constexpr bool fixup = false;
        mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, false, false>
            (x_use, nullptr, offset_x, y + offset_y, ids_dst_shared, dst + it * I, nullptr, y_scale_tile,
             GGML_GLU_OP_COUNT, 0.0f, nullptr, nullptr, stride_row_use, ncols_y, stride_col_dst,
             tile_x_max_i, tile_y_j_sup, 0, blocks_per_ne00.z);
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, bool has_gate>
static void launch_mul_mat_q_impl(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;

    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
    GGML_ASSERT(config.nthreads % warp_size == 0);
    const int nwarps = config.nthreads / warp_size;
    const int nbytes_shared = mmq_get_nbytes_shared(config, cc);

    const dim3 block_dims(warp_size, nwarps, 1);

    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, has_fusion, has_gate>), nbytes_shared);
    if constexpr (!has_fusion) {
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, /*fallback =*/ true, prec_src1, false, has_gate>), nbytes_shared);
    }

    const int I_dst = has_fusion ? config.I/2 : config.I; // Rows of dst per tile, see mul_mat_q.
    const int nti   = (args.nrows_x + I_dst - 1) / I_dst;
    const int ntzw  = args.nchannels_y * args.nsamples_y;
#if defined(GGML_USE_HIP)
    // For MoE the column tiles are tied to experts, so the column-innermost order does not improve the reuse of x in L2.
    // It also groups blocks with very different runtimes which schedules poorly on AMD GPUs, see #31599.
    // Therefore the row tiles are innermost for MoE. The column-innermost order is kept for dense multiplication.
    const bool rows_innermost = args.ids_dst != nullptr;
#else
    constexpr bool rows_innermost = false;
#endif // defined(GGML_USE_HIP)
    const dim3 block_nums_xy_tiling = rows_innermost ? dim3(nti, args.ntj, ntzw) : dim3(args.ntj, nti, ntzw);

    GGML_ASSERT(args.ids_dst || args.nchannels_y % args.nchannels_x == 0);
    GGML_ASSERT(                args.nsamples_y  % args.nsamples_x  == 0);
    const int channel_ratio = args.ids_dst ? 1 : args.nchannels_y / args.nchannels_x;
    const int sample_ratio  =                    args.nsamples_y  / args.nsamples_x;

    const uint3 blocks_per_ne00_fd = init_fastdiv_values(args.ncols_x / ggml_cuda_type_traits<type>::qk);
    const uint3 ntj_fd             = init_fastdiv_values(args.ntj);
    const uint3 nchannels_y_fd     = init_fastdiv_values(args.nchannels_y);
    const uint3 nsamples_y_fd      = init_fastdiv_values(args.nsamples_y);
    const uint3 channel_ratio_fd   = init_fastdiv_values(channel_ratio);
    const uint3 sample_ratio_fd    = init_fastdiv_values(sample_ratio);

    // RDNA3.5/RDNA4 routed-compact MoE MMQ (port of halo-box/strix-llama.cpp): replaces the mostly-empty
    // (x-tile, expert) block grid with one descriptor per real (expert, J-tile) pair. Bit-identical to
    // the plain path below (same process_tile). has_gate is excluded (the fused gate+up op keeps its
    // own epilogue path); gfx1201 (RDNA4) validated 2026-09-06 (see the section comment above).
    // GGML_CUDA_DISABLE_MMQ_ROUTED=1 disables ONLY this compact dispatch (the per-expert J selection
    // in mul_mat_q_switch_J stays; both are part of the same port).
    static const bool routed_disabled = getenv("GGML_CUDA_DISABLE_MMQ_ROUTED") != nullptr;
    // The routed (ids) convention upstream's mmq_args now carries: tile_spec names the expert per tile, so
    // the grid's channel dimension (nchannels_y) is 1 and the expert count lives in nchannels_x.  Keying the
    // compact dispatch on nchannels_y (the pre-#31047 layout, where z enumerated the experts) silently made
    // it unreachable; expert_bounds is the other thing the compact kernel needs and only the delivery's
    // helper emits it.
    const int64_t n_experts_ids = args.nchannels_x;
    const bool use_compact_routed = args.ids_dst != nullptr && args.expert_bounds != nullptr &&
        mmq_rdna3_5_id_n_experts_ok(n_experts_ids) && mmq_routed_compact_arch_ok(cc) &&
        !has_gate && !ggml_cuda_mmq_get_stream_k(type, J, fallback, cc, prec_src1) && mmq_rdna3_5_id_use_compact(type, J, GGML_CUDA_CC_IS_RDNA4(cc)) &&
        !routed_disabled;
    mmq_routed_src routed_src = {};
    if (use_compact_routed) {
        const int max_descriptors = (args.ncols_dst + J - 1) / J + n_experts_ids;
        ggml_cuda_pool_alloc<uint32_t> descriptors(ctx.pool(id), max_descriptors);
        build_mmq_routed_descriptors<J><<<1, MMQ_ROUTED_MAX_EXPERTS, 0, stream>>>
            (args.expert_bounds, descriptors.get(), n_experts_ids, max_descriptors);

        const int descriptor_blocks = (args.ncols_dst + J - 1) / J;
        const dim3 block_nums_compact(nti, descriptor_blocks, args.nsamples_y);
        // routed-expert GEMM in int8 (mmq-moe-kq.cuh): Q4_K / Q5_K experts on RDNA4, same output; GGML_CUDA_MOE_KQ_GEMM_CHECK=1 checks it
        // against this kernel.  Q6_K is NOT offered: this kernel's Q6_K variant measured 2.3x slower than this one (mmq-moe-kq.cu),
        // so Q6_K always comes here.
        [[maybe_unused]] ggml_cuda_moe_kq_args mkq_args = {};
        [[maybe_unused]] int mkq_mode = 0;
        if constexpr ((type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) && (J != 32 || prec_src1 != GGML_PREC_Q8)) {
            ctx.moe_kq_census[J != 32 ? 1 : 2]++;
        }
        if constexpr ((type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) && J == 32 && prec_src1 == GGML_PREC_Q8) {
            mkq_mode = routed_src.on || args.nsamples_y != 1 || !GGML_CUDA_CC_IS_RDNA4(cc) ? 0 : ggml_cuda_moe_kq_mode();
            if (mkq_mode != 0) {
                mkq_args = { args.x, args.y, args.ids_dst, args.expert_bounds, descriptors.get(), max_descriptors, descriptor_blocks,
                        args.dst, int(args.nrows_x), int(args.stride_row_x), int64_t(args.stride_channel_x), int(args.ncols_y),
                        int(args.nrows_dst), int(args.ncols_x / ggml_cuda_type_traits<type>::qk),
                        int64_t(args.ncols_dst) * int64_t(args.nrows_dst), type == GGML_TYPE_Q5_K ? 1 : 0,
                        int(n_experts_ids) };
            }
            if (mkq_mode == 1 && ggml_cuda_moe_kq_launch(mkq_args, stream)) {
                ctx.moe_kq_census[0]++;
                return;
            }
            ctx.moe_kq_census[mkq_mode == 2 ? 0 : routed_src.on ? 3 : 4]++;
        }
        if constexpr (type == GGML_TYPE_Q6_K && J == 32 && prec_src1 == GGML_PREC_Q8) {
            ctx.moe_kq_census[4]++;   // Q6_K at J = 32: left to this kernel on purpose (measured loss in the int8 one)
        }
        mul_mat_q_routed_compact<type, J, fallback, prec_src1><<<block_nums_compact, block_dims, nbytes_shared, stream>>>
            (args.x, args.y, args.ids_dst, args.expert_bounds, descriptors.get(), max_descriptors, args.dst, args.y_scale,
             blocks_per_ne00_fd, args.nrows_x, args.stride_row_x, args.ncols_y, args.nrows_dst,
             channel_ratio_fd, args.stride_channel_x, sample_ratio_fd, args.stride_sample_x, routed_src);
        if constexpr ((type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) && J == 32 && prec_src1 == GGML_PREC_Q8) {
            if (mkq_mode == 2) {
                ggml_cuda_moe_kq_check(ctx, mkq_args, stream);
            }
        }
        return;
    }

    // The fused arms: upstream's interleaved path (has_fusion) or the delivery's RDNA arm (has_gate).
    const char *    x_gate_arg    = has_gate ? args.x_gate    : (const char *) args.fusion.gate;
    const ggml_glu_op glu_op_arg  = has_gate ? args.glu_op    : args.fusion.glu_op;
    const float     glu_limit_arg = has_gate ? args.glu_limit : args.fusion.glu_limit;
    const float *   x_scale_arg    = has_gate ? nullptr : (const float *) args.fusion.x_scale;
    const float *   gate_scale_arg = has_gate ? nullptr : (const float *) args.fusion.gate_scale;

    if (has_fusion || has_gate || !ggml_cuda_mmq_get_stream_k(type, J, fallback, cc, prec_src1)) {
        GGML_ASSERT((rows_innermost ? args.ntj : nti) <= 65535); // gridDim.y limit
        mul_mat_q<type, J, fallback, prec_src1, has_fusion, has_gate><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>
            (args.x, x_gate_arg, args.y, args.ids_dst, args.tile_spec, args.dst, nullptr, args.y_scale, glu_op_arg, glu_limit_arg,
             x_scale_arg, gate_scale_arg,
             blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
             channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
             sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
             ntj_fd, make_uint3(0, 0, 0));
        return;
    }

    GGML_ASSERT(!has_gate); // gate fusion is only implemented for the non-stream-k path

    // For the stream-k kernel it is possible to run it with tiling by setting the number of CUDA blocks equal to the number of tiles.
    // This is worthwhile if the efficiency of tiling is high and skipping the fixup kernel is more important.
    // Stream-K adds scheduling and fixup overhead when regular tiling already provides enough parallel work.
    const int ntiles_dst = args.ntj * nti * ntzw;
    const int64_t tiles_nwaves = (ntiles_dst + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = int64_t(100) * ntiles_dst / (nsm*tiles_nwaves);
    // GCN and CDNA configs run several blocks per CU, so stream-k uses one block per occupancy slot.
    const bool multi_block_cu = GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    const int stream_k_blocks = multi_block_cu ? nsm * config.occupancy : nsm;
    // Empty tiles in the per-column layout can cause poor load balancing with Stream-K.
    const bool tiles_by_col = args.ids_dst && ggml_cuda_mm_ids_tiles_by_col(args.nchannels_x, args.ncols_dst, J);

    const int k_chunks = (args.ncols_x + config.K_vram - 1) / config.K_vram;
#ifdef GGML_USE_HIP
    // Use tiling when Stream-K is unlikely to improve performance:
    // Prefer tiling after one full wave for per-column tiles and two waves for other layouts.
    // With few K chunks per tile, the extra parallelism of Stream-K is not needed.
    const bool force_tiling = multi_block_cu &&
        ((tiles_by_col && ntiles_dst >= stream_k_blocks) ||
         tiles_efficiency_percent >= 90 || ntiles_dst >= 2*stream_k_blocks ||
         k_chunks <= config.occupancy * tiles_nwaves);

    if (force_tiling && block_nums_xy_tiling.y <= 65535) {
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, has_fusion, has_gate, true>), nbytes_shared);
        mul_mat_q<type, J, fallback, prec_src1, has_fusion, has_gate, true><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>
            (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, nullptr,
             args.y_scale, args.fusion.glu_op, args.fusion.glu_limit, (const float *) args.fusion.x_scale, (const float *) args.fusion.gate_scale,
             blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
             channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
             sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
             ntj_fd, make_uint3(0, 0, 0));
        return;
    }
#endif // GGML_USE_HIP

    GGML_ASSERT(ntiles_dst * blocks_per_ne00_fd.z < (1 << 30)); // Assert that variable kbc will not overflow.

    const int nwork = ntiles_dst * k_chunks; // Maximum number of CUDA blocks that can do useful work.
    int nblocks_stream_k = GGML_CUDA_CC_IS_NVIDIA(cc) && (tiles_by_col || tiles_efficiency_percent >= 90) ? ntiles_dst : std::min(stream_k_blocks, nwork);
    if (multi_block_cu && ntiles_dst < nsm) {
        // Use a 512-thread budget per CU when the tiles do not fill the device.
        nblocks_stream_k = std::min(nwork, nsm * std::max(1, 512 / config.nthreads));
    }
    const dim3 block_nums_stream_k(nblocks_stream_k, 1, 1);

    // If a block works on several tiles, the column tiles go outermost.
    // Then the blocks that work on the same rows of x run at the same time and share x in L2.
    // This only helped on GB10. Only the widest tiles get this kernel variant, to limit the compile time.
    const bool use_jiwz = J == 128 && cc == GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10 &&
        args.ids_dst == nullptr && ntiles_dst > nblocks_stream_k;
    const mmq_iter_order iter_order = use_jiwz ? MMQ_ITER_ORDER_JIWZ : MMQ_ITER_ORDER_IWZJ;
    const uint3 ntizw_fd = (iter_order == MMQ_ITER_ORDER_JIWZ) ? init_fastdiv_values(nti*ntzw) : make_uint3(0, 0, 0);

    const bool fixup_needed = ntiles_dst % block_nums_stream_k.x != 0;

    ggml_cuda_pool & pool = ctx.pool(id);
    ggml_cuda_pool_alloc<float> tmp_fixup(pool);
    if (fixup_needed) {
        tmp_fixup.alloc(block_nums_stream_k.x * config.J*config.I);
    }

    const dim3 block_nums_fixup(block_nums_stream_k.x, config.I/warp_size, 1);

    // GCN wave64 already halves the warp count relative to NVIDIA warp32, so halving nwarps again would halve fixup parallelism.
    const int nwarps_fixup = GGML_CUDA_CC_IS_GCN(cc) ? nwarps : nwarps/2;
    const dim3 block_dims_fixup(block_dims.x, nwarps_fixup, block_dims.z);

    auto kernel = mul_mat_q<type, J, fallback, prec_src1, has_fusion, has_gate>;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#ifdef __CUDA_ARCH_LIST__
    constexpr bool has_gb10 = ggml_cuda_has_arch(GGML_CUDA_CC_GB10);
#else
    constexpr bool has_gb10 = true;
#endif
    if constexpr (has_gb10 && !has_fusion && !has_gate && J == 128) {
        if (iter_order == MMQ_ITER_ORDER_JIWZ) {
            CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, false, false, false, MMQ_ITER_ORDER_JIWZ>), nbytes_shared);
            kernel = mul_mat_q<type, J, fallback, prec_src1, false, false, false, MMQ_ITER_ORDER_JIWZ>;
        }
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    kernel<<<block_nums_stream_k, block_dims, nbytes_shared, stream>>>
        (args.x, x_gate_arg, args.y, args.ids_dst, args.tile_spec, args.dst, tmp_fixup.ptr,
         args.y_scale, glu_op_arg, glu_limit_arg, x_scale_arg, gate_scale_arg,
         blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
         channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
         sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
         ntj_fd, ntizw_fd);

    if (!fixup_needed) {
        return;
    }

    CUDA_CHECK(cudaGetLastError());
    mul_mat_q_stream_k_fixup<type, J, fallback, prec_src1><<<block_nums_fixup, block_dims_fixup, 0, stream>>>
        (args.ids_dst, args.tile_spec, args.dst, tmp_fixup.ptr, blocks_per_ne00_fd, args.nrows_x, args.ncols_dst,
         args.nrows_dst, nchannels_y_fd, args.stride_channel_dst, nsamples_y_fd, args.stride_sample_dst,
         ntj_fd, ntizw_fd);
}

// Keep a launch if any target can select this configuration in ggml_cuda_mmq_get_J_best.
static constexpr bool mmq_has_config(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
#if defined(__CUDA_ARCH_LIST__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int archs[] = { __CUDA_ARCH_LIST__ };
    for (int cc : archs) {
        if (ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1).type != GGML_TYPE_COUNT) {
            return true;
        }
    }
    return false;
#else
    GGML_UNUSED_VARS(type, J, fallback, prec_src1);
    return true;
#endif
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, bool has_gate>
static void launch_mul_mat_q(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    if constexpr (mmq_has_config(type, J, fallback, prec_src1)) {
        launch_mul_mat_q_impl<type, J, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
    } else {
        GGML_ABORT("unsupported MMQ tile width: %d", J);
    }
}

template <ggml_type type, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8, bool has_fusion = false, bool has_gate = false>
void mul_mat_q_switch_J(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.J_best) {
        case   8:
            launch_mul_mat_q<type,   8, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  16:
            launch_mul_mat_q<type,  16, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  24:
            launch_mul_mat_q<type,  24, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  32:
            launch_mul_mat_q<type,  32, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  40:
            launch_mul_mat_q<type,  40, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  48:
            launch_mul_mat_q<type,  48, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  56:
            launch_mul_mat_q<type,  56, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  64:
            launch_mul_mat_q<type,  64, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  72:
            launch_mul_mat_q<type,  72, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  80:
            launch_mul_mat_q<type,  80, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  88:
            launch_mul_mat_q<type,  88, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case  96:
            launch_mul_mat_q<type,  96, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case 104:
            launch_mul_mat_q<type, 104, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case 112:
            launch_mul_mat_q<type, 112, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case 120:
            launch_mul_mat_q<type, 120, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        case 128:
            launch_mul_mat_q<type, 128, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
            break;
        default:
            fprintf(stderr, "J_best=%d\n", args.J_best);
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type, bool fallback, ggml_prec prec_src1, bool has_fusion, bool has_gate>
static void mul_mat_q_switch_fusion(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    if constexpr (!has_gate && !fallback && ggml_cuda_mmq_fusion_supported(type)) {
        if (args.fusion.gate) {
            mul_mat_q_switch_J<type, fallback, prec_src1, true, false>(ctx, args, stream);
            return;
        }
    }
    GGML_ASSERT(has_gate || !args.fusion.gate);
    mul_mat_q_switch_J<type, fallback, prec_src1, false, has_gate>(ctx, args, stream);
}

template <ggml_type type, ggml_prec prec_src1, bool has_fusion, bool has_gate>
void mul_mat_q_case(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    if (ggml_cuda_mmq_needs_fallback(args.nrows_x)) {
        constexpr bool fallback = true;
        mul_mat_q_switch_fusion<type, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
    } else {
        constexpr bool fallback = false;
        mul_mat_q_switch_fusion<type, fallback, prec_src1, has_fusion, has_gate>(ctx, args, stream);
    }
}

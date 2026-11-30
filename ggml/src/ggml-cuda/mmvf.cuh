#pragma once

#include "common-context.cuh"
#include "common-reduce.cuh"
#include "mm.cuh"
#include "convert.cuh"

#define MMVF_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVF kernels.
// The QSA indexer score flattens its indexer heads into the matmul's N dimension, so the
// decode/verify band (n_tokens <= MMVF_MAX_BATCH_SIZE) spans n_idx_h * n_tokens columns.
// That whole band must stay on the decode family or a verify batch falls through to MMF,
// whose different accumulation flips a top-k near-tie (the forced-sparse q8_0 residual).
// n_idx_h = 4 for qwen4exp, so the flattened band is <= 32.
#define MMVF_MAX_BATCH_SIZE_FLAT (MMVF_MAX_BATCH_SIZE * 4)

// mul_mat_vec_f's plain dot (no fusion, F32 src1, F32 or BF16 weights) and its multi-warp reduction, as device helpers
// that mul_mat_vec_f itself runs: the router + topk-moe fold (topk-moe.cu) calls the same two, so its logits are the
// same instructions on the same values (FMA contraction and order cannot drift apart).  Thread tid of a block_size-wide
// row; sumf starts at 0.
template <typename T, int ncols_dst, int block_size, typename T_y = float>
static __device__ __forceinline__ void ggml_cuda_mmvf_dot(const T * GGML_CUDA_RESTRICT x, const T_y * GGML_CUDA_RESTRICT y,
        const int ncols2, const int stride_col_y2, const int tid, float (&sumf)[ncols_dst]) {
    static_assert(std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> &&
        (std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>)), "mmvf_dot: F32/BF16 weights with F32/BF16 src1");
    using T_y2 = std::conditional_t<std::is_same_v<T_y, nv_bfloat16>, nv_bfloat162, float2>;
    const T_y2 * y2 = (const T_y2 *) y;
    if constexpr (std::is_same_v<T, float> && std::is_same_v<T_y, nv_bfloat16>) {
        const float2 * x2 = (const float2 *) x;
#pragma unroll 4
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            }
        }
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 * x2 = (const float2 *) x;
#pragma unroll 4
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            }
        }
    } else {
        static_assert(std::is_same_v<T, nv_bfloat16>, "ggml_cuda_mmvf_dot: F32 and BF16 weights only");
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
        const int * x2 = (const int *) x;
#pragma unroll 4
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const int tmpx = x2[col2];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);
            }
        }
#else
        const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const nv_bfloat162 tmpx = x2[col2];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            }
        }
#endif // defined(GGML_USE_HIP)
    }
}

// The cross-warp reduction of a block_size > warp_size row without fusion: every column's warp butterfly, then warp 0
// butterflies the per-warp sums (0 past the warps).  One column: through buf_iw (warp_size floats, zero past the warps
// on entry), as the fused arm does it.  Several: one exchange for all columns instead of two barriers per column.
// Afterwards lane j < warp_size holds every column's sum.
template <int ncols_dst, int block_size>
static __device__ __forceinline__ void ggml_cuda_mmvf_reduce(float (&sumf)[ncols_dst], float * buf_iw, const int tid) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(block_size > warp_size, "a single-warp row has no cross-warp reduction");
    if constexpr (ncols_dst > 1) {
        GGML_UNUSED(buf_iw);
        __shared__ float buf_cols[ncols_dst][warp_size];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            // only lane 0 of each warp's butterfly reaches the shared slot (upstream's ec3dac264 lane-0
            // capability, applied to the delivery's batched exchange), so one write per warp
            sumf[j] = warp_reduce_sum<warp_size, true>(sumf[j]);
            if (tid % warp_size == 0) {
                buf_cols[j][tid/warp_size] = sumf[j];
            }
        }
        __syncthreads();
        if (tid < warp_size) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                // ncols_dst > 1 by construction here, so every one of the first ncols_dst lanes is a consumer
                sumf[j] = warp_reduce_sum<warp_size>(tid < block_size/warp_size ? buf_cols[j][tid] : 0.0f);
            }
        }
    } else {
        sumf[0] = warp_reduce_sum<warp_size, true>(sumf[0]);
        // one write per warp
        if (tid % warp_size == 0) {
            buf_iw[tid/warp_size] = sumf[0];
        }
        __syncthreads();
        if (tid < warp_size) {
            sumf[0] = buf_iw[tid];
            sumf[0] = warp_reduce_sum<warp_size, true>(sumf[0]);
        }
        __syncthreads();
    }
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr, const ggml_cuda_mm_fusion_args_device * gb = nullptr);

// The F32 arm of that launch as rows another launch computes (the window-form GDN conv, gdn_conv_front_gb_kernel): rows
// [0, nrows) read x_alpha and write softplus(v + dt[r]) * a[r] to dst_alpha, rows [nrows, 2*nrows) read x_beta and write
// v (the caller applies the beta SIGMOID it folds), each exactly as mul_mat_vec_f<float, float, ncols_dst, 256, false,
// false, true> computes it.  Strides in floats, as that kernel takes them.
struct ggml_cuda_gate_beta_f32_rows {
    const float * x_alpha        = nullptr;
    const float * x_beta         = nullptr;
    const float * y              = nullptr;
    float       * dst_alpha      = nullptr;   // the gate MUL's tensor
    float       * dst_beta       = nullptr;   // the beta projection's tensor (the caller may redirect it)
    const float * dt             = nullptr;
    const float * a              = nullptr;
    int           nrows          = 0;
    int           ncols2         = 0;
    int           ncols_dst      = 0;         // tokens
    int           stride_row     = 0;
    int           stride_col_y2  = 0;
    int           stride_col_dst = 0;
};
// defer != nullptr: the F32 pair only, 1..4 tokens, a 256-thread block on a 32-wide warp; fills *defer and launches nothing
// (returns the same node count), and returns 0 wherever the plain call would take another arm.
int ggml_cuda_gate_beta_bf16_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                      ggml_cuda_gate_beta_f32_rows * defer = nullptr);
int ggml_cuda_shexp_gate_sigmoid_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, const ggml_tensor * src1, int cc, int warp_size, int64_t ne11, bool mul_mat_id, int64_t nchannels_y = 1);
// mul_mat_vec_f's block size for a row of ncols values (the launch's own picker)
int64_t ggml_cuda_mmvf_block_size(int64_t ncols, int cc, int warp_size);

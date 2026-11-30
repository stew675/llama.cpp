#pragma once

#include "common-context.cuh"
#include "mm.cuh"

#define MMVF_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVF kernels.
// The QSA indexer score flattens its indexer heads into the matmul's N dimension, so the
// decode/verify band (n_tokens <= MMVF_MAX_BATCH_SIZE) spans n_idx_h * n_tokens columns.
// That whole band must stay on the decode family or a verify batch falls through to MMF,
// whose different accumulation flips a top-k near-tie (the forced-sparse q8_0 residual).
// n_idx_h = 4 for qwen4exp, so the flattened band is <= 32.
#define MMVF_MAX_BATCH_SIZE_FLAT (MMVF_MAX_BATCH_SIZE * 4)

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

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, int cc, int warp_size, int64_t ne11, bool mul_mat_id, int64_t nchannels_y = 1);
// mul_mat_vec_f's block size for a row of ncols values (the launch's own picker)
int64_t ggml_cuda_mmvf_block_size(int64_t ncols, int cc, int warp_size);

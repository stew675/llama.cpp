// MUL_MAT_ID (routed-expert) MMVQ kernel: the dedicated multi-token MoE kernel and
// its launch.  Declared here, defined in mmvq-moe.cu.
#pragma once

#include "common.cuh"
#include "mm.cuh"

template <ggml_type type>
void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst, const ggml_type type_dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream);

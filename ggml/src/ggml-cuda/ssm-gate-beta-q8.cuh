#pragma once
#include "common-reduce.cuh"
// The Q8_0 merged GDN gate / beta row (ssm_gate_beta_fused_q8_0): one row of both projections for all ncols tokens, shared by
// that kernel (one row per block, block (32, nwarps)) and the window-form conv launch that runs the rows as extra blocks
// (gdn_conv_front_q8gb_kernel, block (256, 1)): the same source, so the same per-row arithmetic.  wid / lid are the warp and
// the lane of the 32 * nwarps threads working on the row.
#include "common.cuh"
#include "vecdotq.cuh"

// This MUST be unary.cu's `op_softplus` verbatim: `logf(1.0f + expf(x))` is NOT `log1pf(expf(x))` (log1p is
// exact for a small argument, log(1+y) loses the low bits), and the fused SSM kernels are contractually
// bit-identical to the ADD -> SOFTPLUS -> MUL chain they replace (issue #265: the last-ulp difference was a
// 0.000562 KLD / 99.0 % top-p divergence at `-ub 4`, i.e. at the width an MTP verify batch actually runs, and
// it moved the target's greedy text as well).  GREEDY-PURITY.md §81.
static __device__ __forceinline__ float ssm_op_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float ssm_op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Each workgroup computes one row of both outputs for all ncols tokens; each token keeps the single-token accumulation
// order, so the verify band matches decode bit for bit.
template <int nwarps, int ncols>
static __device__ __forceinline__ void ssm_gate_beta_q8_0_row(
        const int row, const int wid, const int lid,
        const void * vx_alpha, const void * vx_beta, const block_q8_1 * y,
        const float * dt, const float * ssm_a,
        float * dst_gate, float * dst_beta,
        const int nrows, const int ncols_x, const int stride_col_y) {
    constexpr int warp_size = 32;
    const int tid = warp_size*wid + lid;
    constexpr int qk = 32; // Q8_0 block size
    constexpr int qi = QI8_0; // int32 per Q8_0 block
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    const int blocks_per_row_x = ncols_x / qk;

    const block_q8_0 * w_alpha = (const block_q8_0 *) vx_alpha + (int64_t) row * blocks_per_row_x;
    const block_q8_0 * w_beta  = (const block_q8_0 *) vx_beta  + (int64_t) row * blocks_per_row_x;

    float sum_alpha[ncols] = { 0.0f };
    float sum_beta[ncols]  = { 0.0f };
    // a block wider than nwarps warps (the conv-front kernel's 256-thread block) has inactive warps that only
    // supply __syncthreads; they must not touch the nwarps-sized shared buffer
    const bool active = wid < nwarps;
    const int blocks_per_iter = vdr * nwarps*warp_size / qi;
    if (active) {
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx; // qk == QK8_1
            const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                sum_alpha[j] += vec_dot_q8_0_q8_1(w_alpha, &y[j*stride_col_y + kby], kbx, kqs);
                sum_beta[j]  += vec_dot_q8_0_q8_1(w_beta,  &y[j*stride_col_y + kby], kbx, kqs);
            }
        }
    }

    // cross-warp reduction, same order as mul_mat_vec_q
    __shared__ float sh_alpha[nwarps > 1 ? nwarps-1 : 1][ncols][warp_size];
    __shared__ float sh_beta[nwarps > 1 ? nwarps-1 : 1][ncols][warp_size];
    if (active && wid > 0) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            sh_alpha[wid-1][j][lid] = sum_alpha[j];
            sh_beta[wid-1][j][lid] = sum_beta[j];
        }
    }
    __syncthreads();
    if (wid != 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        for (int l = 0; l < nwarps-1; ++l) {
            sum_alpha[j] += sh_alpha[l][j][lid];
            sum_beta[j]  += sh_beta[l][j][lid];
        }
        sum_alpha[j] = warp_reduce_sum<warp_size>(sum_alpha[j]);
        sum_beta[j]  = warp_reduce_sum<warp_size>(sum_beta[j]);

        if (lid == 0) {
            dst_gate[j*nrows + row] = ssm_op_softplus(sum_alpha[j] + dt[row]) * ssm_a[row];
            dst_beta[j*nrows + row] = ssm_op_sigmoid(sum_beta[j]);
        }
    }

    GGML_UNUSED(nrows);
}

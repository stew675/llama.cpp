#pragma once
#include "common-context.cuh"
#include "ggml.h"

#include <initializer_list>

// Rows that one CUDA block handles.
#define TOPK_MOE_ROWS_PER_BLOCK 8

// sum_rows' short path width (CUDA_REDUCE_ROWS_SHORT_NCOLS in reduce_rows.cuh): at or below it the generic
// reduction is a sequential loop, above it a warp/block tree.  The gating-weight sum must match it -- see the
// normalization in topk-moe.cu.
#define TOPK_MOE_SUM_ROWS_SHORT_NCOLS 8

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool use_sigmoid;
    bool use_sqrt_softplus;
    bool with_norm;
    bool delayed_softmax;
    int  n_groups;
    int  n_group_used;
    float norm_bias;       // the weight sum gets SCALE (sum + bias) instead of CLAMP: upstream 51ab45e3c
    bool sorted;           // per-lane sorted candidates (see topk_moe_sort_lane); set by the launcher
};

struct ggml_cuda_topk_moe_args {
    bool sigmoid{};
    bool sqrt_softplus{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool norm_bias{};    // the weight sum gets SCALE (sum + bias) instead of CLAMP
    bool scale{};
    int  n_groups{};     // > 0: pick experts only from the top n_group_used expert groups
    int  n_group_used{};
};

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args);

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids);

bool ggml_cuda_router_topk_moe_ok(const ggml_backend_cuda_context & ctx, const ggml_tensor * router, const ggml_tensor * logits,
                                  const ggml_tensor * bias, const ggml_cuda_topk_moe_args & args);

void ggml_cuda_op_router_topk_moe(ggml_backend_cuda_context &     ctx,
                                  const ggml_tensor *             router,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             denom,   // CLAMP, or SCALE(sum + bias)
                                  const ggml_tensor *             scale,
                                  const ggml_tensor *             bias,    // selection bias (exp_probs_b), or nullptr
                                  const ggml_cuda_topk_moe_args & args);

// The router + topk launch's arguments (ggml_cuda_router_topk_moe_prepare), so the shexp-down co-launch (mmvq.cu) can
// run them as the leading blocks of its own launch.
struct ggml_cuda_router_topk_launch {
    const float *   logits;
    float *         weights;
    int32_t *       ids;
    int             n_experts;
    int             n_tokens;
    int             n_expert_used;
    float           clamp_val;
    float           scale_val;
    topk_moe_config config;
    const void *    x;
    ggml_type       x_type;
    const void *    y;
    ggml_type       y_type;
    const float *   bias;    // selection bias (exp_probs_b), or nullptr
    int             ncols2;
    int64_t         stride_row;
    int *           cnt;
    unsigned        grid_x;   // n_experts, + 1 when the gfx1201 grid-stall pad applies
};

void ggml_cuda_router_topk_moe_prepare(ggml_backend_cuda_context &     ctx,
                                       const ggml_tensor *             router,
                                       ggml_tensor *                   weights,
                                       ggml_tensor *                   ids,
                                       const ggml_tensor *             denom,
                                       const ggml_tensor *             scale,
                                       const ggml_tensor *             bias,
                                       const ggml_cuda_topk_moe_args & args,
                                       ggml_cuda_router_topk_launch &  L);

void ggml_cuda_router_topk_moe_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_router_topk_launch & L);

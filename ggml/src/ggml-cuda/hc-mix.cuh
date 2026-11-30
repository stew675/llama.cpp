#include "common-context.cuh"
#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_hc_combine(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_hc_combine_mix_fusable(const ggml_tensor * comb, const ggml_tensor * mix);
// The qwen4exp shared-expert gate folded into the combine that reads its ADD (ggml_cuda_hc_shexp_fold_try_fuse):
// block_out = r + x * sigmoid(w . y[t]), w one F32 row of 2*ncols2 values, as mul_mat_vec_f's sig_mul_add arm.
struct hc_shg_args {
    const float * w;
    const void  * y;
    const void  * x;
    const void  * r;
    int64_t       y_stride2;   // per-token stride of y in pairs of y elements
    int64_t       x_stride;    // per-token stride of x / r in elements of their type
    int64_t       r_stride;
    int           ncols2;
    int           one_col;     // n_tokens == 1: mul_mat_vec_f's single-column reduction instantiation
    bool          bf16_y;      // gate input y is BF16 (otherwise F32)
};
void ggml_cuda_op_hc_combine_mix(ggml_backend_cuda_context & ctx, ggml_tensor * comb, ggml_tensor * mix,
        const hc_shg_args * shg = nullptr);
// index of the HC_COMBINE the gate chain at i feeds (structure only, for graph_optimize's alloc deps), or -1
int  ggml_cuda_hc_shexp_fold_pattern(const ggml_cgraph * cgraph, int i, int * mix_idx = nullptr);
int  ggml_cuda_hc_shexp_fold_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
int  ggml_cuda_hc_combine_mix_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

#include "common-context.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

// DSV4_HC_POST -> RMS_NORM -> MUL(gamma) as one kernel (tensor-split prefill); false: shape not supported, run unfused
bool ggml_cuda_op_dsv4_hc_post_rms_fused(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post,
        const ggml_tensor * rms, ggml_tensor * mul);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_scale_pair_fused(ggml_backend_cuda_context & ctx, ggml_tensor * norm0, ggml_tensor * scale0,
        ggml_tensor * norm1, ggml_tensor * scale1);

int ggml_cuda_rms_norm3_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

bool ggml_cuda_norm_hub_on();
// consumer window of an FFN input norm the hub reorder moved (norm_q8_1_match): the reorder keeps every consumer in it
#define GGML_CUDA_NORM_HUB_WINDOW 128
int  ggml_cuda_rms_norm_hub_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm_pair(ggml_backend_cuda_context & ctx,
                               const ggml_tensor * src0_0, ggml_tensor * dst0,
                               const ggml_tensor * src0_1, ggml_tensor * dst1,
                               const float eps);

void ggml_cuda_op_rms_norm_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * norm_node, const ggml_tensor * mul_node);

bool ggml_cuda_op_add_rms_norm_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * add_node, ggml_tensor * norm_node, const ggml_tensor * mul_node);

int  ggml_cuda_add_rms_q8_1_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
int  ggml_cuda_norm_q8_1_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

int  ggml_cuda_l2_norm_pair_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);

// L2_NORM -> SCALE (no w, no f) whose output is also a K cache row write, with the V row write after it: the kernel writes the
// F16 cache rows the two SET_ROWS would write (k[k_idx[t]*k_s1 + r] = half(dst[t][r]), v[v_idx[t]*v_s1 + r] = half(v_src[t][r]),
// r the position in the token's row of row_len values), with k_set_rows' cast
struct ggml_cuda_l2_clip_kv {
    half          * k;
    half          * v;
    const int64_t * k_idx;
    const int64_t * v_idx;
    const float   * v_src;
    int64_t         k_s1;
    int64_t         v_s1;
};

void ggml_cuda_op_l2_clip_kv(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, ggml_tensor * dst, const ggml_cuda_l2_clip_kv & kv);

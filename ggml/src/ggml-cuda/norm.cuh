#pragma once

#include "common-context.cuh"
#include "common-math.cuh"
#include "convert.cuh"

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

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
int ggml_cuda_rms_norm_post_pre_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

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
// NemoChonk hc read (tiny-K MUL_MAT) + RESHAPE + the norm_q8_1 pair as one kernel; returns the extra nodes consumed
// the NemoChonk hyper-connection write in front of the read (ggml_cuda_hc_write_read_norm_try_fuse, ggml-cuda-try-fuse.cu):
// B = w x u, A = mix x s_old, add = B + A (or A + B), already matched there
struct ggml_cuda_hc_write_args {
    const ggml_tensor * B;
    const ggml_tensor * A;
    ggml_tensor *       add;
};
int  ggml_cuda_hc_read_norm_q8_1_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                          const ggml_cuda_hc_write_args * wr = nullptr);
// WIP STEP 6 bit 3: NemoChonk prefill read (+ optional hyper-connection write) + RMS_NORM + MUL
// in one kernel, writing the norm F32 output and its BF16 src1-cache copy.
int  ggml_cuda_hc_read_norm_prefill_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                             const ggml_cuda_hc_write_args * wr = nullptr);
// WIP STEP 6 bit 9: NemoChonk GDN prefill tail (CONT(view) + SILU/MUL + RMS_NORM + norm weight MUL)
// as one kernel, writing the F32 output and its BF16 src1-cache copy.
int  ggml_cuda_nc_gdn_tail_prefill_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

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

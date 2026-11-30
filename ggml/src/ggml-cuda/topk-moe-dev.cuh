#pragma once
// topk-moe device code (topk-moe.cu), shared with the shexp-down co-launch in mmvq.cu

#include "common.cuh"
#include "topk-moe.cuh"
#include "mmvf.cuh"

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
//
// Must be bit-identical to the generic softmax -> block_reduce chain, otherwise whether this
// fusion fires (an address-overlap decision in ggml_cuda_check_fusion_memory_ranges) changes the
// model output.  The generic soft_max_f32 kernel launches one thread per column (a power of two
// >= ncols, capped at 1024) and reduces with a per-warp butterfly followed by a cross-warp
// butterfly.  Here lane l holds column `l + i*WARP_SIZE`, so the generic per-warp phase is exactly
// warp_reduce_sum(vals[i]); the cross-warp phase then re-reduces those per-warp results.  The
// fused kernel used to do a single flat warp reduction, which differs by ULPs.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    if (experts_per_thread == 1) {
        // the generic kernel uses a single warp for ncols <= WARP_SIZE: one warp reduction
        const bool  active  = !use_limit || (lane < limit);
        vals[0]             = active ? expf(vals[0] - max_val) : 0.f;
        const float sum     = warp_reduce_sum(vals[0]);
        const float inv_sum = 1.0f / sum;

        if (active) {
            vals[0] *= inv_sum;
        }
        return;
    }

    // phase 1: per "virtual warp" (the generic kernel's consecutive 32-column group)
    float partial = 0.f;
#pragma unroll
    for (int w = 0; w < experts_per_thread; w++) {
        const int   idx    = lane + w * WARP_SIZE;
        const bool  active = !use_limit || (idx < limit);
        vals[w]            = active ? expf(vals[w] - max_val) : 0.f;
        const float rw     = warp_reduce_sum(vals[w]);
        if (lane == w) {
            partial = rw;
        }
    }

    // phase 2: re-reduce the per-warp results (lanes >= experts_per_thread contribute 0)
    const float sum     = warp_reduce_sum(lane < experts_per_thread ? partial : 0.f);
    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

#if !defined(GGML_USE_HIP) || HIP_VERSION >= 60300000
// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}
#endif // !defined(GGML_USE_HIP) || HIP_VERSION >= 60300000

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}
// Lane exchange of the top-k argmax butterfly.  On RDNA (GGML_CUDA_DPP_XOR) a DPP / permlanex16 move instead of
// __shfl_xor_sync, which lowers to ds_bpermute through LDS: the argmax runs n_expert_used rounds of 5 dependent
// stages with two exchanges each, so the LDS round trip was most of the kernel.  Same values, so the same result.
template <int mask, typename T>
static __device__ __forceinline__ T topk_moe_xor(const T x) {
#if defined(GGML_CUDA_DPP_XOR)
    return ggml_cuda_xor_lane<mask>(x);
#else
    return ggml_cuda_shfl_xor(x, mask, WARP_SIZE);
#endif // defined(GGML_CUDA_DPP_XOR)
}

template <int mask>
static __device__ __forceinline__ void topk_moe_argmax_stage(float & max_val, int & max_expert) {
    const float val    = topk_moe_xor<mask>(max_val);
    const int   expert = topk_moe_xor<mask>(max_expert);
    if (val > max_val || (val == max_val && expert < max_expert)) {
        max_val    = val;
        max_expert = expert;
    }
}

template <int mask>
static __device__ __forceinline__ void topk_moe_argmax_stage_bias(float & max_val, float & max_val_s, int & max_expert) {
    const float val    = topk_moe_xor<mask>(max_val);
    const float val_s  = topk_moe_xor<mask>(max_val_s);
    const int   expert = topk_moe_xor<mask>(max_expert);
    if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
        max_val    = val;
        max_val_s  = val_s;
        max_expert = expert;
    }
}

// The argmax rounds pick experts in the order (value descending, lower expert index first on ties).  With `sorted`,
// each candidate becomes one 64-bit key that orders the same way: the float's order-preserving bit pattern above the
// inverted expert index (unique, so no two keys are equal), and each lane sorts its keys once (bitonic network, E a
// power of 2).  A round is then a 5-stage max over the lane heads and a shift on the winning lane, with one unsigned
// compare per step instead of the float/index tie logic.  The keys order exactly as the float compare does for any
// non-NaN value except -0.0 vs +0.0, so the path is limited to the gating outputs (softmax, sigmoid, sqrt-softplus:
// never -0.0; NaN is already sanitized), and recovers the float bit-exactly from the key.
static __device__ __forceinline__ uint64_t topk_moe_key(const float v, const int expert) {
    const uint32_t u = __float_as_uint(v);
    const uint32_t o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((uint64_t) o << 32) | (uint32_t) ~(uint32_t) expert;
}

static __device__ __forceinline__ float topk_moe_key_val(const uint64_t key) {
    const uint32_t o = (uint32_t) (key >> 32);
    return __uint_as_float((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
}

static __device__ __forceinline__ int topk_moe_key_expert(const uint64_t key) {
    return (int) ~(uint32_t) key;
}

template <int mask>
static __device__ __forceinline__ uint64_t topk_moe_key_max_stage(const uint64_t key) {
    const uint32_t lo = topk_moe_xor<mask>((int) (uint32_t) key);
    const uint32_t hi = topk_moe_xor<mask>((int) (uint32_t) (key >> 32));
    const uint64_t other = ((uint64_t) hi << 32) | lo;
    return other > key ? other : key;
}

template <int E>
static __device__ __forceinline__ void topk_moe_sort_keys(uint64_t (&key)[E]) {
    static_assert((E & (E - 1)) == 0, "bitonic network needs a power of 2");
#pragma unroll
    for (int k = 2; k <= E; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int i = 0; i < E; ++i) {
                const int l = i ^ j;
                if (l > i) {
                    // descending within (i & k) == 0 blocks, ascending in the others: a descending sort overall
                    const uint64_t a = key[i];
                    const uint64_t b = key[l];
                    const bool swap = (i & k) == 0 ? b > a : a > b;
                    key[i] = swap ? b : a;
                    key[l] = swap ? a : b;
                }
            }
        }
    }
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
// router: block b first computes logit b of each of the r_ncols token columns of the router MUL_MAT (F32 or BF16
// weights r_x, F32 input r_y, contiguous) exactly as mul_mat_vec_f<r_T, float, r_ncols, 256> does (the same dot and
// reduction helpers, mmvf.cuh), and the block that finishes last (r_cnt, a self-resetting counter) runs the selection
// below on the full rows (row = threadIdx.y < n_rows = r_ncols), so the separate topk launch goes away.
template <int n_experts, bool has_bias, bool router = false, typename r_T = float, int r_ncols = 1, typename r_Ty = float>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config,
                              const r_T *           r_x,
                              const r_Ty *          r_y,
                              const int             r_ncols2,
                              const int64_t         r_stride_row,
                              int *                 r_cnt) {
#include "topk-moe-body.inc"
}

// The kernel body as a device function: the router + topk blocks of the shexp-down co-launch
// (mul_mat_vec_q_ksplit_router_topk, mmvq.cu) run it; topk_moe_cuda includes the same body text.
template <int n_experts, bool has_bias, bool router, typename r_T, int r_ncols, typename r_Ty = float>
static __device__ __forceinline__ void topk_moe_cuda_body(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config,
                              const r_T *           r_x,
                              const r_Ty *          r_y,
                              const int             r_ncols2,
                              const int64_t         r_stride_row,
                              int *                 r_cnt) {
#include "topk-moe-body.inc"
}

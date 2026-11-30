#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the weight scale of an NVFP4 (MUL_MAT) or F8_E4M3 (MUL_MAT per-tensor, MUL_MAT_ID per-expert) src0 and the requested src1 precision, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// neighboring MUL_MATs with the same src1 (gate and up, or Q, K and V) in one launch
static constexpr int GGML_CUDA_MMQ_FEW_MAX_MULTI = 3;
bool ggml_cuda_mul_mat_q_few_multi_supported(const ggml_tensor * first, const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_q_few_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * dst, int n);


// Layout-preserving Q4_K/Q5_K/Q6_K prefill (Q4KW): reads original block weights directly, T > 32 with the
// narrow-width performance guard.  RDNA4 default ON (kill switch GGML_CUDA_Q4KW=0); RDNA3/RDNA3.5 Q4_K
// opt-in default OFF (GGML_CUDA_Q4KW=1).
struct ggml_cuda_mmq_few_multi_item {
    const ggml_tensor * src0;
    ggml_tensor       * dst;
};
bool ggml_cuda_q4kw_should_use(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
void ggml_cuda_q4kw_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_q4kw_mul_mat_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * src0_up, const ggml_tensor * src0_gate, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_q4kw_mul_mat_multi(ggml_backend_cuda_context & ctx, const ggml_cuda_mmq_few_multi_item * items, int n_items, const ggml_tensor * src1);

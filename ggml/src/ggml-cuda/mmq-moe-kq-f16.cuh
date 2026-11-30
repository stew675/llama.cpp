#pragma once

// Routed-expert k-quant GEMM in f16 (mmq-moe-kq-f16.cu): the Q4_K / Q5_K / Q6_K experts of a MUL_MAT_ID batch on RDNA4, taken over
// after the routing (mm_ids_helper) and before the q8_1 quantization of the activations.  The weights are dequantized to f16 in
// registers, the activations are read from src1 as f32 and rounded once to f16, f16 WMMA accumulates in f32 over the whole row:
// no q8_1 quantize and no MMQ kernel.  Changes values (closer to an f32 product than MMQ, whose activations are int8).
// Opt-in: GGML_CUDA_MOE_KQ_F16=1 (any RDNA4 device; off by default).  Without it the bit-identical int8 kernel of mmq-moe-kq.cuh runs.

#include "common.cuh"

int ggml_cuda_moe_kq_f16_mode();
bool ggml_cuda_moe_kq_f16_glu_enabled();
bool ggml_cuda_moe_kq_f16_glu_ok(const ggml_tensor * const * src0s, const ggml_tensor * src1, int64_t n_expert_used,
        const ggml_tensor * glu_dst, bool eligible);

// the products of n weight tensors (1, or the gate / up pair) that share src1 and the routing: ids_dst and expert_bounds from
// mm_ids_helper with tile width 32 or any other; true = done (dst written), false = not handled (the caller goes on with MMQ).
// eligible: the caller's own conditions (RDNA4, no fusion); false only counts the call as declined in the census (common.cuh).
// When n == 2 and glu_dst != nullptr, src0s[0] is gate, src0s[1] is up, and silu(gate)*up is fused in registers into glu_dst.
bool ggml_cuda_moe_kq_f16_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, int n,
        const ggml_tensor * src1, int64_t n_expert_used, const int32_t * ids_dst, const int32_t * expert_bounds, bool eligible,
        cudaStream_t stream, ggml_tensor * glu_dst = nullptr);

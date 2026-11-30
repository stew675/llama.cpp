#pragma once
#include "common-context.cuh"

// Routed-expert k-quant/IQ GEMMs on RDNA4 (mmq-moe-kq-f16.cu): the Q4_K / Q5_K / Q6_K and IQ/Q2_0 experts of a MUL_MAT_ID
// batch, taken over after the routing (mm_ids_helper) and before the q8_1 quantization of the activations.  The default paths
// are exact-integer INT8-WMMA (`mkqk_*` for Q4_K/Q5_K/Q6_K, `mkqi_*` for IQ/Q2_0): same Q8_1 quantization, integer codes and
// MMQ accumulation order, bit-identical to the exact chain.  The opt-in f16 paths (`GGML_CUDA_MOE_KQ_F16=1` for k-quants,
// `GGML_CUDA_MOE_KQ_F16_IQ=1` for IQ/Q2_0) round weights and activations to f16 and change values; they are never default.
// `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` turns the exact k-quant path off (stock routed MMQ runs); `GGML_CUDA_MOE_KQ_I8_IQ=0`
// restores stock MMQ for the six IQ/Q2_0 layouts.

#include "common.cuh"

int ggml_cuda_moe_kq_f16_mode();
bool ggml_cuda_moe_kq_f16_iq_enabled();
bool ggml_cuda_moe_kq_f16_type_ok(ggml_type type);
bool ggml_cuda_moe_kq_f16_glu_enabled();
bool ggml_cuda_moe_kq_f16_glu_ok(const ggml_tensor * const * src0s, const ggml_tensor * src1, int64_t n_expert_used,
        const ggml_tensor * glu_dst, bool eligible);

// the products of n weight tensors (1, or the gate / up pair) that share src1 and the routing: ids_dst and expert_bounds from
// mm_ids_helper with tile width 32 or any other (tile width is chosen inside this API; the helper's ids_dst/expert_bounds mapping
// is tile-width independent); true = done (dst written), false = not handled (the caller goes on with MMQ).
// eligible: the caller's own conditions (RDNA4, no fusion); false only counts the call as declined in the census (common.cuh).
// When n == 2 and glu_dst != nullptr, src0s[0] is gate, src0s[1] is up, and silu(gate)*up is fused in registers into glu_dst.
bool ggml_cuda_moe_kq_f16_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, int n,
        const ggml_tensor * src1, int64_t n_expert_used, const int32_t * ids_dst, const int32_t * expert_bounds, bool eligible,
        cudaStream_t stream, ggml_tensor * glu_dst = nullptr);

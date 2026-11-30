#pragma once

#include "common.cuh"
#include "common-context.cuh"

// Prefill flash attention for head size 256 with 6 query heads per KV head (Qwen3.5 / Qwen3.8 dense) on RDNA4 WMMA,
// over q8_0 K and q8_0 or q4_0 V read directly. See fattn-prefill-rdna4.cu. Default ON for RDNA4;
// GGML_CUDA_PP_ATTN=0 is the kill switch.

// true when ggml_cuda_flash_attn_ext_prefill_rdna4 takes this op
bool ggml_cuda_flash_attn_ext_prefill_rdna4_applies(int device, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_prefill_rdna4(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

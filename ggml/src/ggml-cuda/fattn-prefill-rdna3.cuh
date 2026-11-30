#pragma once

#include "common.cuh"
#include "common-context.cuh"

// Flash attention for head size 128 with 16 query heads per KV head (Muse Glimmer) on RDNA3_0 WMMA, over q8_0
// K and V read directly. See fattn-prefill-rdna3.cu. GGML_CUDA_PP_ATTN_RDNA3=0 is the kill switch.

// true when ggml_cuda_flash_attn_ext_prefill_rdna3 takes this op
bool ggml_cuda_flash_attn_ext_prefill_rdna3_applies(int device, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_prefill_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

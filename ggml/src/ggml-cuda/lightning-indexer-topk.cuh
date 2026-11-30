#pragma once

#include "common-context.cuh"

// WIP NemoChonk prefill campaign (STEP 2): filtered/streamed lightning indexer + exact top-k.
void ggml_cuda_lightning_indexer_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_topk_supported(int device, const ggml_tensor * dst);

#pragma once

#include "common-context.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// The attention output's Hadamard rotation (64-wide FWHT) + Q8_1 publish for the output projection, offered by the fusion
// dispatcher to the FLASH_ATTN_EXT it runs next (reshape: the rotation's RESHAPE that the projection reads); done: the
// combine kernel did it.  Set and cleared around one ggml_cuda_flash_attn_ext call on the dispatching thread.
struct ggml_cuda_fa_had_req {
    const ggml_tensor * had     = nullptr;
    const ggml_tensor * reshape = nullptr;
    bool                done    = false;
};
extern thread_local ggml_cuda_fa_had_req ggml_cuda_fa_had;

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

// Whether this FLASH_ATTN_EXT node's launch would reach `ggml_cuda_kv_stage_begin` (MMA family, native-read
// band, a native-capable K/V pair this build compiled).  The graph-capture compatibility check asks this
// before a capture so a graph that would stage declines capture BEFORE its first fill (issue #603).
bool ggml_cuda_flash_attn_ext_stage_eligible(const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// a new graph evaluation: the attention layers' shared packed KV-group bitmap is rebuilt (fattn.cu,
// GGML_CUDA_FA_KQ_BLOCKS_REUSE)
void ggml_cuda_fattn_new_graph_eval(ggml_backend_cuda_context & ctx);

// the context is freed: print the census (GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1) and free the shared bitmap
void ggml_cuda_fattn_kq_blocks_free(ggml_backend_cuda_context & ctx);

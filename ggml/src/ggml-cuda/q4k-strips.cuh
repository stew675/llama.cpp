#pragma once

#include "common-context.cuh"

// GGML_TYPE_Q4_K_STRIPS: Q4_K weights whose super-blocks each have one scale and one min, repacked in place after loading
// (GGML_CUDA_Q4K_STRIPS=1, RDNA3_0).  A strip holds 16 rows of G = K/256 super-blocks: [G][block 8][row 16] 16 bytes of
// codes, then [G][row 16] float2 (d*scale, -dmin*min).  Word j of a block: low nibbles = values 8j..8j+3, high nibbles =
// 8j+4..8j+7.  A strip uses 16*G*136 bytes of the 16*G*144 its rows had, so sizes and offsets are those of Q4_K.
// Only MUL_MAT reads this type; reading or writing such a tensor from the host aborts.
static constexpr int Q4K_STRIP_WORDS = 576; // uint32 per super-block column of a strip (16*144 bytes)

// repacks t (in a weight buffer of this device) and sets its type; false (t unchanged) if it is not eligible
bool ggml_cuda_q4k_strips_convert(ggml_tensor * t, int device);

bool ggml_cuda_q4k_strips_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// Up to this many tokens the kernels below run.  Above it the tiles of mmb.cu do: the exact INT8 one where Q4_K has it
// (same results), else the BF16 one.
static constexpr int ggml_cuda_q4k_strips_max_tokens() { return 128; }
void ggml_cuda_mul_mat_q4k_strips(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// whether a producer of mm->src[1] may write its Q8_1 rows ahead for this MUL_MAT (the widths the producers support)
static inline bool ggml_cuda_q4k_strips_reads_q8_1(const ggml_tensor * mm) {
    return mm->op == GGML_OP_MUL_MAT && mm->src[0]->type == GGML_TYPE_Q4_K_STRIPS && mm->src[1]->type == GGML_TYPE_F32 && mm->ne[1] <= 8;
}

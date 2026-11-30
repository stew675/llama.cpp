#pragma once
#include "common-context.cuh"

// Routed-expert k-quant GEMM in int8 (mmq-moe-kq.cu): the Q4_K / Q5_K / Q6_K experts of MUL_MAT_ID in place of the routed MMQ kernel
// (J = 32), same output bit for bit.  On by default with one GPU that is an RDNA4 one (off with several devices);
// GGML_CUDA_DISABLE_MOE_KQ_GEMM=1 turns it off (the routed MMQ kernel runs); GGML_CUDA_MOE_KQ_GEMM_CHECK=1 runs the MMQ kernel,
// then this one into a NaN-filled copy of dst, and logs how many values differ bit for bit (slow, a diagnostic).
// GGML_CUDA_MOE_KQ_CENSUS=1 logs, when the context is freed, how many launches it took and why it left the others to MMQ.
// mmq-moe-kq-f16.cuh takes these experts over earlier in its default exact INT8-WMMA k-quant path (and, with
// GGML_CUDA_MOE_KQ_F16=1, in its opt-in f16 path); this kernel remains the fallback for the shapes that path declines.

#include "common.cuh"
#include "moe-expert-cache.h"

int ggml_cuda_moe_kq_mode();

struct ggml_cuda_moe_kq_args {
    const char     * x;              // weights, all experts
    const int      * y;              // activations, block_q8_1_mmq layout
    const int32_t  * ids_dst;
    const int32_t  * expert_bounds;
    const uint32_t * descriptors;    // (expert, 32-column tile) pairs, UINT32_MAX ends the list
    int              max_descriptors;
    int              descriptor_blocks;
    float          * dst;
    int              nrows_x;        // rows of one expert's weight matrix
    int              stride_row_x;   // in blocks
    int64_t          stride_channel_x;   // in blocks, one expert to the next
    int              ncols_y;
    int              stride_col_dst;
    int              nkb;            // blocks of 256 values per row
    int64_t          n_dst;          // dst elements (for the check)
    int              qtype;          // 0 Q4_K, 1 Q5_K, 2 Q6_K
    int              n_experts;      // entries of expert_bounds minus one (for the check)
    moe_cache_l1_src l1;             // optional prefill zero-copy L1 arena source
};

// false: type not handled (the caller keeps the MMQ kernel)
bool ggml_cuda_moe_kq_launch(const ggml_cuda_moe_kq_args & a, cudaStream_t stream);
void ggml_cuda_moe_kq_check(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_kq_args & a, cudaStream_t stream);

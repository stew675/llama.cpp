#pragma once

#include "common.cuh"
#include "quantize-types.cuh"

#include <cstdint>

#define CUDA_QUANTIZE_BLOCK_SIZE     256
#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING %    CUDA_QUANTIZE_BLOCK_SIZE      == 0, "Risk of out-of-bounds access.");
static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

// halo-box merge (gated to gfx1151 / Strix Halo, validated): quantize_mmq_q8_1 splits its
// gridDim.y work across ggml_cuda_quantize_mmq_q8_1_n_chunks(cc) consecutive 512-float slices
// per block. The mmq q8_1 feed tensors have up to 262144 rows, so the unchunked form launches
// tens of millions of tiny 128-thread blocks and is block-dispatch-bound on RDNA3.5; the 2x
// block-count reduction measured ~1.5x faster per call with byte-identical output (each slice
// is exactly the work one unchunked block did - per-slice element math is unchanged). GATED:
// only the exact validated SKU gfx1151 (Strix Halo) enables it. gfx1150 (Strix Point) shares the
// RDNA3.5 block dispatcher and likely benefits but is NOT validated; gfx120x/RDNA4 and all
// non-AMD targets keep n_chunks = 1 = the upstream unchunked launch — RDNA4 A/B measured flat
// on gfx1201 (2026-09-06, wip 1.2: pp8192/pp16384 r3 ON-vs-OFF within ±1% drift; gfx1201's
// dispatcher does not share gfx1151's small-block dispatch bottleneck). The chunk count is a
// runtime kernel argument (not a compile-time define): the HIP host pass does not see __gfx*__
// macros, so a define would disagree between the host (gridDim.y) and device (loop) passes.
static inline int ggml_cuda_quantize_mmq_q8_1_n_chunks(const int cc) {
    return GGML_CUDA_CC_IS_GFX1151(cc) ? 2 : 1;
}

static_assert((4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) % QK8_1_MMQ == 0, "Quantization chunks must contain complete Q8_1 MMQ blocks.");

// x holds the src1 values, type_src1 is GGML_TYPE_F32 or GGML_TYPE_BF16 (upstream 09c141064)
typedef void (*quantize_cuda_t)(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, const int n_chunks, cudaStream_t stream);

void quantize_row_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_q8_1_cuda(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, const int n_chunks, cudaStream_t stream);

void quantize_mmq_q8_1_glu_cuda(
        const float * gate, const float * up, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t gate_s01, const int64_t up_s01,
        const int64_t ne0, const int64_t ne1, const int n_chunks, cudaStream_t stream);

void quantize_mmq_q8_1_swiglu_cuda(
        const float * gate, const float * up, const int32_t * ids, void * vy, ggml_type type_src0,
        int64_t ne00, int64_t ne0, int64_t ne1, int logical_n1,
        int64_t gate_s1, int64_t gate_st, int64_t up_s1, int64_t up_st, cudaStream_t stream);

// src1 of the few-row MMQ in the layout of the MMA fragments. Per channel, 256 values and group of MMQ_FEW_NCOLS columns:
//   qs: int4[4][32], [j][lane] holds the B fragments of sub-blocks 2j and 2j+1 of lane (g, t): the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of column g.
//   ds: int4[4][4], [t][j] holds d (D4, float) or (d, sum) (DS4, half2) of the columns 2t and 2t+1 for sub-block 2j, then 2j+1.
// The column groups of a unit are adjacent, columns beyond ne1 are zero.
static constexpr int MMQ_FEW_NCOLS     = 8; // src1 columns per column group
static constexpr int MMQ_FEW_Q8_1_INT4 = 4*WARP_SIZE + 4*4; // int4 per 256 values and column group

// nvfp4_order: the value order of block_nvfp4 within 16 values, see quantize_mmq_few_q8_1.
void quantize_mmq_few_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy, mmq_q8_1_ds_layout ds_layout, bool nvfp4_order, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// src1 of the few-row MMQ for RDNA3/RDNA4 WMMA, which multiplies 16 src1 columns and needs the same A and B data in both half-warps.
// Used only for the 9..16-column band (the delivery's decode/verify band is 1..8 columns and stays on MMVQ).
// Per channel, 256 values and group of MMQ_FEW_WMMA_NCOLS columns:
//   qs: int4[8][16][2], [s][m][k] holds the values [16k, 16k + 16) of sub-block s of column m, the A fragments of lanes m and m + 16.
//   ds: int4[8][2][2], [s][h][k] holds d (D4, float) or (d, sum) (DS4, half2) of sub-block s of the columns 2v + h, v = 4k .. 4k + 3.
static constexpr int MMQ_FEW_WMMA_NCOLS     = 16;
static constexpr int MMQ_FEW_WMMA_Q8_1_INT4 = 8*16*2 + 8*2*2;

void quantize_mmq_few_wmma_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy, mmq_q8_1_ds_layout ds_layout, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// src1 of the few-row MMQ for NVFP4 src0 with 4-bit src1 (Blackwell), quantized like quantize_mmq_nvfp4: a float scale per column, E2M1 values with a UE4M3 scale per 16 values.
// A 64 value block has the block_nvfp4 layout: 8 ints of packed values and an int of 4 scales. The values of int i are k = 8i .. 8i + 7 of the m16n8k64 MMA.
// Per channel, 256 values and column group:
//   qs: int4[2][32], [h][lane] holds the B fragments of the blocks 2h and 2h+1 of lane (g, t): ints t and t + 4 of column g.
//   sc: int4[8], [g] holds the scales of the 4 blocks of column g.
// The column scales are a float array per channel, ne1 padded to a multiple of MMQ_FEW_NCOLS.
static constexpr int MMQ_FEW_FP4_INT4 = 2*WARP_SIZE + MMQ_FEW_NCOLS; // int4 per 256 values and column group

void quantize_mmq_few_nvfp4_cuda(
        const void * x, ggml_type type_src1, void * vy, float * y_scale, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// src1 of the few-row MMQ for F8_E4M3 src0 (FP16 m16n8k16 MMA): FP16 values with a power of 2 scale per 256 values and column.
// In a block of 64 values lane (g, t) takes the values [16t, 16t + 16), so that the src0 bytes of a lane are contiguous.
// Value 16t + 4j + i is k = 2t + i (i < 2) or k = 2t + 8 + i - 2 (i >= 2) of MMA j of the block.
// Per channel, 256 values and column group:
//   h: int4[8][32], [2b + q][lane] holds the values 16t + 8q + [0, 8) of block b of column g, divided by the scale.
//   d: int4[2], the scales of the 8 columns as float.
static constexpr int MMQ_FEW_F16_INT4 = 8*WARP_SIZE + 2; // int4 per 256 values and column group

void quantize_mmq_few_f16_cuda(
        const void * x, ggml_type type_src1, void * vy, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// MUL_MAT_ID: a pair is an expert and one column group of up to MMQ_FEW_NCOLS of its (token, slot) entries. The src1 of pair p is channel p above, its columns past the entries are not written.
// A pair is MMQ_FEW_PAIR_INTS ints: expert, number of entries (0 for an unused pair), then the entries token*n_expert_used + slot.
static constexpr int MMQ_FEW_PAIR_INTS = 2 + MMQ_FEW_NCOLS;

// Up to MMQ_FEW_ID_HASH_MAX_ENTRIES entries the quantize kernel counts the entries per expert in a hash table, a slot holds (expert + 1) << MMQ_FEW_ID_KEY_SHIFT | count.
static constexpr int          MMQ_FEW_ID_HASH_MAX_ENTRIES = 1024;
static constexpr int          MMQ_FEW_ID_KEY_SHIFT        = 12;
static constexpr unsigned int MMQ_FEW_ID_COUNT_MASK       = (1u << MMQ_FEW_ID_KEY_SHIFT) - 1u;
static_assert(MMQ_FEW_ID_HASH_MAX_ENTRIES <= (int) MMQ_FEW_ID_COUNT_MASK, "the entries of an expert must fit in MMQ_FEW_ID_KEY_SHIFT bits");

static inline bool quantize_mmq_few_id_use_hash(const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens) {
    return n_tokens > 0 && n_expert_used <= MMQ_FEW_ID_HASH_MAX_ENTRIES / n_tokens &&
        n_experts < (int64_t(1) << (32 - MMQ_FEW_ID_KEY_SHIFT));
}

// The dst rows of the skipped slots (id -1) are zeroed here: dst has the type type_dst, its strides are in units of its values.
void quantize_mmq_few_id_q8_1_cuda(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, mmq_q8_1_ds_layout ds_layout, int64_t ne00, int64_t s11, int64_t s12,
        int64_t ne11, int64_t n_experts, int64_t n_expert_used, int64_t n_tokens, int64_t si1, int64_t npairs_max,
        void * dst, int64_t nrows_dst, int64_t stride_channel_dst, int64_t stride_col_dst, ggml_type type_dst, cudaStream_t stream);

void quantize_mmq_few_id_f16_cuda(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, int64_t ne00, int64_t s11, int64_t s12,
        int64_t ne11, int64_t n_experts, int64_t n_expert_used, int64_t n_tokens, int64_t si1, int64_t npairs_max,
        void * dst, int64_t nrows_dst, int64_t stride_channel_dst, int64_t stride_col_dst, ggml_type type_dst, cudaStream_t stream);

void quantize_mmq_fp4_cuda(const void *    x,
                             ggml_type       type_src1,
                             const int32_t * ids,
                             void *          vy,
                             float *         scale,
                             ggml_type       type_src0,
                             bool            use_aligned_float8,
                             int64_t         ne00,
                             int64_t         s01,
                             int64_t         s02,
                             int64_t         s03,
                             int64_t         ne0,
                             int64_t         ne1,
                             int64_t         ne2,
                             int64_t         ne3,
                             cudaStream_t    stream);

// quantize each token once and scatter the block to its compact rows (via the inverse map)
void quantize_scatter_mmq_fp4_cuda(const void *    x,
                                   ggml_type       type_src1,
                                   const int32_t * ids_src1_inv,
                                   void *          vy,
                                   float *         scale,
                                   ggml_type       type_src0,
                                   bool            use_aligned_float8,
                                   int64_t         ne00,
                                   int64_t         stride_token,
                                   int64_t         ne0,
                                   int64_t         n_tokens,
                                   int64_t         nrows_dst,
                                   int             n_expert_used,
                                   cudaStream_t    stream);

void quantize_scatter_mmq_q8_1_cuda(const void *    x,
                                    ggml_type       type_src1,
                                    const int32_t * ids_src1_inv,
                                    void *          vy,
                                    ggml_type       type_src0,
                                    int64_t         ne00,
                                    int64_t         stride_token,
                                    int64_t         ne0,
                                    int64_t         n_tokens,
                                    int64_t         nrows_dst,
                                    int             n_expert_used,
                                    const int       n_chunks,
                                    cudaStream_t    stream);

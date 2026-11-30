#pragma once

#include "common-context.cuh"

#if defined(_WIN32) && defined(GGML_USE_HIP)
// Defined in ggml-cuda.cu and called from both ggml-cuda.cu and mm.cu.
void ggml_cuda_win32_flush_active_comm(int kind);
#endif

// True iff ggml_cuda_mul_mat() will run this MUL_MAT through the cuBLAS/rocBLAS BF16 path with
// an existing bf16_src1_cache entry (so a fused producer may elide the F32 activation store).
bool ggml_cuda_mul_mat_uses_bf16_src1_cache(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

struct ggml_cuda_mm_fusion_args_host {
    const ggml_tensor * x_bias = nullptr; // F32, or BF16 for a BF16 result in MMVQ and MMVF without ids (e.g. the residual)
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * gate_bias = nullptr;
    const ggml_tensor * x_scale = nullptr;
    const ggml_tensor * gate_scale = nullptr;
    // when set (with glu_op == GGML_GLU_OP_NONE), the gate result is written
    // to this separate destination instead of being combined into the main output
    const ggml_tensor * dst_gate = nullptr;
    // SSM conv-input fusion: the matmul output is the last row of an
    // interleaved [conv_kernel_size, channels] conv input. The kernel writes
    // conv_input[cs*c + cs-1] = result and copies the (cs-1) conv states rows
    // from conv_states (a contiguous [(cs-1)*channels] GET_ROWS output) into
    // conv_input[cs*c + k], k < cs-1. The separate CONCAT kernel is skipped.
    const ggml_tensor * conv_input = nullptr;
    const ggml_tensor * conv_states = nullptr;
    int conv_kernel_size = 0;
    // Index x_scale by the destination channel (token), not the source channel
    // (expert). Used for the MoE down x topk-weights fusion.
    bool x_scale_channel_dst = false;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    ggml_prec prec_src1 = GGML_PREC_UNDEFINED; // src1 precision requested by the fused MUL_MATs (MMQ)
    const ggml_tensor * shared_up = nullptr;
    const ggml_tensor * shared_gate = nullptr;
    ggml_tensor * shared_dst = nullptr;
    // dense row concat (ggml_cuda_mul_mat_row_concat_try_fuse): up to two more weights over the same src1, their rows
    // appended after the rows of src0 in the same launch, each written to its own destination
    const ggml_tensor * cat_x[2] = { nullptr, nullptr };
    ggml_tensor * cat_dst[2] = { nullptr, nullptr };
    // GDN gate / beta epilogue on the row concat (mmvq_gdn_epi_find, mmvq.cu): segment gdn_gate_seg (0 = src0, k + 1 =
    // cat_x[k]) writes softplus(v + gdn_dt[row]) * gdn_a[row], segment gdn_beta_seg writes sigmoid(v); -1: none
    const ggml_tensor * gdn_dt = nullptr;
    const ggml_tensor * gdn_a = nullptr;
    int gdn_gate_seg = -1;
    int gdn_beta_seg = -1;
    // gate-lane routing when the gate table has its own slot remap (nullptr: same as ids)
    const ggml_tensor * gate_ids = nullptr;
};
struct ggml_cuda_mm_fusion_args_device {
    const void * x_bias = nullptr;
    ggml_type x_bias_type = GGML_TYPE_F32;
    const void * gate = nullptr;
    const void * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    const void * dst_gate = nullptr;
    ggml_type dst_gate_type = GGML_TYPE_F32;
    const void * conv_input = nullptr;
    const void * conv_states = nullptr;
    int conv_kernel_size = 0;
    bool x_scale_channel_dst = false;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    const void * shared_up = nullptr;
    const void * shared_gate = nullptr;
    void * shared_dst = nullptr;
    ggml_type shared_dst_type = GGML_TYPE_F32;
    uint32_t shared_stride_col_dst = 0;
    // fused MoE gate/up + GLU (mul_mat_vec_q_moe, 1 token): the GLU output's Q8_1 for the down projection (nullptr = off),
    // its counters and the Q8_1 blocks per expert slot (padded row / QK8_1)
    block_q8_1 * glu_q8 = nullptr;
    int * glu_q8_cnt = nullptr;
    uint32_t glu_q8_stride_channel = 0;
    // the shared-expert lane's GLU output (shared_dst) as Q8_1 for the shared down projection (nullptr = off); its
    // counters follow the routed lanes' (lane index = the number of routed lanes)
    block_q8_1 * shared_glu_q8 = nullptr;
    uint32_t shared_glu_q8_stride = 0;
    // MoE down (1 token) + weighted reduction: the last expert lane of a row block writes
    // red_dst[r] = sum_e ((dst_e[r] * wscale_e) * scale_e) * w_e (red_dst = nullptr: off).  `red_wscale` is the down
    // matmul's own weight scale (ggml_get_src_scale(dst, 0)), which the graph applies as a post-pass kernel over the
    // output this fold consumes in-register: the fold must apply it too, or the reduction silently runs without that
    // operand (issue #408).  It is per-tensor (broadcast) or per-expert (indexed through red_ids, the RAW routing ids,
    // not the expert-cache remap); a per-channel x per-expert scale is not foldable and is declined at ARM time.
    float * red_dst = nullptr;
    const float * red_w = nullptr;
    const float * red_scale = nullptr;
    const float * red_wscale = nullptr;
    const int32_t * red_ids = nullptr;
    uint32_t red_ids_stride = 1;
    bool red_wscale_per_expert = false;
    int * red_cnt = nullptr;
    // BF16 activation stream chain: the reduction destination type (BF16: round the down result to BF16,
    // round each expert product to BF16, then either sum in F32 with one BF16 store (red_bf16_add_fused)
    // or round after every add).
    ggml_type red_dst_type = GGML_TYPE_F32;
    bool      red_bf16_add_fused = true;
    // GGML_CUDA_MWR_EXACT=0: the fold's pre-r324 fma-contracted sum (the standalone kernels contract too, one knob)
    bool red_contract = false;
    // RDNA2, mul_mat_vec_q_moe: walk the K-blocks once with the rows of a block side by side instead of one
    // (row, K-block) item at a time (set by the launch; GGML_CUDA_MOE_ROWS_ABREAST=0: off)
    bool moe_rows_abreast = false;
    // GDN alpha/beta pair in one mmvf launch (ggml_cuda_gate_beta_bf16_try_fuse): rows >= gb_nrows read gb_x2 and
    // write gb_dst2; rows below write softplus(v + gb_dt[row]) * gb_a[row].
    const void * gb_x2 = nullptr;
    float * gb_dst2 = nullptr;
    const float * gb_dt = nullptr;
    const float * gb_a = nullptr;
    int gb_nrows = 0;
    // 1: the beta rows store sigmoid(v) (the merged ssm_beta_alpha fold, which writes the SIGMOID node's tensor)
    int gb_beta_sig = 0;
    // mmvq row concat GDN epilogue (ggml_cuda_mm_fusion_args_host::gdn_*): reads gb_dt / gb_a; -1: no such segment
    int gdn_gate_seg = -1;
    int gdn_beta_seg = -1;
    // dense row concat (ksplit, 1 token): rows >= cat_row[k] read cat_x[k] and write cat_dst[k], at row - cat_row[k]
    const void * cat_x[2] = { nullptr, nullptr };
    void * cat_dst[2] = { nullptr, nullptr };
    ggml_type cat_dst_type[2] = { GGML_TYPE_F32, GGML_TYPE_F32 };
    uint32_t cat_row[2] = { 0, 0 };
    // mixed-type row concat (RDNA4, ggml_cuda_mmvq_cat2_ok): cat_x[cat2_k] has type cat2_type and row stride cat2_stride_row
    // (blocks); its row blocks run that type's kernel body (-1: every segment has the launch's type)
    int       cat2_k          = -1;
    ggml_type cat2_type       = GGML_TYPE_COUNT;
    uint32_t  cat2_stride_row = 0;
    // shared-expert gate (ggml_cuda_shexp_gate_sigmoid_try_fuse): one weight row, every block computes the gate dot g[t],
    // then block b writes sma_dst[t][i] = sma_y[t][i] + sma_x[t][i] * sigmoid(g[t]) for its slice of i
    const float * sma_x = nullptr;
    const float * sma_y = nullptr;
    float * sma_dst = nullptr;
    int sma_ne0 = 0;
    int sma_nblk = 0;
    int64_t sma_x_s1 = 0;
    int64_t sma_y_s1 = 0;
    int64_t sma_dst_s1 = 0;
    // the segments' own column strides (floats); read by the RDNA4 verify-width row concat (Q6_K / Q8_0), whose segments
    // may have different row counts (GDN attn_qkv + attn_gate, wg | alpha | beta)
    uint32_t cat_stride_col_dst[2] = { 0, 0 };
    // separate slot-remapped routing for the gate lane (nullptr: reuse ids)
    const void * gate_ids = nullptr;
    uint32_t gate_ids_stride = 0;
};


void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, int cc);
// tiny-K F32 matmul (mm.cu): the matmuls its kernel takes, and GGML_CUDA_TINY_K_MM (0 off, 1 on, 2 verify)
bool ggml_cuda_mul_mat_tiny_k_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
int ggml_cuda_tiny_k_mode();
// NemoChonk hyper-connection write (+ the read after it) in one kernel (mm.cu; matcher in ggml-cuda-try-fuse.cu)
void ggml_cuda_hc_write(ggml_backend_cuda_context & ctx, const ggml_tensor * B, const ggml_tensor * A, ggml_tensor * add,
        const ggml_tensor * c);

void ggml_cuda_mul_mat_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

bool ggml_cuda_should_use_mmf(enum ggml_type type, int cc, int warp_size, const int64_t * scr0_ne, const size_t * src0_nb, const int src1_ncols, bool mul_mat_id);

static constexpr __host__ bool ggml_cuda_mmq_needs_fallback(const int64_t nrows_x) {
    return nrows_x % 128 != 0;
}

// Weight types with a fused gate/up/GLU path (see ggml_cuda_mmq_get_util_funcs).
static constexpr __host__ __device__ bool ggml_cuda_mmq_fusion_supported(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_XS ||
        type == GGML_TYPE_NVFP4;
}

bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device);

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr, const ggml_tensor * swiglu = nullptr, bool swiglu_dense = false);

// Dense SWIGLU -> MUL_MAT (prefill mmq): the down projection quantizes silu(gate) * up directly.
void ggml_cuda_mul_mat_q_swiglu_dense(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * dst, const ggml_tensor * swiglu);

void ggml_cuda_mul_mat_q_swiglu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * swiglu);

// `src0_0`/`src0_1`/`ids_o` (TODO #327): optional arena-backed replacements for the two expert tables and the
// routing, as resolved by `moe_cache_fusion_serve()`.  Null keeps the graph's own (staged) tensors.
void ggml_cuda_mul_mat_q_pair(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst0, ggml_tensor * dst1,
        const ggml_tensor * src0_0 = nullptr, const ggml_tensor * src0_1 = nullptr,
        const ggml_tensor * ids_o = nullptr);

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts, int64_t ne0 = 0, int64_t ne1 = 0);
bool ggml_cuda_rdna3_5_kquant_cublas_shape(int64_t ne0, int64_t ne11);

// The RDNA4 dense K-quant large-batch route's switch (PR #476): OFF when `ROCBLAS_USE_HIPBLASLT=0` (the
// determinism control, and rocBLAS Tensile is not a win here) or `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0` (the kill
// switch).  Read by BOTH the routing decision in ggml_cuda_should_use_mmq() and the BF16 compute-type choice in
// ggml_cuda_mul_mat_cublas(), so the A/B arm restores the pre-r483 arithmetic at both sites.
bool ggml_cuda_rdna4_kquant_cublas();

// The src1 precision of MMQ: GGML_PREC_Q4 for MXFP4 and NVFP4 on Blackwell unless the precision is GGML_PREC_Q8, else GGML_PREC_Q8.
// GGML_CUDA_MMQ_PREC, if set, replaces prec_requested. prec_requested must pass ggml_cuda_mmq_prec_src1_supported (asserted).
ggml_prec ggml_cuda_mmq_get_prec_src1(ggml_type type, ggml_prec prec_requested, int cc);

// Whether MMQ takes this src1 precision request: UNDEFINED, Q8 or Q4 after the GGML_CUDA_MMQ_PREC override.
bool ggml_cuda_mmq_prec_src1_supported(ggml_prec prec_requested);

// prec_requested: the src1 precision requested by the fused MUL_MATs.
bool ggml_cuda_mmq_fusion_is_efficient(ggml_type type, ggml_prec prec_requested, int64_t nrows_x, int64_t ncols, int64_t nchannels, int device);

int ggml_cuda_mul_mat_q_pair_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

int ggml_cuda_mul_mat_q_swiglu_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
int ggml_cuda_mul_mat_q_swiglu_dense_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

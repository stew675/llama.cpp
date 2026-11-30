#include "common-arch.cuh"
#include "common-context.cuh"
#include "mm.cuh"
#include "topk-moe.cuh"

#include <cstdlib>   // getenv / atoi: the GDN epilogue's kill switch (static inline below)

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
#define MMVQ_MAX_GROUP_SIZE 8 // Max. MUL_MATs per MMVQ group, it sizes the kernel argument arrays that each block searches for its matrix.
#define MMVQ_MAX_GROUP_BATCH_SIZE 4 // Max. src1 columns of an MMVQ group (decode and spec-decode verify), wider batches run each MUL_MAT alone.
// Dedicated MUL_MAT_ID MoE kernel band (mul_mat_vec_q_moe).  That kernel is one warp per token and
// its per-token reduction does not depend on the column count, so it covers the whole speculative
// verify range (--spec-draft-n-max <= 15 -> n_tokens <= 16) on a single accumulation order.  The
// dense MMVQ band above stays at 8; only the MUL_MAT_ID (routed expert) path uses this one.
#define MMVQ_MOE_MAX_BATCH_SIZE 16

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int ggml_cuda_mmvq_get_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr, bool allow_q8_1_cache = true);

// n MUL_MATs on the same 2D F32 src1, each in the MMVQ path: src1 is quantized at most once and the MUL_MATs of each weight type run in one launch.
void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

// whether ggml_cuda_mul_mat_vec_q_group has a kernel for this weight type
bool ggml_cuda_mul_mat_vec_q_group_supports_type(ggml_type type);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

void ggml_cuda_op_ssm_gate_beta(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0_alpha, const ggml_tensor * src0_beta, const ggml_tensor * src1,
    const ggml_tensor * dt, const ggml_tensor * ssm_a,
    ggml_tensor * dst_gate, ggml_tensor * dst_beta,
    int64_t m_rows = 0,    // 0: src0_alpha's rows; else the rows of the merged weight the plain launch covers
    struct ggml_cuda_gate_beta_q8_rows * defer = nullptr);   // see ggml_cuda_gate_beta_q8_rows

// The merged ssm_beta_alpha (qwen4exp) gate / beta chain in one launch; returns 7 when fused.
// The BF16 arm of the merged gate / beta launch as rows another launch computes (gdn_conv_gate_beta_kernel): rows
// [0, H) read x_alpha and write softplus(v + dt[r]) * a[r] to dst_alpha, rows [H, 2H) read x_beta and write sigmoid(v)
// to dst_beta, each exactly as mul_mat_vec_f<nv_bfloat16, float, 1, 256, false, false, true> computes it.
struct ggml_cuda_gate_beta_bf16_rows {
    const void  * x_alpha    = nullptr;
    const void  * x_beta     = nullptr;
    const float * y          = nullptr;
    float       * dst_alpha  = nullptr;
    float       * dst_beta   = nullptr;
    const float * dt         = nullptr;
    const float * a          = nullptr;
    int           H          = 0;
    int           ncols2     = 0;
    int64_t       stride_row = 0;   // elements (BF16) between weight rows
};
// The Q8_0 arm of the merged gate / beta launch as rows another launch computes (gdn_conv_front_q8gb_kernel): row r of
// ssm_gate_beta_fused_q8_0<8, ncols> (ssm_gate_beta_q8_0_row), y the Q8_1 copy of the input, which is written (or found in
// the quantize cache) when this is filled.
struct ggml_cuda_gate_beta_q8_rows {
    const void       * x_alpha      = nullptr;
    const void       * x_beta       = nullptr;
    const block_q8_1 * y            = nullptr;
    const float      * dt           = nullptr;
    const float      * a            = nullptr;
    float            * dst_gate     = nullptr;
    float            * dst_beta     = nullptr;
    int                nrows        = 0;   // H
    int                ncols_x      = 0;   // K
    int                stride_col_y = 0;   // Q8_1 blocks per token
    int                ncols        = 0;   // tokens
};
// defer != nullptr: one token, BF16 weights and a 256-thread mul_mat_vec_f block only; fills *defer and launches nothing
// (returns the same node count), and returns 0 wherever the plain call would take another arm.
// defer_q8 != nullptr: Q8_0 weights, 2..4 tokens, RDNA3_0 / RDNA4, the 8-warp block only; fills *defer_q8 the same way.
int ggml_cuda_gate_beta_merged_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                        ggml_cuda_gate_beta_bf16_rows * defer = nullptr,
                                        ggml_cuda_gate_beta_q8_rows * defer_q8 = nullptr);
// structure of that chain at i (graph_optimize keeps its input alive until the SIGMOID)
bool ggml_cuda_gate_beta_merged_pattern(const ggml_cgraph * cgraph, int i);

void ggml_cuda_op_ssm_conv_l2_gatebeta(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * conv_input, const ggml_tensor * conv_w,
    const ggml_tensor * src0_alpha, const ggml_tensor * src0_beta, const ggml_tensor * src1,
    const ggml_tensor * dt, const ggml_tensor * ssm_a,
    ggml_tensor * q_norm, ggml_tensor * k_norm, ggml_tensor * v_raw,
    ggml_tensor * dst_gate, ggml_tensor * dst_beta,
    const int head_k_dim, const int n_qk_heads,
    const int head_v_dim, const int n_v_heads, const float eps);

void ggml_cuda_op_shexp_down_gate(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * w_down, const ggml_tensor * swiglu,
    const ggml_tensor * w_gate, const ggml_tensor * x_gate,
    const ggml_tensor * moe_out, const ggml_tensor * ffn_residual,
    ggml_tensor * dst);

// qwen4exp IQ4_NL/Q8_0 routed down projection fused with the 10-expert weighted sum (RDNA3.5,
// single-token): ggml_cuda_mul_mat_id_weighted_rdna3_5_ok returns whether the graph pattern's
// experts/weights/dst match the specialized kernel's shape fingerprint.
bool ggml_cuda_mul_mat_id_weighted_rdna3_5_ok(const ggml_tensor * experts, const ggml_tensor * weights, const ggml_tensor * dst);
void ggml_cuda_mul_mat_id_weighted_rdna3_5(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * experts, const ggml_tensor * weights, ggml_tensor * dst);

// scale_arm: the caller's only fusion is the weight-scale fold (fusion.x_scale), which the MMVQ epilogue applies itself
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, const bool verify_band = false, const bool scale_arm = false);
// The verify-width folds that stop at 4 tokens (Q8_0 row concat, NemoChonk GDN tail, router + top-k) at 5..8 tokens too: a pass
// that verifies the drafts of two sequences.  RDNA4 only.  GGML_CUDA_VERIFY_FOLDS_WIDE=0: 4 tokens, as before.
bool ggml_cuda_verify_folds_wide(int cc);
// a MUL_MAT_ID whose src1 the MoE MMVQ path quantizes through the Q8_1 cache (src1->ne[1] = the expert count)
bool ggml_cuda_glu_q8_1_mmid_ok(const ggml_tensor * mm);

// the shexp-down co-launch request (mmvq.cu; armed by ggml_cuda_router_shexp_down_try_fuse)
void ggml_cuda_router_shexp_arm(const ggml_tensor * down, const ggml_cuda_router_topk_launch * L);
bool ggml_cuda_router_shexp_taken();

int ggml_cuda_mul_mat_id_weighted_down_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// GDN gate / beta epilogue kill switch (`GGML_CUDA_FUSE_GDN_EPI=0`).  It lives here, in F2, because F2 reads it too
// -- this TU's alpha/beta/z row concat and its verify-band gate/beta launch -- and a knob belongs to the layer that
// reads it (patch-restructure, decision D-B; the GDN family in ggml-cuda-gdn-arms.cu reads it DOWNWARD).  Inline and
// per-TU: the value comes from the environment, so every copy resolves the same answer.
static inline bool ggml_cuda_gdn_epi_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_EPI"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

int ggml_cuda_mul_mat_dual_output_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
int ggml_cuda_mul_mat_row_concat_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
int ggml_cuda_moe_down_fold_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
// The down + weighted-reduction fold's NODE-level serve conditions (mmvq-moe.cu's `fusion.red_dst` store).  Anything
// that stands aside for that fold must ask THIS predicate: ggml_cuda_mwr_fold_mark arms from the graph pattern
// alone, so a looser test in moe_down_fold_try_fuse would hand back its own fold for a node the reduction fold
// cannot serve (a warp-64 device, n_embd above the counter span, a non-contiguous down output, ne[3] != 1).
bool ggml_cuda_mwr_fold_serve_ok(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

int ggml_cuda_gate_beta_verify_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
int ggml_cuda_shexp_down_gate_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx);
int  ggml_cuda_match_shared_expert_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_glu_q8_1_mark(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool allow_decode = false);

// --- F2 policy the GDN family reads DOWNWARD (patch-restructure T4, LAYER-MAP.md §5.2 item H-1) ----------
// The mmvq table-id space and its host selector were file-local to mmvq.cu, which made the GDN verify-band
// matcher (ggml-cuda-gdn-arms.cu) unable to see them without living in this TU.  They are mmvq's own policy,
// so their home is this header; mmvq-rdna.cuh relies on the enum being defined before it is included.

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN,
    // halo-hybrid: real RDNA2 (gfx103x). gfx1151 also uses the RDNA3_5 table above by default (GGML_CUDA_MMVQ_RDNA35),
    // so the Navi21 tuning (llama-navi21-furnace 0aa20a02b, b5f65d215, 05512bb1d) gets its own id
    MMVQ_PARAMETERS_NAVI21,
    // re-base 261130 (upstream e3c3f666a): one warp per block at ncols=1 on RDNA1 (gfx101x/103x)
    MMVQ_PARAMETERS_RDNA1,
    // re-base 261206 (upstream 509468d5a, #25479): Pascal cc 6.1/6.2 DP4A decode.  APPENDED, never inserted
    // after GENERIC as upstream has it, so no existing enumerator's value moves (TRAPS.md T-6)
    MMVQ_PARAMETERS_PASCAL_DP4A
};

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_NAVI21;
    }
    if (GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// GDN gate / beta epilogue of a row concat (ggml_cuda_mm_fusion_args_host::gdn_*): the epilogue types, and the
// shared match state.  The two matchers below stay DEFINED in mmvq.cu (the alpha/beta/z row-concat arm there owns
// them); they are part of F2's surface because the GDN family's verify-band matcher reads them.
static constexpr __host__ __device__ bool mmvq_gdn_epi_type(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS ||
           type == GGML_TYPE_MXFP4;
}
// the direct form of mmvq_gdn_epi_find (chains that read the matmul itself, NemoChonk) also takes Q8_0
static constexpr __host__ __device__ bool mmvq_gdn_epi_direct_type(ggml_type type) {
    return mmvq_gdn_epi_type(type) || type == GGML_TYPE_Q8_0;
}

struct mmvq_gdn_epi_m {
    int ia = -1;                    // alpha / beta: indices into mm
    int ib = -1;
    ggml_tensor * gate = nullptr;   // MUL(softplus, ssm_a)
    ggml_tensor * beta = nullptr;   // SIGMOID
    const ggml_tensor * dt = nullptr;
    const ggml_tensor * a  = nullptr;
};

int  mmvq_gdn_epi_find(const ggml_cgraph * cgraph, const int first, const int last, ggml_tensor * const * mm,
                       const int n_mm, const int * mm_idx, mmvq_gdn_epi_m & m, int max_cols = 1);
void mmvq_gdn_epi_log(const char * what, const ggml_tensor * x, const int ncols);

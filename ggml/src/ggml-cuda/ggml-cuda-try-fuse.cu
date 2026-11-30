#include "common-context.cuh"
// CUDA graph fusion dispatcher: the delivery's matchers and the one-line-per-concern try-fuse
// arms.  Split out of ggml-cuda.cu so an upstream change to the shared graph/evaluate path
// collides with the single ggml_cuda_try_fuse() call, not with every arm body.

#include "ggml-cuda.h"

#include <climits>   // INT_MAX (the FILL/PAD fusion's index bound)
#include "ggml-impl.h"
#include "ggml-moe-weighted-reduction.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "common-rdna-host.cuh"
#include "ggml-cuda/graph.cuh"       // ggml_cuda_stream_context / ggml_cuda_graph (moved out of common.cuh)
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/gdn-conv-store.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fattn-qsa.cuh"
#include "ggml-cuda/indexer-topk.cuh"
#include "ggml-cuda/indexer-score.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/gdn-conv.cuh"
#include "ggml-cuda/ple-conv.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/inkling2.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmb.cuh"
#include "ggml-cuda/moe-expert-cache.h"
#include "ggml-cuda/cpy-batch.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"  // ggml_cuda_should_use_mmq_few (MMVQ group candidate)
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mm.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/ggml-cuda-gdn-arms.cuh"   // the GDN family's SSM fusion arms (patch-restructure T4: H-1)
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/norm-gated.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tq.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/hc-mix.cuh"
#include "ggml-cuda/hyperconn.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/ggml-cuda-try-fuse.cuh"
#include "ggml.h"
#include <algorithm>
#include <numeric>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include "dflash-conv.cuh"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// ---- fusion debugging / test-fusion interface (upstream 0447d8f3f) --------
struct ggml_cuda_fusion_info {
    std::atomic<bool> enabled { true };
    std::atomic<bool> stats_enabled { false };
    std::mutex        mutex;
    std::map<std::string, uint64_t> counts;
};

static ggml_cuda_fusion_info ggml_cuda_fusion_infos[GGML_CUDA_MAX_DEVICES];

static bool ggml_cuda_fusion_env_disabled() {
    static const bool disabled = [] {
        const char * env = getenv("GGML_CUDA_DISABLE_FUSION");
        return env != nullptr && atoi(env) != 0;
    }();
    return disabled;
}

struct ggml_cuda_fusion_info * ggml_cuda_fusion_info_get(int device) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    return &ggml_cuda_fusion_infos[device];
}

void ggml_cuda_fusion_info_stats_init(struct ggml_cuda_fusion_info * finfo) {
    finfo->stats_enabled.store(true, std::memory_order_relaxed);
}

void ggml_cuda_fusion_info_stats_reset(struct ggml_cuda_fusion_info * finfo) {
    std::lock_guard<std::mutex> lock(finfo->mutex);
    // Keep labels and their order stable between fused and unfused runs.
    for (auto & entry : finfo->counts) {
        entry.second = 0;
    }
}

int ggml_cuda_fusion_info_stats_get(struct ggml_cuda_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    std::lock_guard<std::mutex> lock(finfo->mutex);
    if (labels == nullptr) {
        return (int) finfo->counts.size();
    }
    int i = 0;
    for (const auto & entry : finfo->counts) {
        if (i >= n) {
            break;
        }
        labels[i] = entry.first.c_str();
        if (counts) {
            counts[i] = entry.second;
        }
        i++;
    }
    return i;
}

void ggml_cuda_fusion_info_set_enabled(struct ggml_cuda_fusion_info * finfo, bool enabled) {
    finfo->enabled.store(enabled, std::memory_order_relaxed);
}

bool ggml_cuda_fusion_disabled(int device) {
    if (ggml_cuda_fusion_env_disabled()) {
        return true;
    }
    return !ggml_cuda_fusion_info_get(device)->enabled.load(std::memory_order_relaxed);
}

bool ggml_cuda_fusion_stats_enabled(int device) {
    return ggml_cuda_fusion_info_get(device)->stats_enabled.load(std::memory_order_relaxed);
}

void ggml_cuda_fusion_count(int device, const char * label) {
    ggml_cuda_fusion_info * finfo = ggml_cuda_fusion_info_get(device);
    if (!finfo->stats_enabled.load(std::memory_order_relaxed)) {
        return;
    }
    std::lock_guard<std::mutex> lock(finfo->mutex);
    finfo->counts[label]++;
}


// RDNA3_5 (Strix Halo, gfx1151): the dense gate+up+GLU mmvq fusion is single-token-only
// (mmvq.cu restricts fusion to ncols_dst == 1) and its fused kernel does not reproduce the
// standalone mul_mat_vec_q arithmetic, so a 1-token decode and an n-token speculative verify
// batch of the same layer are not bit-identical - the decode==verify invariant greedy MTP
// depends on.  Measured 2026-09-12: W=1 8abc6206... vs W=8 453eaa61...; skipping it (together
// with the weighted-down MoE tail, gated in ggml_cuda_mul_mat_id_weighted_rdna3_5_ok) restores
// W=1..8 == 453eaa61... .  Skip it on that arch unless explicitly re-enabled for A/B.
static bool ggml_cuda_rdna3_5_dense_glu_disabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS");
        return env != nullptr && std::atoi(env) != 0;
    }();
    if (enabled) {
        return false;
    }
    return GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    if (ggml_cuda_mm_scaled(tensor)) {
        return false;   // the weight scale is a matmul operand now, and these arms do not apply it (#405)
    }
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    // D105 / T-33: this predicate gates the DELIVERY's fused MMVF arms (a MUL / GLU / scale epilogue
    // folded into the launch, including the shared-expert gate/beta pair), and those read src1 as scalar
    // floats.  A BF16 src1 therefore declines the FUSION and takes the plain MMVF launch upstream
    // 09c141064 added for it (which reads the pairs through its T_y template parameter) -- no delivery
    // kernel ever sees BF16 arithmetic.
    const bool src1_bf16_ok = src1->type == GGML_TYPE_BF16 &&
        (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3);
    if (src1->type != GGML_TYPE_F32 && !src1_bf16_ok) {
        return false;
    }

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1_bf16_ok) &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, ne11, /*mul_mat_id =*/ is_mul_mat_id);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {
    // The fusion is selected by ggml_cuda_check_fusion_memory_ranges(), i.e. by buffer addresses, so
    // its rounding path must be identical to the unfused chain.  Keep a kill switch to bisect it.
    static const bool disabled = getenv("GGML_CUDA_DISABLE_ROPE_SET_ROWS") != nullptr;
    if (disabled) {
        return false;
    }

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    // The cache type must be one the rope dispatch has an arm for.  Since r328 that is every pair of
    // {F32, F16, BF16}: upstream #32387 supplied BF16->{BF16,F16} and the delivery's block 04 supplies
    // F32->BF16 and F16->BF16.  Upstream also added a guard refusing every non-BF16 rope into a BF16 cache
    // (its matrix had no such arm); with the arms present the guard is what would disable the fusion, so
    // the pair test is the outer list below and nothing more.
    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

// a BF16 rope written as F32 (flash attention reads Q as F32)
static bool ggml_cuda_should_fuse_rope_cpy(const ggml_tensor * rope, const ggml_tensor * cpy) {
    if (rope->op != GGML_OP_ROPE || cpy->op != GGML_OP_CPY || cpy->src[0] != rope) {
        return false;
    }

    if (rope->src[0]->type != GGML_TYPE_BF16 || rope->type != GGML_TYPE_BF16 || cpy->type != GGML_TYPE_F32) {
        return false;
    }

    // the kernel writes cpy with the strides of rope
    if (!ggml_is_contiguous(rope) || !ggml_is_contiguous(cpy)) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    return mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
           mode == GGML_ROPE_TYPE_MROPE  || mode == GGML_ROPE_TYPE_IMROPE;
}

// bcast_row: one MUL operand may be a single contiguous row broadcast over the other's rows (the NemoChonk GDN tail's
// norm weight at verify width); only that caller passes it.
static bool ggml_cuda_should_fuse_mul_q8_1(const ggml_tensor * mul,
                                           const ggml_tensor * mm, const bool bcast_row = false) {
    if (mul->op != GGML_OP_MUL || (mm->op != GGML_OP_MUL_MAT && mm->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }

    // The matmul must run on the mmvq path (the only consumer of the arena).
    if (!ggml_cuda_should_fuse_mul_mat_vec_q(mm, true)) {
        return false;
    }

    const bool mul_f32 = mul->type == GGML_TYPE_F32 && mul->src[0]->type == GGML_TYPE_F32 && mul->src[1]->type == GGML_TYPE_F32;
    const bool mul_bf16 = mul->type == GGML_TYPE_BF16 &&
                          ((mul->src[0]->type == GGML_TYPE_BF16 && mul->src[1]->type == GGML_TYPE_F32) ||
                           (mul->src[0]->type == GGML_TYPE_F32 && mul->src[1]->type == GGML_TYPE_BF16));
    if ((!mul_f32 && !mul_bf16) || !ggml_is_quantized(mm->src[0]->type)) {
        return false;
    }

    // The matmul's activation must be the MUL (or a no-op view of it).
    const ggml_tensor * mm_src1 = mm->src[1];
    const ggml_tensor * src1 = mm_src1;
    while (src1 != nullptr && src1->view_src != nullptr) {
        src1 = src1->view_src;
    }
    if (src1 != mul) {
        return false;
    }

    // Same-shape, contiguous F32 inputs; rows must align with Q8_1 blocks.
    const auto row_bcast = [&](const ggml_tensor * a, const ggml_tensor * b) {
        return ggml_are_same_shape(a, mul) && ggml_is_contiguous(b) && b->ne[0] == mul->ne[0] &&
               ggml_nelements(b) == mul->ne[0];
    };
    if (!(ggml_are_same_shape(mul->src[0], mul->src[1]) ||
          (bcast_row && (row_bcast(mul->src[0], mul->src[1]) || row_bcast(mul->src[1], mul->src[0])))) ||
        !ggml_is_contiguous(mul->src[0]) || !ggml_is_contiguous(mul->src[1]) ||
        !ggml_is_contiguous(mul) || mul->ne[0] % QK8_1 != 0 ||
        ggml_nelements(mul) != ggml_nelements(mm_src1)) {
        return false;
    }

    return true;
}

static int ggml_cuda_count_uses_walk(const ggml_cgraph * cgraph, const ggml_tensor * t);

// GGML_CUDA_FUSE_TRACE=1 (presence-only): one line per process per (elements, readers) whose Q8_1 MUL fusion was
// declined because the MUL has more readers than the fused chain accounts for (issue #331 -- a LoRA matmul reading
// the same activation through a view).
static void mul_q8_1_trace_decline(const ggml_tensor * mul, int uses, int want) {
    static const bool on = getenv("GGML_CUDA_FUSE_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::map<std::string, int> seen;
    const std::string k = std::to_string((long long) ggml_nelements(mul)) + "/" + std::to_string(uses) + "/" + std::to_string(want);
    if (seen.emplace(k, 1).second) {
        GGML_LOG_WARN("FUSE_TRACE MUL_Q8_1 DECLINE ne=%lld readers=%d want=%d\n",
                (long long) ggml_nelements(mul), uses, want);
    }
}

// If the MUL output feeds a single mmvq matmul (directly or via a no-op
// reshape at the next node), return that matmul; otherwise return nullptr.
// uses_known >= 0: ggml_cuda_use_count(cgraph, mul, uc), already counted by the caller.
static const ggml_tensor * ggml_cuda_find_mul_q8_1_matmul(const ggml_cgraph * cgraph, int mul_idx,
                                                          const ggml_tensor * mul, int uses_known,
                                                          const ggml_cuda_use_counts * uc, const bool bcast_row = false) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * n1 = (mul_idx + 1 < n) ? cgraph->nodes[mul_idx + 1] : nullptr;
    if (n1 == nullptr) {
        return nullptr;
    }

    const ggml_tensor * mm = nullptr;
    if (n1->op == GGML_OP_MUL_MAT) {
        mm = n1;
    } else if (n1->op == GGML_OP_RESHAPE && mul_idx + 2 < n && cgraph->nodes[mul_idx + 2]->op == GGML_OP_MUL_MAT) {
        mm = cgraph->nodes[mul_idx + 2];
    } else {
        return nullptr;
    }

    // the MUL output must have exactly the readers the fused chain accounts for: the matmul itself when it reads
    // the MUL directly, or the no-op reshape plus the matmul when it reads a view of it.  Count readers THROUGH
    // VIEWS (ggml_cuda_use_count), not just direct `src` pointers: the fused kernel writes only the Q8_1 activation
    // and never the F32 output, so any other reader of the MUL -- or of a reshape of it, e.g. the LoRA A matmul
    // llama_graph_apply_lora appends for a down/out projection -- would read an F32 buffer nobody wrote (issue #331).
    // A LoRA-free graph reads exactly `want` (it did before this check: the reshape counts directly and the matmul
    // through it), so the fusion still fires there.
    const int want = n1 == mm ? 1 : 2;
    const int uses = uses_known >= 0 ? uses_known : ggml_cuda_use_count(cgraph, mul, uc);
    if (uses != want) {
        mul_q8_1_trace_decline(mul, uses, want);
        return nullptr;
    }

    if (!ggml_cuda_should_fuse_mul_q8_1(mul, mm, bcast_row)) {
        return nullptr;
    }
    return mm;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    // Address-selected like the rope_set_rows fusion above; kill switch for bisection.
    static const bool disabled = getenv("GGML_CUDA_DISABLE_RMS_NORM_MUL_ROPE") != nullptr;
    if (disabled) {
        return false;
    }
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    // x is F32 or BF16, the norm weight is F32
    const ggml_type     type    = rms_norm->src[0]->type;
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->type != type ||
        mul_src->type != GGML_TYPE_F32 || mul->type != type || rope->type != type) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes, and M-RoPE / IMROPE (rope_multi's section-selected
    // positions, NEOX pairing; not VISION).  GGML_CUDA_DISABLE_ROPE_MROPE_FUSE keeps M-RoPE on the unfused chain.
    static const bool mrope_disabled = getenv("GGML_CUDA_DISABLE_ROPE_MROPE_FUSE") != nullptr;
    const int mode = ((const int32_t *) rope->op_params)[2];
    const bool mrope = mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE;
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && !(mrope && !mrope_disabled)) {
        return false;
    }

    // upstream 922cff91e: a degenerate section list makes the kernel's `sector = (iw/2) % sect_dims` divide by
    // zero (or select no row), so refuse it here and leave the chain unfused.
    if (mrope) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy

// GET_ROWS that gathers a GATED_DELTA_NET input state from the recurrent cache (build_rs): the GDN can read the cache
// rows itself (row ids = the gather's src[1]), so the gather is skipped (GGML_CUDA_FUSE_GDN_STATE_GATHER=0: off).
// Only when the row ids are a graph output (the allocator never reuses them; llama flags rs_s_copy so), the GDN is
// in this graph, in the decode/verify band (single sequence, <= 16 tokens: the sequential kernel), every other reader
// of the gathered rows is empty (the zero-row extra-states copy of a single sequence), and no node in between writes
// the cache tensor.
static const ggml_tensor * gdn_gather_root_of(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

// the gather-side conditions: the cache root, or nullptr when the gather does not qualify
static const ggml_tensor * gdn_gather_candidate(const ggml_tensor * gr) {
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        gr->src[0]->type != GGML_TYPE_F32 || gr->src[0]->nb[0] != sizeof(float) || gr->src[0]->ne[0] != gr->ne[0] ||
        gr->src[1]->type != GGML_TYPE_I32 || gr->src[1]->nb[0] != sizeof(int32_t) || !ggml_is_contiguous(gr)) {
        return nullptr;
    }
    // the row ids are read when the GDN runs, so they must outlive the gather: graph outputs are never reused
    if (!(gdn_gather_root_of(gr->src[1])->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return nullptr;
    }
    return gdn_gather_root_of(gr->src[0]);
}

const ggml_tensor * ggml_cuda_gdn_gather_candidate(const ggml_cgraph * cgraph, int node_idx) {
    return gdn_gather_candidate(cgraph->nodes[node_idx]);
}

// the GDN-side conditions
static bool gdn_gather_gdn_ok(const ggml_tensor * gr, const ggml_tensor * gdn) {
    if (gdn == nullptr || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * src_v = gdn->src[2];
    const ggml_tensor * state = gdn->src[5];
    return src_v->ne[2] <= 16 && src_v->ne[3] == 1 && state->data == gr->data &&
           ggml_nelements(state) == gr->ne[0] && gr->ne[0] == src_v->ne[0] * src_v->ne[0] * src_v->ne[1];
}

bool ggml_cuda_gdn_state_gather_deferrable(const ggml_cgraph * cgraph, int node_idx) {
    const ggml_tensor * gr = cgraph->nodes[node_idx];
    const ggml_tensor * cache_root = gdn_gather_candidate(gr);
    if (cache_root == nullptr) {
        return false;
    }
    const auto root_of = gdn_gather_root_of;

    const ggml_tensor * gdn = nullptr;
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_is_empty(n)) {
            continue;
        }
        bool reads_gr = n->view_src != nullptr && root_of(n) == gr;
        for (int s = 0; s < GGML_MAX_SRC && !reads_gr; ++s) {
            reads_gr = n->src[s] != nullptr && root_of(n->src[s]) == gr;
        }
        if (n->op == GGML_OP_GATED_DELTA_NET && root_of(n->src[5]) == gr) {
            if (gdn != nullptr) {
                return false;
            }
            gdn = n;
            continue;
        }
        if (reads_gr) {
            if (ggml_cuda_is_view_or_noop(n)) {
                continue; // the reshape/view chain into the GDN (a view reads nothing)
            }
            return false;
        }
        // nothing may write the cache before the GDN reads it
        if (gdn == nullptr && !ggml_cuda_is_view_or_noop(n) && root_of(n) == cache_root) {
            return false;
        }
    }
    return gdn_gather_gdn_ok(gr, gdn);
}

void ggml_cuda_gdn_gather_index_build(const ggml_cgraph * cgraph, ggml_cuda_gdn_gather_index & idx) {
    idx.gathers.clear();
    idx.wins.clear();
    idx.writers.clear();
    idx.built = true;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * cache_root = gdn_gather_candidate(cgraph->nodes[j]);
        if (cache_root != nullptr) {
            idx.gathers.emplace(cgraph->nodes[j], ggml_cuda_gdn_gather_index::gather_info{});
            idx.writers.emplace(cache_root, std::vector<int>{});
        }
    }
    if (idx.gathers.empty()) {
        return;
    }

    const auto root_of = gdn_gather_root_of;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_is_empty(n)) {
            continue;
        }
        const bool view_or_noop = ggml_cuda_is_view_or_noop(n);
        const ggml_tensor * gdn_root =
            n->op == GGML_OP_GATED_DELTA_NET && n->src[5] != nullptr ? root_of(n->src[5]) : nullptr;
        const ggml_tensor * concat_root = n->op == GGML_OP_CONCAT && n->src[0] != nullptr ? root_of(n->src[0]) : nullptr;

        // a non-view node reading a gather is a reader that blocks the deferral, unless it is that gather's GDN
        if (!view_or_noop) {
            const ggml_tensor * read[GGML_MAX_SRC + 1];
            int n_read = 0;
            if (n->view_src != nullptr) {
                read[n_read++] = root_of(n);
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (n->src[s] != nullptr) {
                    read[n_read++] = root_of(n->src[s]);
                }
            }
            for (int k = 0; k < n_read; ++k) {
                // a reader of a window gather (every reader, before the GDN / CONCAT exemptions below)
                auto iw = idx.wins.find(read[k]);
                if (iw != idx.wins.end()) {
                    const ggml_tensor * s0 = n->src[0];
                    const bool own_s1 = n->src[1] != nullptr && root_of(n->src[1]) == read[k];
                    if (k == 0 && n->view_src == nullptr && n->op == GGML_OP_CONT && s0->op == GGML_OP_TRANSPOSE &&
                            s0->view_src == read[k]) {
                        iw->second.cont = j;
                        iw->second.n_cont++;
                    } else if (k == 0 && n->view_src == nullptr && n->op == GGML_OP_CONCAT && s0->op == GGML_OP_VIEW &&
                            s0->view_src == read[k] && !own_s1) {
                        iw->second.concat = j;
                        iw->second.n_concat++;
                    } else {
                        iw->second.other = true;
                    }
                }
                if (read[k] == gdn_root) {
                    continue;
                }
                // read[0] is a CONCAT's src[0] (a CONCAT is no view): its state operand
                if (k == 0 && concat_root != nullptr && read[k] == concat_root && n->view_src == nullptr &&
                        (n->src[1] == nullptr || root_of(n->src[1]) != concat_root)) {
                    continue;   // the CONCAT's state operand: counted below, decided by ggml_cuda_gdn_conv_gather_deferrable
                }
                auto it = idx.gathers.find(read[k]);
                if (it != idx.gathers.end()) {
                    it->second.other_reader = true;
                    // the rs_replay window gather GET_ROWS(view of the gathered row, column ids): ggml_cuda_gdn_conv_row_decide
                    if (k == 0 && n->op == GGML_OP_GET_ROWS && n->view_src == nullptr && n->src[1] != nullptr &&
                            root_of(n->src[1]) != read[k]) {
                        it->second.win = j;
                        it->second.n_win++;
                        idx.wins.emplace(n, ggml_cuda_gdn_gather_index::win_info{});
                    } else {
                        it->second.other_nonwin = true;
                    }
                }
            }
        }
        if (gdn_root != nullptr) {
            auto it = idx.gathers.find(gdn_root);
            if (it != idx.gathers.end()) {
                it->second.gdn = j;
                it->second.n_gdn++;
            }
        }
        if (concat_root != nullptr) {
            auto it = idx.gathers.find(concat_root);
            if (it != idx.gathers.end()) {
                it->second.concat = j;
                it->second.n_concat++;
            }
        }
        if (!view_or_noop) {
            auto it = idx.writers.find(root_of(n));
            if (it != idx.writers.end()) {
                it->second.push_back(j);
            }
        }
    }
}

// same answer as the per-gather walk above, read from the index
bool ggml_cuda_gdn_state_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx) {
    const ggml_tensor * gr = cgraph->nodes[node_idx];
    const auto g = idx.gathers.find(gr);
    if (g == idx.gathers.end() || g->second.n_gdn != 1 || g->second.n_concat != 0 || g->second.other_reader) {
        return false;
    }
    const int gdn_idx = g->second.gdn;
    if (gdn_idx < node_idx) {
        return false;
    }

    // nothing may write the cache between the gather and the GDN
    const auto w = idx.writers.find(gdn_gather_root_of(gr->src[0]));
    if (w != idx.writers.end()) {
        const auto first_after = std::upper_bound(w->second.begin(), w->second.end(), node_idx);
        if (first_after != w->second.end() && *first_after < gdn_idx) {
            return false;
        }
    }
    return gdn_gather_gdn_ok(gr, cgraph->nodes[gdn_idx]);
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

// The conv-state gather (build_rs's GET_ROWS of the recurrent conv cache) feeding a GDN conv CONCAT that the direct conv
// takes with its snapshot fold: the direct kernel reads the cache row itself (row id = the gather's src[1]) and the
// GET_ROWS launches nothing.  It holds each channel's three state values in registers before it writes the snapshots,
// one of which is the write-back to that same row.  Only for a single sequence in the decode / verify band (<= 16
// tokens), when the CONCAT is the gather's only reader and nothing but the folded snapshot CPYs writes the cache before
// the conv.  GGML_CUDA_FUSE_GDN_CONV_GATHER=0: off.
bool ggml_cuda_gdn_conv_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_CONV_GATHER"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * gr = cgraph->nodes[node_idx];
    const auto g = idx.gathers.find(gr);
    if (!fuse || g == idx.gathers.end() || g->second.n_gdn != 0 || g->second.n_concat != 1 || g->second.other_reader ||
            g->second.concat < node_idx) {
        return false;
    }
    ggml_cuda_gdn_conv_match m;
    if (!ggml_cuda_gdn_conv_match_at_concat(cgraph, g->second.concat, m) || !m.snap || m.T > 16 ||
            gdn_gather_root_of(m.state) != gr || m.state->data != gr->data || ggml_nelements(gr) != 3 * m.C ||
            gr->src[1]->ne[0] != 1 || ggml_nrows(gr) != 1) {
        return false;
    }
    const auto w = idx.writers.find(gdn_gather_root_of(gr->src[0]));
    if (w != idx.writers.end()) {
        for (const int j : w->second) {
            if (j <= node_idx || j >= m.conv_idx) {
                continue;
            }
            bool snap = false;
            for (int a = 0; a < m.n_snap; ++a) {
                snap = snap || m.snap_idx[a] == j;
            }
            if (!snap) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_cuda_topk_moe_fusion_disabled() {
    // A/B kill-switch for the fused MoE router.  The fused kernel is bit-identical to the generic
    // softmax -> argsort -> get_rows -> norm chain (both the softmax reduction/normalization and
    // the argsort tie-break are matched), so this only exists to compare the two execution paths.
    static const bool disabled = [] {
        const char * e = getenv("GGML_CUDA_DISABLE_TOPK_MOE_FUSION");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return disabled;
}

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
#if defined(GGML_USE_HIP) && HIP_VERSION < 60300000
    GGML_UNUSED_VARS(cgraph, node_idx, selection, args);
    return false;
#else
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
#endif // defined(GGML_USE_HIP) && HIP_VERSION < 60300000
}

bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the divisor's own node: the sum clamped from below, or a SCALE with scale 1 that ADDS a bias
        // (upstream 51ab45e3c; DeepSeek-V4.1 / Inkling 2).  Any other node means no fusion.
        const ggml_tensor * denom  = nodes[node_idx];
        const bool          is_clamp = denom->op == GGML_OP_CLAMP;
        const bool          is_bias  = denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// A leaf (GGML_OP_NONE) src that a fusion-window alias check may ignore: it is not produced inside the window, and
// its memory cannot have been handed to a graph result.  A scheduler copy of a host weight (`--ncmoe`/`--cpu-moe`
// plus op offload) is a leaf too, but it lives in the COMPUTE buffer, and the allocator's last-use rule is computed
// on the UNFUSED graph: a fused window reads the copy before the later node that owns its output runs, so the
// allocator may already have reused the copy's memory for that output (GitHub issue #287).
static bool ggml_cuda_leaf_is_immutable(const ggml_tensor * t) {
    return t->buffer == nullptr ||
           ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

// GGML_CUDA_FUSE_TRACE=1: one line per process per (dst op <- src op, src elements, class) whose fusion was declined
// because that src overlaps the fused output and the window does not produce it.  `copy` is the compute-buffer leaf of
// issue #287; `node` is a graph input or an op node outside the window.
static void fusion_alias_trace(const ggml_tensor * dst, const ggml_tensor * src) {
    static const bool on = getenv("GGML_CUDA_FUSE_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::map<std::string, int> seen;
    const std::string k = std::string(ggml_op_name(dst->op)) + "<-" + ggml_op_name(src->op) +
        (src->op == GGML_OP_NONE ? "/copy" : "/node") + "@" + std::to_string((int64_t) ggml_nelements(src));
    if (seen.emplace(k, 1).second) {
        GGML_LOG_WARN("FUSE_TRACE ALIAS %s\n", k.c_str());
    }
}

// the fused mat-vec kernels read a bias with the element strides of the result
static bool ggml_cuda_bias_has_dst_strides(const ggml_tensor * bias, const ggml_tensor * dst) {
    const size_t ts_bias = ggml_type_size(bias->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    if (bias->nb[0] != ts_bias || dst->nb[0] != ts_dst) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (bias->nb[i] / ts_bias != dst->nb[i] / ts_dst) {
            return false;
        }
    }
    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const ggml_tensor * may_alias,
                                                 const bool          check_inputs) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                // src[1] of a CPY is the tensor it writes to, not an input
                if (!src || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias)) ||
                    (cgraph->nodes[j]->op == GGML_OP_CPY && src_idx == 1)) {
                    continue;
                }

                // A leaf is skipped only when it really is an immutable weight: see ggml_cuda_leaf_is_immutable
                // (GitHub issue #287 -- the gate+up+GLU MoE fusion overwrote the host-expert scheduler copy it
                // was still reading).
                if (src->op == GGML_OP_NONE && ggml_cuda_leaf_is_immutable(src)) {
                    continue;
                }
                if (!check_inputs && src->op == GGML_OP_NONE && !src->buffer) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        fusion_alias_trace(dst, src);
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// RMS_NORM + MUL + ROPE followed by the KV rotation (RESHAPE + Hadamard MUL_MAT, run as fwht_cuda): one launch
// that writes the rotated rows.  The FWHT is the same code as fwht_cuda, so the result is the same either way.
static bool ggml_cuda_should_fuse_rms_norm_mul_rope_fwht(const ggml_cgraph * cgraph, const int node_idx) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_ROPE_FWHT") != nullptr;
    if (disabled || node_idx + 5 > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
    const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
    const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
    const ggml_tensor * reshape  = cgraph->nodes[node_idx + 3];
    const ggml_tensor * mm       = cgraph->nodes[node_idx + 4];

    // ggml_can_fuse for the RMS_NORM .. ROPE part; the RESHAPE is a view of the ROPE, so its use count is
    // checked directly (ggml_node_has_n_uses rejects every view)
    if (!ggml_can_fuse(cgraph, node_idx, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }) ||
        !ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) ||
        !ggml_node_has_n_uses(cgraph, node_idx + 2, 1)) {
        return false;
    }
    if (reshape->op != GGML_OP_RESHAPE || reshape->src[0] != rope ||
        ggml_node_get_use_count(cgraph, node_idx + 3) != 1 || (reshape->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        mm->op != GGML_OP_MUL_MAT || mm->src[1] != reshape || !ggml_cuda_op_mul_mat_use_fwht(mm) ||
        (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    // one rotation block per head
    const int64_t n = mm->src[0]->ne[0];
    if (rope->ne[0] != n || (n != 64 && n != 128 && n != 256) || !ggml_is_contiguous(rope)) {
        return false;
    }

    // As ggml_cuda_check_fusion_memory_ranges, except that dst may alias the norm input x exactly (the
    // allocator hands the dead Q/K projection to the rotation output): each block reads its whole row of x
    // before a barrier and only then writes the same row of dst.
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a0 = (int64_t) a->data;
        const int64_t a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b0 = (int64_t) b->data;
        const int64_t b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
        return a0 < b1 && b0 < a1;
    };
    const ggml_tensor * x = rms_norm->src[0];
    for (int j = node_idx; j < node_idx + 5; ++j) {
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * src = cgraph->nodes[j]->src[k];
            if (!src || !overlap(mm, src)) {
                continue;
            }
            // same rule as ggml_cuda_check_fusion_memory_ranges: a compute-buffer leaf may already be mm's memory
            if (src->op == GGML_OP_NONE && ggml_cuda_leaf_is_immutable(src)) {
                continue;
            }
            if (j > node_idx && src == cgraph->nodes[j - 1]) {
                continue;   // intermediate node, not read by the fused kernel
            }
            // x has rope's shape and both are contiguous, as is mm with the same element count: same linear layout
            const bool exact_alias = src == x && x->data == mm->data && ggml_is_contiguous(x);
            if (!exact_alias) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_cuda_can_fuse(const struct ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops);

// ROPE alone (no Q / K norm, e.g. Llama) followed by the quantized-KV rotation: ROPE, RESHAPE, Hadamard MUL_MAT at i run as
// one rms_norm_mul_rope_f32<.., no_norm> launch writing the rotated rows (Q: returns 2), and for K also the RESHAPE, VIEW,
// cache SET_ROWS that follow (returns 5), with the V row's VIEW, cache SET_ROWS after that when allow_v (returns 7).  The
// kernel reads x as is and runs the same rope arithmetic as rope_norm / rope_neox (the norm+rope fusion's), the same
// FWHT as fwht_cuda and the same quantization as the cache's own 32-lane group quantizer (k_set_rows_q8_0_group's for
// q8_0, ggml_cuda_quantize_q4_0_group for q4_0, ..._q5_0_group for q5_0, ..._iq4_nl_group for iq4_nl -- see
// ggml_cuda_kv_fold_type_ok).  0: no match.
// GGML_CUDA_FUSE_ROPE_FWHT=0: off.
// cache quantizers the fused K / V cache writes reproduce: q8_0, q4_0 (GGML_CUDA_KV_FOLD_Q4_0=0: q8_0 only), q5_0
// (GGML_CUDA_KV_FOLD_Q5_0=0) and iq4_nl (GGML_CUDA_KV_FOLD_IQ4_NL=0).  A cache type that is NOT quantized (f16, bf16,
// f32) has no attention rotation to fold at all -- llama-kv-cache's attn_rot_k/attn_rot_v require
// ggml_is_quantized(type_k/type_v) -- so these matchers never see one.
// warp_size is the device the gate runs on (the caller's ctx.device -- never a per-call device query and never the
// primary device): the q4_0 / q5_0 / iq4_nl group quantizers ballot and shuffle over one 32-lane wave, so a wave64
// device keeps its separate launches.  q8_0's shuffle width is wave-size agnostic.
static bool ggml_cuda_kv_fold_type_ok(const ggml_type t, const int warp_size) {
    static const bool q4 = [] { const char * e = getenv("GGML_CUDA_KV_FOLD_Q4_0"); return e   == nullptr || atoi(e)   != 0; }();
    static const bool q5 = [] { const char * e = getenv("GGML_CUDA_KV_FOLD_Q5_0"); return e   == nullptr || atoi(e)   != 0; }();
    static const bool nl = [] { const char * e = getenv("GGML_CUDA_KV_FOLD_IQ4_NL"); return e == nullptr || atoi(e) != 0; }();
    const bool wave32 = warp_size == 32;
    return t == GGML_TYPE_Q8_0 ||
           (wave32 && ((q4 && t == GGML_TYPE_Q4_0) || (q5 && t == GGML_TYPE_Q5_0) || (nl && t == GGML_TYPE_IQ4_NL)));
}

static int ggml_cuda_rope_fwht_count(const ggml_cgraph * cgraph, const int i, const bool allow_v, const int warp_size) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_ROPE_FWHT"); return e == nullptr || atoi(e) != 0; }();
    if (!on || i + 3 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * rope    = cgraph->nodes[i];
    const ggml_tensor * reshape = cgraph->nodes[i + 1];
    const ggml_tensor * mm      = cgraph->nodes[i + 2];
    if (rope->op != GGML_OP_ROPE || rope->type != GGML_TYPE_F32 || rope->src[0]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous_rows(rope->src[0]) || rope->src[0]->nb[0] != sizeof(float) || rope->ne[3] != 1) {
        return 0;
    }
    const int mode   = ((const int32_t *) rope->op_params)[2];
    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if ((mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) || n_dims != rope->ne[0] || n_offs != 0) {
        return 0;
    }
    if (!ggml_node_has_n_uses(cgraph, i, 1) || reshape->op != GGML_OP_RESHAPE || reshape->src[0] != rope ||
            ggml_node_get_use_count(cgraph, i + 1) != 1 || (reshape->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            mm->op != GGML_OP_MUL_MAT || mm->src[1] != reshape || !ggml_cuda_op_mul_mat_use_fwht(mm) ||
            (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 0;
    }
    const int64_t n = mm->src[0]->ne[0];
    if (rope->ne[0] != n || (n != 64 && n != 128 && n != 256) || !ggml_is_contiguous(rope)) {
        return 0;
    }
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a0 = (int64_t) a->data, a1 = a0 + ggml_nbytes(a);
        const int64_t b0 = (int64_t) b->data, b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    // the rotation output may alias x exactly (each block reads its whole row before it writes it), nothing else
    const ggml_tensor * x = rope->src[0];
    for (const ggml_tensor * r : { rope->src[1], rope->src[2] }) {
        if (r != nullptr && overlap(mm, r)) {
            return 0;
        }
    }
    if (overlap(mm, x) && !(x->data == mm->data && ggml_is_contiguous(x))) {
        return 0;
    }

    // K: RESHAPE, VIEW, cache SET_ROWS of the rotated rows (+ V's VIEW, cache SET_ROWS)
    if (i + 6 > cgraph->n_nodes) {
        return 2;
    }
    const ggml_tensor * reshape2 = cgraph->nodes[i + 3];
    const ggml_tensor * k_view   = cgraph->nodes[i + 4];
    const ggml_tensor * k_sr     = cgraph->nodes[i + 5];
    const int64_t row_len = rope->ne[0]*rope->ne[1];
    const int64_t n_tok   = rope->ne[2];
    const auto is_row_write = [&](const ggml_tensor * view, const ggml_tensor * sr) {
        const ggml_tensor * idx = sr->src[1];
        return view->op == GGML_OP_VIEW && view->type == GGML_TYPE_F32 && ggml_is_contiguous(view) &&
               view->ne[0] == row_len && view->ne[1] == n_tok && view->ne[2] == 1 && view->ne[3] == 1 &&
               sr->op == GGML_OP_SET_ROWS && sr->src[0] == view && ggml_cuda_kv_fold_type_ok(sr->type, warp_size) &&
               sr->ne[0] == row_len && sr->ne[2] == 1 && sr->ne[3] == 1 &&
               idx->type == GGML_TYPE_I64 && ggml_is_contiguous(idx) && idx->ne[0] == n_tok && ggml_nelements(idx) == n_tok;
    };
    const auto single_use = [&](const int j) {
        return ggml_node_get_use_count(cgraph, j) == 1 && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    };
    if (row_len % QK8_0 != 0 || reshape2->op != GGML_OP_RESHAPE || reshape2->src[0] != mm || k_view->src[0] != reshape2 ||
            !single_use(i + 2) || !single_use(i + 3) || !single_use(i + 4) || !is_row_write(k_view, k_sr)) {
        return 2;
    }
    bool with_v = false;
    if (allow_v && i + 8 <= cgraph->n_nodes) {
        // the plain V write folds only into a K write of its own type (r187 refuses mixed K / V cache types anyway)
        with_v = is_row_write(cgraph->nodes[i + 6], cgraph->nodes[i + 7]) && cgraph->nodes[i + 7]->type == k_sr->type && single_use(i + 6);
    }
    std::vector<const ggml_tensor *> reads = { x, rope->src[1], k_sr->src[1] };
    if (rope->src[2] != nullptr) {
        reads.push_back(rope->src[2]);
    }
    std::vector<const ggml_tensor *> writes = { k_sr };
    if (with_v) {
        const ggml_tensor * v_sr = cgraph->nodes[i + 7];
        reads.push_back(v_sr->src[0]);
        reads.push_back(v_sr->src[1]);
        writes.push_back(v_sr);
    }
    for (const ggml_tensor * w : writes) {
        for (const ggml_tensor * r : reads) {
            if (overlap(w, r)) {
                return 2;
            }
        }
    }
    if (with_v && overlap(writes[0], writes[1])) {
        with_v = false;
    }
    return with_v ? 7 : 5;
}

// Q / K norm+rope pairing: the Q chain RMS_NORM, MUL, ROPE at i (plain F32 output) and the K chain RMS_NORM, MUL, ROPE, VIEW,
// SET_ROWS of the same layer at j (a few nodes later, after the K / V matmuls) with the same rope parameters and positions run
// as one launch at j.  Returns j, or 0.  The deferred Q kernel reads the Q chain's inputs at j, so nothing in between (and no
// cache row the K chain writes) may write over them or over the Q output, and nothing in between may read the Q chain.
// GGML_CUDA_ROPE_QK_PAIR=0: off.
static int ggml_cuda_qk_pair_k_at(const ggml_cgraph * cgraph, const int i, const bool allow) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_ROPE_QK_PAIR"); return e == nullptr || atoi(e) != 0; }();
    if (!on || !allow) {
        return 0;
    }
    const ggml_tensor * q_norm = cgraph->nodes[i];
    const ggml_tensor * q_mul  = cgraph->nodes[i + 1];
    const ggml_tensor * q_rope = cgraph->nodes[i + 2];
    if (q_rope->type != GGML_TYPE_F32 || q_norm->src[0]->ne[0] >= 1024 || q_rope->src[1] == nullptr) {
        return 0;
    }
    // a plain RMS_NORM in between (no weight MUL after it, e.g. gemma4's V norm) is not the K chain: look past it.
    // GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0: off (the first RMS_NORM is taken, as before).
    static const bool skip_plain = [] { const char * e = getenv("GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN"); return e == nullptr || atoi(e) != 0; }();
    int j = -1;
    bool skipped_plain = false;
    for (int n = i + 3; n < std::min(cgraph->n_nodes, i + 16); ++n) {
        if (cgraph->nodes[n]->op == GGML_OP_RMS_NORM) {
            const ggml_tensor * nx = n + 1 < cgraph->n_nodes ? cgraph->nodes[n + 1] : nullptr;
            if (skip_plain && (nx == nullptr || nx->op != GGML_OP_MUL || (nx->src[0] != cgraph->nodes[n] && nx->src[1] != cgraph->nodes[n]))) {
                skipped_plain = true;
                continue;
            }
            j = n;
            break;
        }
    }
    if (j < 0 || j + 5 > cgraph->n_nodes ||
            !ggml_cuda_can_fuse(cgraph, j, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        return 0;
    }
    const ggml_tensor * k_norm = cgraph->nodes[j];
    const ggml_tensor * k_rope = cgraph->nodes[j + 2];
    const ggml_tensor * k_sr   = cgraph->nodes[j + 4];
    if ((k_sr->type != GGML_TYPE_F16 && k_sr->type != GGML_TYPE_F32) || k_norm->src[0]->ne[0] >= 1024 ||
            memcmp(q_rope->op_params, k_rope->op_params, sizeof(q_rope->op_params)) != 0 ||
            q_rope->src[1] != k_rope->src[1] || q_rope->src[2] != k_rope->src[2] ||
            q_norm->src[0]->ne[2] != k_norm->src[0]->ne[2] || q_norm->src[0]->ne[3] != k_norm->src[0]->ne[3]) {
        return 0;
    }
    const ggml_tensor * q_mul_src = q_mul->src[0] == q_norm ? q_mul->src[1] : q_mul->src[0];
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a0 = (int64_t) a->data, a1 = a0 + ggml_nbytes(a);
        const int64_t b0 = (int64_t) b->data, b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    const ggml_tensor * q_live[] = { q_norm->src[0], q_mul_src, q_rope->src[1], q_rope->src[2], q_rope };
    const int last = std::min(cgraph->n_nodes - 1, j + 6);
    for (int n = i + 3; n <= last; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        // of the K chain the pair kernel writes only the SET_ROWS destinations (j + 4, and j + 6 with the V row)
        const bool written = n < j || n == j + 4 || n == j + 6;
        for (const ggml_tensor * l : q_live) {
            if (written && l != nullptr && t->data != nullptr && overlap(t, l)) {
                return 0;
            }
        }
        if (n < j) {
            for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                const ggml_tensor * r = t->src[s];
                while (r->view_src != nullptr) {
                    r = r->view_src;
                }
                if (r == q_norm || r == q_mul || r == q_rope) {
                    return 0;
                }
            }
        }
    }
    // GGML_CUDA_QK_PAIR_CENSUS=1: one line per process per Q chain the pair arms (INFO, so `-lv 4`), because a pair
    // that silently stops arming reads the same text as one that runs.  `skip_plain=1` names the shape this delivery
    // added: the K chain was reached past a plain RMS_NORM (gemma4's V norm), which the unextended matcher took for K
    // and then declined.  A kill-switch arm must print NOTHING here (the matcher's own non-vacuity proof).
    static const bool census = [] { const char * e = getenv("GGML_CUDA_QK_PAIR_CENSUS"); return e != nullptr && atoi(e) != 0; }();
    if (census) {
        static std::set<std::string> seen;
        const std::string key = std::string(q_norm->name) + (skipped_plain ? "/plain" : "/direct");
        if (seen.emplace(key).second) {
            GGML_LOG_INFO("QK_PAIR ARM %s k=%s skip_plain=%d\n", q_norm->name, cgraph->nodes[j]->name, (int) skipped_plain);
        }
    }
    return j;
}

// The plain (F32 / F16 cache) K path RMS_NORM, MUL, ROPE, VIEW, SET_ROWS at i, followed at i + 5 / i + 6 by the V row's
// VIEW and SET_ROWS into a cache of the same type with the same row length: the fused kernel's per-head blocks also write
// the V row (k_set_rows' cast), so the V set_rows launch goes away.  GGML_CUDA_ROPE_SET_ROWS_V=0: off.
static bool ggml_cuda_rope_set_rows_v_ok(const ggml_cgraph * cgraph, const int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_ROPE_SET_ROWS_V"); return e == nullptr || atoi(e) != 0; }();
    if (!on || i + 7 > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * rope   = cgraph->nodes[i + 2];
    const ggml_tensor * k_sr   = cgraph->nodes[i + 4];
    const ggml_tensor * v_view = cgraph->nodes[i + 5];
    const ggml_tensor * v_sr   = cgraph->nodes[i + 6];
    const int64_t row_len = rope->ne[0]*rope->ne[1];
    const int64_t n_tok   = rope->ne[2];
    if (rope->ne[3] != 1 || k_sr->op != GGML_OP_SET_ROWS || (k_sr->type != GGML_TYPE_F16 && k_sr->type != GGML_TYPE_F32) ||
            v_view->op != GGML_OP_VIEW || v_view->type != GGML_TYPE_F32 || !ggml_is_contiguous(v_view) ||
            v_view->ne[0] != row_len || v_view->ne[1] != n_tok || v_view->ne[2] != 1 || v_view->ne[3] != 1 ||
            v_sr->op != GGML_OP_SET_ROWS || v_sr->src[0] != v_view || v_sr->type != k_sr->type ||
            v_sr->ne[0] != row_len || v_sr->ne[2] != 1 || v_sr->ne[3] != 1 ||
            ggml_node_get_use_count(cgraph, i + 5) != 1 || (v_view->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    const ggml_tensor * idx = v_sr->src[1];
    if (idx->type != GGML_TYPE_I64 || !ggml_is_contiguous(idx) || ggml_nelements(idx) != n_tok) {
        return false;
    }
    // the V write must not touch anything the fused kernel reads or the K cache rows it writes
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a0 = (int64_t) a->data, a1 = a0 + ggml_nbytes(a);
        const int64_t b0 = (int64_t) b->data, b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    const ggml_tensor * rms_norm = cgraph->nodes[i];
    const ggml_tensor * mul      = cgraph->nodes[i + 1];
    const ggml_tensor * mul_src  = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ rms_norm->src[0], mul_src, rope->src[1], k_sr, k_sr->src[1], v_view }) {
        if (t != nullptr && overlap(v_sr, t)) {
            return false;
        }
    }
    return true;
}

// gemma4: the plain V norm at i + 3, between the Q chain at i and the K chain at j = i + 4 whose pair launch writes the V
// row (ggml_cuda_rope_set_rows_v_ok) from a view of that norm: the pair kernel's K blocks can run the norm on the raw V
// row (one block per head, rms_norm_f32<256>'s code) and write both its output and the cache row, so the norm's own launch
// goes away.  Its output must be read by that view only and must not touch anything the pair launch reads or writes
// (raw V exactly is fine: each block reads its head in full before writing it).  GGML_CUDA_QK_PAIR_VNORM=0: off.
static bool ggml_cuda_qk_pair_vnorm_ok(const ggml_cgraph * cgraph, const int i, const int j) {
    // unset: RDNA3_0, RDNA3_5 and RDNA4, the archs whose folded norm and cache rows were compared bit for bit (the first shuffle add
    // of the reduction may take the square as an fma differently per kernel and device pass); 1: every arch; 0: off
    static const int mode = [] { const char * e = getenv("GGML_CUDA_QK_PAIR_VNORM"); return e == nullptr ? -1 : atoi(e); }();
    const int  cc_vn = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool on = mode >= 0 ? mode != 0 : GGML_CUDA_CC_IS_RDNA3_0(cc_vn) || GGML_CUDA_CC_IS_RDNA3_5(cc_vn) || GGML_CUDA_CC_IS_RDNA4(cc_vn);
    if (!on || j != i + 4 || j + 7 > cgraph->n_nodes || ggml_cuda_rms_norm_vec()) {
        return false;
    }
    const ggml_tensor * vn     = cgraph->nodes[i + 3];
    const ggml_tensor * k_norm = cgraph->nodes[j];
    const ggml_tensor * k_mul  = cgraph->nodes[j + 1];
    const ggml_tensor * k_rope = cgraph->nodes[j + 2];
    const ggml_tensor * k_sr   = cgraph->nodes[j + 4];
    const ggml_tensor * v_view = cgraph->nodes[j + 5];
    const ggml_tensor * v_sr   = cgraph->nodes[j + 6];
    if (vn->op != GGML_OP_RMS_NORM || vn->type != GGML_TYPE_F32 || vn->src[0]->type != GGML_TYPE_F32 ||
            v_view->op != GGML_OP_VIEW || v_view->view_src != vn || v_view->view_offs != 0 ||
            ggml_node_get_use_count(cgraph, i + 3) != 1 || (vn->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            !ggml_is_contiguous(vn) || !ggml_is_contiguous(vn->src[0]) ||
            vn->ne[0] != k_norm->src[0]->ne[0] || vn->ne[1] != k_norm->src[0]->ne[1] || vn->ne[2] != 1 || vn->ne[3] != 1 ||
            !ggml_are_same_shape(vn, vn->src[0])) {
        return false;
    }
    // the standalone launch it replaces is the 256-thread scalar wide form (rms_norm_f32_dispatch): ncols < 1024, and not
    // RDNA2's one-warp form for ncols <= 128; the pair kernel's blocks are 256 threads.  At most one column per thread:
    // a thread's partial square sum is then the one product, the same whether or not the compiler contracts it into the
    // accumulation.  With two columns per thread (gemma4's 512-wide global heads) the two kernels contract the loop
    // differently and the scale moved in the last bit (a measured mismatch), so those keep the standalone launch.
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (vn->ne[0] > 256 || (GGML_CUDA_CC_IS_RDNA2(cc) && vn->ne[0] <= 128)) {
        return false;
    }
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
            return false;
        }
        const int64_t a0 = (int64_t) a->data, a1 = a0 + ggml_nbytes(a);
        const int64_t b0 = (int64_t) b->data, b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    const ggml_tensor * q_norm = cgraph->nodes[i];
    const ggml_tensor * q_mul  = cgraph->nodes[i + 1];
    const ggml_tensor * q_rope = cgraph->nodes[i + 2];
    const ggml_tensor * q_mul_src = q_mul->src[0] == q_norm ? q_mul->src[1] : q_mul->src[0];
    const ggml_tensor * k_mul_src = k_mul->src[0] == k_norm ? k_mul->src[1] : k_mul->src[0];
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q_norm->src[0], q_mul_src, q_rope->src[1], q_rope->src[2], q_rope,
                                   k_norm->src[0], k_mul_src, k_rope->src[1], k_rope->src[2], k_sr, k_sr->src[1], v_sr, v_sr->src[1] }) {
        if (overlap(vn, t)) {
            return false;
        }
    }
    return !overlap(vn, vn->src[0]) || vn->data == vn->src[0]->data;
}

// The K path's rms_norm_mul_rope + FWHT (above) followed by its KV-cache write, RESHAPE, VIEW, SET_ROWS (the cache's
// quant type), and usually by the V write, VIEW, SET_ROWS of the V row rotated earlier: the fused kernel writes both
// cache rows with the cache's own group quantizer, so the two set_rows launches go away.  Returns the number of fused
// nodes (10 with the V write, 8 without, 0 if the pattern doesn't match).  GGML_CUDA_DISABLE_ROPE_FWHT_SET_ROWS turns
// it off.  allow_v: false inside a concurrent-stream region (GGML_CUDA_GRAPH_OPT=1), where the V row comes from
// another stream.  warp_size: the running device's (ggml_cuda_kv_fold_type_ok).
static int ggml_cuda_rms_norm_mul_rope_fwht_set_rows_count(const ggml_cgraph * cgraph, const int i, const bool allow_v,
                                                          const int warp_size) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_ROPE_FWHT_SET_ROWS") != nullptr;
    if (disabled || i + 8 > cgraph->n_nodes || !ggml_cuda_should_fuse_rms_norm_mul_rope_fwht(cgraph, i)) {
        return 0;
    }
    const ggml_tensor * rms_norm = cgraph->nodes[i];
    const ggml_tensor * mul      = cgraph->nodes[i + 1];
    const ggml_tensor * rope     = cgraph->nodes[i + 2];
    const ggml_tensor * mm       = cgraph->nodes[i + 4];
    const ggml_tensor * reshape  = cgraph->nodes[i + 5];
    const ggml_tensor * k_view   = cgraph->nodes[i + 6];
    const ggml_tensor * k_sr     = cgraph->nodes[i + 7];

    // one contiguous F32 row of nrows*ncols per token written as cache rows through I64 indices
    const int64_t row_len = rope->ne[0]*rope->ne[1];
    const int64_t n_tok   = rope->ne[2];
    const auto is_row_write = [&](const ggml_tensor * view, const ggml_tensor * sr) {
        const ggml_tensor * idx = sr->src[1];
        return view->op == GGML_OP_VIEW && view->type == GGML_TYPE_F32 && ggml_is_contiguous(view) &&
               view->ne[0] == row_len && view->ne[1] == n_tok && view->ne[2] == 1 && view->ne[3] == 1 &&
               sr->op == GGML_OP_SET_ROWS && sr->src[0] == view && ggml_cuda_kv_fold_type_ok(sr->type, warp_size) &&
               sr->ne[0] == row_len && sr->ne[2] == 1 && sr->ne[3] == 1 &&
               idx->type == GGML_TYPE_I64 && ggml_is_contiguous(idx) && idx->ne[0] == n_tok && ggml_nelements(idx) == n_tok;
    };
    const auto single_use = [&](const int j) {
        return ggml_node_get_use_count(cgraph, j) == 1 && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
    };
    if (rope->ne[3] != 1 || row_len % QK8_0 != 0 ||
        reshape->op != GGML_OP_RESHAPE || reshape->src[0] != mm || k_view->src[0] != reshape ||
        !single_use(i + 4) || !single_use(i + 5) || !single_use(i + 6) || !is_row_write(k_view, k_sr)) {
        return 0;
    }

    bool with_v = false;
    if (allow_v && i + 10 <= cgraph->n_nodes) {
        const ggml_tensor * v_view = cgraph->nodes[i + 8];
        const ggml_tensor * v_sr   = cgraph->nodes[i + 9];
        with_v = is_row_write(v_view, v_sr) && v_sr->type == k_sr->type && single_use(i + 8);
    }

    // the cache writes must not touch anything the fused kernel reads, nor each other
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a0 = (int64_t) a->data;
        const int64_t a1 = a0 + ggml_nbytes(a);
        const int64_t b0 = (int64_t) b->data;
        const int64_t b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    std::vector<const ggml_tensor *> reads = { rms_norm->src[0], mul->src[0] == rms_norm ? mul->src[1] : mul->src[0],
                                               rope->src[1], k_sr->src[1] };
    if (rope->src[2] != nullptr) {
        reads.push_back(rope->src[2]);
    }
    std::vector<const ggml_tensor *> writes = { k_sr };
    if (with_v) {
        const ggml_tensor * v_sr = cgraph->nodes[i + 9];
        reads.push_back(v_sr->src[0]);
        reads.push_back(v_sr->src[1]);
        writes.push_back(v_sr);
    }
    for (const ggml_tensor * w : writes) {
        for (const ggml_tensor * r : reads) {
            if (overlap(w, r)) {
                return 0;
            }
        }
    }
    if (with_v && overlap(writes[0], writes[1])) {
        with_v = false;
    }
    return with_v ? 10 : 8;
}

// Hadamard MUL_MAT (run as fwht_cuda) feeding an mmvq matmul through a RESHAPE (the attention-output rotation in
// front of the output projection): the FWHT kernel also writes the matmul's Q8_1 activation into the quantize
// cache, so the matmul skips its quantize_q8_1 launch.  The F32 output is still written.  Returns 1 (the RESHAPE
// is a no-op) when fused.  GGML_CUDA_DISABLE_FWHT_Q8_1 turns it off.
static int ggml_cuda_fwht_q8_1_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_FWHT_Q8_1") != nullptr;
    if (disabled || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor *       had     = cgraph->nodes[i];
    const ggml_tensor * reshape = cgraph->nodes[i + 1];
    const ggml_tensor * mm      = cgraph->nodes[i + 2];
    if (had->op != GGML_OP_MUL_MAT || !ggml_cuda_op_mul_mat_use_fwht(had) || had->src[1]->type != GGML_TYPE_F32 ||
        reshape->op != GGML_OP_RESHAPE || reshape->src[0] != had ||
        mm->op != GGML_OP_MUL_MAT || mm->src[1] != reshape || !ggml_is_quantized(mm->src[0]->type) ||
        !ggml_cuda_should_fuse_mul_mat_vec_q(mm, true)) {
        return 0;
    }
    // the FWHT rows (one warp each) tile the matmul's unpadded, contiguous activation rows
    const int64_t n    = had->ne[0];
    const int64_t ne10 = reshape->ne[0];
    if ((n != 64 && n != 128 && n != 256 && n != 512) || ne10 % n != 0 || ne10 % MATRIX_ROW_PADDING != 0 ||
        !ggml_is_contiguous(reshape)) {
        return 0;
    }

    // the mmvq launcher's key and layout: the view root of src1 (here the Hadamard output) and src1's shape
    const size_t  ts          = ggml_type_size(reshape->type);
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_1_size   = reshape->ne[3]*reshape->ne[2] * reshape->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    bool cached = false;
    void * y = ctx.q8_1_cache_get(had, ctx.curr_stream_no, q8_1_size,
                                  ne10, reshape->ne[1], reshape->ne[2], reshape->ne[3],
                                  reshape->nb[1]/ts, reshape->nb[2]/ts, reshape->nb[3]/ts, cached);
    if (cached) {
        return 0;
    }
    // the cache entry now exists, so it must be filled
    GGML_ASSERT(ggml_cuda_op_fwht(ctx, had->src[1], had, y));
    return 1;
}

// FLASH_ATTN_EXT followed (through views) by the output rotation's Hadamard MUL_MAT (64 wide), its RESHAPE and the
// output projection (the fwht_q8_1 pattern): the attention's combine kernel also does the rotation and the projection's
// Q8_1 input, so the fwht_cuda launch goes away.  The rotation's F32 output is still written.  If the combine kernel does
// not run (one parallel block), the FWHT runs as usual.  Returns the index offset of the last node done, or 0 (FA not
// run).  1-token graphs.  GGML_CUDA_FA_COMBINE_FWHT=0: off.
static int ggml_cuda_fa_had_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FA_COMBINE_FWHT"); return e == nullptr || atoi(e) != 0; }();
    ggml_tensor * fa = cgraph->nodes[i];
    if (!on || fa->op != GGML_OP_FLASH_ATTN_EXT || fa->src[0]->ne[1] != 1 || fa->type != GGML_TYPE_F32 ||
            ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    int j = i + 1;
    while (j < std::min(cgraph->n_nodes, i + 4) && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j < i + 2 || j + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * had     = cgraph->nodes[j];
    const ggml_tensor * reshape = cgraph->nodes[j + 1];
    const ggml_tensor * mm      = cgraph->nodes[j + 2];
    if (had->op != GGML_OP_MUL_MAT || !ggml_cuda_op_mul_mat_use_fwht(had) || had->src[1]->type != GGML_TYPE_F32 ||
            had->src[0]->ne[0] != 64 || reshape->op != GGML_OP_RESHAPE || reshape->src[0] != had ||
            mm->op != GGML_OP_MUL_MAT || mm->src[1] != reshape || !ggml_is_quantized(mm->src[0]->type) ||
            !ggml_cuda_should_fuse_mul_mat_vec_q(mm, true) ||
            reshape->ne[0] % 64 != 0 || reshape->ne[0] % MATRIX_ROW_PADDING != 0 || !ggml_is_contiguous(reshape)) {
        return 0;
    }
    // the rotation reads the attention output through the views in between, and only the views and it read them
    const ggml_tensor * r = had->src[1];
    while (r->view_src) {
        r = r->view_src;
    }
    if (r != fa || ggml_node_get_use_count(cgraph, j) != 1 || (had->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    ggml_cuda_fa_had = { had, reshape, false };
    ggml_cuda_flash_attn_ext(ctx, fa);
    const bool done = ggml_cuda_fa_had.done;
    ggml_cuda_fa_had = {};
    // done: FA, the views and the rotation (its RESHAPE is a no-op, the projection follows); else FA and the views
    return done ? j + 1 - i : j - 1 - i;
}

// V's Hadamard MUL_MAT (64 wide) at i + its RESHAPE, directly in front of the 10-node K chain + K / V q8_0 cache writes,
// whose V VIEW reads that RESHAPE (the QK rotate's order with a quantized KV cache): the fused K kernel can rotate the
// V row itself.  GGML_CUDA_FUSE_V_FWHT=0: off.
static bool ggml_cuda_v_fwht_fold_at(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool v_fwht_on = [] { const char * e = getenv("GGML_CUDA_FUSE_V_FWHT"); return e == nullptr || atoi(e) != 0; }();
    if (!v_fwht_on || i < 0 || i + 12 > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (!ggml_cuda_op_mul_mat_use_fwht(node) || node->src[0]->ne[0] != 64 || node->src[1]->type != GGML_TYPE_F32 ||
            ggml_cuda_info().devices[ctx.device].warp_size != 32 ||
            cgraph->nodes[i + 1]->op != GGML_OP_RESHAPE || cgraph->nodes[i + 1]->src[0] != node ||
            ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
            (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (cgraph->nodes[i + 1]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ggml_cuda_rms_norm_mul_rope_fwht_set_rows_count(cgraph, i + 2, true, ggml_cuda_info().devices[ctx.device].warp_size) != 10 ||
            cgraph->nodes[i + 10]->src[0] != cgraph->nodes[i + 1] || cgraph->nodes[i + 2]->ne[0] % 64 != 0) {
        return false;
    }
    const ggml_tensor * vin = node->src[1];
    const auto ov = [&](const ggml_tensor * w) {
        const int64_t a0 = (int64_t) w->data, a1 = a0 + ggml_nbytes(w);
        const int64_t b0 = (int64_t) vin->data, b1 = b0 + ggml_nbytes(vin);
        return a0 < b1 && b0 < a1;
    };
    return !ov(cgraph->nodes[i + 9]) && !ov(cgraph->nodes[i + 11]);
}

static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        // thread_scale: the pair fold this mirrors (ggml_cuda_gate_up_pair_try_fuse) threads the weight scale
        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias, /*thread_scale=*/true)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, nullptr, nullptr, /*thread_scale=*/true)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1,
                                                        src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_cpy_ops      = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        // ggml_cuda_op_rms_norm_mul_rope_fused writes F32 / F16 rows only; a BF16 cache keeps rope's own set_rows path
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            set_rows->type != GGML_TYPE_BF16 &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * cpy      = cgraph->nodes[node_idx + 3];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) && ggml_cuda_should_fuse_rope_cpy(rope, cpy)) {
            // the cpy is allocated after the rope, it may reuse an input that only the fused nodes read (e.g. pos)
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1,
                                                        x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_cpy_ops = { GGML_OP_ROPE, GGML_OP_CPY };

    if (is_equal(rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rope = cgraph->nodes[node_idx];
        const ggml_tensor * cpy  = cgraph->nodes[node_idx + 1];

        // normal rope stores a pair of F32 values with one 8-byte store
        const bool aligned = ((const int32_t *) rope->op_params)[2] != GGML_ROPE_TYPE_NORMAL || ggml_cuda_is_aligned(cpy, 2*sizeof(float));

        if (ggml_cuda_should_fuse_rope_cpy(rope, cpy) && aligned) {
            // the cpy is allocated after the rope, it may reuse an input that only the rope reads (e.g. pos)
            int out_nodes[] = { node_idx + 1 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == type;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || silu->type != ssm_conv->type) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || add->type != ssm_conv->type ||
            silu->type != ssm_conv->type) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// Structural identification of the qwen4exp hyper-connection combine+norm subgraph for the BF16 HC
// streams (LLAMA_HC_BLK16 / LLAMA_HC_RES16, both default OFF).  graph_optimize runs before the
// buffers are assigned, so this is structure/shape only (no alias checks); the fusion site
// re-checks everything.  Only the repeat-anchored form qwen4exp emits is recognised (the narrow
// block_out base is a graph output and the REPEAT is consumed inside the fused window); if it does
// not match, the caller simply does not mark and the two flags stay inert.

// Prefill indexer head reduction: relu + head-sum.  Anchored at the RELU.  Our qwen4exp graph (the
// L2a memory win) puts the relu BEFORE the 4-D reshape, so an optional RESHAPE between the relu and
// the head views is accepted; the reference's relu-on-4-D form matches with no reshape.  The fused
// kernel recomputes the relu from the pre-relu scores and sums in graph order, so it is bit-identical.
// wip/moe-expert-cache (H1): while the cache is active, only the fusions that read a routed
// expert table in the cache band stand down; every other backend fusion (router/topk, GDN, QSA,
// rope, norms, and the *prefill* MoE fusions) stays on.  The decode/verify MoE must run through
// `ggml_cuda_mul_mat_id`, which is where the slot-remap consumer lives; a fused MoE bypasses it
// and would read the redirected `input_cpy`, which the scheduler did not populate (the cache took
// the input over).  Prefill (n_tokens > band) is untouched: the cache does not take those inputs
// over, their `input_cpy` is fully copied, and their fusions keep firing bit-identically.
static void moe_fuse_trace(int ne2, bool blocked, const char * why) {
    static const bool on = getenv("GGML_CUDA_FUSE_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::map<std::string, int> seen;
    const std::string k = std::to_string(ne2) + "/" + (blocked ? "block" : "allow") + "/" + why;
    if (seen.emplace(k, 1).second) {
        GGML_LOG_WARN("FUSE_TRACE ne2=%d %s (%s)\n", ne2, blocked ? "BLOCK" : "allow", why);
    }
}

// P7b (GGML_SCHED_MOE_IDENTITY_NOSPLIT): a routed op whose expert table the scheduler left out of its split reads
// the HOST MASTER unless the cache serves it from the identity arena.  The fusions read src0 directly (or fall back
// to it raw), so any such lane the cache does not serve -- including with the cache released -- stands the fusion
// down and the per-op dispatch (which stages it) runs instead.  Discrete devices only: an integrated one reads host
// memory.
static bool ggml_cuda_moe_host_lane_unserved(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * mm) {
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT_ID || mm->src[0] == nullptr || mm->src[0]->buffer == nullptr ||
        !ggml_backend_buffer_is_host(mm->src[0]->buffer) || ggml_cuda_info().devices[cuda_ctx->device].integrated) {
        return false;
    }
    return !moe_cache_table_serves(mm, mm->src[0], cuda_ctx->device);
}

static bool ggml_cuda_cache_blocks_fusion(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    {
        // The routed lanes of every matcher that starts here sit within the next two nodes: [i] and [i + 1] for the
        // plain pair / GLU folds, [i] and [i + 2] for the biased gate+up+GLU (MUL_MAT_ID, ADD_ID, MUL_MAT_ID, ...).
        const ggml_tensor * n0 = cgraph->nodes[i];
        const ggml_tensor * n1 = i + 1 < cgraph->n_nodes ? cgraph->nodes[i + 1] : nullptr;
        const ggml_tensor * n2 = i + 2 < cgraph->n_nodes ? cgraph->nodes[i + 2] : nullptr;
        if (ggml_cuda_moe_host_lane_unserved(cuda_ctx, n0) || ggml_cuda_moe_host_lane_unserved(cuda_ctx, n1) ||
            ggml_cuda_moe_host_lane_unserved(cuda_ctx, n2)) {
            return true;
        }
    }
    if (!moe_cache_enabled()) {
        return false;
    }
    const ggml_tensor * node = cgraph->nodes[i];

    // gate+up+GLU, the routed pair, and the qwen4exp weighted-down all start at the routed
    // matmul; `ne[2]` is its token count, so gate on the cache band.
    if (node->op == GGML_OP_MUL_MAT_ID) {
        if (node->ne[2] > MOE_EXPERT_CACHE_MAX_TOK) {
            // TODO #133 / TODO #327: ABOVE the band an identity (fully resident) table is served IN PLACE -- the
            // scheduler takes the input over and skips the `input_cpy` copy entirely, so the table's bytes live
            // only in the arena.  The prefill MoE fusions read the expert table DIRECTLY (`gate->src[0]`/
            // `up->src[0]`, mmb / fused-MMQ / MMQ pair / MMQ-swiglu), bypassing the dispatch's
            // `moe_cache_get_table` redirect, and they used to stand down for such a table, which made residency
            // select the kernel set (TODO #321, r284: a run's greedy text was a function of the persisted heat
            // prior).  They now carry the in-place contract instead: each of them asks
            // `moe_cache_fusion_serve()` and launches on the arena copies for a served table, so the fused set is
            // the same whichever table happens to be resident, and the staged arm is byte-for-byte what it was.
            // Every other matcher above the band is band-limited by its own predicate (`MUL_MAT_ID` width caps in
            // `ggml_cuda_should_fuse_mul_mat_vec_q/_f`, `node->ne[2] == 1` for the MWR fold, the qwen4exp
            // weighted-down's `!moe_cache_enabled()` gate), so nothing else can reach a table here.
            moe_fuse_trace((int) node->ne[2], false, "prefill");
            return false;
        }
        // No routed expert table at all (the model is fully device-resident: `-ncmoe 0`, or a `-ncmoe`
        // that did not offload, e.g. on unified memory).  The cache can never take an input over, so its
        // fusions must behave exactly as if it were disabled -- otherwise enabling the cache changes the
        // output vs the cache-less oracle, because this stand-down changes the arithmetic.
        if (!moe_cache_has_tables()) {
            moe_fuse_trace((int) node->ne[2], false, "no-tables");
            return false;
        }
        // Tables exist but cannot serve (priming pass, every arena allocation failed, or a budget below
        // one expert): the cache takes no input over, so its cache-aware fusions MUST stay stood down.
        // The gate+up mmvq fusion reads the scheduler's copy through the fused call site, which is only
        // staged when the scheduler performs the copy itself; forcing the per-op path here is what keeps
        // the output byte-identical to the cache-less run.
        //
        // wip/moe-verify-fusions (OPEN 2 / #50): this used to be the GLOBAL `moe_cache_has_arena()`,
        // which requires EVERY table.  The movable-boundary slab evicts tables PER TABLE, so one
        // evicted table flipped the cache-band arithmetic of the whole graph -- and because the plain
        // and MTP arms evict at different points, the greedy streams diverged at a near-tie.  Ask THIS
        // table instead, so the fusion guard and the per-op dispatch agree per table (OPEN 2 invariant).
        const int device = cuda_ctx->device;
        // gate+up+GLU: one fused kernel reads both lanes.  Each lane can be served from its own
        // identity arena or its own slot remap, so both tables must be fusable.
        if (i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID &&
                cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            const bool up_ok   = moe_cache_table_fusion_serves(node, node->src[0], device);
            const bool gate_ok = moe_cache_table_fusion_serves(cgraph->nodes[i + 1],
                                                               cgraph->nodes[i + 1]->src[0], device);
            moe_fuse_trace((int) node->ne[2], !(up_ok && gate_ok), up_ok && gate_ok ? "gate+up+glu" : "gate+up+glu-unserveable");
            return !(up_ok && gate_ok);   // allowed: the plain gate+up+GLU decode fusion
        }
        // down projection + per-(expert,token) routing-weight fold ([MUL_MAT_ID, MUL]): the
        // cache-aware variant in the epilogue below redirects the down table and the routing onto
        // the arena/remap, so it may fire.  The qwen4exp weighted-down chain (a 21-node tail,
        // opt-in via GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS and RDNA3_5-only) is NOT
        // redirect-safe; it is kept stood down by its own `!moe_cache_enabled()` gate at its site.
        if (i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 1]->src[0] == node) {
            const bool ok = moe_cache_table_serves(node, node->src[0], device);
            // The down-fold is redirect-safe by construction: its call site (`moe_cache_fusion_serve`)
            // sends a served table to the arena and falls back to the raw, scheduler-copied table when
            // the cache does not serve, and the raw fallback is bit-identical to the per-op chain (the
            // fallback re-fills a copy a broken take-over promise left empty).  Do NOT stand it down
            // while the arena is still cold: that selected raw MUL_MAT_ID + MWR at
            // W=1 and the cache-aware down-fold at W>=2, which are not bit-identical (the qwen35moe
            // (35B-A3B) `-sm tensor -ncmoe` width impurity, TODO #53).
            moe_fuse_trace((int) node->ne[2], false, ok ? "down-fold" : "down-fold-unserveable-fallback");
            return false;   // allowed unconditionally: the call site redirects or falls back to the raw table
        }
        moe_fuse_trace((int) node->ne[2], true, "other");
        return true;
    }

    // swiglu -> routed-down fold (leading GLU, consuming the next MUL_MAT_ID).  Prefill-only in
    // practice (the MMQ `mul_mat_q_swiglu` arm).  In the cache band it reads the DOWN table directly, so it
    // stands down; above the band it carries the in-place contract (TODO #327) and redirects for itself.
    if (node->op == GGML_OP_GLU && i + 1 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID) {
        if (cgraph->nodes[i + 1]->ne[2] <= MOE_EXPERT_CACHE_MAX_TOK) {
            return true;
        }
    }

    return false;
}

// issue #294 (TODO #327): the fused-launch contract for every fusion that reads a ROUTED expert table directly.
// A fused MoE never passes `ggml_cuda_mul_mat_id`'s redirect, so without this it read the scheduler's
// `input_cpy` -- which a cache take-over deliberately never filled.  Resolve every routed lane through the
// cache with the same per-table query the per-op consumer makes, and hand the caller the arena copies:
//   returns true  -> launch on `src0_c`/`ids_c`, with `args.gate` repointed at `gate_c`
//   returns false -> the lanes are unanimous STAGED: keep the graph's tensors (the scheduler filled them)
// `*stand_down` is set when the lanes DISAGREE (one served in place, one staged).  A take-over is per TABLE, so
// one lane's copy may never have been written, and only the per-op chain -- which resolves each table for
// itself -- may consume that state.  A caller that stands down must leave `fused_node_count` at 0, so the
// nodes run unfused.  `kind` is the decode census kind (4 = mmvf, 5 = mmvq).
static bool fuse_serve_routed(ggml_backend_cuda_context * ctx, const ggml_tensor * op,
        const ggml_tensor * src0, const ggml_tensor * gate, const ggml_tensor * ids,
        ggml_cuda_mm_fusion_args_host * args, int kind,
        ggml_tensor * src0_c, ggml_tensor * ids_c, ggml_tensor * gate_c,
        ggml_tensor * gate_ids_c, bool * stand_down) {
    *stand_down = false;
    if (ids == nullptr) {
        return false;   // a dense matmul: no routed table, so no take-over can be outstanding
    }
    const moe_cache_serve_status serve = moe_cache_fusion_serve(op, src0, gate, ids, ctx->device, ctx->stream(),
                                                               src0_c, ids_c, gate_c, false, gate_ids_c);
    moe_cache_fusion_launched(serve, kind);
    if (serve == MOE_CACHE_SERVE_MIXED) {
        *stand_down = true;
        return false;
    }
    if (serve != MOE_CACHE_SERVE_IN_PLACE) {
        // STAGED: the lanes the scheduler copied.  A lane whose take-over promise was broken by a mid-pass
        // eviction has already been re-filled by the serve query (`moe_cache_fusion_serve` owns that repair
        // for every fusion, so a new fused site cannot forget it); return false so the caller launches on the
        // graph's own tensors.
        return false;
    }
    if (gate != nullptr) {
        args->gate = gate_c;
        if (gate_ids_c != nullptr) {
            args->gate_ids = gate_ids_c;
        }
    }
    return true;
}

// The pre-#379 count: every source slot of every node, one graph walk per tensor.
static int ggml_cuda_count_uses_walk(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    int uses = 0;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == t || (n->src[s] && n->src[s]->view_src == t)) {
                uses++;
            }
        }
    }
    return uses;
}

// The per-graph index (ggml_cuda_use_counts): one pass for every tensor's count.  A slot whose source is a view
// counts for the view and for its view_src, which is exactly what ggml_cuda_count_uses_walk counts.
static void ggml_cuda_use_counts_build(const ggml_cgraph * cgraph, ggml_cuda_use_counts & uc) {
    uc.uses.clear();
    uc.uses.reserve((size_t) cgraph->n_nodes * 4);
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src == nullptr) {
                continue;
            }
            uc.uses[src]++;
            if (src->view_src != nullptr) {
                uc.uses[src->view_src]++;
            }
        }
    }
    uc.built = true;
}

int ggml_cuda_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t, const ggml_cuda_use_counts * uc) {
    // GGML_CUDA_USE_COUNT_INDEX=0: the per-count walk (the A/B arm); =2: both, abort on a different answer
    static const int mode = [] { const char * e = getenv("GGML_CUDA_USE_COUNT_INDEX"); return e ? atoi(e) : 1; }();
    if (mode == 0 || uc == nullptr) {
        return ggml_cuda_count_uses_walk(cgraph, t);
    }
    ggml_cuda_use_counts * idx = const_cast<ggml_cuda_use_counts *>(uc);
    if (!idx->built) {
        ggml_cuda_use_counts_build(cgraph, *idx);
    }
    const auto it = idx->uses.find(t);
    const int uses = it == idx->uses.end() ? 0 : it->second;
    if (mode == 2) {
        const int walked = ggml_cuda_count_uses_walk(cgraph, t);
        if (walked != uses) {
            GGML_ABORT("use count mismatch for %s: index %d, walk %d", t->name, uses, walked);
        }
    }
    return uses;
}

// The three reader counts a matcher needs, from the per-graph index (one walk for the whole graph, ggml_cuda_use_count).
static void ggml_cuda_count_uses3(const ggml_cgraph * cgraph, const ggml_tensor * const t[3], int uses[3],
                                 const ggml_cuda_use_counts * uc) {
    uses[0] = ggml_cuda_use_count(cgraph, t[0], uc);
    uses[1] = ggml_cuda_use_count(cgraph, t[1], uc);
    uses[2] = ggml_cuda_use_count(cgraph, t[2], uc);
}

// The NemoChonk GDN front / tail folds at MTP verify width (2..4 tokens; also 2..4 concurrent one-token sequences): RDNA3/RDNA4 (exactness measured on RDNA4; RDNA3 port validated in wip/rdna4-to-rdna3).
// GGML_CUDA_NC_GDN_VERIFY=0: one token only, as before.
static bool nc_gdn_verify_ok(const ggml_backend_cuda_context * cuda_ctx, const int64_t nt) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_NC_GDN_VERIFY"); return e == nullptr || atoi(e) != 0; }();
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    return nt == 1 || (on && nt >= 2 && nt <= 4 && (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)));
}

// WIP STEP 5: extend the NemoChonk GDN front fold (q/k l2 norm pair + q/k/value/gate pad) to prefill
// widths (nt > 4).  Default off; bit 0 of LLAMA_NEMOCHONK_STEP5 enables it.  RDNA4 only, as the
// verify-width fold; census LLAMA_NEMOCHONK_STEP5_CENSUS=1 prints the folded shape once.
static bool nmx_step5_gdn_front_prefill() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_FUSE_GDN_FRONT_PREFILL");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}
static bool nmx_step5_census() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_STEP5_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    return on;
}

// NemoChonk GDN front at one token: RMS_NORM(q view) -> SCALE -> PAD(steps before), RMS_NORM(k view) -> SCALE,
// PAD(value view, columns after), PAD(gate, steps after) -- views / no-ops only in between -- as one launch
// (unary.cu nc_gdn_front_kernel).  The norms take the dispatch's 256-thread scalar form (vec / RDNA2 narrow decline), the
// SCALE is the rms_norm + scale fusion's scale_out * (scale * x).  Writes the four outputs at the first node: nothing
// between runs, so only the inputs (the views' source rows, the gate) must not overlap them.
// GGML_CUDA_NC_GDN_FRONT=0: off.  Returns the extra nodes consumed.
static int ggml_cuda_nc_gdn_front_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_NC_GDN_FRONT"); return e == nullptr || atoi(e) != 0; }();
    // the chains can sit on different concurrent branch streams (GGML_CUDA_GRAPH_OPT=1): decline until they join
    const int cc_front = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!fuse || cgraph->nodes[i]->op != GGML_OP_RMS_NORM || !cuda_ctx->stream_context().concurrent_events.empty() ||
            ggml_cuda_rms_norm_vec() ||
            !(GGML_CUDA_CC_IS_RDNA3(cc_front) || GGML_CUDA_CC_IS_RDNA4(cc_front))) {
        return 0;
    }
    const ggml_op want[7] = { GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_PAD, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_PAD, GGML_OP_PAD };
    int idx[7];
    int n = 0;
    for (int j = i; j < std::min(cgraph->n_nodes, i + 24) && n < 7; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (t->op != want[n]) {
            return 0;
        }
        idx[n++] = j;
    }
    if (n < 7) {
        return 0;
    }
    const ggml_tensor * rq = cgraph->nodes[idx[0]];
    const ggml_tensor * sq = cgraph->nodes[idx[1]];
    ggml_tensor *       pq = cgraph->nodes[idx[2]];
    const ggml_tensor * rk = cgraph->nodes[idx[3]];
    ggml_tensor *       sk = cgraph->nodes[idx[4]];
    ggml_tensor *       pv = cgraph->nodes[idx[5]];
    ggml_tensor *       pg = cgraph->nodes[idx[6]];
    const ggml_tensor * q = rq->src[0];
    const ggml_tensor * k = rk->src[0];
    const ggml_tensor * v = pv->src[0];
    const ggml_tensor * g = pg->src[0];
    const auto f32 = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; };
    const auto f32c = [&](const ggml_tensor * t) { return f32(t) && ggml_is_contiguous(t); };
    const auto pads = [](const ggml_tensor * p, int lp0, int rp0, int lp1, int rp1, int lp2, int rp2) {
        const int32_t * o = (const int32_t *) p->op_params;
        return o[0] == lp0 && o[1] == rp0 && o[2] == lp1 && o[3] == rp1 && o[4] == lp2 && o[5] == rp2 && o[6] == 0 && o[7] == 0 && o[8] == 0;
    };
    const int64_t d  = q->ne[0];
    const int64_t nh = q->ne[1];
    const int64_t r  = k->ne[2];
    const int64_t nt = q->ne[3];   // tokens: 1 at decode, 2..4 at MTP verify (nc_gdn_verify_ok)
    const bool step5_nt = nt > 4 && nmx_step5_gdn_front_prefill() &&
        (GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[cuda_ctx->device].cc) ||
         GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[cuda_ctx->device].cc));
    if (!f32(q) || !f32(k) || !f32(v) || !f32c(g) || q->nb[0] != sizeof(float) || k->nb[0] != sizeof(float) || v->nb[0] != sizeof(float) ||
            !(nc_gdn_verify_ok(cuda_ctx, nt) || step5_nt) ||
            d != 128 || q->ne[2] != 1 || k->ne[0] != d || k->ne[1] != nh || k->ne[3] != nt || r < 1 ||
            v->ne[0] > d || v->ne[1] != nh || v->ne[2] != r || v->ne[3] != nt || g->ne[0] != nh || ggml_nelements(g) != nh*nt ||
            q->nb[1] % sizeof(float) || k->nb[1] % sizeof(float) || k->nb[2] % sizeof(float) || v->nb[1] % sizeof(float) ||
            v->nb[2] % sizeof(float) || q->nb[3] % sizeof(float) || k->nb[3] % sizeof(float) || v->nb[3] % sizeof(float) ||
            nh + nh*r > 65535 || nh*r > 256 ||
            sq->src[0] != rq || sk->src[0] != rk || pq->src[0] != sq || !f32c(pq) || !f32c(sk) || !f32c(pv) || !f32c(pg) ||
            !f32c(rq) || !f32c(rk) || !f32c(sq) ||
            pq->ne[0] != d || pq->ne[1] != nh || pq->ne[2] != r || pq->ne[3] != nt || !pads(pq, 0, 0, 0, 0, (int) r - 1, 0) ||
            sk->ne[0] != d || sk->ne[1] != nh || sk->ne[2] != r || sk->ne[3] != nt ||
            pv->ne[0] != d || pv->ne[1] != nh || pv->ne[2] != r || pv->ne[3] != nt || !pads(pv, 0, (int) (d - v->ne[0]), 0, 0, 0, 0) ||
            pg->ne[0] != nh || pg->ne[1] != r || pg->ne[2] != nt || ggml_nelements(pg) != nh*r*nt || g->ne[1] != 1 ||
            g->ne[2] != nt || !pads(pg, 0, 0, 0, (int) r - 1, 0, 0) ||
            ggml_get_op_params_f32(sq, 1) != 0.0f || ggml_get_op_params_f32(sk, 1) != 0.0f) {
        return 0;
    }
    const int outs[4] = { idx[2], idx[4], idx[5], idx[6] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 7, want, outs, 4)) {
        return 0;
    }
    // the inputs read after the early writes
    const auto span = [](const ggml_tensor * t, uintptr_t & a0, uintptr_t & a1) {
        a0 = (uintptr_t) t->data;
        a1 = a0 + (t->ne[0] - 1)*t->nb[0] + (t->ne[1] - 1)*t->nb[1] + (t->ne[2] - 1)*t->nb[2] + (t->ne[3] - 1)*t->nb[3] + t->nb[0];
    };
    for (const ggml_tensor * o : { (const ggml_tensor *) pq, (const ggml_tensor *) sk, (const ggml_tensor *) pv, (const ggml_tensor *) pg }) {
        uintptr_t o0, o1;
        span(o, o0, o1);
        for (const ggml_tensor * in : { q, k, v, g }) {
            uintptr_t a0, a1;
            span(in, a0, a1);
            if (a0 < o1 && o0 < a1) {
                return 0;
            }
        }
    }
    float eps_q, eps_k;
    memcpy(&eps_q, rq->op_params, sizeof(float));
    memcpy(&eps_k, rk->op_params, sizeof(float));
    if (step5_nt && nmx_step5_census()) {
        static int64_t seen_nt[8] = {0};
        static int nseen = 0;
        bool seen = false;
        for (int k = 0; k < nseen; ++k) if (seen_nt[k] == nt) { seen = true; break; }
        if (!seen && nseen < 8) {
            seen_nt[nseen++] = nt;
            GGML_LOG_INFO("NEMOCHONK_STEP5 gdn_front_fold nt=%lld heads=%lld steps=%lld value=%lld form=prefill\n",
                (long long) nt, (long long) nh, (long long) r, (long long) v->ne[0]);
        }
    }
    ggml_cuda_nc_gdn_front(*cuda_ctx, q, k, v, g, eps_q, ggml_get_op_params_f32(sq, 0), eps_k, ggml_get_op_params_f32(sk, 0),
                           pq, sk, pv, pg);
    return idx[6] - i;
}

// FFN activation build_relu_clamp + LLM_FFN_RELU_SQR (NemoChonk routed and shared experts): SCALE -> UNARY(TANH) ->
// SCALE -> UNARY(RELU) -> SQR, strictly adjacent, feeding the next node's decode matmul (MUL_MAT, RESHAPE + MUL_MAT, or
// MUL_MAT_ID) as one kernel (unary.cu ffn_act_q8_1_kernel) that writes the SQR's F32 output and the matmul's Q8_1 input,
// with the arithmetic of the softcap and relu_sqr launches and the launcher's quantize_q8_1.  The matmul must take the
// MMVQ path (the reader of the Q8_1 cache) with a contiguous activation starting at the SQR; the F32 output keeps every
// other reader right.  RDNA4 only (the arch it is measured on).  GGML_CUDA_FFN_ACT_Q8_1=0: off.  Returns the extra nodes
// consumed.
static int ggml_cuda_ffn_act_q8_1_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_FFN_ACT_Q8_1"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * s1 = cgraph->nodes[i];
    const int cc_q8 = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool rdna3_q8 = GGML_CUDA_CC_IS_RDNA3(cc_q8);
    if (!fuse || s1->op != GGML_OP_SCALE || i + 5 >= cgraph->n_nodes || !cuda_ctx->stream_context().concurrent_events.empty() ||
            !(rdna3_q8 || GGML_CUDA_CC_IS_RDNA4(cc_q8)) ||
            ggml_cuda_info().devices[cuda_ctx->device].warp_size != 32) {
        return 0;
    }
    const ggml_tensor * th = cgraph->nodes[i + 1];
    const ggml_tensor * s2 = cgraph->nodes[i + 2];
    const ggml_tensor * re = cgraph->nodes[i + 3];
    ggml_tensor *       sq = cgraph->nodes[i + 4];
    const ggml_tensor * x  = s1->src[0];
    if (th->op != GGML_OP_UNARY || ggml_get_unary_op(th) != GGML_UNARY_OP_TANH || th->src[0] != s1 ||
            s2->op != GGML_OP_SCALE || s2->src[0] != th ||
            re->op != GGML_OP_UNARY || ggml_get_unary_op(re) != GGML_UNARY_OP_RELU || re->src[0] != s2 ||
            sq->op != GGML_OP_SQR || sq->src[0] != re || x == nullptr) {
        return 0;
    }
    const int64_t k = ggml_nelements(sq);
    const auto f32c = [k](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == k;
    };
    if (!f32c(x) || !f32c(s1) || !f32c(th) || !f32c(s2) || !f32c(re) || !f32c(sq) ||
            ggml_get_op_params_f32(s1, 1) != 0.0f || ggml_get_op_params_f32(s2, 1) != 0.0f) {
        return 0;
    }
    // the kernel runs at the first SCALE and writes the SQR early: elementwise in place (same address) is fine,
    // any other overlap with x is not
    {
        const uintptr_t x0 = (uintptr_t) x->data, d0 = (uintptr_t) sq->data, nb = (uintptr_t) k*sizeof(float);
        if (x0 != d0 && x0 < d0 + nb && d0 < x0 + nb) {
            return 0;
        }
    }
    const ggml_tensor * mm = nullptr;
    const ggml_tensor * n5 = cgraph->nodes[i + 5];
    if (n5->op == GGML_OP_MUL_MAT || (n5->op == GGML_OP_MUL_MAT_ID && n5->src[0]->buffer != nullptr)) {
        mm = n5;
    } else if (n5->op == GGML_OP_RESHAPE && i + 6 < cgraph->n_nodes && cgraph->nodes[i + 6]->op == GGML_OP_MUL_MAT) {
        mm = cgraph->nodes[i + 6];
    } else {
        return 0;
    }
    const ggml_tensor * a = mm->src[1];
    const ggml_tensor * a_root = a;
    while (a_root->view_src != nullptr) {
        a_root = a_root->view_src;
    }
    if (a_root != sq || a->data != sq->data || a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) ||
            ggml_nelements(a) != k || a->ne[0] % MATRIX_ROW_PADDING != 0 || !ggml_is_quantized(mm->src[0]->type) ||
            !(mm->op == GGML_OP_MUL_MAT_ID ? ggml_cuda_glu_q8_1_mmid_ok(mm) : ggml_cuda_should_fuse_mul_mat_vec_q(mm, true))) {
        return 0;
    }
    // On RDNA3 the routed/dense MMB path writes its own activation cache in ffn_act_f32_try_fuse
    // (GGML_CUDA_MMB_FFN_ACT_Q8_1); do not steal that launch with the MMVQ Q8_1 cache producer.
    if (rdna3_q8 && (mm->op == GGML_OP_MUL_MAT_ID
                ? ggml_cuda_mmb_supported_mmid(mm->src[0], mm->src[1], mm->src[2], mm)
                : ggml_cuda_mmb_supported_mm(mm->src[0], mm->src[1], mm))) {
        return 0;
    }
    const int idx[5] = { i, i + 1, i + 2, i + 3, i + 4 };
    const ggml_op ops[5] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
    const int outs[1] = { i + 4 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 5, ops, outs, 1)) {
        return 0;
    }
    ggml_cuda_ffn_act_q8_1(*cuda_ctx, x, ggml_get_op_params_f32(s1, 0), ggml_get_op_params_f32(s2, 0), sq, mm);
    return 4;
}

// SCALE -> UNARY(TANH) -> SCALE -> UNARY(RELU) -> SQR (build_relu_clamp + LLM_FFN_RELU_SQR) as ONE F32
// kernel, and optionally the downstream matmul's Q8_1 activation cache, regardless of the SQR consumer.
// RDNA3_0/RDNA3_5/RDNA4.  Bit-identical to the softcap_f32 and op_relu_sqr launches it replaces.
// GGML_CUDA_FFN_ACT_F32=0: off.  Returns the extra nodes consumed.
static int ggml_cuda_ffn_act_f32_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_FFN_ACT_F32"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * s1 = cgraph->nodes[i];
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!fuse || !(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) || s1->op != GGML_OP_SCALE || i + 4 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * th = cgraph->nodes[i + 1];
    const ggml_tensor * s2 = cgraph->nodes[i + 2];
    const ggml_tensor * re = cgraph->nodes[i + 3];
    ggml_tensor *       sq = cgraph->nodes[i + 4];
    const ggml_tensor * x  = s1->src[0];
    if (th->op != GGML_OP_UNARY || ggml_get_unary_op(th) != GGML_UNARY_OP_TANH || th->src[0] != s1 ||
            s2->op != GGML_OP_SCALE || s2->src[0] != th ||
            re->op != GGML_OP_UNARY || ggml_get_unary_op(re) != GGML_UNARY_OP_RELU || re->src[0] != s2 ||
            sq->op != GGML_OP_SQR || sq->src[0] != re || x == nullptr) {
        return 0;
    }
    const int64_t k = ggml_nelements(sq);
    const auto f32c = [k](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == k;
    };
    if (!f32c(x) || !f32c(s1) || !f32c(th) || !f32c(s2) || !f32c(re) || !f32c(sq) ||
            ggml_get_op_params_f32(s1, 1) != 0.0f || ggml_get_op_params_f32(s2, 1) != 0.0f) {
        return 0;
    }
    {
        const uintptr_t x0 = (uintptr_t) x->data, d0 = (uintptr_t) sq->data, nb = (uintptr_t) k*sizeof(float);
        if (x0 != d0 && x0 < d0 + nb && d0 < x0 + nb) {
            return 0;
        }
    }
    const int idx[5] = { i, i + 1, i + 2, i + 3, i + 4 };
    const ggml_op ops[5] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
    const int outs[1] = { i + 4 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 5, ops, outs, 1)) {
        return 0;
    }
    const ggml_tensor * mm = nullptr;
    if (i + 5 < cgraph->n_nodes) {
        const ggml_tensor * n5 = cgraph->nodes[i + 5];
        if ((n5->op == GGML_OP_MUL_MAT || n5->op == GGML_OP_MUL_MAT_ID) && n5->src[1] != nullptr) {
            mm = n5;
        } else if (n5->op == GGML_OP_RESHAPE && i + 6 < cgraph->n_nodes && cgraph->nodes[i + 6]->op == GGML_OP_MUL_MAT) {
            mm = cgraph->nodes[i + 6];
        }
    }
    const float act_scale = ggml_get_op_params_f32(s1, 0);
    const float act_softcap = ggml_get_op_params_f32(s2, 0);
    bool need_dst = true;
    if (mm != nullptr && mm->src[1] != nullptr && mm->src[1]->data == sq->data) {
        need_dst = false;
        for (int j = i + 5; j < cgraph->n_nodes && !need_dst; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t == mm) continue;
            bool reads_sq = false;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * r = t->src[s];
                if (!r) continue;
                while (r->view_src) r = r->view_src;
                if (r == sq) { reads_sq = true; break; }
            }
            if (!reads_sq) continue;
            if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) continue;
            need_dst = true;
        }
    }
    if (mm != nullptr && ggml_cuda_mmb_ffn_act_q8_1(*cuda_ctx, x, act_scale, act_softcap, sq, mm, need_dst)) {
        return 4;
    }
    // WIP STEP 6 bit 0: routed-MoE activation at the END of its split (the routed down MUL_MAT_ID is
    // the first node of the NEXT split, so no matmul is adjacent here).  When the activation input is
    // the grouped MXFP4 routed up projection, produce the Q8_1 cache into the persistent cross-split
    // buffer (no F32 activation written) and skip the 5 chain nodes; the next split's routed down
    // MUL_MAT_ID consumes the cache instead of running its own quantiser kernel.  Requires
    // LLAMA_NEMOCHONK_MXFP4_EXPERT bit 0 (grouped routed path), RDNA4, T >= 64 and the single-down-op
    // host offload (GGML_OP_OFFLOAD_MIN_BATCH default 32).  Bit-identical.
    const int step6 = ggml_cuda_nemochonk_step6_mode();
    if (mm == nullptr && (step6 & 1) != 0 && (ggml_cuda_nemochonk_mxfp4_expert_mode() & 1) != 0 &&
            !cuda_ctx->capturing && cuda_ctx->curr_stream_no == 0 &&
            cuda_ctx->stream_context().concurrent_events.empty() &&
            x->op == GGML_OP_MUL_MAT_ID && x->src[0] != nullptr && x->src[1] != nullptr && x->src[2] != nullptr &&
            x->src[0]->type == GGML_TYPE_MXFP4 &&
            (GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[cuda_ctx->device].cc) ||
             GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[cuda_ctx->device].cc)) &&
            ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32 &&
            ggml_cuda_mmb_supported_mmid(x->src[0], x->src[1], x->src[2], x)) {
        // no other node of this split may read the SQR tensor: this path never writes its F32 data
        bool sq_read_later = false;
        for (int j = i + 5; j < cgraph->n_nodes && !sq_read_later; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * r = t->src[s];
                if (!r) continue;
                while (r->view_src) r = r->view_src;
                if (r == sq) { sq_read_later = true; break; }
            }
        }
        if (!sq_read_later &&
                ggml_cuda_mmb_ffn_act_q8_1_xsplit(*cuda_ctx, x, act_scale, act_softcap, sq)) {
            return 4;
        }
    }
    // WIP STEP 6 bit 11 (2048): when the activation output feeds a dense BF16 GEMM directly, also write
    // its RNE BF16 copy into bf16_src1_cache so the GEMM skips its F32 -> BF16 conversion pass.  The F32
    // output is still written, so every other reader (and the pinned F32 path) sees the same bytes.
    uint16_t * dst16 = nullptr;
    if ((step6 & 2048) != 0 && mm != nullptr && mm->op == GGML_OP_MUL_MAT &&
            mm->src[0] != nullptr && mm->src[0]->type == GGML_TYPE_BF16 &&
            mm->src[1] != nullptr && mm->src[1]->type == GGML_TYPE_F32 &&
            ggml_cuda_bf16_producer_mode() != 0 && ggml_cuda_bf16_src1_cache_on() &&
            sq->view_src == nullptr && ggml_cuda_mul_mat_uses_bf16_src1_cache(*cuda_ctx, mm)) {
        const ggml_tensor * a_root = mm->src[1];
        while (a_root->view_src != nullptr) {
            a_root = a_root->view_src;
        }
        if (a_root == sq && mm->src[1]->data == sq->data) {
            dst16 = (uint16_t *) cuda_ctx->bf16_src1_cache_put(sq, k);
            static const bool census = [] { const char * e = getenv("LLAMA_NEMOCHONK_STEP6_CENSUS"); return e != nullptr && e[0] != '\0' && atoi(e) != 0; }();
            if (census) {
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    GGML_LOG_INFO("NEMOCHONK_STEP6 ffn_act_bf16 k=%lld\n", (long long) k);
                }
            }
        }
    }
    // When the BF16 producer copy is written and the matmul is the only reader of sq, the F32 output has no
    // consumer: skip its store (bit-identical: the BF16 copy is the same RNE rounding of the same xi).
    const bool elide_f32 = dst16 != nullptr && !need_dst && !(sq->flags & GGML_TENSOR_FLAG_OUTPUT);
    if (elide_f32) {
        static const bool census = [] { const char * e = getenv("LLAMA_NEMOCHONK_STEP6_CENSUS"); return e != nullptr && e[0] != '\0' && atoi(e) != 0; }();
        if (census) {
            static int64_t lk = -1;
            if (k != lk) {
                lk = k;
                GGML_LOG_INFO("NEMOCHONK_STEP6 ffn_act_bf16_elide_f32 k=%lld\n", (long long) k);
            }
        }
    }
    ggml_cuda_ffn_act_f32(*cuda_ctx, x, act_scale, act_softcap, sq, dst16, !elide_f32);
    return 4;
}

// NemoChonk GDN tail at one token: CONT(the last-step view of the GDN output) -> SILU(z) -> MUL -> RESHAPE -> RMS_NORM
// -> RESHAPE -> MUL(norm weight) -> decode matmul (wo) as one kernel (unary.cu nc_gdn_tail_q8_1_kernel) that reads the
// view, writes the MUL's F32 output and wo's Q8_1 input; the norm takes the dispatch's 256-thread scalar form, so the
// vec / RDNA2 narrow forms decline.  The kernel runs at the CONT and writes the last MUL early: nothing between them
// runs, so only the inputs it still reads (the view, z, the weight) must not overlap that output.
// GGML_CUDA_NC_GDN_TAIL=0: off.  Returns the extra nodes consumed.
static int ggml_cuda_nc_gdn_tail_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_NC_GDN_TAIL"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * c = cgraph->nodes[i];
    // tokens: 1 at decode, 2..4 at MTP verify (nc_gdn_verify_ok), 5..8 when two sequences verify (ggml_cuda_verify_folds_wide)
    const auto nt_ok = [&](const int64_t n) {
        return nc_gdn_verify_ok(cuda_ctx, n) || (n > 4 && n <= MMVQ_MAX_BATCH_SIZE && nc_gdn_verify_ok(cuda_ctx, 4) &&
                                                 ggml_cuda_verify_folds_wide(ggml_cuda_info().devices[cuda_ctx->device].cc));
    };
    if (!fuse || c->op != GGML_OP_CONT || !cuda_ctx->stream_context().concurrent_events.empty() ||
            c->type != GGML_TYPE_F32 || !nt_ok(c->ne[1]) || c->ne[2] != 1 || c->ne[3] != 1 ||
            !ggml_is_contiguous(c) || ggml_cuda_rms_norm_vec() ||
            !(GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[cuda_ctx->device].cc) ||
              GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[cuda_ctx->device].cc))) {
        return 0;
    }
    const int64_t nt = c->ne[1];
    const ggml_tensor * o = c->src[0];
    if (o == nullptr || o->type != GGML_TYPE_F32 || o->nb[0] != sizeof(float) || o->ne[2] != nt || o->ne[3] != 1 ||
            o->ne[0] % QK8_1 != 0 || o->ne[0] > 256 || o->nb[1] % sizeof(float) != 0 || o->nb[2] % sizeof(float) != 0 ||
            ggml_nelements(o) != ggml_nelements(c) || c->ne[0] != o->ne[0]*o->ne[1]) {
        return 0;
    }
    // the next nodes: UNARY, MUL, RESHAPE, RMS_NORM, RESHAPE, MUL
    const ggml_op want[6] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL };
    int idx[7] = { i, -1, -1, -1, -1, -1, -1 };
    if (i + 6 >= cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < 6; ++k) {
        if (cgraph->nodes[i + 1 + k]->op != want[k]) {
            return 0;
        }
        idx[k + 1] = i + 1 + k;
    }
    const ggml_tensor * un  = cgraph->nodes[idx[1]];
    const ggml_tensor * mul = cgraph->nodes[idx[2]];
    const ggml_tensor * r1  = cgraph->nodes[idx[3]];
    const ggml_tensor * rn  = cgraph->nodes[idx[4]];
    const ggml_tensor * r2  = cgraph->nodes[idx[5]];
    ggml_tensor *       m2  = cgraph->nodes[idx[6]];
    const ggml_tensor * z   = un->src[0];
    const ggml_tensor * w   = m2->src[0] == r2 ? m2->src[1] : m2->src[0];
    const int64_t n   = ggml_nelements(c);   // all tokens
    const int64_t row = c->ne[0];             // one token's row (v * h)
    const auto f32c = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); };
    // z must not be the CONT (or a view of it): the CONT is never written
    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU || !f32c(z) || ggml_nelements(z) != n || z == c || z->view_src == c ||
            !((mul->src[0] == c && mul->src[1] == un) || (mul->src[0] == un && mul->src[1] == c)) || !f32c(mul) ||
            r1->src[0] != mul || rn->src[0] != r1 || rn->ne[0] != o->ne[0] || ggml_nelements(rn) != n || !f32c(rn) ||
            rn->ne[1] != o->ne[1] || rn->ne[2] != nt ||
            r2->src[0] != rn || !(m2->src[0] == r2 || m2->src[1] == r2) || !f32c(w) || ggml_nelements(w) != row ||
            !f32c(m2) || ggml_nelements(m2) != n || w->buffer == nullptr ||
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return 0;
    }
    const int outs[1] = { idx[6] };
    const ggml_op ops[7] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 7, ops, outs, 1)) {
        return 0;
    }
    const ggml_tensor * mm = ggml_cuda_find_mul_q8_1_matmul(cgraph, idx[6], m2, -1,
            (const ggml_cuda_use_counts *) cuda_ctx->use_counts_cur, /*bcast_row=*/true);
    if (mm == nullptr || mm->src[1]->ne[0] != row || mm->src[1]->ne[1] != nt) {
        return 0;
    }
    const int64_t row_len = row;
    const int npad = (int) (GGML_PAD(row_len, MATRIX_ROW_PADDING) / QK8_1 - row_len / QK8_1);
    if (npad > o->ne[1]*((256 - o->ne[0]) / 32)) {
        return 0;
    }
    // the inputs read after the early write (all four dims: o carries the token stride in nb[2])
    const auto range = [](const ggml_tensor * t, uintptr_t & a0, uintptr_t & a1) {
        a0 = (uintptr_t) t->data;
        a1 = a0 + (t->ne[0] - 1)*t->nb[0] + (t->ne[1] - 1)*t->nb[1] + (t->ne[2] - 1)*t->nb[2] + (t->ne[3] - 1)*t->nb[3] +
             t->nb[0];
    };
    uintptr_t d0, d1;
    range(m2, d0, d1);
    for (const ggml_tensor * t : { o, z, w }) {
        uintptr_t a0, a1;
        range(t, a0, a1);
        if (a0 < d1 && d0 < a1) {
            return 0;
        }
    }
    float eps;
    memcpy(&eps, rn->op_params, sizeof(float));
    ggml_cuda_nc_gdn_tail_q8_1(*cuda_ctx, o, z, w, eps, m2, mm);
    return idx[6] - i;
}

// CONT(view) -> UNARY -> MUL -> decode matmul (the qwen4exp attention output gate: the gate half of each Q head):
// the gate -> Q8_1 kernel reads the row-strided view itself, so the CONT launches nothing.  The CONT is an exact
// copy, so the result is bit-identical.  GGML_CUDA_FUSE_CONT_GATE_Q8_1=0: off.  Returns the extra nodes consumed.
static int ggml_cuda_cont_gate_q8_1_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_FUSE_CONT_GATE_Q8_1"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * c = cgraph->nodes[i];
    if (!fuse || c->op != GGML_OP_CONT || c->type != GGML_TYPE_F32 || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * un  = cgraph->nodes[i + 1];
    ggml_tensor * mul = cgraph->nodes[i + 2];
    const ggml_tensor * v = c->src[0];
    if (un->op != GGML_OP_UNARY || un->src[0] != c || ggml_get_unary_op(un) != GGML_UNARY_OP_SIGMOID ||
            !v || v->type != GGML_TYPE_F32 || v->nb[0] != sizeof(float) || !ggml_is_contiguous_1(v) ||
            ggml_nelements(v) != ggml_nelements(c) || !ggml_is_contiguous(c) ||
            !ggml_cuda_can_fuse(cgraph, i + 1, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID })) {
        return 0;
    }
    const ggml_tensor * other = mul->src[0] == un ? mul->src[1] : mul->src[0];
    // a skipped GDN norm is computed only at its own gate node (ggml_cuda_gdn_norm_gate_try_fuse)
    if (!other || other == cuda_ctx->gdn_norm_pending || other->type != GGML_TYPE_F32 || !ggml_is_contiguous(other) ||
            ggml_nelements(other) != ggml_nelements(c) ||
            !ggml_are_same_shape(other, c) ||
            ggml_cuda_use_count(cgraph, c, (const ggml_cuda_use_counts *) cuda_ctx->use_counts_cur) != 1) {
        return 0;
    }
    const ggml_tensor * mm = ggml_cuda_find_mul_q8_1_matmul(cgraph, i + 2, mul, -1,
            (const ggml_cuda_use_counts *) cuda_ctx->use_counts_cur);
    if (mm == nullptr) {
        return 0;
    }
    ggml_cuda_op_unary_mul_q8_1(*cuda_ctx, un, mul, mm, v);
    return cgraph->nodes[i + 3] == mm ? 2 : 3;
}

// GDN output: RMS_NORM(xn) -> MUL(w) at r, r+1, and later UNARY(gate)(z) -> MUL(norm, .) -> decode matmul at s, s+1.
// The gate is SIGMOID (qwen4exp) or SILU (qwen35 / qwen35moe / qwen3next / clover-moe, whose build_norm_gated emits
// ggml_silu): the gate -> Q8_1 kernel is templated on the op either way, so the same matcher serves both.
// GGML_CUDA_FUSE_GDN_NORM_GATE_SILU=0 keeps it to SIGMOID -- the A/B arm, since the SILU models are the firing ones.
// Returns r when the gate -> Q8_1 kernel at s can compute the norm itself (same decision at both nodes), -1 otherwise.
static bool ggml_cuda_gdn_norm_gate_silu_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_NORM_GATE_SILU"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS=1: the decisions below are counted at the gate node (the fused ones, and the
// SILU ones the switch declined) and logged by the context destructor.  Off by default, so a passing run pays nothing
// for the counted walk and a census is its own arm.
static bool ggml_cuda_gdn_norm_gate_census_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// The gate ops the fusion takes: SIGMOID always, SILU only while GGML_CUDA_FUSE_GDN_NORM_GATE_SILU is on.
static bool ggml_cuda_gdn_norm_gate_op(const ggml_tensor * un, bool silu) {
    return un != nullptr && un->op == GGML_OP_UNARY &&
        (ggml_get_unary_op(un) == GGML_UNARY_OP_SIGMOID || (silu && ggml_get_unary_op(un) == GGML_UNARY_OP_SILU));
}

// The gate operand z of the GDN norm + gate kernel: contiguous, or (the merged qkvz form at a verify width) 128-wide heads
// back to back inside each token with any token stride -- the z rows of a [q k v z] projection row per token.  The
// kernel reads z at token * nb[2] + head * 128 + col, which for one token is the contiguous address.
// GGML_CUDA_GDN_NORM_GATE_ZSTRIDE=0: contiguous z only (the decode-only form before).
// z = un->src[0]; the strided form is measured only for Qwen4's SIGMOID gate
static bool ggml_cuda_gdn_norm_gate_z_ok(const ggml_tensor * un) {
    static const bool zstride = [] { const char * e = getenv("GGML_CUDA_GDN_NORM_GATE_ZSTRIDE"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * z = un->src[0];
    const ggml_type ty = un->type;
    const size_t sz = ggml_type_size(ty);
    if (z == nullptr || (ty != GGML_TYPE_F32 && ty != GGML_TYPE_BF16) || z->type != ty) {
        return false;
    }
    if (ggml_is_contiguous(z)) {
        return true;
    }
    return zstride && ggml_get_unary_op(un) == GGML_UNARY_OP_SIGMOID && z->ne[0] == 128 && z->nb[0] == sz &&
           z->nb[1] == 128*sz && z->ne[3] == 1 && z->nb[2] % sz == 0 &&
           z->nb[2] >= (size_t) z->ne[1]*z->nb[1];
}

// ggml_cuda_can_fuse's UNARY + MUL rule for the norm + gate kernel, whose gate operand may be the strided z above (the
// elementwise unary-mul kernel that rule is written for needs ggml_is_contiguous_1(z); this kernel reads z per row).
static bool ggml_cuda_gdn_norm_gate_strided_ok(const ggml_cgraph * cgraph, int s) {
    const ggml_tensor * un  = cgraph->nodes[s];
    const ggml_tensor * mul = cgraph->nodes[s + 1];
    const ggml_tensor * other = mul->src[0] == un ? mul->src[1] : mul->src[0];
    return ggml_can_fuse(cgraph, s, { GGML_OP_UNARY, GGML_OP_MUL }) &&
           (un->type == GGML_TYPE_F32 || un->type == GGML_TYPE_BF16) && mul->type == un->type &&
           other->type == GGML_TYPE_F32 && ggml_is_contiguous_1(other) && ggml_are_same_shape(other, un) &&
           ggml_cuda_gdn_norm_gate_z_ok(un);
}

static int ggml_cuda_gdn_norm_gate_match(const ggml_cgraph * cgraph, int s, bool silu, const ggml_cuda_use_counts * uc) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_NORM_GATE"); return e == nullptr || atoi(e) != 0; }();
    if (!fuse || s < 2 || s + 1 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * un  = cgraph->nodes[s];
    const ggml_tensor * mul = cgraph->nodes[s + 1];
    if (!ggml_cuda_gdn_norm_gate_op(un, silu) ||
            (un->type != GGML_TYPE_F32 && un->type != GGML_TYPE_BF16) || mul->type != un->type ||
            mul->op != GGML_OP_MUL || (mul->src[0] != un && mul->src[1] != un) ||
            !(ggml_cuda_can_fuse(cgraph, s, { GGML_OP_UNARY, GGML_OP_MUL }, { ggml_get_unary_op(un) }) ||
              ggml_cuda_gdn_norm_gate_strided_ok(cgraph, s))) {
        return -1;
    }
    const ggml_tensor * nm = mul->src[0] == un ? mul->src[1] : mul->src[0];
    if (nm == nullptr || nm->type != GGML_TYPE_F32) {
        return -1;
    }
    int m = -1;
    for (int j = s - 1; j >= 1 && j >= s - 32; --j) {
        if (cgraph->nodes[j] == nm) { m = j; break; }
    }
    if (m < 1) {
        return -1;
    }
    const ggml_tensor * rn = cgraph->nodes[m - 1];
    const ggml_tensor * w  = nm->src[1];
    const ggml_tensor * xn = rn->src[0];
    const ggml_tensor * z  = un->src[0];
    if (nm->op != GGML_OP_MUL || rn->op != GGML_OP_RMS_NORM || nm->src[0] != rn || rn->type != GGML_TYPE_F32 ||
            nm->type != GGML_TYPE_F32 || !w || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != 128 ||
            ggml_nelements(w) != 128 || !xn || xn->type != GGML_TYPE_F32 || xn->ne[0] != 128 || xn->nb[0] != sizeof(float) ||
            xn->ne[3] != 1 || !ggml_are_same_shape(rn, nm) || !ggml_are_same_shape(nm, z) || !ggml_is_contiguous(nm) ||
            !ggml_cuda_gdn_norm_gate_z_ok(un) || ggml_nelements(mul) % 256 != 0 || ggml_nelements(mul) != ggml_nelements(z)) {
        return -1;
    }
    // nothing between the norm and the gate writes over its input or weight
    const uintptr_t xlo = (uintptr_t) xn->data;
    const uintptr_t xhi = xlo + (size_t) (xn->ne[1] - 1)*xn->nb[1] + (size_t) (xn->ne[2] - 1)*xn->nb[2] + 128*sizeof(float);
    for (int j = m + 1; j < s; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE ||
                t->op == GGML_OP_NONE || !t->data) {
            continue;
        }
        const uintptr_t lo = (uintptr_t) t->data, hi = lo + ggml_nbytes(t);
        if ((lo < xhi && xlo < hi) || (lo < (uintptr_t) w->data + 128*sizeof(float) && (uintptr_t) w->data < hi)) {
            return -1;
        }
    }
    // The norm, its MUL and the gate MUL each need a reader count (ggml_cuda_use_count: a lookup in the per-graph
    // index, which fills every tensor's count in one pass, TODO #379 -- it used to be one graph walk per count).
    const ggml_tensor * const counted[3] = { rn, nm, mul };
    int uses[3];
    ggml_cuda_count_uses3(cgraph, counted, uses, uc);
    if (uses[0] != 1 || uses[1] != 1) {
        return -1;
    }
    if (ggml_cuda_find_mul_q8_1_matmul(cgraph, s + 1, mul, uses[2], uc) == nullptr) {
        return -1;
    }
    return m - 1;
}

// The GDN output gated norm produced by the GDN decode launch itself (the last CTA of each head, gated_delta_net.cu)
// instead of by the gate -> Q8_1 kernel's own launch: at the GATED_DELTA_NET node, arm the request when this GDN's output
// feeds the norm + SIGMOID gate the gate kernel would take (the same match), the gate operand is computed already (the
// merged qkvz form) and the attn view is this GDN's [128, H, T] rows.  The launch takes it or not (ggml_cuda_gdn_ng_take);
// when taken, the norm and the gate nodes are skipped here (the ssm_out matmul finds its Q8_1 written).  Any other path
// computes everything as before.  GGML_CUDA_FUSE_GDN_NG=0: off.
static void ggml_cuda_gdn_ng_arm(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_NG"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * gdn = cgraph->nodes[i];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }
    cuda_ctx->gdn_ng_req = {};
    if (!on || gdn->src[2] == nullptr) {
        return;
    }
    const int64_t S_v = gdn->src[2]->ne[0];
    const int64_t H   = gdn->src[2]->ne[1];
    // At an MTP verify width the rs_replay pending-row stores (views, reshapes and CPYs into cache leaves, which the
    // GDN launch itself performs) sit between the GDN and its norm: past the first 8 nodes the scan only steps over
    // those, up to 32 nodes (RDNA3_0 and RDNA4, where the replay launch with the finisher at T > 1 was measured, and only in
    // a graph with the merged gate / beta form, ctx.gdn_merged_gb; the gate operand and the norm weight must not be what a
    // store writes).  GGML_CUDA_GDN_NG_REPLAY=0: the first 8 nodes only, as
    // before.
    static const bool replay_scan_env = [] { const char * e = getenv("GGML_CUDA_GDN_NG_REPLAY"); return e == nullptr || atoi(e) != 0; }();
    const int  replay_cc   = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool replay_scan = replay_scan_env && cuda_ctx->gdn_merged_gb && (GGML_CUDA_CC_IS_RDNA3_0(replay_cc) || GGML_CUDA_CC_IS_RDNA4(replay_cc));
    int  rn_idx = -1;
    bool stores = true;   // every node after the GDN so far is a view-like op or a CPY into a cache leaf
    const ggml_tensor * store_roots[32];
    int n_store_roots = 0;
    for (int j = i + 1; j < cgraph->n_nodes && j <= (replay_scan ? i + 32 : i + 8); ++j) {
        const ggml_tensor * t  = cgraph->nodes[j];
        const ggml_tensor * xn = t->src[0];
        if (t->op == GGML_OP_RMS_NORM && xn != nullptr && xn->view_src == gdn && xn->view_offs == 0 &&
                xn->ne[0] == 128 && xn->ne[1] == H && xn->nb[1] == 128*sizeof(float) && xn->nb[2] == (size_t) (128*H)*sizeof(float)) {
            if (j <= i + 8 || stores) {
                rn_idx = j;
            }
            break;
        }
        if (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE &&
                t->op != GGML_OP_NONE) {
            const ggml_tensor * dr = t->op == GGML_OP_CPY ? t->src[1] : nullptr;
            while (dr != nullptr && dr->view_src != nullptr) {
                dr = dr->view_src;
            }
            stores = stores && dr != nullptr && dr->op == GGML_OP_NONE && !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
            if (stores && j > i + 8) {
                store_roots[n_store_roots++] = dr;
            }
        }
        if (!stores && j >= i + 8) {
            break;
        }
    }
    if (S_v != 128 || rn_idx < 0) {
        return;
    }
    for (int s = rn_idx + 2; s < cgraph->n_nodes && s <= rn_idx + 32; ++s) {
        const ggml_tensor * un = cgraph->nodes[s];
        if (un->op != GGML_OP_UNARY || ggml_get_unary_op(un) != GGML_UNARY_OP_SIGMOID) {
            continue;
        }
        if (ggml_cuda_gdn_norm_gate_match(cgraph, s, false, (const ggml_cuda_use_counts *) cuda_ctx->use_counts_cur) != rn_idx) {
            return;
        }
        // the gate operand must be computed before this GDN launch (a leaf, or a node ahead of it)
        const ggml_tensor * z = un->src[0];
        const ggml_tensor * zr = z;
        while (zr->view_src != nullptr) {
            zr = zr->view_src;
        }
        if (zr->op != GGML_OP_NONE) {
            bool before = false;
            for (int j = i - 1; j >= 0 && !before; --j) {
                before = cgraph->nodes[j] == zr;
            }
            if (!before) {
                return;
            }
        }
        const ggml_tensor * rn  = cgraph->nodes[rn_idx];
        const ggml_tensor * nm  = cgraph->nodes[rn_idx + 1];
        const ggml_tensor * mul = cgraph->nodes[s + 1];
        const bool direct = s + 2 < cgraph->n_nodes && cgraph->nodes[s + 2]->op == GGML_OP_MUL_MAT;
        const ggml_tensor * mm = direct ? cgraph->nodes[s + 2] : (s + 3 < cgraph->n_nodes ? cgraph->nodes[s + 3] : nullptr);
        if (nm->src[0] != rn || mm == nullptr || mm->op != GGML_OP_MUL_MAT ||
                (!direct && (cgraph->nodes[s + 2]->op != GGML_OP_RESHAPE || cgraph->nodes[s + 2]->src[0] != mul)) ||
                z->type != GGML_TYPE_F32 || z->nb[0] != sizeof(float) || z->ne[0] != 128 || z->ne[1] != H) {
            return;
        }
        // a store the scan stepped over (past the first 8 nodes) must not write the gate operand or the norm weight:
        // the plain norm reads them after it, the finisher before
        {
            const ggml_tensor * wr = nm->src[1];
            while (wr != nullptr && wr->view_src != nullptr) {
                wr = wr->view_src;
            }
            for (int k = 0; k < n_store_roots; ++k) {
                if (store_roots[k] == zr || store_roots[k] == wr) {
                    return;
                }
            }
        }
        ggml_cuda_gdn_ng_request req;
        req.gdn = gdn;
        req.rn  = rn;
        req.z   = z;
        req.w   = nm->src[1];
        req.mm  = mm;
        memcpy(&req.eps, rn->op_params, sizeof(float));
        req.gate_at   = s;
        req.gate_skip = direct ? 1 : 2;
        cuda_ctx->gdn_ng_req = req;
        return;
    }
}

// The nodes of a norm the GDN launch produced: the RMS_NORM with its MUL, and the gate UNARY with its MUL (+ reshape).
static int ggml_cuda_gdn_ng_skip(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if (cuda_ctx->gdn_ng_rn != nullptr && cgraph->nodes[i] == cuda_ctx->gdn_ng_rn) {
        cuda_ctx->gdn_ng_rn = nullptr;
        return 1;
    }
    if (cuda_ctx->gdn_ng_gate_at == i && cuda_ctx->gdn_ng_rn == nullptr) {
        cuda_ctx->gdn_ng_gate_at = -1;
        return cuda_ctx->gdn_ng_gate_skip;
    }
    return 0;
}

// At the RMS_NORM: skip RMS_NORM + MUL when the gate kernel below will compute them.  GGML_CUDA_FUSE_GDN_NORM_GATE=0: off.
static int ggml_cuda_gdn_norm_gate_skip(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * rn = cgraph->nodes[i];
    if (rn->op != GGML_OP_RMS_NORM || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const bool silu = ggml_cuda_gdn_norm_gate_silu_on();
    for (int s = i + 2; s < cgraph->n_nodes && s <= i + 32; ++s) {
        const ggml_tensor * t = cgraph->nodes[s];
        if (ggml_cuda_gdn_norm_gate_op(t, silu) && ggml_cuda_gdn_norm_gate_match(cgraph, s, silu,
                (const ggml_cuda_use_counts *) cuda_ctx->use_counts_cur) == i) {
            if (cuda_ctx->gdn_norm_pending != nullptr) {
                GGML_ABORT("GDN norm %s was skipped but never computed", cuda_ctx->gdn_norm_pending->name);
            }
            cuda_ctx->gdn_norm_pending = cgraph->nodes[i + 1];
            cuda_ctx->gdn_norm_gate_at = s;
            return 1;
        }
    }
    return 0;
}

// At the gate: the skipped norm computed by the gate -> Q8_1 kernel.  Returns the extra nodes consumed.
// The skip already matched this gate to the pending norm on this graph (ggml_cuda_gdn_norm_gate_skip records the gate
// node), so the decision is taken from there instead of being matched again: the match walks the whole graph for its
// reader counts, and repeating it at every gate cost a decode step one graph walk per GDN layer per count whenever the
// node loop runs (no graph replay).  It is the same decision -- the pending norm has one reader, the gate's MUL, so
// no other node can match it -- and the same kernel, norm (the MUL's RMS_NORM source) and matmul.
static int ggml_cuda_gdn_norm_gate_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int s) {
    const ggml_tensor * un = cgraph->nodes[s];
    if (cuda_ctx->gdn_norm_pending == nullptr || un->op != GGML_OP_UNARY || s != cuda_ctx->gdn_norm_gate_at) {
        return 0;
    }
    const ggml_tensor * rn  = cuda_ctx->gdn_norm_pending->src[0];
    ggml_tensor *       mul = cgraph->nodes[s + 1];
    // The matmul the skip's match accepted (ggml_cuda_find_mul_q8_1_matmul): the next node, or the one after the
    // MUL's no-op reshape.  Derived and asserted BEFORE the pending state is cleared, and bounds-checked: the peek
    // must never read past the graph, and a mismatch must trip the assert rather than fuse a wrong matmul.
    const int  n      = cgraph->n_nodes;
    const bool direct = s + 2 < n && cgraph->nodes[s + 2]->op == GGML_OP_MUL_MAT;
    const ggml_tensor * mm = direct ? cgraph->nodes[s + 2] : (s + 3 < n ? cgraph->nodes[s + 3] : nullptr);
    GGML_ASSERT(mm != nullptr && mm->op == GGML_OP_MUL_MAT && rn->op == GGML_OP_RMS_NORM &&
                (direct || (s + 2 < n && cgraph->nodes[s + 2]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[s + 2]->src[0] == mul)));
    cuda_ctx->gdn_norm_pending = nullptr;
    cuda_ctx->gdn_norm_gate_at = -1;
    cuda_ctx->gdn_norm_gate_census[ggml_get_unary_op(un) == GGML_UNARY_OP_SILU ? 1 : 0]++;
    ggml_cuda_op_unary_mul_q8_1(*cuda_ctx, cgraph->nodes[s], mul, mm, nullptr, rn);
    return cgraph->nodes[s + 2] == mm ? 1 : 2;
}

// BF16 gate-first node order (llm_graph_bf16_first puts the BF16 gate operand first, so the gate UNARY precedes
// the norm pair in graph order):
//   UNARY(gate) ... VIEW ... RMS_NORM -> MUL(w) -> MUL(gate, norm) -> [RESHAPE] -> MUL_MAT
// The gate -> Q8_1 kernel at the UNARY computes the norm itself (the F32 GDN output norm, weight F32, BF16 gate and
// BF16 product roundings), writes the matmul's Q8_1 rows, and the UNARY, the norm pair and the MUL are skipped.
static int ggml_cuda_gdn_norm_gate_bf16_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int s) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_NORM_GATE"); return e == nullptr || atoi(e) != 0; }();
    const bool silu = ggml_cuda_gdn_norm_gate_silu_on();
    if (!fuse || cuda_ctx->gdn_norm_pending != nullptr || s < 0 || s + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * un = cgraph->nodes[s];
    if (!ggml_cuda_gdn_norm_gate_op(un, silu) || un->type != GGML_TYPE_BF16) {
        return 0;
    }
    const ggml_tensor * z = un->src[0];
    if (!ggml_cuda_gdn_norm_gate_z_ok(un)) {
        return 0;
    }
    int mul_idx = -1;
    const ggml_tensor * mul = nullptr, *nm = nullptr, *rn = nullptr, *xn = nullptr, *w = nullptr;
    for (int j = s + 1; j < cgraph->n_nodes && j <= s + 16; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_MUL || t->type != GGML_TYPE_BF16 || (t->src[0] != un && t->src[1] != un)) {
            continue;
        }
        const ggml_tensor * o = t->src[0] == un ? t->src[1] : t->src[0];
        if (o == nullptr || o->type != GGML_TYPE_F32 || o->op != GGML_OP_MUL || o->src[0] == nullptr || o->src[1] == nullptr) {
            continue;
        }
        const ggml_tensor * r  = o->src[0];
        const ggml_tensor * ww = o->src[1];
        if (r->op != GGML_OP_RMS_NORM || r->type != GGML_TYPE_F32 || ww->type != GGML_TYPE_F32) {
            continue;
        }
        mul = t; mul_idx = j; nm = o; rn = r; w = ww; xn = r->src[0];
        break;
    }
    if (mul == nullptr || xn == nullptr || xn->type != GGML_TYPE_F32 || xn->ne[0] != 128 || xn->nb[0] != sizeof(float) ||
            xn->ne[3] != 1 || w == nullptr || !ggml_is_contiguous(w) || w->ne[0] != 128 || ggml_nelements(w) != 128 ||
            !ggml_are_same_shape(rn, nm) || !ggml_are_same_shape(nm, z) || !ggml_are_same_shape(nm, un) ||
            !ggml_is_contiguous(nm) || !ggml_is_contiguous(mul) || ggml_nelements(mul) % 256 != 0 ||
            ggml_nelements(mul) != ggml_nelements(z)) {
        return 0;
    }
    bool seen_rn = false, seen_nm = false;
    for (int j = s + 1; j < mul_idx; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t == rn) { seen_rn = true; continue; }
        if (t == nm) { seen_nm = true; continue; }
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE ||
                t->op == GGML_OP_NONE) {
            continue;
        }
        return 0;
    }
    if (!seen_rn || !seen_nm) {
        return 0;
    }
    const ggml_cuda_use_counts * uc = (const ggml_cuda_use_counts *) cuda_ctx->use_counts_cur;
    if (ggml_cuda_use_count(cgraph, un, uc) != 1 || ggml_cuda_use_count(cgraph, rn, uc) != 1 || ggml_cuda_use_count(cgraph, nm, uc) != 1) {
        return 0;
    }
    ggml_tensor * mul_nc = const_cast<ggml_tensor *>(mul);
    const ggml_tensor * mm = ggml_cuda_find_mul_q8_1_matmul(cgraph, mul_idx, mul,
            ggml_cuda_use_count(cgraph, mul, uc), uc);
    if (mm == nullptr) {
        return 0;
    }
    ggml_cuda_op_unary_mul_q8_1(*cuda_ctx, cgraph->nodes[s], mul_nc, mm, nullptr, rn);
    return mul_idx - s;
}

// BF16 mixed attention-output gate (qwen4exp / qwen35): the gate UNARY produced gate_sigmoid (BF16, by its own node
// because the gate view can alias the attention output's buffer), then MUL(BF16 gate_sigmoid, F32 attention output) ->
// BF16, then RESHAPE + wo matmul (quantized).  This launches at the MUL, writes the wo matmul's Q8_1 rows from the
// BF16-rounded product and skips the MUL and its RESHAPE.  GGML_CUDA_FUSE_CONT_GATE_Q8_1=0: off.
static bool ggml_cuda_attn_gate_bf16_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_CONT_GATE_Q8_1"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

static int ggml_cuda_attn_gate_bf16_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_attn_gate_bf16_on()) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[i];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_BF16 || i + 2 >= cgraph->n_nodes ||
            cgraph->nodes[i + 1]->op != GGML_OP_RESHAPE || cgraph->nodes[i + 1]->src[0] != mul) {
        return 0;
    }
    const ggml_tensor * un = nullptr, *other = nullptr;
    for (int k = 0; k < 2; ++k) {
        const ggml_tensor * t = mul->src[k];
        if (t != nullptr && t->op == GGML_OP_UNARY && t->type == GGML_TYPE_BF16) {
            un = t; other = mul->src[1 - k];
            break;
        }
    }
    if (un == nullptr || other == nullptr || other->type != GGML_TYPE_F32 || !ggml_is_contiguous(other) ||
            !ggml_is_contiguous(mul) || !ggml_are_same_shape(other, un) || !ggml_is_contiguous(un) ||
            un->nb[0] != sizeof(nv_bfloat16)) {
        return 0;
    }
    const enum ggml_unary_op uop = ggml_get_unary_op(un);
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SOFTPLUS) {
        return 0;
    }
    const ggml_cuda_use_counts * uc = (const ggml_cuda_use_counts *) cuda_ctx->use_counts_cur;
    if (ggml_cuda_use_count(cgraph, un, uc) != 1) {
        return 0;
    }
    const ggml_tensor * mm = ggml_cuda_find_mul_q8_1_matmul(cgraph, i, mul,
            ggml_cuda_use_count(cgraph, mul, uc), uc);
    if (mm == nullptr || cgraph->nodes[i + 2] != mm) {
        return 0;
    }
    ggml_cuda_op_unary_mul_q8_1(*cuda_ctx, const_cast<ggml_tensor *>(un), const_cast<ggml_tensor *>(mul), mm, nullptr, nullptr);
    return 1;
}

// Census only (GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS=1 with the switch off): the SILU gate the widened matcher WOULD
// have taken, counted at the same node as the fused ones so the OFF arm is symmetric and provably not vacuous.  Inert
// unless the census is on, so a passing run never pays for the extra match.
static void ggml_cuda_gdn_norm_gate_census_decline(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int s) {
    if (!ggml_cuda_gdn_norm_gate_census_on() || ggml_cuda_gdn_norm_gate_silu_on() || cuda_ctx->gdn_norm_pending != nullptr) {
        return;
    }
    const ggml_tensor * un = cgraph->nodes[s];
    if (un->op == GGML_OP_UNARY && ggml_get_unary_op(un) == GGML_UNARY_OP_SILU &&
            ggml_cuda_gdn_norm_gate_match(cgraph, s, true, (const ggml_cuda_use_counts *) cuda_ctx->use_counts_cur) >= 0) {
        cuda_ctx->gdn_norm_gate_census[2]++;
    }
}

struct ggml_cuda_topk_moe_match {
    ggml_cuda_topk_moe_args args;
    const ggml_tensor *     logits;
    ggml_tensor *           weights;
    ggml_tensor *           ids;
    const ggml_tensor *     bias;
    const ggml_tensor *     denom;  // CLAMP, or SCALE(sum + bias) -- upstream 51ab45e3c
    const ggml_tensor *     scale;
};

// upstream 0447d8f3f: the label names the topk-moe variant so a change in its options moves the count
static std::string ggml_cuda_topk_moe_label(const ggml_cuda_topk_moe_args & args) {
    std::string label = "TOPK_MOE";
    if (args.delayed_softmax) {
        label += "_DELAYED_SOFTMAX";
    } else if (args.sigmoid) {
        label += "_SIGMOID";
    } else if (args.sqrt_softplus) {
        label += "_SQRT_SOFTPLUS";
    } else {
        label += "_SOFTMAX";
    }
    if (args.prob_bias) {
        label += "_BIAS";
    }
    if (args.norm) {
        label += args.norm_bias ? "_NORM_BIAS" : "_NORM_CLAMP";
    }
    if (args.n_groups > 0) {
        label += "_GROUPS";
    }
    if (args.scale) {
        label += "_SCALE";
    }
    return label;
}

// The topk-moe chain starting at node i: the number of nodes it covers (0: no fusion) and its tensors.
static int ggml_cuda_topk_moe_match_at(const ggml_cgraph * cgraph, int i, ggml_cuda_topk_moe_match & m) {
    if (cgraph->nodes[i]->op != GGML_OP_UNARY && cgraph->nodes[i]->op != GGML_OP_SOFT_MAX &&
            cgraph->nodes[i]->op != GGML_OP_ARGSORT) {
        return 0;
    }
    ggml_cuda_topk_moe_args args;
    const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
    std::vector<ggml_op>    ops;
    ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

    if (can_fuse) {
        const ggml_tensor * logits  = cgraph->nodes[i]->src[0];
        ggml_tensor *       weights = nullptr;
        ggml_tensor *       ids     = nullptr;
        const ggml_tensor * bias    = nullptr;
        const ggml_tensor * denom   = nullptr;
        const ggml_tensor * scale   = nullptr;

        // one block reads all logits before it writes, so logits may alias the out nodes
        const ggml_tensor * logits_may_alias = ggml_nrows(cgraph->nodes[i]) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

        if (!args.delayed_softmax) {
            int out_nodes[2];  // nodes which can't be elided

            if (args.sigmoid) {
                ops.insert(ops.end(), { GGML_OP_UNARY });
            } else if (args.sqrt_softplus) {
                ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
            } else {
                ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
            }
            ops.push_back(GGML_OP_RESHAPE);
            if (args.prob_bias) {
                ops.push_back(GGML_OP_ADD);
                bias = cgraph->nodes[i + ops.size() - 1]->src[1];
            }
            if (args.n_groups > 0) {
                for (const auto & p : topk_moe_group_pattern) {
                    ops.push_back(p.op);
                }
            }
            ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
            out_nodes[0] = i + ops.size() - 2;
            ids = cgraph->nodes[out_nodes[0]];

            if (args.norm) {
                ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                        args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                denom = cgraph->nodes[i + ops.size() - 3];
            }
            if (args.scale) {
                ops.insert(ops.end(), { GGML_OP_SCALE });
                scale = cgraph->nodes[i + ops.size() - 1];
            }

            weights      = cgraph->nodes[i + ops.size() - 1];
            out_nodes[1] = i + ops.size() - 1;

            if (!ggml_cuda_topk_moe_fusion_disabled() &&
                    ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                    ggml_cuda_should_use_topk_moe(cgraph->nodes[i], logits, weights, ids) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                m = { args, logits, weights, ids, bias, denom, scale };
                return (int) ops.size();
            }
        } else if (!args.norm && !args.prob_bias) {
            //special case gpt-oss, no norm, no bias.
            ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
            weights                     = cgraph->nodes[i + 5];
            ids                         = cgraph->nodes[i + 1];
            const ggml_tensor * softmax = cgraph->nodes[i + 4];

            int out_nodes[2] = { i + 1, i + 5 };
            if (!ggml_cuda_topk_moe_fusion_disabled() &&
                    ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                    ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                m = { args, logits, weights, ids, bias, denom, scale };
                return (int) ops.size();
            }
        }
    }
    return 0;
}

// NVFP4 weight-scale matchers, used by the upstream arms in the fallback dispatcher below (the delivery's
// dispatcher keeps its own lambdas with the same bodies).
static const ggml_tensor * ggml_cuda_get_mul_mat_scale(const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    const bool scale_lhs_mm = scale_node->src[0] == mm_node;
    const bool scale_rhs_mm = scale_node->src[1] == mm_node;
    if (!scale_lhs_mm && !scale_rhs_mm) {
        return nullptr;
    }
    const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
    if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }
    return scale;
}

static const ggml_tensor * ggml_cuda_get_mul_mat_id_scale(const ggml_tensor * reshape, const ggml_tensor * repeat,
        const ggml_tensor * getrows, const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
        return nullptr;
    }
    if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
            (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
        return nullptr;
    }
    const ggml_tensor * scale = reshape->src[0];
    if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }
    return scale;
}

// TQ1_0 / TQ2_0 weights, one src1 column (tq.cu's vec kernel): gate + up + SWIGLU as one launch that writes the GLU,
// a matmul and the ADD of its result (the residual) as one launch that writes the ADD, or two or three matmuls over the
// same src1 (e.g. the K and V projections) as one launch.  Every row keeps its own
// unchanged dot product, and the GLU is computed as the GLU kernel does, so the results are those of the separate ops.
// Returns the index offset of the last fused node.  GGML_CUDA_TQ_FUSE=0: off.
static int ggml_cuda_tq_try_fuse(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_TQ_FUSE"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * node = cgraph->nodes[i];
    // The paired/tripled TQ matmuls share src1 and may be on different concurrent branch streams.
    if (!on || !ctx->stream_context().concurrent_events.empty() || node->op != GGML_OP_MUL_MAT ||
            !ggml_cuda_mul_mat_tq_vec_ok(node)) {
        return 0;
    }
    const auto same = [&](const ggml_tensor * t) {
        return t->op == GGML_OP_MUL_MAT && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && t->src[1] == node->src[1] &&
               t->src[0]->type == node->src[0]->type && t->src[0]->ne[0] == node->src[0]->ne[0] &&
               ggml_cuda_mul_mat_tq_vec_ok(t) && ggml_is_matrix(t->src[0]) && ggml_is_vector(t) && ggml_is_contiguous(t);
    };
    if (!same(node)) {
        return 0;
    }
    if (i + 2 < cgraph->n_nodes) {
        const ggml_tensor * mm1 = cgraph->nodes[i + 1];
        ggml_tensor       * glu = cgraph->nodes[i + 2];
        const ggml_op ops[3]    = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
        const int     out[1]    = { i + 2 };
        if (glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && !ggml_get_op_params_i32(glu, 1) &&
                glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && same(mm1) &&
                ((glu->src[0] == node && glu->src[1] == mm1) || (glu->src[0] == mm1 && glu->src[1] == node)) &&
                ggml_are_same_shape(node->src[0], mm1->src[0]) && ggml_are_same_shape(glu, node) &&
                ggml_can_fuse_subgraph(cgraph, i, 3, ops, out, 1) && ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out, 1)) {
            const ggml_tensor * mm[2] = { glu->src[0], glu->src[1] }; // gate, up
            ggml_cuda_mul_mat_tq_vec(*ctx, mm, 2, glu, nullptr);
            return 2;
        }
    }

    // matmul + ADD (the residual): the sum is written by the matmul's threads, element by element, so the ADD may write in
    // place over its other operand, but not over the matmul's src1, which other thread blocks may still be reading
    if (i + 1 < cgraph->n_nodes) {
        ggml_tensor   * add    = cgraph->nodes[i + 1];
        const ggml_op   ops[2] = { GGML_OP_MUL_MAT, GGML_OP_ADD };
        const int       out[1] = { i + 1 };
        const ggml_tensor * res = add->src[0] == node ? add->src[1] : add->src[0];
        const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
            const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a), b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
            return a0 < b1 && b0 < a1;
        };
        if (add->op == GGML_OP_ADD && (add->src[0] == node || add->src[1] == node) && res != node &&
                add->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 && ggml_are_same_shape(add, node) &&
                ggml_are_same_shape(res, add) && ggml_is_contiguous(add) && ggml_is_contiguous(res) &&
                ggml_can_fuse_subgraph(cgraph, i, 2, ops, out, 1) && !overlap(add, node->src[1]) && !overlap(res, node->src[1]) &&
                (!overlap(add, res) || add->data == res->data)) {
            const ggml_tensor * mm[1] = { node };
            ggml_cuda_mul_mat_tq_vec(*ctx, mm, 1, nullptr, add);
            return 1;
        }
    }

    const ggml_tensor * mm[3] = { node, nullptr, nullptr };
    int n    = 1;
    int last = i;
    for (int j = i + 1; j < std::min(cgraph->n_nodes, i + 8) && n < 3; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (!same(t)) {
            break;
        }
        mm[n++] = t;
        last    = j;
    }
    if (n < 2) {
        return 0;
    }
    ggml_cuda_mul_mat_tq_vec(*ctx, mm, n, nullptr, nullptr);
    return last - i;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
// GGML_CUDA_FUSE_TRACE=1 (presence-only): one line per process per (row_len, n_tok) when the l2_clip -> K/V row-write
// fusion fires.  It removes two SET_ROWS launches per layer, so the census is the non-vacuity proof of an arm that
// otherwise has to be read with a profiler (TESTING: a text arm cannot see it -- the fusion is bit-identical).
static void l2_clip_kv_trace(int64_t row_len, int64_t n_tok) {
    static const bool on = getenv("GGML_CUDA_FUSE_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::map<std::string, int> seen;
    const std::string k = std::to_string((long long) row_len) + "/" + std::to_string((long long) n_tok);
    if (seen.emplace(k, 1).second) {
        GGML_LOG_WARN("FUSE_TRACE L2_CLIP_KV row_len=%lld n_tok=%lld (2 SET_ROWS folded per layer)\n",
                (long long) row_len, (long long) n_tok);
    }
}

static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // Its K/V cache-row fold can straddle two concurrent branch streams (GGML_CUDA_GRAPH_OPT=1).
    if (!cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }


        // the K cache row write and the V row write after it: VIEW(dst), [RESHAPE(cache)], SET_ROWS, VIEW(v), [RESHAPE(cache)], SET_ROWS
        // (Inkling 2 attention). The kernel writes both F16 rows with k_set_rows' cast. GGML_CUDA_L2_CLIP_KV=0: off.
        static const bool kv_on = [] { const char * e = getenv("GGML_CUDA_L2_CLIP_KV"); return e == nullptr || atoi(e) != 0; }();
        if (kv_on && !has_w && !has_f && dst->ne[3] == 1 && dst->ne[2] <= UINT16_MAX) {
            const int64_t row_len = dst->ne[0]*dst->ne[1];
            const int64_t n_tok   = dst->ne[2];
            // a row write at j: returns the node count (2 or 3 with the RESHAPE of a multi-stream cache) or 0
            const auto row_write = [&](const int j, const ggml_tensor *& view, const ggml_tensor *& sr) -> int {
                if (j + 1 >= cgraph->n_nodes) {
                    return 0;
                }
                view = cgraph->nodes[j];
                int k = j + 1;
                const ggml_tensor * rs = nullptr;
                if (cgraph->nodes[k]->op == GGML_OP_RESHAPE && cgraph->nodes[k]->src[0] != nullptr && cgraph->nodes[k]->src[0]->op == GGML_OP_NONE) {
                    rs = cgraph->nodes[k];
                    ++k;
                    if (k >= cgraph->n_nodes) {
                        return 0;
                    }
                }
                sr = cgraph->nodes[k];
                if (rs != nullptr && sr->src[2] != rs) {
                    return 0;
                }
                const ggml_tensor * idx = sr->src[1];
                const bool ok = view->op == GGML_OP_VIEW && view->type == GGML_TYPE_F32 && ggml_is_contiguous(view) &&
                    view->ne[0] == row_len && view->ne[1] == n_tok && view->ne[2] == 1 && view->ne[3] == 1 &&
                    ggml_node_get_use_count(cgraph, j) == 1 && (view->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    sr->op == GGML_OP_SET_ROWS && sr->src[0] == view && sr->type == GGML_TYPE_F16 && sr->nb[0] == sizeof(half) &&
                    sr->ne[0] == row_len && sr->ne[2] == 1 && sr->ne[3] == 1 && (sr->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    idx != nullptr && idx->type == GGML_TYPE_I64 && ggml_is_contiguous(idx) && idx->ne[0] == n_tok &&
                    ggml_nelements(idx) == n_tok;
                return ok ? k - j + 1 : 0;
            };
            const ggml_tensor * kview = nullptr;
            const ggml_tensor * ksr   = nullptr;
            const ggml_tensor * vview = nullptr;
            const ggml_tensor * vsr   = nullptr;
            const int nk = row_write(i + n, kview, ksr);
            const int nv = nk ? row_write(i + n + nk, vview, vsr) : 0;
            if (nk && nv && kview->view_src == dst && kview->view_offs == 0 && vview->view_src != nullptr &&
                vview->view_src->type == GGML_TYPE_F32 && ggml_is_contiguous(vview->view_src) && vview->view_offs == 0 &&
                ggml_nelements(vview->view_src) == row_len*n_tok) {
                const ggml_tensor * vsrc = vview->view_src;
                bool ok = !ggml_cuda_tensors_overlap(ksr, vsr) && (vsrc == dst || !ggml_cuda_tensors_overlap(dst, vsrc));
                for (const ggml_tensor * wr : { ksr, vsr }) {
                    for (const ggml_tensor * rd : std::initializer_list<const ggml_tensor *>{ x, dst, vsrc, ksr->src[1], vsr->src[1] }) {
                        ok = ok && !ggml_cuda_tensors_overlap(wr, rd);
                    }
                }
                if (ok) {
                    ggml_cuda_l2_clip_kv kv = {};
                    kv.k     = (half *) ksr->data;
                    kv.v     = (half *) vsr->data;
                    kv.k_idx = (const int64_t *) ksr->src[1]->data;
                    kv.v_idx = (const int64_t *) vsr->src[1]->data;
                    kv.v_src = (const float *) vsrc->data;
                    kv.k_s1  = ksr->nb[1]/sizeof(half);
                    kv.v_s1  = vsr->nb[1]/sizeof(half);
                    l2_clip_kv_trace(row_len, n_tok);
                    ggml_cuda_op_l2_clip_kv(*cuda_ctx, x, l2, sc, dst, kv);
                    return n - 1 + nk + nv;
                }
            }
        }

        ggml_cuda_fusion_count(cuda_ctx->device, w ? (f ? "MUL+L2_NORM+SCALE+MUL" : "MUL+L2_NORM+SCALE")
        : (f ? "L2_NORM+SCALE+MUL" : "L2_NORM+SCALE"));
    ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    const ggml_type type = gate->type;
    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || up->type != type || gate->nb[0] != ggml_type_size(type) ||
        up->nb[0] != ggml_type_size(type) || !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) ||
        !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != type) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_fusion_count(cuda_ctx->device, "SITU");
    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX -> TRANSPOSE -> OUT_PROD,
// or with the weighted sum as a mul_mat over a transposed copy of the states, as for BF16 states:
// [RMS_NORM(cur)] -> CONCAT(stack, norm) -> TRANSPOSE -> CONT -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX -> MUL_MAT
int ggml_cuda_match_depth_mix(const ggml_cgraph * cgraph, int i, ggml_cuda_depth_mix_match & match) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool is_mm  = cgraph->nodes[j + 1]->op == GGML_OP_TRANSPOSE;
    const int  jr     = j + (is_mm ? 3 : 1);
    if (jr >= cgraph->n_nodes) {
        return 0;
    }
    const bool has_rep = cgraph->nodes[jr]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (is_mm) {
        ops[n++] = GGML_OP_TRANSPOSE;
        ops[n++] = GGML_OP_CONT;
    }
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    if (is_mm) {
        ops[n++] = GGML_OP_MUL_MAT;
    } else {
        ops[n++] = GGML_OP_TRANSPOSE;
        ops[n++] = GGML_OP_OUT_PROD;
    }

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[jr] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[jr + (has_rep ? 1 : 0)];
    const ggml_tensor * sm  = cgraph->nodes[jr + (has_rep ? 2 : 1)];
    const ggml_tensor * tr  = cgraph->nodes[is_mm ? j + 1 : i + n - 2];
    const ggml_tensor * ct  = is_mm ? cgraph->nodes[j + 2] : nullptr;
    ggml_tensor *       op  = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    const bool sum_ok = is_mm ?
        tr->src[0] == cc && ct->src[0] == tr && op->src[0] == ct && op->src[1] == sm && !ggml_get_src_scale(op, 0) && !ggml_get_src_scale(op, 1) :
        tr->src[0] == sm && op->src[0] == cc && op->src[1] == tr;
    if (!sum_ok || mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_src_scale(mm1, 0) || ggml_get_src_scale(mm1, 1) || ggml_get_op_params_f32(sm, 1) != 0.0f) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    const ggml_type t_in = stack->type;
    if ((t_in != GGML_TYPE_F32 && t_in != GGML_TYPE_BF16) || cur->type != t_in || cc->type != t_in || (ct && ct->type != t_in)) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ query, mm1, sm }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    // there is no kernel for an F32 stack with a BF16 result
    if (op->type != GGML_TYPE_F32 && !(op->type == GGML_TYPE_BF16 && t_in == GGML_TYPE_BF16)) {
        return 0;
    }
    if (cur->nb[0] != ggml_type_size(t_in) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        op->ne[0] != ne || op->ne[1] != Q || op->ne[2] != T || op->ne[3] != 1 || !ggml_is_contiguous(op)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1)) {
        return 0;
    }

    match.stack    = stack;
    match.cur      = cur;
    match.query    = query;
    match.dst      = op;
    match.norm_cur = has_norm;
    match.eps      = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    match.scale    = ggml_get_op_params_f32(sm, 0);
    return n;
}

static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_depth_mix_match match;
    const int                 n   = ggml_cuda_match_depth_mix(cgraph, i, match);
    const int                 out = i + n - 1;
    if (n == 0 || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    ggml_cuda_fusion_count(cuda_ctx->device, match.norm_cur ? "RMS_NORM+DEPTH_MIX" : "DEPTH_MIX");
    ggml_cuda_op_depth_mix(*cuda_ctx, match.stack, match.cur, match.norm_cur, match.eps, match.query, match.scale,
                           match.dst);
    return n - 1;
}

// GGML_CUDA_FUSE_TRACE=1 (presence-only): one line per process per (ne, T) when the loop controller reads its message
// view in place.  It removes one copy launch per controller; the result is bit-identical, so the census is the proof
// that an arm took it.
static void loop_ctrl_msg_view_trace(int64_t ne, int64_t T) {
    static const bool on = getenv("GGML_CUDA_FUSE_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::map<std::string, int> seen;
    const std::string k = std::to_string((long long) ne) + "/" + std::to_string((long long) T);
    if (seen.emplace(k, 1).second) {
        GGML_LOG_WARN("FUSE_TRACE LOOP_CTRL_MSG_VIEW ne=%lld n_tok=%lld (1 CONT folded per controller)\n", (long long) ne, (long long) T);
    }
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD, optionally after the copies of msg, or of cur and msg, from columns of [k, n, T] tensors
// cont_idx >= 0: the message is CONT(VIEW) at node cont_idx (the delivery's earlier msg-view form: the controller reads that
// column in place and the CONT is skipped)
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int cont_idx = -1) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    // the nodes before the CONCAT: none, CONT -> RESHAPE -> RESHAPE for msg, or the same for cur, VIEW and the same for msg
    int n_pre = 0;
    if (cont_idx < 0 && cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONCAT) {
            n_pre = 3;
        } else if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
            n_pre = 7;
        } else {
            return 0;
        }
    }
    const int ic = cont_idx < 0 ? i + n_pre : i;

    if (ic + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[ic + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + ic;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1) {
        return 0;
    }

    // the model's layout since upstream cbe12fcef: the CONCAT inputs are [n, 1, T] views of cur and msg, which may have
    // a row stride; the delivery's message-view mechanism now reads those views directly (no copy exists to fold).
    // GGML_CUDA_LOOP_CTRL_MSG_VIEW=0: off (falls back to the generic ops, bit-identical)
    if (cont_idx < 0 && cc->src[0]->op == GGML_OP_VIEW && cc->src[1]->op == GGML_OP_VIEW) {
        static const bool on = [] { const char * e = getenv("GGML_CUDA_LOOP_CTRL_MSG_VIEW"); return e == nullptr || atoi(e) != 0; }();
        if (!on) {
            return 0;
        }

        const ggml_tensor * cur_v  = cc->src[0];
        const ggml_tensor * msg_v  = cc->src[1];
        const ggml_tensor * cur    = cur_v->src[0];
        const ggml_tensor * msg    = msg_v->src[0];
        const ggml_tensor * down   = nd[3];
        const ggml_tensor * wd     = down->src[0];
        const ggml_tensor * wf     = nd[4]->src[0];
        const ggml_tensor * wg     = nd[8]->src[0];
        ggml_tensor *       dst    = nd[11];

        if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
            ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
            nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
            nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
            nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
            return 0;
        }

        const int64_t ne_v   = cur->ne[0];
        const int64_t T_v    = cur->ne[1];
        const int64_t rank_v = wd->ne[1];

        if (T_v > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || cur->nb[0] != sizeof(float) || msg->nb[0] != sizeof(float) || !ggml_are_same_shape(cur, msg) ||
            cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
            !ggml_is_contiguous(down) || down->ne[0] != rank_v || down->ne[1] != T_v) {
            return 0;
        }
        // the kernels read cur and msg, so the views must hold the same elements
        for (const ggml_tensor * v : { cur_v, msg_v }) {
            const ggml_tensor * x = v->src[0];
            if (v->data != x->data || v->ne[0] != ne_v || v->ne[1] != 1 || v->ne[2] != T_v || v->nb[0] != x->nb[0] || v->nb[2] != x->nb[1]) {
                return 0;
            }
        }
        for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
            if (t->type != GGML_TYPE_F32) {
                return 0;
            }
        }
        for (const ggml_tensor * w : { wd, wf, wg }) {
            if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
                return 0;
            }
        }
        if (wd->ne[0] != 2*ne_v || wf->ne[0] != rank_v || wg->ne[0] != rank_v || wf->ne[1] != ne_v || wg->ne[1] != ne_v) {
            return 0;
        }

        // dst may be cur when both are contiguous: both kernels read each element of cur before it is overwritten
        const bool in_place = ggml_is_contiguous(cur) && dst->data == cur->data;

        // the down product is written by the first kernel and read by the second, so the output must not overlap it
        // only dst may be cur, so down is checked without may_alias
        const int outs[] = { i + 3, i + n - 1 };
        if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 2) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &outs[0], 1) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &outs[1], 1, in_place ? cur : nullptr) || ggml_cuda_tensors_overlap(dst, down)) {
            return 0;
        }

        loop_ctrl_msg_view_trace(ne_v, T_v);
        ggml_cuda_fusion_count(cuda_ctx->device, "LOOP_CTRL");
        ggml_cuda_op_loop_ctrl(*cuda_ctx, cur, msg, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
        return n - 1;
    }

    if (cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    if (cont_idx >= 0) {
        // delivery's CONT(VIEW) msg form: the message is read from the view in place
        const ggml_tensor * cont = cgraph->nodes[cont_idx];
        const ggml_tensor * view = cont->src[0];
        int msg_idx = -1;
        int cat_idx = -1;
        for (int k = cont_idx + 1; k < ic; ++k) {
            if (cgraph->nodes[k] == msg) {
                msg_idx = k;
            }
            if (cgraph->nodes[k] == cc->src[1]) {
                cat_idx = k;
            }
        }
        if (msg->src[0] != cont || cont->type != GGML_TYPE_F32 || view->type != GGML_TYPE_F32 || view->ne[0] != 1 ||
            view->ne[1] != ne || view->ne[2] != T || view->ne[3] != 1 || view->nb[1] % sizeof(float) || view->nb[2] % sizeof(float) ||
            (cont->flags & GGML_TENSOR_FLAG_OUTPUT) || (msg->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (cc->src[1]->flags & GGML_TENSOR_FLAG_OUTPUT) || msg_idx < 0 || cat_idx < 0 ||
            ggml_node_get_use_count(cgraph, cont_idx) != 1 || ggml_node_get_use_count(cgraph, msg_idx) != 2 ||
            ggml_node_get_use_count(cgraph, cat_idx) != 1 ||
            ggml_cuda_tensors_overlap(view, dst) || ggml_cuda_tensors_overlap(view, down)) {
            return 0;
        }
        // dst may be cur where the kernels read cur directly: both kernels read each element of cur before it is overwritten
        const bool in_place = dst->data == cur->data;
        const int outs[] = { ic + 3, ic + n - 1 };
        if (!ggml_can_fuse_subgraph(cgraph, ic, n, ops, outs, 2) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, ic, n, &outs[0], 1) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, ic, n, &outs[1], 1, in_place ? cur : nullptr) ||
            ggml_cuda_tensors_overlap(dst, down)) {
            return 0;
        }
        loop_ctrl_msg_view_trace(ne, T);
        ggml_cuda_fusion_count(cuda_ctx->device, "LOOP_CTRL");
        ggml_cuda_op_loop_ctrl(*cuda_ctx, cur, view, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
        return n - 1;
    }

    // the subgraph without the VIEW of msg, which is a view of a tensor outside of it
    int     idxs[7 + n];
    ggml_op sub_ops[7 + n];
    int     count = 0;

    // the tensors the kernels read cur and msg from
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    if (n_pre > 0) {
        static const bool on = [] { const char * e = getenv("GGML_CUDA_LOOP_CTRL_MSG_VIEW"); return e == nullptr || atoi(e) != 0; }();
        if (!on) {
            return 0;
        }
        ggml_tensor ** pre = cgraph->nodes + i;

        // pre[k] copies a [1, n, T] tensor to x, pre[k + 2] is x as the CONCAT input x3
        auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
            const ggml_tensor * v = pre[k]->src[0];
            return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->op == GGML_OP_RESHAPE && x->src[0] == pre[k] && pre[k + 2] == x3 &&
                v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == T &&
                v->nb[1] % sizeof(float) == 0 && v->nb[2] % sizeof(float) == 0;
        };
        // the kernels read cur as it is, so it must be neither msg nor the copy of msg, which is skipped
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg || cur == pre[n_pre - 3]) {
            return 0;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return 0;
            }
            cur_src = pre[0]->src[0];
        }
        for (int k = 0; k < n_pre; ++k) {
            if (pre[k]->op != GGML_OP_VIEW) {
                idxs[count]    = i + k;
                sub_ops[count] = pre[k]->op;
                count++;
            }
        }
        loop_ctrl_msg_view_trace(ne, T);
    }
    for (int k = 0; k < n; ++k) {
        idxs[count]    = ic + k;
        sub_ops[count] = ops[k];
        count++;
    }

    // dst may be cur where the kernels read cur directly: both kernels read each element of cur before it is overwritten
    const bool in_place = cur_src == cur && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { ic + 3, ic + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, sub_ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[0], 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[1], 1, in_place ? cur : nullptr) ||
        ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
    // the range check above skips the msg VIEW in the subgraph and sources without an op, so check down and dst against the columns
    for (const ggml_tensor * out : std::initializer_list<const ggml_tensor *>{ down, dst }) {
        if ((n_pre > 0 && ggml_cuda_tensors_overlap(out, msg_src)) || (n_pre == 7 && ggml_cuda_tensors_overlap(out, cur_src))) {
            return 0;
        }
    }

    ggml_cuda_fusion_count(cuda_ctx->device, "LOOP_CTRL");
    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur_src, msg_src, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n_pre + n - 1;
}

// CONT(VIEW) -> [views] -> the loop controller reading it as its message: the controller reads the view, no copy.
// GGML_CUDA_LOOP_CTRL_MSG_VIEW=0: off
static int ggml_cuda_try_fuse_loop_ctrl_msg_view(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LOOP_CTRL_MSG_VIEW"); return e == nullptr || atoi(e) != 0; }();
    if (!on || cgraph->nodes[i]->src[0] == nullptr || cgraph->nodes[i]->src[0]->op != GGML_OP_VIEW) {
        return 0;
    }
    // only no-op nodes between the copy and the controller's CONCAT, which are safe to skip
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 8; ++j) {
        const ggml_op op = cgraph->nodes[j]->op;
        if (op == GGML_OP_CONCAT) {
            const int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, j, i);
            return n ? (j - i) + n : 0;
        }
        if (op != GGML_OP_RESHAPE && op != GGML_OP_VIEW && op != GGML_OP_PERMUTE && op != GGML_OP_TRANSPOSE && op != GGML_OP_NONE) {
            return 0;
        }
    }
    return 0;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_fusion_count(cuda_ctx->device, "SHORT_CONV");
    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

static bool ggml_cuda_rel_bias_match(const ggml_cgraph * cgraph, int i, const ggml_tensor *& w, const ggml_tensor *& r,
        const ggml_tensor *& s, ggml_tensor *& dst);

// FILL followed (past views only) by an independent PAD that appends zeros on the right: one launch writes both
// (Inkling's zero attention sinks and its padded relative-bias table, one pair per attention layer).  The
// kernel is ggml_cuda_op_fill_pad (inkling2.cu); this arm only decides.  GGML_CUDA_FUSE_FILL_PAD=0: off.
// GGML_CUDA_FUSE_TRACE=1 (presence-only): one line per process per (fill elements, pad ne0 x ne1) when the pair runs as
// one launch (bit-identical, so the census is the proof that an arm took it)
static void fill_pad_trace(int64_t nf, int64_t ne0, int64_t ne1) {
    static const bool on = getenv("GGML_CUDA_FUSE_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::map<std::string, int> seen;
    const std::string k = std::to_string((long long) nf) + "/" + std::to_string((long long) ne0) + "x" + std::to_string((long long) ne1);
    if (seen.emplace(k, 1).second) {
        GGML_LOG_WARN("FUSE_TRACE FILL_PAD fill=%lld pad=%lldx%lld (1 launch folded)\n", (long long) nf, (long long) ne0, (long long) ne1);
    }
}

static int ggml_cuda_try_fuse_fill_pad(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_FILL_PAD"); return e == nullptr || atoi(e) != 0; }();
    ggml_tensor * fill = cgraph->nodes[i];
    if (!on || fill->op != GGML_OP_FILL || fill->type != GGML_TYPE_F32 || !ggml_is_contiguous(fill)) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && j <= i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j >= cgraph->n_nodes || j > i + 4) {
        return 0;
    }
    ggml_tensor *       pad = cgraph->nodes[j];
    const ggml_tensor * src = pad->src[0];
    if (pad->op != GGML_OP_PAD || (pad->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || pad->type != GGML_TYPE_F32 ||
        src->type != GGML_TYPE_F32 || !ggml_is_contiguous(pad) || src->nb[0] != sizeof(float) || src->nb[1] % sizeof(float) ||
        pad->ne[2] != 1 || pad->ne[3] != 1 || src->ne[2] != 1 || src->ne[3] != 1) {
        return 0;
    }
    // right padding of the first two dims only, no wrap: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int k = 0; k < 9; ++k) {
        if (k != 1 && k != 3 && ggml_get_op_params_i32(pad, k) != 0) {
            return 0;
        }
    }
    if (pad->ne[0] != src->ne[0] + ggml_get_op_params_i32(pad, 1) || pad->ne[1] != src->ne[1] + ggml_get_op_params_i32(pad, 3) ||
        pad->ne[0] > INT_MAX || pad->ne[1] > INT_MAX || ggml_nelements(pad) > INT_MAX) {
        return 0;
    }
    // independent: the pad reads nothing the fill writes, and the two outputs are apart
    if (src == fill || ggml_cuda_tensors_overlap(fill, src) || ggml_cuda_tensors_overlap(fill, pad) ||
        ggml_cuda_tensors_overlap(pad, src)) {
        return 0;
    }

    // a PAD that starts the rel-bias chain (upstream PAD -> MUL_MAT -> SUB): the FILL matcher runs both fused
    // launches and skips the whole window, so the fill+pad pair and the rel-bias chain both fire regardless of
    // this matcher's position in the graph (and GGML_CUDA_FUSE_FILL_PAD=0 leaves the PAD to the rel-bias matcher)
    const ggml_tensor * rb_w = nullptr;
    const ggml_tensor * rb_r = nullptr;
    const ggml_tensor * rb_s = nullptr;
    ggml_tensor *       rb_dst = nullptr;
    const bool rb = ggml_cuda_rel_bias_match(cgraph, j, rb_w, rb_r, rb_s, rb_dst) &&
        !ggml_cuda_tensors_overlap(fill, rb_w) && !ggml_cuda_tensors_overlap(fill, rb_r) &&
        !ggml_cuda_tensors_overlap(fill, rb_s) && !ggml_cuda_tensors_overlap(fill, rb_dst);

    ggml_cuda_op_fill_pad(*cuda_ctx, fill, pad);
    fill_pad_trace(ggml_nelements(fill), pad->ne[0], pad->ne[1]);
    if (rb) {
        ggml_cuda_fusion_count(cuda_ctx->device, "PAD+MUL_MAT+SUB");
        ggml_cuda_op_rel_bias(*cuda_ctx, rb_w, rb_r, rb_s, rb_dst);
        return j - i + 2;
    }
    return j - i;
}

// The delivery's own GDN conv fusions (gdn-conv-store.cu / gdn-conv.cu) own the shapes they match; when
// one matches, leave the graph order and the alloc deps to them (the delivery's validated path).  Upstream's
// conv-state / prologue arms and their node gathers only run where the delivery's arms decline.
static bool ggml_cuda_gdn_conv_claimed_at_cat(const ggml_cgraph * cgraph, const ggml_tensor * cat) {
    int cat_idx = -1;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        if (cgraph->nodes[j] == cat) {
            cat_idx = j;
            break;
        }
    }
    if (cat_idx < 0) {
        return false;
    }
    ggml_cuda_gdn_store_match sm;
    if (ggml_cuda_gdn_store_match_at_concat(cgraph, cat_idx, sm, false)) {
        return true;
    }
    ggml_cuda_gdn_conv_match gm;
    if (ggml_cuda_gdn_conv_claims_at_concat(cgraph, cat_idx, gm)) {
        return true;
    }
    return false;
}

// relative-position bias: PAD (zero rows after w) -> MUL_MAT(pad, r) -> SUB(one value per column)
static bool ggml_cuda_rel_bias_match(const ggml_cgraph * cgraph, int i, const ggml_tensor *& w, const ggml_tensor *& r,
        const ggml_tensor *& s, ggml_tensor *& dst) {
    static constexpr ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (i + 2 >= cgraph->n_nodes || !ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return false;
    }

    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    dst = cgraph->nodes[i + 2];
    w   = pad->src[0];
    r   = mm->src[1];
    s   = dst->src[1];

    // accept only zero rows after w (rp1 >= 0, every other value 0); op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return false;
        }
    }
    // the chain must be pad -> mm -> dst with r and s from outside it, because the kernel never writes the PAD or MUL_MAT results
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return false;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > GGML_CUDA_REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3]) {
        return false;
    }
    // the kernel indexes the rows with int, rounded up to its 64-thread blocks
    if (dst->ne[0] > INT32_MAX - 64) {
        return false;
    }
    if (ggml_cuda_tensors_overlap(w, dst) || ggml_cuda_tensors_overlap(r, dst) || ggml_cuda_tensors_overlap(s, dst)) {
        return false;
    }
    return true;
}

static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * w;
    const ggml_tensor * r;
    const ggml_tensor * s;
    ggml_tensor *       dst;
    if (!ggml_cuda_rel_bias_match(cgraph, i, w, r, s, dst)) {
        return 0;
    }

    ggml_cuda_fusion_count(cuda_ctx->device, "PAD+MUL_MAT+SUB");
    ggml_cuda_op_rel_bias(*cuda_ctx, w, r, s, dst);
    return 2;
}

// ggml_cast: a CPY that is its own src[1]
static bool ggml_cuda_is_cast(const ggml_tensor * t) {
    return t->op == GGML_OP_CPY && t->src[1] == t;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns; past 64 tokens tile 0 writes the store, so n_dst must not need window columns
    if (n_dst < 1 || n_dst > n_conv + n_t || (n_t > 64 && n_dst > n_t) || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state<float> args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_fusion_count(cuda_ctx->device, "SSM_CONV_HIST");
    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
// if x is not F32, a cast of the state to the type of x comes first
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    const int n_cast = ggml_cuda_is_cast(cgraph->nodes[i]) ? 1 : 0;
    const int j      = i + n_cast; // the CONCAT
    if (j + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[j + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + j;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state_x = cat->src[0]; // the state as the type of x
    const ggml_tensor * state   = n_cast ? state_x->src[0] : state_x;
    const ggml_tensor * xt      = cat->src[1];
    const ggml_tensor * w       = conv->src[1];

    if ((n_cast && state_x != cgraph->nodes[i]) || ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE ||
        tail->src[0] != cat || tail->view_src != cat || nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat ||
        silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    // the state and the store are F32, x and the conv F32 or BF16
    const ggml_type type_x = x->type;
    if (type_x != GGML_TYPE_F32 && type_x != GGML_TYPE_BF16) {
        return 0;
    }
    for (const ggml_tensor * t : { state, store, w }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { state_x, x, cat, tail, conv, (const ggml_tensor *) silu }) {
        if (t->type != type_x || t->nb[0] != ggml_type_size(type_x)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*ggml_type_size(type_x) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the group: the cast if there is one, and the nodes above except the cell, a view of the state outside the group
    int     idxs[n];
    ggml_op ops_ext[n];
    int     n_sub = 0;
    if (n_cast) {
        idxs[n_sub]      = i;
        ops_ext[n_sub++] = GGML_OP_CPY;
    }
    for (const int k : { 0, 1, 3, 4, 5 }) {
        idxs[n_sub]      = j + k;
        ops_ext[n_sub++] = ops[k];
    }
    const int outs[] = { j + 3, j + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    const auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        ggml_cuda_ssm_conv_state<T> args = {};
        args.state    = (const float *) state->data;
        args.state_sc = n_conv;
        args.state_sj = 1;
        args.state_ss = state->nb[2]/sizeof(float);
        args.x        = (const T *) x->data;
        args.x_st     = x->nb[1]/sizeof(T);
        args.x_ss     = x->nb[2]/sizeof(T);
        args.store    = (float *) store->data;
        args.store_sc = n_conv;
        args.store_sj = 1;
        args.store_ss = store->nb[1]/sizeof(float);
        args.n_dst    = n_conv;
        ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    };
    ggml_cuda_fusion_count(cuda_ctx->device, n_cast ? "SSM_CONV_STATE_CAST" : "SSM_CONV_STATE");
    switch (type_x) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(type_x));
    }
    return n_cast + n - 1;
}


static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    // without rollback, an x that is not F32 has a cast of the state in front of the concat
    const ggml_tensor * cast = !hist && ggml_cuda_is_cast(win) ? win : nullptr;
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    // only where the upstream matcher's shape can match, and only when no delivery GDN conv fusion owns the chain
    {
        const ggml_tensor * w = conv->src[1];
        const int64_t C = hist ? x->ne[0] : cat->ne[1];
        const int64_t n_t = x->ne[1];
        if (!w || C % 128 != 0 || n_t < 1 || cat->ne[3] != 1 ||
                w->ne[0] != 4 || w->ne[1] != C ||
                (!hist && (cat->src[0] == nullptr || cat->ne[2] != 1 || cat->src[0]->ne[0] != 3 || cat->src[0]->ne[1] != C))) {
            return;
        }
        if (ggml_cuda_gdn_conv_claimed_at_cat(cgraph, cat)) {
            return;
        }
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the gather checks only the state against the nodes in between, so the cast must read the state
    const ggml_tensor * state = ggml_cuda_view_root(cpy->src[1]);
    if (cast && ggml_cuda_view_root(cast->src[0]) != state) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (cast) {
        run.insert(run.begin(), cast);
    }
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, state)) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    // q, k and their norms are F32 or BF16, the rest is F32
    const ggml_type type_qk = q->type;
    if (type_qk != GGML_TYPE_F32 && type_qk != GGML_TYPE_BF16) {
        return 0;
    }
    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != (j < 4 ? type_qk : GGML_TYPE_F32)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k }) {
        if (t->type != type_qk || t->nb[0] != ggml_type_size(type_qk)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = q;
    pro.k        = k;
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    // arm the delivery's GDN output gated norm for this launch (the dispatcher arms at a GDN node; the prologue
    // matcher launches the GDN from an earlier node and skips it)
    ggml_cuda_gdn_ng_arm(cuda_ctx, cgraph, i + n - 1);
    ggml_cuda_fusion_count(cuda_ctx->device, "GDN_PROLOGUE");
    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    // only where the upstream prologue can run and no delivery GDN fusion owns the layer's graph order
    {
        const ggml_tensor * v = gdn->src[2];
        if (v->ne[0] != 128 || gdn->src[3]->ne[0] != 1 || ggml_get_op_params_i32(gdn, 0) > 1 ||
                ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
            return;
        }
        if (gdn->src[6] == nullptr && v->ne[2] > 16) {
            static const int chunked_env = [] {
                const char * env = getenv("GGML_CUDA_GDN_CHUNKED");
                if (env == nullptr) {
                    return -1;
                }
                return strcmp(env, "0") != 0 ? 1 : 0;
            }();
            bool chunked_on = (chunked_env != 0);
#if defined(GGML_USE_HIP) && defined(__HIP_PLATFORM_AMD__)
            if (chunked_env < 0 && GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                chunked_on = (v->ne[1] * v->ne[3] <= 4 && v->ne[2] > 256);
            }
#endif
            if (chunked_on) {
                return;
            }
        }
        const ggml_tensor * qn = q->src[0];
        const ggml_tensor * root = qn ? qn->src[0] : nullptr;
        while (root && root->view_src) {
            root = root->view_src;
        }
        const ggml_tensor * conv = root && root->op == GGML_OP_UNARY && ggml_get_unary_op(root) == GGML_UNARY_OP_SILU ? root->src[0] : nullptr;
        const ggml_tensor * cat = conv && conv->op == GGML_OP_SSM_CONV ? conv->src[0] : nullptr;
        while (cat && (cat->op == GGML_OP_CONT || cat->op == GGML_OP_TRANSPOSE) && cat->src[0]) {
            cat = cat->src[0];
        }
        if (cat && cat->op == GGML_OP_CONCAT && ggml_cuda_gdn_conv_claimed_at_cat(cgraph, cat)) {
            return;
        }
        const ggml_tensor * alpha_in = add->src[0] && add->src[0]->op == GGML_OP_VIEW ? add->src[0] :
                                       (add->src[1] && add->src[1]->op == GGML_OP_VIEW ? add->src[1] : nullptr);
        const ggml_tensor * ba = alpha_in ? alpha_in->view_src : nullptr;
        if (ba && ba->op == GGML_OP_MUL_MAT) {
            for (int j = 0; j < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j] == ba && ggml_cuda_gate_beta_merged_pattern(cgraph, j)) {
                    return;
                }
            }
        }
    }

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}


static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_loop_ctrl_msg_view(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_FILL:
            return ggml_cuda_try_fuse_fill_pad(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    // if only HC_PRE uses the weights, it computes them
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE && ggml_node_has_n_uses(cgraph, idxs[3], 1)) {
        ggml_tensor * pre   = cgraph->nodes[j];
        const bool    gated = ggml_get_op_params_i32(pre, 1) != 0;
        if (pre->src[1] == dst && pre->type == GGML_TYPE_F32 && !gated && (pre->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !ggml_cuda_tensors_overlap(x, pre) && !ggml_cuda_tensors_overlap(scale_in, pre) && !ggml_cuda_tensors_overlap(base, pre)) {
            ggml_cuda_fusion_count(cuda_ctx->device, "MUL+ADD+UNARY+SCALE+DSV4_HC_PRE");
            ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, pre, dst);
            return j - i;
        }
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_fusion_count(cuda_ctx->device, "MUL+ADD+UNARY+SCALE");
    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// Consecutive GET_ROWS that gather rows with the SAME index tensor (the rs_replay GDN layer's pending-input gathers, pk / pv /
// pgb, all on s_copy): one launch copies every member's rows, as k_get_rows_float does each (a plain F32 copy, bit-identical).
// Only view / no-op / empty nodes may sit between members (an empty FILL is a rollback state that is not cleared this step; a
// non-empty one stops the scan, its write must land first), no member may be a gather the graph loop would defer, and no
// member's dst may overlap any member's src or the ids.  GGML_CUDA_FUSE_GET_ROWS_BATCH=0: off.
// (the window-form conv + Q8_0 or F32 gate / beta launch takes the copies instead when the layer's CONT is right ahead:
// recorded in ctx.gdn_grb_rec, GGML_CUDA_GDN_FRONT_Q8GB_ROWS=0 / GGML_CUDA_GDN_FRONT_GB_ROWS=0: never)
static __global__ void k_get_rows_batch_f32(const ggml_cuda_rows_copy_args a, const int32_t * __restrict__ ids, const int64_t nrows) {
    const int m = blockIdx.y;
    if (m >= a.n) {
        return;
    }
    for (int64_t r = blockIdx.z; r < nrows; r += gridDim.z) {
        const float * s = (const float *) (a.src[m] + (int64_t) ids[r] * a.nb01[m]);
        float *       d = (float *) (a.dst[m] + r * a.nb1[m]);
        for (int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; c < a.ncols[m]; c += (int64_t) gridDim.x * blockDim.x) {
            d[c] = s[c];
        }
    }
}

void ggml_cuda_rows_copy_launch(const ggml_cuda_rows_copy_args & a, cudaStream_t stream) {
    int64_t max_cols = 0;
    for (int k = 0; k < a.n; ++k) {
        max_cols = std::max(max_cols, a.ncols[k]);
    }
    const dim3 block(256);
    const dim3 grid((unsigned) std::min<int64_t>((max_cols + 255) / 256, 1024), (unsigned) a.n, (unsigned) std::min<int64_t>(a.nrows, 64));
    k_get_rows_batch_f32<<<grid, block, 0, stream>>>(a, a.ids, a.nrows);
    CUDA_CHECK(cudaGetLastError());
}

static bool get_rows_batch_member_ok(const ggml_tensor * t) {
    const ggml_tensor * s = t->src[0];
    const ggml_tensor * ids = t->src[1];
    return t->op == GGML_OP_GET_ROWS && t->type == GGML_TYPE_F32 && s && ids && s->type == GGML_TYPE_F32 &&
           ids->type == GGML_TYPE_I32 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) &&
           s->ne[2] == 1 && s->ne[3] == 1 && s->nb[0] == sizeof(float) &&
           ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1 && ggml_is_contiguous(ids) &&
           ggml_is_contiguous(t) && t->ne[0] == s->ne[0] && t->ne[1] == ids->ne[0] && t->ne[2] == 1 && t->ne[3] == 1;
}

static bool get_rows_batch_deferrable(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int j) {
    const int mode = ctx->gdn_gather_mode_cur;
    if (mode < 0 || ggml_cuda_gdn_gather_candidate(cgraph, j) == nullptr) {
        return false;
    }
    if (mode == 0 || ctx->gdn_gather_index_cur == nullptr) {
        return ggml_cuda_gdn_state_gather_deferrable(cgraph, j);
    }
    ggml_cuda_gdn_gather_index & idx = *static_cast<ggml_cuda_gdn_gather_index *>(ctx->gdn_gather_index_cur);
    if (!idx.built) {
        ggml_cuda_gdn_gather_index_build(cgraph, idx);
    }
    return ggml_cuda_gdn_state_gather_deferrable(cgraph, j, idx) || ggml_cuda_gdn_conv_gather_deferrable(cgraph, j, idx) ||
           ggml_cuda_gdn_store_gather_deferrable(cgraph, j, idx) || ggml_cuda_gdn_conv_row_decide(*ctx, cgraph, j, idx, nullptr);
}

static int ggml_cuda_get_rows_batch_try_fuse(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_GET_ROWS_BATCH"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * g0 = cgraph->nodes[i];
    // members on different concurrent-branch streams would all run on node i's stream (as cpy-batch, decline then)
    if (!on || !get_rows_batch_member_ok(g0) || !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    int mem[4] = { i };
    int n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && n < 4; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            break;
        }
        // the window gather of a recorded replay-row conv launches nothing (ggml_cuda_gdn_conv_row_decide)
        if (t == ctx->gdn_row_rec.g2) {
            break;
        }
        if (get_rows_batch_member_ok(t) && t->src[1] == g0->src[1] && !get_rows_batch_deferrable(ctx, cgraph, j)) {
            mem[n++] = j;
            continue;
        }
        break;
    }
    if (n < 2) {
        return 0;
    }
    const auto span = [](const ggml_tensor * t, uintptr_t & lo, uintptr_t & hi) {
        lo = (uintptr_t) t->data;
        size_t last = 0;
        for (int k = 0; k < GGML_MAX_DIMS; ++k) last += (size_t) (t->ne[k] - 1) * t->nb[k];
        hi = lo + last + ggml_type_size(t->type);
    };
    const auto overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        uintptr_t a0, a1, b0, b1;
        span(a, a0, a1); span(b, b0, b1);
        return a0 < b1 && b0 < a1;
    };
    for (int a = 0; a < n; ++a) {
        const ggml_tensor * da = cgraph->nodes[mem[a]];
        if (overlap(da, g0->src[1])) return 0;
        for (int b = 0; b < n; ++b) {
            const ggml_tensor * db = cgraph->nodes[mem[b]];
            if (overlap(da, db->src[0])) return 0;
            if (b != a && overlap(da, db)) return 0;
        }
    }
    ggml_cuda_rows_copy_args args;
    for (int a = 0; a < n; ++a) {
        const ggml_tensor * t = cgraph->nodes[mem[a]];
        args.src[a]   = (const char *) t->src[0]->data;
        args.dst[a]   = (char *) t->data;
        args.ncols[a] = t->ne[0];
        args.nb01[a]  = (int64_t) t->src[0]->nb[1];
        args.nb1[a]   = (int64_t) t->nb[1];
        args.srcn[a]  = ggml_nbytes(t->src[0]);
    }
    args.n     = n;
    args.ids   = (const int32_t *) g0->src[1]->data;
    args.nrows = g0->ne[1];
    // The layer's window-form conv + Q8_0 gate / beta launch may copy them instead (RDNA3 / RDNA4): its CONT is right ahead, and
    // nothing from here through that chain's SIGMOID reads a destination or writes a source or the ids (the GDN that reads
    // the destinations comes after).  Recorded; the CONT launches them itself if its launch does not take them.
    static const bool q8gb_rows = [] { const char * e = getenv("GGML_CUDA_GDN_FRONT_Q8GB_ROWS"); return e == nullptr || atoi(e) != 0; }();
    // The window-form conv + separate F32 gate / beta launch (Flash-Next) takes them the same way when there is no Q8_0
    // merged chain: GGML_CUDA_GDN_FRONT_GB_ROWS=0: never.
    static const bool f32gb_rows = [] { const char * e = getenv("GGML_CUDA_GDN_FRONT_GB_ROWS"); return e == nullptr || atoi(e) != 0; }();
    int until = -1;
    const int  grb_cc = ggml_cuda_info().devices[ctx->device].cc;
    const bool grb_arch = (GGML_CUDA_CC_IS_RDNA3(grb_cc) || GGML_CUDA_CC_IS_RDNA4(grb_cc)) && ctx->gdn_grb_rec.cont == nullptr;
    const int ci = !grb_arch ? -1 :
        ctx->gdn_merged_gb ? (q8gb_rows  ? ggml_cuda_gdn_conv_front_cont_after(cgraph, mem[n - 1], &until, true)  : -1) :
                             (f32gb_rows ? ggml_cuda_gdn_conv_front_cont_after(cgraph, mem[n - 1], &until, false) : -1);
    if (ci > 0) {
        bool clear = true;
        for (int k = mem[n - 1] + 1; clear && k <= until && k < cgraph->n_nodes; ++k) {
            const ggml_tensor * t = cgraph->nodes[k];
            if (ggml_is_empty(t) || ggml_cuda_is_view_or_noop(t)) {
                continue;   // launches nothing (a later reader of a view is checked as reading the view)
            }
            for (int a = 0; clear && a < n; ++a) {
                const ggml_tensor * d = cgraph->nodes[mem[a]];
                for (int s = 0; clear && s < GGML_MAX_SRC; ++s) {
                    clear = t->src[s] == nullptr || t->src[s]->data == nullptr || !overlap(t->src[s], d);
                }
                if (clear && t->data != nullptr) {
                    clear = !overlap(t, d->src[0]) && !overlap(t, g0->src[1]) && !overlap(t, d);
                }
            }
        }
        if (clear) {
            ctx->gdn_grb_rec.cont     = cgraph->nodes[ci];
            ctx->gdn_grb_rec.cont_idx = ci;
            ctx->gdn_grb_rec.until    = until;
            ctx->gdn_grb_rec.a        = args;
            return mem[n - 1] - i;
        }
    }
    const int64_t nrows = g0->ne[1];
    ggml_cuda_rows_copy_launch(args, ctx->stream());
    static const bool trace = getenv("GGML_CUDA_FUSE_TRACE") != nullptr;
    static std::atomic<int> traced{0};
    if (trace && traced.fetch_add(1) < 4) {
        GGML_LOG_WARN("FUSE_TRACE GET_ROWS_BATCH members=%d rows=%lld cols0=%lld device=%d\n", n, (long long) nrows,
                      (long long) g0->ne[0], ctx->device);
    }
    return mem[n - 1] - i;
}


// The weight-scale FORM helpers for the gate+up pair folds (TODO #405, r491).
//
// ggml_cuda_mm_scale_foldable() decides whether a matmul's scale is in a form a fused epilogue can apply; this pair
// decides whether the two lanes may thread theirs at all (the fold switch, DIAGNOSTIC.md section 40), and whether a
// per-expert scale is coupled to the routing ids the kernel reads.
static bool ggml_cuda_pair_scale_thread_ok(const ggml_tensor * up, const ggml_tensor * gate) {
    static const bool fold_on = [] { const char * e = getenv("GGML_CUDA_MMVQ_SCALE_FOLD"); return e == nullptr || atoi(e) != 0; }();
    return fold_on && ggml_cuda_mm_scale_foldable(up) && ggml_cuda_mm_scale_foldable(gate);
}

static bool ggml_cuda_pair_scale_needs_raw_ids(const ggml_tensor * up_scale, const ggml_tensor * gate_scale) {
    const auto per_expert = [](const ggml_tensor * s) { return s != nullptr && !ggml_is_scalar(s); };
    return per_expert(up_scale) || per_expert(gate_scale);
}

// GGML_CUDA_FUSE_TRACE=1 (presence-only): one line per process per (up form, gate form) of a pair whose MMVQ launch
// THREADED a weight scale.  The threaded arms are the same arithmetic as the plain chain, so a text hash cannot tell
// them apart -- this census is the non-vacuity check that the fused launch really took the scale (and the
// GGML_CUDA_MMVQ_SCALE_FOLD=0 arm is the control that must make it disappear).
static void ggml_cuda_pair_scale_trace(const ggml_tensor * up_scale, const ggml_tensor * gate_scale) {
    static const bool on = getenv("GGML_CUDA_FUSE_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::map<std::string, int> seen;
    const auto form = [](const ggml_tensor * s) {
        return s == nullptr ? "none" : (ggml_is_scalar(s) ? "per-tensor" : "per-expert");
    };
    const std::string k = std::string(form(up_scale)) + "/" + form(gate_scale);
    if (seen.emplace(k, 1).second) {
        GGML_LOG_WARN("FUSE_TRACE PAIR_SCALE up=%s gate=%s\n", form(up_scale), form(gate_scale));
    }
}

// bias_node (ADD dense / ADD_ID routed) reads mul_node plus this tensor; nullptr when it is not that pattern.
static const ggml_tensor * ggml_cuda_get_bias_tensor(const ggml_tensor * bias_node, const ggml_tensor * mul_node,
                                                    const ggml_op op_bias) {
    if (op_bias == GGML_OP_ADD) {
        if (bias_node->src[0] == mul_node) {
            return bias_node->src[1];
        }
        if (bias_node->src[1] == mul_node) {
            return bias_node->src[0];
        }
        return nullptr;
    }
    GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
    GGML_ASSERT(bias_node->src[0] == mul_node);
    return bias_node->src[1];
}

// Neighboring dense MUL_MATs that read the same src1 at 9..16 columns (gate and up, or Q, K and V): one few-row MMQ launch that
// writes all outputs.  Every node must take the few-row kernel on its own (the checks ggml_cuda_mul_mat makes before it).
// Returns the number of nodes after i that are done, 0: no match.
static int ggml_cuda_mmq_few_multi_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    if (!cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;

    ggml_tensor * dst[GGML_CUDA_MMQ_FEW_MAX_MULTI];
    int n = 0;
    for (; n < GGML_CUDA_MMQ_FEW_MAX_MULTI && i + n < cgraph->n_nodes; ++n) {
        ggml_tensor * t = cgraph->nodes[i + n];
        if (t->op != GGML_OP_MUL_MAT || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(t) ||
                !t->src[0] || !t->src[1] ||
                !ggml_cuda_mul_mat_q_few_multi_supported(n == 0 ? t : dst[0], t, cc)) {
            break;
        }
        // weights only: a src0 computed by the graph could depend on one of the other nodes
        const ggml_tensor * w  = t->src[0];
        const ggml_backend_buffer_t wb = (w->view_src ? w->view_src : w)->buffer;
        if (ggml_cuda_mm_scaled(t) || wb == nullptr || ggml_backend_buffer_get_usage(wb) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                ggml_cuda_mmb_supported_mm(w, t->src[1], t, cuda_ctx->device, cuda_ctx->capturing)) {
            break;
        }
        dst[n] = t;
    }
    if (n < 2) {
        return 0;
    }
    int out_nodes[GGML_CUDA_MMQ_FEW_MAX_MULTI];
    for (int k = 0; k < n; ++k) {
        out_nodes[k] = i + k;
    }
    // src1 is read only by the shared quantize launch before any output is written
    const ggml_tensor * src1 = cgraph->nodes[i]->src[1];
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, out_nodes, n, src1, /*check_inputs=*/ true)) {
        return 0;
    }
    ggml_cuda_mul_mat_q_few_multi(*cuda_ctx, dst, n);
    return n - 1;
}

// Q4KW: neighbouring dense MUL_MATs over Q4_K/Q5_K/Q6_K weights that share src1 (Q/K/V, or any pair)
// run as one Q4KW multi-projection launch (RDNA4; RDNA3 Q4_K opt-in GGML_CUDA_Q4KW=1).  Gate/up have already been taken by ggml_cuda_gate_up_pair_try_fuse.
// GGML_CUDA_Q4KW_MULTI=0 is the A/B kill switch.
static int ggml_cuda_q4kw_multi_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_Q4KW_MULTI"); return e == nullptr || atoi(e) != 0; }();
    if (!on || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    ggml_cuda_mmq_few_multi_item items[4];
    int n = 0;
    const ggml_tensor * src1 = nullptr;
    const int64_t ne00 = 0;
    for (; n < 4 && i + n < cgraph->n_nodes; ++n) {
        ggml_tensor * t = cgraph->nodes[i + n];
        if (t->op != GGML_OP_MUL_MAT || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(t) ||
                !t->src[0] || !t->src[1]) {
            break;
        }
        if (n == 0) {
            src1 = t->src[1];
        } else if (t->src[1] != src1) {
            break;
        }
        if (t->src[0]->ne[0] != (n == 0 ? t->src[0]->ne[0] : items[0].src0->ne[0]) ||
                (n > 0 && t->src[0]->type != items[0].src0->type)) {
            break;
        }
        if (ggml_cuda_mm_scaled(t) || !ggml_cuda_q4kw_should_use(t->src[0], src1, t, cc)) {
            break;
        }
        if (t->ne[0] != t->src[0]->ne[1] || t->ne[1] != src1->ne[1] || t->ne[2] != 1 || t->ne[3] != 1 ||
                src1->ne[2] != 1 || src1->ne[3] != 1) {
            break;
        }
        items[n].src0 = t->src[0];
        items[n].dst  = t;
    }
    (void) ne00;
    if (n < 2) {
        return 0;
    }
    int out_nodes[4];
    for (int k = 0; k < n; ++k) {
        out_nodes[k] = i + k;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, out_nodes, n, src1, /*check_inputs=*/ true)) {
        return 0;
    }
    ggml_cuda_q4kw_mul_mat_multi(*cuda_ctx, items, n, src1);
    return n - 1;
}

// gate + up + GLU as ONE launch: the two matmuls with the GLU (and, when both lanes carry one, the bias) folded in.
// Returns the index offset of the fused node (the GLU), or 0.  This is the ONE arm family that THREADS a matmul's
// weight scale into its kernel (upstream a38695013 moved the scale onto the matmul; TODO #405), so the dispatcher runs
// it for a scaled node before declining every other arm, and again in its normal place for the unscaled graph.
// Where a kernel cannot apply the scale -- MMB, the MMQ gate arms, a dense per-channel or a per-channel x per-expert
// scale -- the pair keeps the class decline and the per-op chain plus ggml_cuda_op_mul_mat_scale runs.
static int ggml_cuda_gate_up_pair_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    // Gate and up share src1 and may be assigned to different concurrent branch streams (GGML_CUDA_GRAPH_OPT=1).
    if (!cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    // fused gate+up+GLU MMQ (prefill): hard opt-out for A/B and regression testing
    static const bool disable_moe_mmq = [] { const char * e = getenv("GGML_CUDA_DISABLE_MOE_MMQ_FUSION"); return e != nullptr && std::atoi(e); }();


    // gate + up + GLU, with and without a bias on both lanes.  A scaled pair is threaded or declined lane by lane
    // (see the preamble inside each branch).
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }
            if ((gate_n->src[0] && gate_n->src[1] && ggml_cuda_q4kw_should_use(gate_n->src[0], gate_n->src[1], gate_n, cc)) ||
                    (up_n->src[0] && up_n->src[1] && ggml_cuda_q4kw_should_use(up_n->src[0], up_n->src[1], up_n, cc))) {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = ggml_cuda_get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = ggml_cuda_get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }
            // the fused kernels read an F32 bias; a BF16 bias takes the per-op chain
            if (up_bias_tensor->type != GGML_TYPE_F32 || gate_bias_tensor->type != GGML_TYPE_F32) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }
            // The weight scale is a MUL_MAT operand since upstream a38695013 (src[2] dense / src[3] routed).  This
            // arm THREADS it: each lane's row is multiplied before its bias and before the GLU, exactly the
            // post-multiply ggml_cuda_op_mul_mat_scale would have applied (the fused MMVQ kernel multiplies the
            // reduced row by x_scale[channel] / gate_scale[channel]).
            // Only the forms a kernel can apply are threaded (ggml_cuda_mm_scale_foldable) and only while the fold
            // switch is on (GGML_CUDA_MMVQ_SCALE_FOLD, DIAGNOSTIC.md section 40).  Every other scaled pair keeps the
            // class decline -- the plain matmuls plus the scale pass are the same numbers.  TODO #405.
            const ggml_tensor * up_scale     = ggml_get_src_scale(up_n,   0);
            const ggml_tensor * gate_scale   = ggml_get_src_scale(gate_n, 0);
            const bool          scaled_pair  = up_scale != nullptr || gate_scale != nullptr;
            const bool          scale_thread = ggml_cuda_pair_scale_thread_ok(up_n, gate_n);
            const bool          scale_raw_id = ggml_cuda_pair_scale_needs_raw_ids(up_scale, gate_scale);
            if (scaled_pair && !scale_thread) {
                continue;
            }


            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            // upstream a38695013: for a dense MUL_MAT src[2] is the weight scale, not ids
            const ggml_tensor * ids  = up_n->op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n) && (ids != nullptr || !ggml_cuda_rdna3_5_dense_glu_disabled())) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                // issue #294: the per-lane scale/bias shapes are NOT recognised by the cache's fusion
                // guard, so one lane can be served while the other is staged -- resolve both here.
                ggml_cuda_mm_fusion_args_host fusion_local = fusion_data;
                ggml_tensor src0_c, ids_c, gate_c, gate_ids_c;
                bool stand_down = false;
                const bool arena = fuse_serve_routed(cuda_ctx, glu, src0, fusion_data.gate, ids, &fusion_local, 4,
                                                     &src0_c, &ids_c, &gate_c, &gate_ids_c, &stand_down);
                // a cache-served (in-place) table hands over SLOT ids: a PER-EXPERT scale is indexed by the ids
                // the kernel reads, so it may only be applied when those are the graph's own (the per-op chain
                // applies it with the raw ids from its outer call).  A per-tensor scale has no such coupling (#405).
                // Bias is also indexed by the slot id (`channel_x`): stand down when either lane carries a
                // remapped ids buffer instead of relying on cache_blocks_fusion to decline the chain.
                const bool remapped_bias_ids = arena && (up_bias_tensor != nullptr || gate_bias_tensor != nullptr) &&
                    (ids_c.data != ids->data ||
                     (fusion_local.gate_ids != nullptr && fusion_local.gate_ids->data != ids->data));
                if (stand_down || (arena && scale_raw_id) || remapped_bias_ids) {
                    return 0;
                }
                ggml_cuda_fusion_count(cuda_ctx->device,
                        op == GGML_OP_MUL_MAT ? "MUL_MAT+ADD+GLU_MMVF" : "MUL_MAT_ID+ADD_ID+GLU_MMVF");
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, arena ? &src0_c : src0, src1, arena ? &ids_c : ids, glu, &fusion_local);
                return 4;   // the GLU at i + 4 is the last node the launch writes
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, false, scale_thread) && (ids != nullptr || !ggml_cuda_rdna3_5_dense_glu_disabled())) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mm_fusion_args_host fusion_local = fusion_data;
                ggml_tensor src0_c, ids_c, gate_c, gate_ids_c;
                bool stand_down = false;
                const bool arena = fuse_serve_routed(cuda_ctx, glu, src0, fusion_data.gate, ids, &fusion_local, 5,
                                                     &src0_c, &ids_c, &gate_c, &gate_ids_c, &stand_down);
                // a cache-served (in-place) table hands over SLOT ids: a PER-EXPERT scale is indexed by the ids
                // the kernel reads, so it may only be applied when those are the graph's own (the per-op chain
                // applies it with the raw ids from its outer call).  A per-tensor scale has no such coupling (#405).
                // Bias is also indexed by the slot id (`channel_x`): stand down when either lane carries a
                // remapped ids buffer instead of relying on cache_blocks_fusion to decline the chain.
                const bool remapped_bias_ids = arena && (up_bias_tensor != nullptr || gate_bias_tensor != nullptr) &&
                    (ids_c.data != ids->data ||
                     (fusion_local.gate_ids != nullptr && fusion_local.gate_ids->data != ids->data));
                if (stand_down || (arena && scale_raw_id) || remapped_bias_ids) {
                    return 0;
                }
                if (scaled_pair) {
                    ggml_cuda_pair_scale_trace(up_scale, gate_scale);
                }
                if (ids == nullptr) {
                    ggml_cuda_glu_q8_1_mark(*cuda_ctx, cgraph, i + 4, /*allow_decode=*/true);
                }
                ggml_cuda_fusion_count(cuda_ctx->device,
                        op == GGML_OP_MUL_MAT ? "MUL_MAT+ADD+GLU_MMVQ" : "MUL_MAT_ID+ADD_ID+GLU_MMVQ");
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, arena ? &src0_c : src0, src1, arena ? &ids_c : ids, glu, &fusion_local);
                cuda_ctx->glu_q8_1_node = nullptr;
                cuda_ctx->glu_q8_1_mm   = nullptr;
                return 4;   // the GLU at i + 4 is the last node the launch writes
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            // the weight scale: threaded here, declined for the forms no kernel applies (see the bias block above).
            const ggml_tensor * up_scale     = ggml_get_src_scale(up,   0);
            const ggml_tensor * gate_scale   = ggml_get_src_scale(gate, 0);
            const bool          scaled_pair  = up_scale != nullptr || gate_scale != nullptr;
            const bool          scale_thread = ggml_cuda_pair_scale_thread_ok(up, gate);
            const bool          scale_raw_id = ggml_cuda_pair_scale_needs_raw_ids(up_scale, gate_scale);
            if (scaled_pair && !scale_thread) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            // upstream a38695013: for a dense MUL_MAT src[2] is the weight scale, not ids
            const ggml_tensor * ids  = up->op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            // Q4KW fused gate+up+SwiGLU prefill (RDNA4 default ON; RDNA3 Q4_K opt-in GGML_CUDA_Q4KW=1; T > 32 with guard);
            // below that width the stock fusion arms serve the pair unchanged.
            if (ggml_cuda_q4kw_should_use(up->src[0], src1, up, cc) ||
                    ggml_cuda_q4kw_should_use(gate->src[0], src1, gate, cc)) {
                static const bool q4kw_glu_on = [] { const char * e = getenv("GGML_CUDA_Q4KW_GLU"); return e == nullptr || atoi(e) != 0; }();
                // Narrow-width guard: the fused Q4KW SwiGLU tile (4x1 warps, 64-row) is slower than the
                // separate Q4KW gate/up launches at T <= 64 (Swift Q4_K_S pp64 871 vs 915 t/s with GLU=0,
                // stock 903).  Keep the fused launch for T > 64 where it wins.
                if (q4kw_glu_on && op == GGML_OP_MUL_MAT && ids == nullptr && !scaled_pair &&
                        src1->ne[1] > 64 &&
                        up->src[0]->type == gate->src[0]->type &&
                        ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && ggml_get_op_params_i32(glu, 1) == 0 &&
                        ggml_cuda_q4kw_should_use(up->src[0], src1, up, cc) &&
                        ggml_cuda_q4kw_should_use(gate->src[0], src1, gate, cc)) {
                    ggml_cuda_q4kw_mul_mat_glu(*cuda_ctx, up->src[0], gate->src[0], src1, glu);
                    return 2;
                }
                return 0;
            }

            // MMB fused MoE gate+up+swiglu (pwilkin port). Prefill-only by the shared predicate.
            // MMB does not fold a weight scale, so a scaled pair keeps the per-op chain (declined above).
            if (op == GGML_OP_MUL_MAT_ID && ids != nullptr && !scaled_pair &&
                    ggml_cuda_mmb_supported_glu(gate->src[0], up->src[0], src1, ids, glu)) {
                // TODO #327: the in-place contract.  A cache-served (in-place identity) table lives ONLY in the
                // arena -- the scheduler skipped its copy -- so the fused kernel must read the same arena base
                // the per-op chain would have.  Redirect BOTH lanes together; MIXED (one lane arena, one staged)
                // means a lane's copy was never filled, so stand the fusion down and let the per-op chain, which
                // resolves each table itself, run.  Prefill callers pass no `gate_ids_cpy`, so any slot remap
                // stands down as MIXED regardless of GGML_CUDA_MOE_NONID_GLU (safer than pre-patch up-remap reuse).
                ggml_tensor src0_c, ids_c, gate_c;
                const moe_cache_serve_status serve = moe_cache_fusion_serve(
                    glu, up->src[0], gate->src[0], ids, cuda_ctx->device, cuda_ctx->stream(),
                    &src0_c, &ids_c, &gate_c, /*keep_prefill_l1=*/true);
                if (serve == MOE_CACHE_SERVE_MIXED) {
                    moe_cache_fusion_launched(serve, 0);
                    return 0;
                }
                const ggml_tensor * gw_use  = (serve == MOE_CACHE_SERVE_IN_PLACE) ? &gate_c : gate->src[0];
                const ggml_tensor * uw_use  = (serve == MOE_CACHE_SERVE_IN_PLACE) ? &src0_c : up->src[0];
                const ggml_tensor * ids_use = (serve == MOE_CACHE_SERVE_IN_PLACE) ? &ids_c  : ids;
                const void *    l1_arena_g = nullptr;
                const int32_t * l1_prs_g   = nullptr;
                int             l1_slots_g = 0;
                const void *    l1_arena_u = nullptr;
                const int32_t * l1_prs_u   = nullptr;
                int             l1_slots_u = 0;
                if (moe_cache_has_prefill_l1_staged()) {
                    if (!moe_cache_get_prefill_l1(gw_use, cuda_ctx->device, &l1_arena_g, &l1_prs_g, &l1_slots_g, nullptr)) {
                        moe_cache_materialize_prefill_l1(gw_use->data, cuda_ctx->device, cuda_ctx->stream());
                    }
                    if (!moe_cache_get_prefill_l1(uw_use, cuda_ctx->device, &l1_arena_u, &l1_prs_u, &l1_slots_u, nullptr)) {
                        moe_cache_materialize_prefill_l1(uw_use->data, cuda_ctx->device, cuda_ctx->stream());
                    }
                }
                ggml_cuda_mul_mat_id_mmb_glu(*cuda_ctx, gw_use, uw_use, src1, ids_use, glu,
                                             l1_arena_g, l1_prs_g, l1_slots_g,
                                             l1_arena_u, l1_prs_u, l1_slots_u);
                moe_cache_fusion_launched(serve, 0);
                return 2;   // the GLU at i + 2 is the last node the launch writes
            }
            // RDNA4 FP8 WMMA fused dense gate+up+SwiGLU (opt-in via GGML_CUDA_MMB_FP8=1).
            if (op == GGML_OP_MUL_MAT && ids == nullptr && !scaled_pair &&
                    ggml_cuda_mmb_supported_dense_glu(gate->src[0], up->src[0], src1, glu, cuda_ctx->device, cuda_ctx->capturing)) {
                ggml_cuda_mul_mat_mmb_dense_glu(*cuda_ctx, gate->src[0], up->src[0], src1, glu);
                return 2;
            }
            if (ggml_cuda_should_fuse_mul_mat_vec_f(up) && (ids != nullptr || !ggml_cuda_rdna3_5_dense_glu_disabled())) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                // issue #294: this arm reads F32/F16/BF16 expert weights directly -- the reporter's
                // corrupting path on a BF16-expert layer -- so it must resolve the cache the same way.
                ggml_cuda_mm_fusion_args_host fusion_local = fusion_data;
                ggml_tensor src0_c, ids_c, gate_c, gate_ids_c;
                bool stand_down = false;
                const bool arena = fuse_serve_routed(cuda_ctx, glu, src0, fusion_data.gate, ids, &fusion_local, 4,
                                                     &src0_c, &ids_c, &gate_c, &gate_ids_c, &stand_down);
                // a cache-served (in-place) table hands over SLOT ids: a PER-EXPERT scale is indexed by the ids
                // the kernel reads, so it may only be applied when those are the graph's own (the per-op chain
                // applies it with the raw ids from its outer call).  A per-tensor scale has no such coupling (#405).
                if (stand_down || (arena && scale_raw_id)) {
                    return 0;
                }
                ggml_cuda_fusion_count(cuda_ctx->device,
                        op == GGML_OP_MUL_MAT ? "MUL_MAT+GLU_MMVF" : "MUL_MAT_ID+GLU_MMVF");
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, arena ? &src0_c : src0, src1, arena ? &ids_c : ids, glu, &fusion_local);
                return 2;   // the GLU at i + 2 is the last node the launch writes
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up, false, scale_thread) && (ids != nullptr || !ggml_cuda_rdna3_5_dense_glu_disabled())) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                // issue #294: the decode MoE may read a compact arena + slot-remapped ids instead of the
                // full expert tables.  Resolve BOTH lanes together: a take-over skips the scheduler copy
                // per TABLE, so a one-lane redirect would read a lane nobody filled.
                ggml_cuda_mm_fusion_args_host fusion_local = fusion_data;
                ggml_tensor src0_c, ids_c, gate_c, gate_ids_c;
                bool stand_down = false;
                const bool arena = fuse_serve_routed(cuda_ctx, glu, src0, fusion_data.gate, ids, &fusion_local, 5,
                                                     &src0_c, &ids_c, &gate_c, &gate_ids_c, &stand_down);
                // a cache-served (in-place) table hands over SLOT ids: a PER-EXPERT scale is indexed by the ids
                // the kernel reads, so it may only be applied when those are the graph's own (the per-op chain
                // applies it with the raw ids from its outer call).  A per-tensor scale has no such coupling (#405).
                if (stand_down || (arena && scale_raw_id)) {
                    return 0;
                }
                if (scaled_pair) {
                    ggml_cuda_pair_scale_trace(up_scale, gate_scale);
                }
                if (ids == nullptr) {
                    ggml_cuda_glu_q8_1_mark(*cuda_ctx, cgraph, i + 2, /*allow_decode=*/true);
                }
                ggml_cuda_fusion_count(cuda_ctx->device,
                        op == GGML_OP_MUL_MAT ? "MUL_MAT+GLU_MMVQ" : "MUL_MAT_ID+GLU_MMVQ");
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, arena ? &src0_c : src0, src1, arena ? &ids_c : ids, glu, &fusion_local);
                cuda_ctx->glu_q8_1_node = nullptr;
                cuda_ctx->glu_q8_1_mm   = nullptr;
                return 2;   // the GLU at i + 2 is the last node the launch writes
            }

            // Dense fused gate/up/GLU MMQ (upstream #29948; the write-back relies on the MMA accumulator layout).
            if (!scaled_pair && ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                // TODO #327: this arm is NVIDIA-only (`ggml_cuda_should_fuse_mul_mat_q`'s turing-MMA gate), and
                // the expert cache is not an AMD-only facility, so it carries the same in-place contract.
                ggml_tensor src0_c, ids_c, gate_c;
                const moe_cache_serve_status serve = ids == nullptr ? MOE_CACHE_SERVE_NONE : moe_cache_fusion_serve(
                    glu, src0, gate->src[0], ids, cuda_ctx->device, cuda_ctx->stream(),
                    &src0_c, &ids_c, &gate_c, /*keep_prefill_l1=*/true);
                if (serve == MOE_CACHE_SERVE_MIXED) {
                    moe_cache_fusion_launched(serve, 1);
                    return 0;
                }
                ggml_cuda_fusion_count(cuda_ctx->device,
                        op == GGML_OP_MUL_MAT ? "MUL_MAT+GLU_MMQ" : "MUL_MAT_ID+GLU_MMQ");
                if (serve == MOE_CACHE_SERVE_IN_PLACE) {
                    ggml_cuda_mm_fusion_args_host fusion_local = fusion_data;
                    fusion_local.gate = &gate_c;
                    ggml_cuda_mul_mat_q(*cuda_ctx, &src0_c, src1, &ids_c, glu, &fusion_local);
                } else {
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                }
                moe_cache_fusion_launched(serve, 1);
                return 2;   // the GLU at i + 2 is the last node the launch writes
            }

            // Prefill MMQ path: the mmvq/mmvf fused kernels only handle decode
            // (n_tokens <= MMVQ_MAX_BATCH_SIZE) or F32/F16 src0. For the batched
            // quantized case the gate+up+GLU triple runs as separate ops; fuse it
            // into one MMQ kernel that reads both weight streams and applies the
            // GLU epilogue. The J tile-width caps in mul_mat_q_switch_J are tuned
            // on RDNA4 (gfx1201). RDNA3_5 (Strix Halo, gfx1151) was added after
            // validation 2026-09-05 (coherence IDENTICAL fused-on vs off, pp2048
            // +5.3% / pp16384 +4.6% on Qwen3.6-35B-A3B Q3_K_M ub 2048; the
            // RDNA4-tuned J caps transfer). RDNA3_0 (gfx1100, RX 7900XTX) was
            // added after the 2026-09-05 validation on this box: coherence
            // IDENTICAL, pp2048 +9.4% / pp16384 +7.8%, decode unchanged, and the
            // RDNA4-tuned J caps transfer there too (uncapping regressed pp2048
            // 5405->4819 / pp16384 4487->4070; a Q3_K@96 probe at 5094/4251 also
            // lost to the cap 64).
            const bool moe_mmq_type = src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K ||
                                      src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q8_0 ||
                                      src0->type == GGML_TYPE_Q6_K;
            if (op == GGML_OP_MUL_MAT_ID && ids != nullptr && !scaled_pair && !disable_moe_mmq &&
                    (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA3_0(cc)) && moe_mmq_type &&
                    ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2], src0->ne[0], src0->ne[1])) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                // TODO #327: same in-place contract as the MMB arm above -- the fused MMQ kernel reads both
                // expert streams directly, so it takes the arena copies when the cache serves them in place.
                ggml_tensor src0_c, ids_c, gate_c;
                const moe_cache_serve_status serve = moe_cache_fusion_serve(
                    glu, src0, gate->src[0], ids, cuda_ctx->device, cuda_ctx->stream(),
                    &src0_c, &ids_c, &gate_c, /*keep_prefill_l1=*/true);
                if (serve == MOE_CACHE_SERVE_MIXED) {
                    moe_cache_fusion_launched(serve, 1);
                    return 0;
                }
                ggml_cuda_fusion_count(cuda_ctx->device,
                        op == GGML_OP_MUL_MAT ? "MUL_MAT+GLU_MMQ" : "MUL_MAT_ID+GLU_MMQ");
                if (serve == MOE_CACHE_SERVE_IN_PLACE) {
                    ggml_cuda_mm_fusion_args_host fusion_local = fusion_data;
                    fusion_local.gate = &gate_c;
                    ggml_cuda_mul_mat_q(*cuda_ctx, &src0_c, src1, &ids_c, glu, &fusion_local);
                } else {
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                }
                moe_cache_fusion_launched(serve, 1);
                return 2;   // the GLU at i + 2 is the last node the launch writes
            }
        }
    }
    return 0;
}

// NemoChonk hyper-connection write: nodes i, i+1, i+2 = B (MUL_MAT, the K = 1 update product w x u), A (MUL_MAT, the
// K = n_stream mix of the old streams), ADD (B + A, the new streams), each used once by the next, back to back (the
// model builds B first for this); and when node i+3 is the read of the new streams (a tiny-K MUL_MAT whose src1 is the
// ADD) it is computed in the same kernel.  Values: those of the tiny-K kernel (verified against cuBLAS with
// GGML_CUDA_TINY_K_MM=2) and of k_bin_bcast, so it runs only where the tiny-K kernel is on (mode 1).
// GGML_CUDA_HC_WRITE_FUSE=0: off.
static bool hc_write_fuse_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_HC_WRITE_FUSE"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// the write's nodes i, i+1, i+2 (no launch, no cache): shapes, uses, flags and input/output overlaps
static bool hc_write_match(const ggml_cgraph * cgraph, int i, const ggml_tensor *& B, const ggml_tensor *& A,
                           ggml_tensor *& add) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    B   = cgraph->nodes[i];
    A   = cgraph->nodes[i + 1];
    add = cgraph->nodes[i + 2];
    if (B->op != GGML_OP_MUL_MAT || A->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD) {
        return false;
    }
    if (!(B->flags & GGML_TENSOR_FLAG_COMPUTE) || !(A->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !(add->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    if (!((add->src[0] == B && add->src[1] == A) || (add->src[0] == A && add->src[1] == B))) {
        return false;
    }
    if (!ggml_cuda_mul_mat_tiny_k_ok(B->src[0], B->src[1], B) || !ggml_cuda_mul_mat_tiny_k_ok(A->src[0], A->src[1], A)) {
        return false;
    }
    const int64_t M = A->ne[0];
    if (B->src[0]->ne[0] != 1 || B->ne[0] != M || A->src[0]->ne[0] != M || A->ne[1] != B->ne[1] ||
        add->type != GGML_TYPE_F32 || !ggml_are_same_shape(add, A) || !ggml_is_contiguous(add) ||
        !ggml_is_contiguous(A) || !ggml_is_contiguous(B)) {
        return false;
    }
    // B and A are not written: nothing else may read them
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
        (B->flags & GGML_TENSOR_FLAG_OUTPUT) || (A->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    // the new streams may share memory with B or A (never read) but with no input
    for (const ggml_tensor * t : { B->src[0], B->src[1], A->src[0], A->src[1] }) {
        if (ggml_cuda_tensors_overlap(t, add)) {
            return false;
        }
    }
    return true;
}

// NemoChonk hyper-connection write (nodes i..i+2, hc_write_match) + the read of its new streams (i+3) + RESHAPE, RMS_NORM,
// MUL (i+4..i+6): one kernel (hc_write_read_rms_norm_q8_1_f32, norm.cu) when ggml_cuda_hc_read_norm_q8_1_try_fuse takes
// the read with the write in front (M = 3, RDNA4, its range checks).  Otherwise the write and the read fuse as before.
// GGML_CUDA_HC_WRITE_READ_NORM=0: off (also off with GGML_CUDA_HC_WRITE_FUSE=0 or GGML_CUDA_HC_READ_NORM=0).
static int ggml_cuda_hc_write_read_norm_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_HC_WRITE_READ_NORM"); return e == nullptr || atoi(e) != 0; }();
    const int cc_hwr = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!on || !hc_write_fuse_on() || ggml_cuda_tiny_k_mode() != 1 || i + 6 >= cgraph->n_nodes ||
            !(GGML_CUDA_CC_IS_RDNA3(cc_hwr) || GGML_CUDA_CC_IS_RDNA4(cc_hwr))) {
        return 0;
    }
    const ggml_tensor * B = nullptr;
    const ggml_tensor * A = nullptr;
    ggml_tensor *       add = nullptr;
    if (!hc_write_match(cgraph, i, B, A, add) || A->ne[0] != 3) {
        return 0;
    }
    const ggml_tensor * C = cgraph->nodes[i + 3];
    if (C->op != GGML_OP_MUL_MAT || C->src[1] != add || !(C->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return 0;
    }
    const ggml_cuda_hc_write_args wr = { B, A, add };
    const int n = ggml_cuda_hc_read_norm_q8_1_try_fuse(*cuda_ctx, cgraph, i + 3, &wr);
    if (n) {
        return n + 3;
    }
    const int n_pf = ggml_cuda_hc_read_norm_prefill_try_fuse(*cuda_ctx, cgraph, i + 3, &wr);
    return n_pf ? n_pf + 3 : 0;
}

static int ggml_cuda_hc_write_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int cc_hw = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!hc_write_fuse_on() || ggml_cuda_tiny_k_mode() != 1 ||
            !(GGML_CUDA_CC_IS_RDNA3(cc_hw) || GGML_CUDA_CC_IS_RDNA4(cc_hw))) {
        return 0;
    }
    const ggml_tensor * B   = nullptr;
    const ggml_tensor * A   = nullptr;
    ggml_tensor *       add = nullptr;
    if (!hc_write_match(cgraph, i, B, A, add)) {
        return 0;
    }
    const int64_t M = A->ne[0];
    // the read: written in the same kernel; it may sit exactly on u (each thread reads u[n] before it writes c[n])
    const ggml_tensor * c = nullptr;
    if (i + 3 < cgraph->n_nodes) {
        const ggml_tensor * C = cgraph->nodes[i + 3];
        const ggml_tensor * u = B->src[1];
        if (C->op == GGML_OP_MUL_MAT && (C->flags & GGML_TENSOR_FLAG_COMPUTE) && C->src[1] == add &&
            ggml_cuda_mul_mat_tiny_k_ok(C->src[0], C->src[1], C) &&
            C->src[0]->ne[0] == M && C->src[0]->ne[1] == 1 && ggml_is_contiguous(C->src[0]) &&
            !ggml_cuda_tensors_overlap(C->src[0], add) &&
            !ggml_cuda_tensors_overlap(C, add) && !ggml_cuda_tensors_overlap(C, A->src[1]) &&
            !ggml_cuda_tensors_overlap(C, A->src[0]) && !ggml_cuda_tensors_overlap(C, B->src[0]) &&
            !ggml_cuda_tensors_overlap(C, C->src[0]) &&
            (!ggml_cuda_tensors_overlap(C, u) || (C->data == u->data && C->nb[1] == u->nb[1]))) {
            c = C;
        }
    }
    ggml_cuda_hc_write(*cuda_ctx, B, A, add, c);
    return c ? 3 : 2;
}


// NVIDIA Volta+ only and not cc 12.1, as device or device code (no decode gain there); the group kernel is a stub for the excluded device code and HIP/MUSA don't build it
static bool ggml_cuda_mul_mat_vec_q_group_supported(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc != GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_GB10 &&
        ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA;
}

// a MUL_MAT that an MMVQ group may take, by checks that do not depend on the batch size or GGML_TENSOR_FLAG_COMPUTE
static bool ggml_cuda_mul_mat_vec_q_group_candidate(const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || node->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    for (int s = 2; s < GGML_MAX_SRC; ++s) {
        if (node->src[s]) {
            return false;
        }
    }
    const ggml_tensor * src0 = node->src[0];
    // a view gets its buffer at allocation, so take the buffer of the tensor it views
    const ggml_backend_buffer_t buf = (src0->view_src ? src0->view_src : src0)->buffer;
    return ggml_cuda_mul_mat_vec_q_group_supports_type(src0->type) && ggml_is_matrix(src0) && buf &&
        ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

// whether an ADD or GLU in the next two nodes reads node i, a superset of the bias and gate/up fusions of ggml_cuda_try_fuse
static bool ggml_cuda_mul_mat_fused_with_next(const ggml_cgraph * cgraph, int i) {
    for (int k = i + 1; k < std::min(i + 3, cgraph->n_nodes); ++k) {
        const ggml_tensor * next = cgraph->nodes[k];
        if (next->op != GGML_OP_ADD && next->op != GGML_OP_GLU) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (next->src[s] == cgraph->nodes[i]) {
                return true;
            }
        }
    }
    return false;
}

// whether node j can run before nodes [first, j): it reads none of them and none of them may write memory that it reads
static bool ggml_cuda_can_move_before(const ggml_cgraph * cgraph, int first, int j) {
    const ggml_tensor * node = cgraph->nodes[j];
    for (int k = first; k < j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        // these ops can write srcs that their result does not view (e.g. ggml_internal_cache_fill writes src[1], OPT_STEP_ADAMW writes m and v)
        if (t->op == GGML_OP_CUSTOM || t->op == GGML_OP_OPT_STEP_ADAMW) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            if (src && (t == src || (!ggml_op_is_empty(t->op) && t->view_src && t->view_src == (src->view_src ? src->view_src : src)))) {
                return false;
            }
        }
    }
    return true;
}

// whether node is a MUL_MAT on src1 that ggml_cuda_mul_mat runs with MMVQ, in the form the group takes (the caller checks that src1 is contiguous and 2D)
static bool ggml_cuda_mul_mat_vec_q_groupable(const ggml_tensor * node, const ggml_tensor * src1, const int cc) {
    if (node->src[1] != src1 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(node) ||
            !ggml_cuda_mul_mat_vec_q_group_candidate(node)) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    // the shape checks matter for graphs not built by ggml_mul_mat (ggml-rpc); the row bound keeps a launch's summed row blocks and the kernel's int row indices within INT32_MAX
    if (!ggml_is_contiguous(node) || src0->nb[0] != ggml_type_size(src0->type) || src0->ne[0] != src1->ne[0] ||
            node->ne[0] != src0->ne[1] || node->ne[1] != src1->ne[1] || node->ne[0] > INT32_MAX / MMVQ_MAX_GROUP_SIZE) {
        return false;
    }
    // the order of ggml_cuda_mul_mat for a quantized weight: few-row MMQ, then MMVQ
    return ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, node, cc);
}

// consecutive MUL_MATs on one src1 in the MMVQ path: src1 is quantized once, the MUL_MATs of each weight type run in one launch
static int ggml_cuda_try_fuse_mul_mat_vec_q_group(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;

    ggml_tensor * const * nodes = cgraph->nodes + i;
    const ggml_tensor *   src1  = nodes[0]->src[1];
    // no group with concurrent events: their nodes run on other streams
    if (!ggml_cuda_mul_mat_vec_q_group_supported(cc) || !cuda_ctx->stream_context().concurrent_events.empty() ||
            !ggml_is_contiguous(src1) || src1->ne[1] > MMVQ_MAX_GROUP_BATCH_SIZE || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return 0;
    }

    int n = 0;
    while (n < MMVQ_MAX_GROUP_SIZE && i + n < cgraph->n_nodes && ggml_cuda_mul_mat_vec_q_groupable(nodes[n], src1, cc)) {
        ++n;
    }
    // the last members stay out when a bias or gate/up + GLU fusion after the group reads them
    while (n > 0 && ggml_cuda_mul_mat_fused_with_next(cgraph, i + n - 1)) {
        --n;
    }
    if (n < 2) {
        return 0;
    }

    int out_nodes[MMVQ_MAX_GROUP_SIZE];
    for (int k = 0; k < n; ++k) {
        out_nodes[k] = i + k;
    }
    // src0 can share memory with a member's output on an RPC server (no buffer is marked COMPUTE there); src1 is read only as q8_1 rows
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, out_nodes, n, src1, /*check_inputs =*/ true)) {
        return 0;
    }

    if (ggml_cuda_fusion_stats_enabled(cuda_ctx->device)) {
        ggml_cuda_fusion_count(cuda_ctx->device, ("MUL_MAT_VEC_Q_GROUP_" + std::to_string(n)).c_str());
    }
    ggml_cuda_mul_mat_vec_q_group(*cuda_ctx, nodes, n);
    return n - 1;
}

// the reorder looks for group members in the MMVQ_GROUP_LOOKAHEAD - 1 nodes after the head (like NUM_TO_CHECK in the Vulkan reorder); the farthest member seen so far is 65 nodes away
static constexpr int MMVQ_GROUP_LOOKAHEAD = 80;

bool ggml_cuda_fusion_reorder_mul_mat_vec_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_mul_mat_vec_q_group_supported(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        return false;
    }

    bool grouped = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_mul_mat_vec_q_group_candidate(node) || ggml_cuda_mul_mat_fused_with_next(cgraph, i)) {
            continue;
        }
        int n = 1;
        for (int j = i + 1; j < std::min(i + MMVQ_GROUP_LOOKAHEAD, cgraph->n_nodes) && n < MMVQ_MAX_GROUP_SIZE; ++j) {
            const ggml_tensor * cand = cgraph->nodes[j];
            // stop at a SOFT_MAX or MUL_MAT_ID, as moved outputs would stay allocated across their large intermediates
            if (cand->op == GGML_OP_SOFT_MAX || cand->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cand->src[1] != node->src[1] || !ggml_cuda_mul_mat_vec_q_group_candidate(cand) ||
                    ggml_cuda_mul_mat_fused_with_next(cgraph, j) || !ggml_cuda_can_move_before(cgraph, i + n, j)) {
                continue;
            }
            std::rotate(cgraph->nodes + i + n, cgraph->nodes + j, cgraph->nodes + j + 1);
            ++n;
        }
        grouped = grouped || n > 1;
        i += n - 1;
    }

    return grouped;
}

// WIP NemoChonk prefill campaign (STEP 4 bit 3): fuse the routed up MUL_MAT_ID with its adjacent
// Clamped-ReLU^2 chain (SCALE -> TANH -> SCALE -> RELU -> SQR) into the grouped kernel's epilogue,
// writing the activated F32 result straight into the SQR tensor and skipping the 5 chain nodes.
// The intent is recorded at the matmul node and consumed by the launcher (which keeps the normal
// expert-cache redirect / promise handling); the SCALE node then skips the chain iff the fused
// launch really ran.  Bit-identical to ffn_act_f32_kernel's expression.
static int ggml_cuda_nemochonk_up_act_try_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if (i == 0) {
        cuda_ctx->nmx_up_act_up = nullptr; cuda_ctx->nmx_up_act_out = nullptr; cuda_ctx->nmx_up_act_s1 = nullptr;
        cuda_ctx->nmx_up_act_fused = false;
    }
    if (cuda_ctx->nmx_up_act_s1 != nullptr) {
        if (cgraph->nodes[i] == cuda_ctx->nmx_up_act_s1) {
            const bool fused = cuda_ctx->nmx_up_act_fused;
            cuda_ctx->nmx_up_act_up = nullptr; cuda_ctx->nmx_up_act_out = nullptr; cuda_ctx->nmx_up_act_s1 = nullptr;
            cuda_ctx->nmx_up_act_fused = false;
            return fused ? 4 : 0;
        }
        cuda_ctx->nmx_up_act_up = nullptr; cuda_ctx->nmx_up_act_out = nullptr; cuda_ctx->nmx_up_act_s1 = nullptr;
        cuda_ctx->nmx_up_act_fused = false;
    }
    const int mode = ggml_cuda_nemochonk_mxfp4_expert_mode();
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if ((mode & 9) != 9 || !GGML_CUDA_CC_IS_RDNA4(cc) ||
            ggml_cuda_info().devices[cuda_ctx->device].warp_size != 32 || i + 5 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * up = cgraph->nodes[i];
    if (!up || up->op != GGML_OP_MUL_MAT_ID || up->src[0] == nullptr || up->src[1] == nullptr || up->src[2] == nullptr) {
        return 0;
    }
    if (!ggml_cuda_mmb_supported_mmid(up->src[0], up->src[1], up->src[2], up)) {
        return 0;
    }
    const ggml_tensor * s1 = cgraph->nodes[i + 1];
    const ggml_tensor * th = cgraph->nodes[i + 2];
    const ggml_tensor * s2 = cgraph->nodes[i + 3];
    const ggml_tensor * re = cgraph->nodes[i + 4];
    ggml_tensor *       sq = cgraph->nodes[i + 5];
    if (s1->op != GGML_OP_SCALE || s1->src[0] != up ||
            th->op != GGML_OP_UNARY || ggml_get_unary_op(th) != GGML_UNARY_OP_TANH || th->src[0] != s1 ||
            s2->op != GGML_OP_SCALE || s2->src[0] != th ||
            re->op != GGML_OP_UNARY || ggml_get_unary_op(re) != GGML_UNARY_OP_RELU || re->src[0] != s2 ||
            sq->op != GGML_OP_SQR || sq->src[0] != re ||
            ggml_get_op_params_f32(s1, 1) != 0.0f || ggml_get_op_params_f32(s2, 1) != 0.0f) {
        return 0;
    }
    const int64_t k = ggml_nelements(sq);
    const auto f32c = [k](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == k;
    };
    if (!f32c(up) || !f32c(s1) || !f32c(th) || !f32c(s2) || !f32c(re) || !f32c(sq) ||
            !ggml_are_same_shape(up, sq)) {
        return 0;
    }
    const int idx[6] = { i, i + 1, i + 2, i + 3, i + 4, i + 5 };
    const ggml_op ops[6] = { GGML_OP_MUL_MAT_ID, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
    const int outs[1] = { i + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 6, ops, outs, 1)) {
        return 0;
    }
    const auto span = [](const ggml_tensor * t, uintptr_t & a0, uintptr_t & a1) {
        a0 = (uintptr_t) t->data;
        a1 = a0 + (t->ne[0] - 1)*t->nb[0] + (t->ne[1] - 1)*t->nb[1] + (t->ne[2] - 1)*t->nb[2] + (t->ne[3] - 1)*t->nb[3] + t->nb[0];
    };
    uintptr_t d0, d1;
    span(sq, d0, d1);
    for (const ggml_tensor * t : { up->src[0], up->src[1], up->src[2] }) {
        uintptr_t a0, a1;
        span(t, a0, a1);
        if (a0 < d1 && d0 < a1) {
            return 0;
        }
    }
    cuda_ctx->nmx_up_act_up = up;
    cuda_ctx->nmx_up_act_out = sq;
    cuda_ctx->nmx_up_act_s1 = s1;
    cuda_ctx->nmx_up_act_scale = ggml_get_op_params_f32(s1, 0);
    cuda_ctx->nmx_up_act_softcap = ggml_get_op_params_f32(s2, 0);
    cuda_ctx->nmx_up_act_fused = false;
    return 0;
}

// WIP STEP 5 bit 2: NemoChonk q|k|v GDN input projections write directly into the two-step CONCAT destination
// (concat(q,k) -> concat(...,v)).  The three BF16 dense GEMMs keep their own kernels/arithmetic; only the store
// address and leading dimension change to the concat layout, and the two CONCAT nodes are skipped.  Bit-identical
// to the separate GEMMs plus CONCAT copies (every row's dot product is independent).  Default off; bit 2 (4) of
// LLAMA_NEMOCHONK_STEP5.  Census LLAMA_NEMOCHONK_STEP5_CENSUS=1 prints the fused shape once.
static bool nmx_step5_qkv_direct() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_GDN_QKV_DIRECT");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}
static bool nmx_qkv_mm_ok(const ggml_tensor * t, const ggml_tensor * x) {
    if (t == nullptr || t->op != GGML_OP_MUL_MAT || t->src[0] == nullptr || t->src[1] != x) return false;
    const ggml_tensor * w = t->src[0];
    if (w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32) return false;
    if (!ggml_is_matrix(w) || !ggml_is_contiguous(w) || !ggml_is_contiguous_rows(x) || !ggml_is_contiguous(t)) return false;
    if (t->ne[2] != 1 || t->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) return false;
    if (w->ne[0] != x->ne[0] || t->ne[0] != w->ne[1] || t->ne[1] != x->ne[1]) return false;
    if (t->ne[0] <= 64 || t->ne[0] % 64 != 0 || t->ne[1] <= 64) return false;
    if (w->buffer == nullptr || ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
    if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return false;
    return true;
}
static int ggml_cuda_nemochonk_qkv_dst_try_fuse(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i) {
    if (!nmx_step5_qkv_direct()) return 0;
    const ggml_tensor * cur = cgraph->nodes[i];
    if (ctx->nmx_cat_skip1 != nullptr && cur == ctx->nmx_cat_skip1) {
        ctx->nmx_cat_skip1 = nullptr;
        return 1;   // skip the first CONCAT and the second (verified consecutive by the matcher)
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    const bool rdna3_qkv = GGML_CUDA_CC_IS_RDNA3(cc);
    if (!(rdna3_qkv || GGML_CUDA_CC_IS_RDNA4(cc)) || ggml_cuda_info().devices[ctx->device].warp_size != 32) return 0;
    // the legacy BF16 WMMA dense kernel has no strided store; decline when it is the path that would run
    static const bool legacy = [] { const char * e = getenv("GGML_CUDA_MMB_BF16_LEGACY"); return e != nullptr && e[0] != '\0' && atoi(e) != 0; }();
    if (legacy) return 0;
    // On RDNA3 the BF16 dense MMB path is opt-in (GGML_CUDA_MMB_BF16_DENSE=1); without it the GEMM runs
    // rocBLAS's BF16 compute path, which cannot take the strided store on this arch (mm.cu pref_f32).
    if (rdna3_qkv && !ggml_cuda_mmb_bf16_dense_exact_active()) return 0;
    if (cur->op != GGML_OP_MUL_MAT) return 0;

    const int end = std::min(cgraph->n_nodes, i + 96);
    int c1_idx = -1, c2_idx = -1;
    const ggml_tensor * c1 = nullptr, * c2 = nullptr;
    for (int j = i; j < end && c2_idx < 0; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_CONCAT || ggml_get_op_params_i32(t, 0) != 0 || t->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1) {
            continue;
        }
        const ggml_tensor * sa = t->src[0];
        const ggml_tensor * sb = t->src[1];
        if (sa == nullptr || sb == nullptr) continue;
        const bool a_cat = sa->op == GGML_OP_CONCAT && sa->type == GGML_TYPE_F32;
        const bool b_cat = sb->op == GGML_OP_CONCAT && sb->type == GGML_TYPE_F32;
        if (a_cat == b_cat) continue;
        const ggml_tensor * inner = a_cat ? sa : sb;
        if (j - 1 < i || cgraph->nodes[j - 1] != inner) continue;
        if (inner->src[0] == nullptr || inner->src[1] == nullptr ||
                inner->src[0]->op != GGML_OP_MUL_MAT || inner->src[1]->op != GGML_OP_MUL_MAT) {
            continue;
        }
        c1 = inner; c2 = t; c1_idx = j - 1; c2_idx = j;
    }
    if (c2_idx < 0) return 0;

    const ggml_tensor * pa = c1->src[0];
    const ggml_tensor * pb = c1->src[1];
    const ggml_tensor * pc = (c2->src[0] == c1) ? c2->src[1] : c2->src[0];
    if (pa == pb || pa == pc || pb == pc) return 0;
    const ggml_tensor * x = pa->src[1];
    if (!nmx_qkv_mm_ok(pa, x) || !nmx_qkv_mm_ok(pb, x) || !nmx_qkv_mm_ok(pc, x)) return 0;
    // On RDNA3 only the BF16 dense MMB exact kernel carries the redirected store; rocBLAS's BF16 compute
    // path cannot take it (mm.cu pref_f32), so decline unless all three GEMMs really route to MMB.
    if (rdna3_qkv && !(ggml_cuda_mmb_bf16_dense_exact_active() &&
                       ggml_cuda_mmb_supported_mm(pa->src[0], pa->src[1], pa) &&
                       ggml_cuda_mmb_supported_mm(pb->src[0], pb->src[1], pb) &&
                       ggml_cuda_mmb_supported_mm(pc->src[0], pc->src[1], pc))) return 0;
    if (pa->src[1] != pb->src[1] || pa->src[1] != pc->src[1]) return 0;
    if (pa->src[0]->ne[0] != pb->src[0]->ne[0] || pa->src[0]->ne[0] != pc->src[0]->ne[0]) return 0;
    if (pa->ne[1] != pb->ne[1] || pa->ne[1] != pc->ne[1]) return 0;
    if (c1->ne[0] != pa->ne[0] + pb->ne[0] || c2->ne[0] != c1->ne[0] + pc->ne[0] || c2->ne[1] != pa->ne[1]) return 0;
    if (pa->src[0]->ne[1] != pa->ne[0] || pb->src[0]->ne[1] != pb->ne[0] || pc->src[0]->ne[1] != pc->ne[0]) return 0;

    // locate the three projections' node indices in the scan window
    int i0 = -1, i1 = -1, i2 = -1;
    for (int j = i; j < end && (i0 < 0 || i1 < 0 || i2 < 0); ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t == pa) i0 = j;
        else if (t == pb) i1 = j;
        else if (t == pc) i2 = j;
    }
    if (i0 < 0 || i1 < 0 || i2 < 0) return 0;
    const int imin = std::min(i0, std::min(i1, i2));
    const int imax = std::max(i0, std::max(i1, i2));
    if (i != imin || imax >= c1_idx) return 0;
    for (int idx : { i0, i1, i2, c1_idx }) {
        if (ggml_node_get_use_count(cgraph, idx) != 1 || (cgraph->nodes[idx]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return 0;
    }
    if (c2->buffer == nullptr || x->buffer == nullptr ||
            pa->src[0]->buffer == nullptr || pb->src[0]->buffer == nullptr || pc->src[0]->buffer == nullptr) return 0;
    if (ggml_cuda_tensors_overlap(c2, x)) return 0;
    if (ggml_cuda_tensors_overlap(c2, pa->src[0]) || ggml_cuda_tensors_overlap(c2, pb->src[0]) ||
            ggml_cuda_tensors_overlap(c2, pc->src[0])) return 0;

    // offsets in the final concat layout: concat(dim0) places src[0] at 0 and src[1] at src[0]->ne[0]
    const int64_t c1_base = (c2->src[0] == c1) ? 0 : pc->ne[0];
    const int64_t pa_off = c1_base + ((c1->src[0] == pa) ? 0 : pb->ne[0]);
    const int64_t pb_off = c1_base + ((c1->src[0] == pb) ? 0 : pa->ne[0]);
    const int64_t pc_off = (c2->src[0] == c1) ? c1->ne[0] : 0;

    const ggml_tensor * nodes[3] = { pa, pb, pc };
    const int64_t offs[3] = { pa_off, pb_off, pc_off };
    for (int k = 0; k < 3; ++k) {
        ctx->nmx_cat_node[k] = nodes[k];
        ctx->nmx_cat_ptr[k]  = (float *) c2->data + offs[k];
        ctx->nmx_cat_ldc[k]  = c2->ne[0];
    }
    ctx->nmx_cat_n = 3;
    ctx->nmx_cat_skip1 = c1;
    static const bool census = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_STEP5_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    if (census) {
        static int logged = 0;
        if (__atomic_fetch_add(&logged, 1, __ATOMIC_RELAXED) == 0) {
            GGML_LOG_INFO("NEMOCHONK_STEP5 qkv_direct_store M=%lld,%lld,%lld dst_rows=%lld tokens=%lld\n",
                (long long) pa->ne[0], (long long) pb->ne[0], (long long) pc->ne[0], (long long) c2->ne[0], (long long) c2->ne[1]);
        }
    }
    return 0;
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (const int n_nmx_up_act = ggml_cuda_nemochonk_up_act_try_fuse(cuda_ctx, cgraph, i)) {
        return n_nmx_up_act;
    }
    if (const int n_nmx_qkv = ggml_cuda_nemochonk_qkv_dst_try_fuse(cuda_ctx, cgraph, i)) {
        return n_nmx_qkv;
    }

    // a GET_ROWS batch left to a conv launch (ctx.gdn_grb_rec): at its CONT the conv fold copies it or launches it ahead of
    // the conv; if the fold never ran there (the CONT was skipped by another fusion, or conv fusion is off) it launches here,
    // before this node
    if (cuda_ctx->gdn_grb_rec.cont != nullptr && cgraph->nodes[i] != cuda_ctx->gdn_grb_rec.cont &&
            i > cuda_ctx->gdn_grb_rec.cont_idx) {
        // a fusion that ran past the scanned range could have read the destinations before this launch
        GGML_ASSERT(i <= cuda_ctx->gdn_grb_rec.until + 1 && "a deferred GDN gather batch passed its checked range");
        ggml_cuda_rows_copy_launch(cuda_ctx->gdn_grb_rec.a, cuda_ctx->stream());
        cuda_ctx->gdn_grb_rec = {};
    }
    if (cuda_ctx->gdn_grb_rec.cont != nullptr && cgraph->nodes[i] == cuda_ctx->gdn_grb_rec.cont &&
            (cuda_ctx->gdn_row_rec.g1 == nullptr || cgraph->nodes[i] != cuda_ctx->gdn_row_rec.cont)) {
        const int n = ggml_cuda_gdn_conv_try_fuse(*cuda_ctx, cgraph, i);
        if (cuda_ctx->gdn_grb_rec.cont != nullptr) {
            // the conv fold returned before its CONT branch (GGML_CUDA_DISABLE_CONV_FUSION): the plain CONT runs next
            GGML_ASSERT(n == 0);
            ggml_cuda_rows_copy_launch(cuda_ctx->gdn_grb_rec.a, cuda_ctx->stream());
            cuda_ctx->gdn_grb_rec = {};
        }
        if (n > 0) {
            return n;
        }
    }

    // a recorded replay-row conv (ggml_cuda_gdn_conv_row_decide): its tail CONCAT and its CONT go straight to their folds,
    // ahead of every other fusion, and both must take them (the window was never gathered)
    if (cuda_ctx->gdn_row_rec.g1 != nullptr) {
        if (cgraph->nodes[i] == cuda_ctx->gdn_row_rec.tail_cc) {
            const int n = ggml_cuda_gdn_conv_tail_try_fuse(*cuda_ctx, cgraph, i);
            GGML_ASSERT(n > 0 && "a replay-row conv's tail store must pend");
            return n;
        }
        if (cgraph->nodes[i] == cuda_ctx->gdn_row_rec.cont) {
            const int n = ggml_cuda_gdn_conv_try_fuse(*cuda_ctx, cgraph, i);
            GGML_ASSERT(n > 0 && cuda_ctx->gdn_row_rec.g1 == nullptr && "a replay-row conv must launch at its CONT");
            return n;
        }
    }

    if (ggml_cuda_fusion_disabled(cuda_ctx->device)) {
        return 0;
    }
    // GLU -> Q8_1 marking runs BEFORE the expert-cache stand-down: a GLU followed by a routed down
    // MUL_MAT_ID in the cache band is deliberately not fused into the matmul (the cache stands the
    // routed fold down), but the GLU kernel itself can still publish the down's Q8_1 activation.
    ggml_cuda_glu_q8_1_mark(*cuda_ctx, cgraph, i);
    if (ggml_cuda_cache_blocks_fusion(cuda_ctx, cgraph, i)) {
        cuda_ctx->mwr_fold_experts = nullptr;
        return 0;
    }
    // MoE down + weighted reduction fold (owned by moe-weighted-reduction.cu): arms the down MUL_MAT_ID, fuses no node
    ggml_cuda_mwr_fold_mark(*cuda_ctx, cgraph, i);
    // a skipped GDN norm whose gate node was passed (taken by another fusion) or left in an earlier graph
    if (cuda_ctx->gdn_norm_pending != nullptr && (i == 0 || i > cuda_ctx->gdn_norm_gate_at)) {
        GGML_ABORT("GDN norm %s was skipped but its gate node was never reached", cuda_ctx->gdn_norm_pending->name);
    }
    // a norm the GDN launch took whose nodes were not reached in order (or left in an earlier graph)
    if ((cuda_ctx->gdn_ng_rn != nullptr || cuda_ctx->gdn_ng_gate_at >= 0) && (i == 0 || i > cuda_ctx->gdn_ng_gate_at)) {
        GGML_ABORT("GDN norm produced by the GDN launch but its nodes were never skipped");
    }
    if (const int n_gdn_ng = ggml_cuda_gdn_ng_skip(cuda_ctx, cgraph, i)) {
        return n_gdn_ng;
    }
    // While the GDN launch's norm is taken, no fusion may start before its gate node: one that spanned the gate would
    // consume it unskipped (the abort above).  The same window as the pending-norm guard below.
    if (cuda_ctx->gdn_ng_gate_at >= 0 && i < cuda_ctx->gdn_ng_gate_at) {
        return 0;
    }
    // A request is for the launch at its own GDN node only: drop one that node's launch did not take, before any other
    // node (a GDN launched from another node -- e.g. the beta-sigmoid fusion -- or the next graph) can consume it.
    if (cuda_ctx->gdn_ng_req.gdn != nullptr && (i == 0 || cgraph->nodes[i] != cuda_ctx->gdn_ng_req.gdn)) {
        cuda_ctx->gdn_ng_req = {};
    }
    ggml_cuda_gdn_ng_arm(cuda_ctx, cgraph, i);   // at a GATED_DELTA_NET node, ahead of the fusions that launch it
    // ahead of every other matcher, so the skip and the gate decide on the same nodes
    if (const int n_gdn_norm_skip = ggml_cuda_gdn_norm_gate_skip(cuda_ctx, cgraph, i)) {
        return n_gdn_norm_skip;
    }
    ggml_cuda_gdn_norm_gate_census_decline(cuda_ctx, cgraph, i);   // census only, and only with the SILU switch off
    if (const int n_gdn_norm_gate = ggml_cuda_gdn_norm_gate_try_fuse(cuda_ctx, cgraph, i)) {
        return n_gdn_norm_gate;
    }
    if (const int n_gdn_norm_gate_bf16 = ggml_cuda_gdn_norm_gate_bf16_try_fuse(cuda_ctx, cgraph, i)) {
        return n_gdn_norm_gate_bf16;
    }
    if (const int n_attn_gate = ggml_cuda_attn_gate_bf16_try_fuse(cuda_ctx, cgraph, i)) {
        return n_attn_gate;
    }
    // A skipped GDN output norm is recomputed by the gate kernel, which reads xn and w directly, so its own
    // MUL node is dead: skip it too instead of letting it run unfused over a norm output nobody wrote.
    if (cuda_ctx->gdn_norm_pending != nullptr && cgraph->nodes[i] == cuda_ctx->gdn_norm_pending) {
        return 1;
    }
    // While a norm is pending, no other fusion may start before its gate node: one that spanned the gate
    // would consume it, leaving the skipped norm uncomputed (the two aborts above then fire).  The window
    // is [MUL_MAT, RESHAPE] on the only graph this fires on (qwen4exp; measured span 4, no exceptions), so
    // the nodes run unfused and the cost is one plain matmul per GDN layer.  This makes the abort checks
    // unreachable rather than merely unlikely, so they stay as tripwires.
    if (cuda_ctx->gdn_norm_pending != nullptr && i < cuda_ctx->gdn_norm_gate_at) {
        return 0;
    }

    // A SCALED matmul (upstream a38695013 moved the weight scale onto the matmul operand, src[2+i] / src[3+i]) must
    // not enter a fused arm that does not thread that scale: the arm elides the graph node that would have applied it
    // (ggml_cuda_op_mul_mat_scale runs as that node's own forward pass), or reads the output in-register, and the
    // numbers come out wrong with no error anywhere -- output that depends on which folds a layout happened to allow
    // (issue #408, TODO #405, T-47).  The arms that DO thread it are the matmul launchers themselves, the one fusion
    // that carries the MoE down scale (the down + weighted-reduction fold, armed ABOVE this point and served from
    // inside the MUL_MAT_ID launch), and the gate+up pair folds.  So a scaled node runs the pair folds and NOTHING
    // else: every other arm -- the ones between here and the pair folds in the normal flow, and everything after them
    // -- is skipped for it.  A model without weight scales never reaches any of this.
    if (ggml_cuda_mm_scaled(cgraph->nodes[i])) {
        return ggml_cuda_gate_up_pair_try_fuse(cuda_ctx, cgraph, i);
    }

    // the Inkling 2 chain fusions (short conv, depth mix, loop controller, l2 clip, situ) -- re-homed from
    // upstream's fusion.cu, which this delivery does not carry (block 10 owns the one dispatcher).  Placed
    // behind the delivery's ordering-critical early-outs above, as upstream places it behind its own.
    if (int n = ggml_cuda_dflash_conv_try_fuse(*cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (const int n_hc_wrn = ggml_cuda_hc_write_read_norm_try_fuse(cuda_ctx, cgraph, i)) {
        return n_hc_wrn;
    }
    if (const int n_hc_write = ggml_cuda_hc_write_try_fuse(cuda_ctx, cgraph, i)) {
        return n_hc_write;
    }
    if (const int n_hc_read = ggml_cuda_hc_read_norm_q8_1_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_hc_read;
    }
    if (const int n_hc_read_pf = ggml_cuda_hc_read_norm_prefill_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_hc_read_pf;
    }
    if (const int n_nc_front = ggml_cuda_nc_gdn_front_try_fuse(cuda_ctx, cgraph, i)) {
        return n_nc_front;
    }
    if (const int n_nc_tail = ggml_cuda_nc_gdn_tail_try_fuse(cuda_ctx, cgraph, i)) {
        return n_nc_tail;
    }
    if (const int n_nc_tail_pf = ggml_cuda_nc_gdn_tail_prefill_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_nc_tail_pf;
    }
    if (const int n_cont_gate = ggml_cuda_cont_gate_q8_1_try_fuse(cuda_ctx, cgraph, i)) {
        return n_cont_gate;
    }

    // fused gate+up+GLU MMQ (prefill): the arm and its own opt-out live in ggml_cuda_gate_up_pair_try_fuse

    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;

    ggml_tensor * node = cgraph->nodes[i];

    // HC_COMBINE -> BF16 HC_MIX (GGML_CUDA_FUSE_HC_COMBINE_MIX=0: off): the combine and the mixer's norm in one kernel
    if (const int n_hc_combine_mix = ggml_cuda_hc_combine_mix_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_hc_combine_mix;
    }

    // GDN snapshot CPYs already written by the direct conv kernel (GGML_CUDA_DISABLE_GDN_CONV_SNAP=1: off)
    if (ggml_cuda_gdn_conv_snap_try_fuse(cgraph, i)) {
        return 1;
    }
    // rs_replay conv tail store (CONCAT + CPY into the cache row) written by the window-form conv launch at its CONT
    // (GGML_CUDA_GDN_CONV_REPLAY_TAIL=0: off); ahead of the batched copy, which would otherwise take the CPY
    if (const int n_gdn_tail = ggml_cuda_gdn_conv_tail_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_gdn_tail;
    }

    // batched copy (GGML_CUDA_FUSE_CPY_BATCH=0: off): consecutive same-layout f32 copies as one launch
    if (const int n_cpy_batch = ggml_cuda_cpy_batch_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_cpy_batch;
    }

    // Upstream fused shared-expert MMVQ (owned by mmvq.cu).
    if (const int n_shared_expert = ggml_cuda_match_shared_expert_try_fuse(*cuda_ctx, cgraph, i)) {
        ggml_cuda_fusion_count(cuda_ctx->device, "MUL_MAT_ID+GLU+MUL_MAT+GLU_SHARED");
        return n_shared_expert;
    }

    // Prefill indexer head reduction (relu + head-sum) for the qwen4exp sparse-attention graph.
    if (const int n_idx_relu_sum = ggml_cuda_indexer_relu_sum_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_idx_relu_sum;
    }

    // Depthwise causal conv1d fusions (qwen4exp GDN + PLE), ported from the halo-box
    // reference: the CONCAT(state, x) materialization and the SSM_CONV / tap-mul-add
    // chain are replaced by a direct kernel that reads state+x and writes the conv
    // output (+ silu).  The CONCAT is still partially materialized for the recurrent
    // snapshot copies (its tail only).  Prefill only (T >= 256, C % 256 == 0).
    // A/B / bisect kill switch: GGML_CUDA_DISABLE_CONV_FUSION=1.
    // The GDN conv of a decode / verify step on upstream's one-SET_ROWS snapshot store as one kernel, ahead of the direct conv
    // (gdn-conv-store.cu; GGML_CUDA_FUSE_GDN_CONV_STORE=0: off)
    if (const int n_gdn_store = ggml_cuda_gdn_store_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_gdn_store;
    }
    if (const int n_ple_conv = ggml_cuda_ple_conv_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_ple_conv;
    }
    if (const int n_gdn_conv = ggml_cuda_gdn_conv_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_gdn_conv;
    }

    // upstream 4f9c6e7bf: the conv-state and GDN-prologue chain fusions.  Placed after the delivery's GDN
    // conv / store arms so those claim the shapes they serve first; their node gathers reorder the graph only
    // where the delivery's arms decline.
    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (node->op == GGML_OP_CONCAT || ggml_cuda_is_cast(node)) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // Narrow-row RMS norm (ncols <= 256, >= 4096 rows) and its sigmoid-gated form, ported from the
    // halo-box reference (Phase-1 item 4): 8 rows per 256-thread block instead of one block per row,
    // which is block-scheduling bound for the model's per-head norms.  Bit-identical to
    // rms_norm_f32<256,{true,false}> (same per-warp xor trees + 8-partial xor tree).
    // A/B / bisect kill switch: GGML_CUDA_DISABLE_NORM_ROWS=1.
    if (const int n_norm_rows = ggml_cuda_norm_rows_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_norm_rows;
    }

    // qwen4exp IQ4_NL/Q8_0 routed down projection followed by the 10-expert weighted sum (ported
    // from halo-box/strix-llama.cpp): compute all selected experts for one output row in a wave and
    // apply their routing weights immediately, avoiding the [n_embd, n_used] intermediate and its
    // separate reduction launch. Hard opt-out (A/B, regression testing). Single-token only
    // (n_tokens == 1, gate in ggml_cuda_mul_mat_id_weighted_rdna3_5_ok).
    // qwen4exp routed down projection + 10-expert weighted sum (owned by mmvq.cu).
    // GGML_CUDA_DISABLE_WEIGHTED_DOWN=1 turns it off.
    if (const int n_weighted_down = ggml_cuda_mul_mat_id_weighted_down_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_weighted_down;
    }

    // Two consecutive MUL_MAT(_ID) nodes sharing src1/ids (owned by mmq.cu).
    // GGML_PAIR_OFF / GGML_PAIR_DENSE_OFF are the A/B kill switches.
    if (const int n_mm_q_pair = ggml_cuda_mul_mat_q_pair_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_mm_q_pair;
    }

    if (const int n_mwr = ggml_cuda_moe_weighted_reduction_try_fuse(*cuda_ctx, cgraph, i)) {
        ggml_cuda_fusion_count(cuda_ctx->device, "MOE_WEIGHTED_REDUCTION");
        return n_mwr;
    }

    // gemma4's attention tail: the post-attention norm + residual and the three norms of its output in one launch
    // (norm.cu; graph_optimize puts the two FFN input norms behind the router norm). GGML_CUDA_FUSE_NORM_HUB=0: off.
    if (const int n_hub = ggml_cuda_rms_norm_hub_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_hub;
    }

    // gemma4's FFN tail: three chained norms (+ the layer scale) in one launch (norm.cu).  Ahead of the verify band's
    // ADD+RMS_NORM->q8_1 arm below, which would otherwise take the last residual ADD of this chain and leave the three
    // norms as separate launches.  GGML_CUDA_FUSE_NORM3=0: off.
    if (const int n_norm3 = ggml_cuda_rms_norm3_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_norm3;
    }

    // Verify band: the residual ADD in front of such a norm is folded into the norm kernel (norm surface).
    // GGML_CUDA_FUSE_ADD_RMS_Q8=0 turns it off.
    if (const int n_add_rms_q8 = ggml_cuda_add_rms_q8_1_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_add_rms_q8;
    }

    // rms_norm + norm-weight MUL whose output feeds an mmvq matmul (norm surface).
    // GGML_CUDA_DISABLE_NORM_Q8_1=1 turns it off.
    if (const int n_norm_q8_1 = ggml_cuda_norm_q8_1_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_norm_q8_1;
    }

    // UNARY(sigmoid) beta -> GATED_DELTA_NET (GGML_CUDA_FUSE_GDN_BETA_SIGMOID=0: off; gdn surface)
    if (const int n_gdn_beta_sig = ggml_cuda_gdn_beta_sigmoid_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_gdn_beta_sig;
    }
    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache (gdn surface)
    if (const int n_gdn_cpy = ggml_cuda_gdn_cache_cpy_try_fuse(*cuda_ctx, cgraph, i)) {
        ggml_cuda_fusion_count(cuda_ctx->device, "GATED_DELTA_NET+CPY");
        return n_gdn_cpy;
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache (ssm-scan surface)
    if (const int n_ssm_cpy = ggml_cuda_ssm_scan_cache_cpy_try_fuse(*cuda_ctx, cgraph, i)) {
        ggml_cuda_fusion_count(cuda_ctx->device, "SSM_SCAN+CPY");
        return n_ssm_cpy;
    }

    // routed SWIGLU -> MMQ down feed (owned by mmq.cu; MMB stands it down for its fused GLU).
    if (const int n_swiglu_mmq = ggml_cuda_mul_mat_q_swiglu_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_swiglu_mmq;
    }
    // dense SWIGLU -> MUL_MAT that runs as mmq (owned by mmq.cu). GGML_CUDA_FUSE_SWIGLU_MMQ=0 off.
    if (const int n_swiglu_mmq_dense = ggml_cuda_mul_mat_q_swiglu_dense_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_swiglu_mmq_dense;
    }

    // shexp down MUL_MAT + router MUL_MAT + topk-moe: the down rows as extra blocks of the router + topk launch (RDNA3/RDNA4;
    // GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN default on, =0 off; GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT default on, =0 legacy
    // Q8_0 + F32 + T==4 + 512 experts only).  The down node runs through its own dispatch with the router launch armed;
    // a route that does not take it launches as it does today and the router + topk launch follows.
    static const bool shexp_down_on  = [] { const char * e = getenv("GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN"); return e == nullptr || atoi(e) != 0; }();
    static const bool shexp_down_ext = [] { const char * e = getenv("GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT"); return e == nullptr || atoi(e) != 0; }();
    // the compute stream only: the router + topk outputs are written on the down node's stream
    const int cc_shexp = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (shexp_down_on && node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes && cuda_ctx->curr_stream_no == 0 &&
            (GGML_CUDA_CC_IS_RDNA3(cc_shexp) || GGML_CUDA_CC_IS_RDNA4(cc_shexp))) {
        ggml_tensor * router = cgraph->nodes[i + 1];
        if (router->op == GGML_OP_MUL_MAT) {
            const int64_t   n_tokens    = node->ne[1];
            const ggml_type down_type   = node->src[0]->type;
            const ggml_type router_type = router->src[0]->type;
            const int64_t   n_experts   = router->src[0]->ne[1];
            const bool down_type_ok   = down_type == GGML_TYPE_Q8_0 || (shexp_down_ext && (down_type == GGML_TYPE_Q5_0 || down_type == GGML_TYPE_IQ4_NL));
            const bool router_type_ok = router_type == GGML_TYPE_F32 || (shexp_down_ext && router_type == GGML_TYPE_BF16);
            const bool n_tokens_ok    = shexp_down_ext ? (n_tokens >= 1 && n_tokens <= 4) : (n_tokens == 4);
            // Gate 76 (gate-router-topk.sh) requires the co-launch to stay inert on 256-expert models.
            const bool n_experts_ok   = n_experts == 512;
            if (down_type_ok && n_tokens_ok && ggml_nrows(node) == n_tokens &&
                    router->ne[1] == n_tokens && router_type_ok && n_experts_ok) {
                ggml_cuda_topk_moe_match m;
                const int n_topk = ggml_cuda_topk_moe_match_at(cgraph, i + 2, m);
                bool reads_down = false;
                for (int j = i + 1; n_topk && j <= i + 1 + n_topk && !reads_down; ++j) {
                    for (int k = 0; k < GGML_MAX_SRC; ++k) {
                        const ggml_tensor * s = cgraph->nodes[j]->src[k];
                        if (s != nullptr && (s == node || s->view_src == node)) {
                            reads_down = true;
                        }
                    }
                }
                // the down output must not overlap anything the router + topk blocks read or write in the same launch
                const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
                        return false;
                    }
                    const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
                    const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
                    return a0 < b1 && b0 < a1;
                };
                const bool overlap = n_topk && (overlaps(node, router->src[0]) || overlaps(node, router->src[1]) ||
                                                overlaps(node, m.logits) || overlaps(node, m.weights) || overlaps(node, m.ids));
                if (n_topk && !reads_down && !overlap && ggml_cuda_router_topk_moe_ok(*cuda_ctx, router, m.logits, m.bias, m.args) &&
                        ggml_nrows(m.logits) == n_tokens) {
                    ggml_cuda_router_topk_launch L;
                    ggml_cuda_router_topk_moe_prepare(*cuda_ctx, router, m.weights, m.ids, m.denom, m.scale, m.bias, m.args, L);
                    ggml_cuda_router_shexp_arm(node, &L);
                    const bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                    const bool taken = ggml_cuda_router_shexp_taken();
                    GGML_ASSERT(ok);
                    if (!taken) {
                        ggml_cuda_router_topk_moe_launch(*cuda_ctx, L);
                    }
                    if (ggml_cuda_fusion_stats_enabled(cuda_ctx->device)) {
                        ggml_cuda_fusion_count(cuda_ctx->device, ggml_cuda_topk_moe_label(m.args).c_str());
                    }
                    // the per-device graph threads share these counters (log only)
                    static std::atomic<int> n_taken{0}, n_declined{0};
                    const int nt = taken ? ++n_taken : n_taken.load();
                    const int nd = taken ? n_declined.load() : ++n_declined;
                    if (getenv("GGML_CUDA_ROUTER_TOPK_LOG") != nullptr && (nt + nd == 1 || nt + nd == 1000)) {
                        fprintf(stderr, "GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN: %d co-launched, %d declined by the down dispatch\n", nt, nd);
                    }
                    return n_topk + 1;
                }
            }
        }
    }

    // router MUL_MAT (1..4 tokens) + topk-moe in one launch (owned by topk-moe.cu)
    if (node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes) {
        ggml_cuda_topk_moe_match m;
        if (const int n_topk = ggml_cuda_topk_moe_match_at(cgraph, i + 1, m)) {
            if (ggml_cuda_router_topk_moe_ok(*cuda_ctx, node, m.logits, m.bias, m.args) && ggml_nrows(m.logits) <= TOPK_MOE_ROWS_PER_BLOCK) {
                if (ggml_cuda_fusion_stats_enabled(cuda_ctx->device)) {
                    ggml_cuda_fusion_count(cuda_ctx->device, ggml_cuda_topk_moe_label(m.args).c_str());
                }
                ggml_cuda_op_router_topk_moe(*cuda_ctx, node, m.weights, m.ids, m.denom, m.scale, m.bias, m.args);
                return n_topk;
            }
        }
    }

    //topk-moe
    {
        ggml_cuda_topk_moe_match m;
        if (const int n_topk = ggml_cuda_topk_moe_match_at(cgraph, i, m)) {
            if (ggml_cuda_fusion_stats_enabled(cuda_ctx->device)) {
                ggml_cuda_fusion_count(cuda_ctx->device, ggml_cuda_topk_moe_label(m.args).c_str());
            }
            ggml_cuda_op_topk_moe(*cuda_ctx, m.logits, m.weights, m.ids, m.denom, m.scale, m.bias, m.args);
            return n_topk - 1;
        }
    }

    //RoPE + view + set-rows
    static const bool disable_rope_setrows = [] { const char * e = getenv("GGML_CUDA_DISABLE_ROPE_SETROWS"); return e != nullptr && std::atoi(e); }();
    if (!disable_rope_setrows && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_fusion_count(cuda_ctx->device, "ROPE+VIEW+SET_ROWS");
        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // RoPE + cast
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_fusion_count(cuda_ctx->device, "ROPE+CPY");
        ggml_cuda_op_rope_fused(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 1]);
        return 1;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    static const bool disable_snake = [] { const char * e = getenv("GGML_CUDA_DISABLE_SNAKE"); return e != nullptr && std::atoi(e); }();
    if (!disable_snake && ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_fusion_count(cuda_ctx->device, "MUL+SIN+SQR+MUL+ADD");
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    static const bool disable_fused_addmul = [] { const char * e = getenv("GGML_CUDA_DISABLE_FUSED_ADDMUL"); return e != nullptr && std::atoi(e); }();
    if (!disable_fused_addmul && (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL)) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            // The fused kernel reads every source of the elided chain into the last node's output in one launch.
            // A source buffer that overlaps that output (partial alias: the allocator reuses a dead operand's range
            // for the final ADD/MUL) is a read/write race between threads -- refuse such a chain.  A LoRA adapter
            // appends an extra MUL_MAT and an ADD to a projection, turning (projection + adapter_add) + residual
            // into a 2-node chain whose adapter operand can land inside the residual output buffer.
            const int out_nodes[1] = { i + n_fuse - 1 };
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_fuse, out_nodes, 1)) {
                ggml_tensor fused_node;
                memcpy(&fused_node, node, sizeof(ggml_tensor));
                for (int j = 0; j < n_fuse - 1; ++j) {
                    fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
                }
                fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
                if (ggml_cuda_fusion_stats_enabled(cuda_ctx->device)) {
                    std::string label = ggml_op_name(node->op);
                    for (int j = 1; j < n_fuse; ++j) {
                        label += '+';
                        label += ggml_op_name(node->op);
                    }
                    ggml_cuda_fusion_count(cuda_ctx->device, label.c_str());
                }
                if (node->op == GGML_OP_ADD) {
                    ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
                } else {
                    ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
                }
                return n_fuse - 1;
            }
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    // SSM conv-input fusion (owned by mmvq.cu). GGML_CUDA_DISABLE_SSM_CONV_IN=1 turns it off.
    if (const int n_ssm_conv_in = ggml_cuda_ssm_conv_in_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_ssm_conv_in;
    }

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    // the gate+up pair folds: the one arm family that THREADS a matmul's weight scale (r491, TODO #405)
    if (const int n_pair = ggml_cuda_gate_up_pair_try_fuse(cuda_ctx, cgraph, i)) {
        return n_pair;
    }

    // Q4KW multi-projection (Q/K/V) at eligible shapes over Q4_K/Q5_K/Q6_K weights (RDNA4; RDNA3 Q4_K opt-in)
    if (const int n_q4kw_multi = ggml_cuda_q4kw_multi_try_fuse(cuda_ctx, cgraph, i)) {
        return n_q4kw_multi;
    }
    // gate and up of a dense FFN, or Q, K and V, at 9..16 tokens (RDNA3_0): the matmuls in one launch
    if (const int n_few_multi = ggml_cuda_mmq_few_multi_try_fuse(cuda_ctx, cgraph, i)) {
        return n_few_multi;
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // TQ1_0 / TQ2_0 decode (tq.cu): gate + up + SWIGLU, or two or three matmuls over the same src1, in one launch
    if (const int n_tq = ggml_cuda_tq_try_fuse(cuda_ctx, cgraph, i)) {
        return n_tq;
    }

    // Dual-output mmvq fusion (owned by mmvq.cu).  The row concat runs first (the submitter's order, measured identical to
    // the reverse on gfx1100/gfx1201 -- see the block-15 notes in patches/README.md): it appends the rows of two more
    // same-src1 matmuls to the largest weight's launch, while the dual-output keeps the equal-height pair it owns.
    if (const int n_row_concat = ggml_cuda_mul_mat_row_concat_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_row_concat;
    }
    if (const int n_gdn_epi = ggml_cuda_gdn_epi_verify_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_gdn_epi;
    }
    if (const int n_dual_output = ggml_cuda_mul_mat_dual_output_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_dual_output;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? ggml_cuda_get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias->type != GGML_TYPE_F32) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            // upstream a38695013: for a dense MUL_MAT src[2] is the weight scale, not ids
            const ggml_tensor * ids  = mm_node->op == GGML_OP_MUL_MAT_ID ? mm_node->src[2] : nullptr;

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                // issue #294: the routed projection (optionally with a per-expert scale/bias) reads the
                // expert table directly; a taken-over lane lives only in the arena.
                ggml_cuda_mm_fusion_args_host fusion_local = fusion_data;
                ggml_tensor src0_c, ids_c, gate_c;
                bool stand_down = false;
                const bool arena = fuse_serve_routed(cuda_ctx, out_node, src0, nullptr, ids, &fusion_local, 5,
                                                     &src0_c, &ids_c, &gate_c, nullptr, &stand_down);
                if (stand_down) {
                    break;
                }
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, arena ? &src0_c : src0, src1, arena ? &ids_c : ids,
                                        out_node, &fusion_local);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // MoE down fold (owned by mmvq.cu). GGML_CUDA_DISABLE_MOE_DOWN_FOLD=1 turns it off.
    if (const int n_moe_down_fold = ggml_cuda_moe_down_fold_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_moe_down_fold;
    }

    // Pair of L2 norms over two views of the same tensor (the SSM conv output
    // q/k slices). The view source is an external compute tensor, so the
    // subgraph helper cannot express the pattern; check the wiring manually.
    // Pair of L2 norms over two views of the same tensor (owned by norm.cu).
    // GGML_CUDA_DISABLE_L2_NORM_PAIR=1 turns it off.
    if (const int n_l2_norm_pair = ggml_cuda_l2_norm_pair_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_l2_norm_pair;
    }

    // SSM gated delta net: gate = softplus(alpha*x + dt) * a, beta = sigmoid(beta*x).
    // Two small Q8_0 projections over the same input plus the gating chain, fused
    // into one kernel. Both outputs feed only the gated delta net kernel.
    // SSM gate/beta verify-band fusion (owned by mmvq.cu).
    // The same chain over a merged ssm_beta_alpha weight (owned by mmvq.cu).
    if (const int n_gate_beta_merged = ggml_cuda_gate_beta_merged_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_gate_beta_merged;
    }
    if (const int n_gate_beta = ggml_cuda_gate_beta_verify_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_gate_beta;
    }
    // The same pair with BF16 projections (owned by mmvf.cu).
    if (const int n_gate_beta_bf16 = ggml_cuda_gate_beta_bf16_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_gate_beta_bf16;
    }
    // The shared-expert gate GEMV with the sigmoid / mul / add after it (owned by mmvf.cu).
    if (const int n_shexp_gate = ggml_cuda_shexp_gate_sigmoid_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_shexp_gate;
    }

    // Shared-expert output chain: down projection + gate + gating + residual
    // adds. dst = down(swiglu) * sigmoid(gate(x)) + moe_out + ffn_residual.
    //
    // This is DISJOINT from upstream's fused shared-expert MMVQ
    // (ggml_cuda_match_shared_expert / the MUL_MAT_ID branch above, base bed0a8566),
    // which folds the routed+shared gate/up pair and writes the shared GLU; this
    // matcher consumes that GLU plus the shared gate_inp sigmoid.  Both fire on the
    // same layer (verified gfx1201 `-sm layer`, Qwen3.6-35B-A3B Q8_0: upstream
    // 200x + this 160x on one 2-token pass).  Under `-sm tensor` the routed expert
    // is sharded while the shared expert is mirrored, so the routed/shared n_ff
    // differs and the upstream arm stands down; this one still runs.  The
    // LLAMA_HC_BLK16 MWR merge (default off) consumes the ffn_out ADD and so
    // intentionally replaces this epilogue when it is armed.  (wip/shared-expert-fusion-reconcile.)
    //
    // Decode/verify band.  The fused gate reduction (shexp_gate_sigmoid) does not
    // reproduce the order of the standalone mmvq/MUL_MAT it replaces, so the fused and the
    // unfused chain are not bit-identical - and a 1-token decode and an n-token verify of
    // the same MoE layer must be.  The fused kernels are therefore token-generic and pinned
    // to the single-token reduction order, and the whole band (n_tokens <= MMVQ_MAX_BATCH_SIZE)
    // takes the fused path: the multi-token path no longer runs the unfused chain.  Worth +3.1%
    // decode on Qwen3.6-35B-A3B (tg128 101.6 vs 98.5 t/s), and the verify widths gain the same
    // epilogue.  The unfused chain remains the reference; set
    // GGML_CUDA_DISABLE_SHEXP_DOWN_GATE=1 to compare against it (then decode and verify differ,
    // as before the 2026-09-11 band amendment).  Hard opt-out for A/B too.
    // Shared-expert output chain (owned by mmvq.cu). GGML_CUDA_DISABLE_SHEXP_DOWN_GATE=1 off.
    if (const int n_shexp_down = ggml_cuda_shexp_down_gate_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_shexp_down;
    }

    // mul_mat + add, with an optional view (reshape) node between the matmul and the add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        // view (reshape) between the matmul and the add
        const bool has_view = i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE;

        if (has_view) {
            // use ggml_can_fuse_subgraph: views in the subgraph are allowed here
            const ggml_op ops[3] = { op, GGML_OP_RESHAPE, bias_op };
            const int out_nodes[] = { i + 2 };
            if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, out_nodes, 1) || cgraph->nodes[i + 1]->src[0] != cgraph->nodes[i]) {
                continue;
            }
        } else {
            if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
                continue;
            }
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[has_view ? i + 2 : i + 1];

        // the add reads the matmul output directly, or through the view
        ggml_tensor * mm_or_view = has_view ? cgraph->nodes[i + 1] : mm_node;

        // The mmvq/mmvf fusion kernels are told to write into bias_node, but the
        // shape checks below (and ggml_cuda_should_fuse_mul_mat_vec_*) look at
        // mm_node.  Without a view those are the same tensor, so the guard is
        // sound.  With one they are not: a reshape can move the tokens between
        // dimensions, so a matmul that looks like a single-column GEMV
        // (ne = [n,1,2]) can be paired with an add whose destination is
        // ne = [n,2,1].  The kernels index the destination by ne[1]/ne[2] and
        // assert on exactly this (mmvq.cu: GGML_ASSERT(ids || dst->ne[1] == 1)).
        // Require the destination to satisfy the same constraint the kernels
        // assert before fusing through a view.  The single-sequence case is
        // unaffected.  (PR #15 / DanoPTT.)
        if (has_view) {
            const ggml_tensor * ids_node = mm_node->src[2];
            if (( ids_node && bias_node->ne[2] != 1) ||
                (!ids_node && bias_node->ne[1] != 1)) {
                continue;
            }
        }

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_or_view) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_or_view) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_or_view) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        // upstream a38695013: for a dense MUL_MAT src[2] is the weight scale, not ids
        const ggml_tensor * ids  = mm_node->op == GGML_OP_MUL_MAT_ID ? mm_node->src[2] : nullptr;

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(bias_node->src[0], bias_node->src[1]) ||
                !ggml_cuda_bias_has_dst_strides(bias_tensor, bias_node))) {
            continue;
        }

        // the fused kernels read an F32 bias; MMVQ and MMVF also read a BF16 bias (e.g. the residual) of a BF16 result
        // the kernels read the bias from memory, so the bias cannot be the matmul result
        const bool bias_bf16 = bias_tensor->type == GGML_TYPE_BF16 && bias_op == GGML_OP_ADD &&
            mm_node->type == GGML_TYPE_BF16 && bias_node->type == GGML_TYPE_BF16;
        if ((bias_tensor->type != GGML_TYPE_F32 && !bias_bf16) || bias_tensor == mm_node) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        // MMVF reads all of src1 while it writes the result
        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node) && !ggml_cuda_tensors_overlap(bias_node, src1)) {
            // issue #294: same contract as the gate+up+GLU arms -- a routed lane may exist only in the arena.
            ggml_cuda_mm_fusion_args_host fusion_local = fusion_data;
            ggml_tensor src0_c, ids_c, gate_c;
            bool stand_down = false;
            const bool arena = fuse_serve_routed(cuda_ctx, bias_node, src0, nullptr, ids, &fusion_local, 4,
                                                 &src0_c, &ids_c, &gate_c, nullptr, &stand_down);
            if (stand_down) {
                break;
            }
            ggml_cuda_fusion_count(cuda_ctx->device,
                    op == GGML_OP_MUL_MAT ? "MUL_MAT+ADD_MMVF" : "MUL_MAT_ID+ADD_ID_MMVF");
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, arena ? &src0_c : src0, src1, arena ? &ids_c : ids, bias_node, &fusion_local);
            fused_mul_mat_vec = true;
            fused_node_count  = has_view ? 3 : 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mm_fusion_args_host fusion_local = fusion_data;
            ggml_tensor src0_c, ids_c, gate_c;
            bool stand_down = false;
            const bool arena = fuse_serve_routed(cuda_ctx, bias_node, src0, nullptr, ids, &fusion_local, 5,
                                                 &src0_c, &ids_c, &gate_c, nullptr, &stand_down);
            if (stand_down) {
                break;
            }
            ggml_cuda_fusion_count(cuda_ctx->device,
                    op == GGML_OP_MUL_MAT ? "MUL_MAT+ADD_MMVQ" : "MUL_MAT_ID+ADD_ID_MMVQ");
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, arena ? &src0_c : src0, src1, arena ? &ids_c : ids, bias_node, &fusion_local);
            fused_mul_mat_vec = true;
            fused_node_count  = has_view ? 3 : 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (const int n_fwht_q8_1 = ggml_cuda_fwht_q8_1_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_fwht_q8_1;
    }

    if (const int n_fa_had = ggml_cuda_fa_had_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_fa_had;
    }

    const bool kv_allow_v = cuda_ctx->curr_stream_no == 0 && cuda_ctx->stream_context().concurrent_events.empty();
    // V's Hadamard rotation (64-wide, fwht_cuda) directly in front of the K chain + K and V cache writes (the order the
    // QK rotate leaves with a quantized KV cache): the K kernel rotates the V row itself, so the FWHT launch goes away.
    // The rotated F32 V is only read by those cache writes (single use).  Same FWHT and quantization code: bit-identical.
    // GGML_CUDA_FUSE_V_FWHT=0: off.
    if (node->op == GGML_OP_ROPE) {
        if (const int n_rf = ggml_cuda_rope_fwht_count(cgraph, i, kv_allow_v, ggml_cuda_info().devices[cuda_ctx->device].warp_size)) {
            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, nullptr, nullptr, node, nullptr, cgraph->nodes[i + 2],
                                                 n_rf >= 5 ? cgraph->nodes[i + 5] : nullptr, n_rf == 7 ? cgraph->nodes[i + 7] : nullptr);
            return n_rf;
        }
    }
    if (kv_allow_v && ggml_cuda_v_fwht_fold_at(*cuda_ctx, cgraph, i)) {
        if (cuda_ctx->qk_pend_graph == cgraph && cuda_ctx->qk_pend_j == i) {
            // the layer's Q norm+rope+FWHT, deferred at its own node (see below): one launch for both
            const int qi = cuda_ctx->qk_pend_i;
            cuda_ctx->qk_pend_graph = nullptr;
            ggml_cuda_op_rms_norm_mul_rope_qk_pair_fwht(*cuda_ctx,
                cgraph->nodes[qi], cgraph->nodes[qi + 1], cgraph->nodes[qi + 2], cgraph->nodes[qi + 4],
                cgraph->nodes[i + 2], cgraph->nodes[i + 3], cgraph->nodes[i + 4], cgraph->nodes[i + 6],
                cgraph->nodes[i + 9], cgraph->nodes[i + 11], node);
            return 11;
        }
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, cgraph->nodes[i + 2], cgraph->nodes[i + 3], cgraph->nodes[i + 4], nullptr,
                                             cgraph->nodes[i + 6], cgraph->nodes[i + 9], cgraph->nodes[i + 11], nullptr, node);
        return 11;
    }
    if (const int n_kv = ggml_cuda_rms_norm_mul_rope_fwht_set_rows_count(cgraph, i, kv_allow_v, ggml_cuda_info().devices[cuda_ctx->device].warp_size)) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 4],
                                             cgraph->nodes[i + 7], n_kv == 10 ? cgraph->nodes[i + 9] : nullptr);
        return n_kv - 1;
    }

    if (ggml_cuda_should_fuse_rms_norm_mul_rope_fwht(cgraph, i)) {
        // Quantized KV cache, QK rotate order: Q chain (RMS_NORM, MUL, ROPE, RESHAPE, Hadamard) at i, its RESHAPE and V's
        // 2-D view (no kernels), then V's rotation + the K chain + K / V cache writes at j = i + 7 (ggml_cuda_v_fwht_fold_at).
        // Defer Q to j and run both in one launch (rms_norm_mul_rope_f32_qk_pair<.., fwht_n, true>): each block runs the
        // single launch's body, so the results are the same.  Nothing runs in between; the pair kernel's writes (Q's
        // rotation, the K / V cache rows) must not touch what the other half reads.  GGML_CUDA_QK_PAIR_FWHT=0: off.
        static const bool pair_fwht_on = [] { const char * e = getenv("GGML_CUDA_QK_PAIR_FWHT"); return e == nullptr || atoi(e) != 0; }();
        const int j = i + 7;
        if (pair_fwht_on && kv_allow_v && cuda_ctx->qk_pend_graph == nullptr && j + 12 <= cgraph->n_nodes &&
                ggml_cuda_is_view_or_noop(cgraph->nodes[i + 5]) && ggml_cuda_is_view_or_noop(cgraph->nodes[i + 6]) &&
                ggml_cuda_v_fwht_fold_at(*cuda_ctx, cgraph, j)) {
            const ggml_tensor * q_norm = node;
            const ggml_tensor * q_mul  = cgraph->nodes[i + 1];
            const ggml_tensor * q_rope = cgraph->nodes[i + 2];
            const ggml_tensor * q_had  = cgraph->nodes[i + 4];
            const ggml_tensor * v_had  = cgraph->nodes[j];
            const ggml_tensor * k_norm = cgraph->nodes[j + 2];
            const ggml_tensor * k_mul  = cgraph->nodes[j + 3];
            const ggml_tensor * k_rope = cgraph->nodes[j + 4];
            const ggml_tensor * k_had  = cgraph->nodes[j + 6];
            const ggml_tensor * k_sr   = cgraph->nodes[j + 9];
            const ggml_tensor * v_sr   = cgraph->nodes[j + 11];
            const ggml_tensor * q_mul_src = q_mul->src[0] == q_norm ? q_mul->src[1] : q_mul->src[0];
            const ggml_tensor * k_mul_src = k_mul->src[0] == k_norm ? k_mul->src[1] : k_mul->src[0];
            const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
                if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
                    return false;
                }
                const int64_t a0 = (int64_t) a->data, a1 = a0 + ggml_nbytes(a);
                const int64_t b0 = (int64_t) b->data, b1 = b0 + ggml_nbytes(b);
                return a0 < b1 && b0 < a1;
            };
            const ggml_tensor * k_reads[] = { k_norm->src[0], k_mul_src, k_rope->src[1], k_rope->src[2], k_sr->src[1], v_had->src[1], v_sr->src[1] };
            const ggml_tensor * q_reads[] = { q_norm->src[0], q_mul_src, q_rope->src[1], q_rope->src[2] };
            // (no op_params comparison as in ggml_cuda_qk_pair_k_at: each half of the pair carries its own rope arguments)
            bool ok = q_rope->src[1] == k_rope->src[1] && q_rope->src[2] == k_rope->src[2] &&
                      q_norm->src[0]->ne[2] == k_norm->src[0]->ne[2] && q_norm->src[0]->ne[3] == k_norm->src[0]->ne[3] &&
                      q_had->src[0]->ne[0] == k_had->src[0]->ne[0];
            for (const ggml_tensor * r : k_reads) {
                ok = ok && !overlap(q_had, r);
            }
            for (const ggml_tensor * r : q_reads) {
                ok = ok && !overlap(k_sr, r) && !overlap(v_sr, r);
            }
            if (ok) {
                cuda_ctx->qk_pend_graph = cgraph;
                cuda_ctx->qk_pend_i     = i;
                cuda_ctx->qk_pend_j     = j;
                return 4;
            }
        }
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_fusion_count(cuda_ctx->device, "RMS_NORM+MUL+ROPE+VIEW+SET_ROWS");
        if (cuda_ctx->qk_pend_graph == cgraph && cuda_ctx->qk_pend_j == i) {
            const int qi = cuda_ctx->qk_pend_i;
            const bool with_v = kv_allow_v && ggml_cuda_rope_set_rows_v_ok(cgraph, i);
            const ggml_tensor * vnorm = cuda_ctx->qk_pend_vnorm;
            cuda_ctx->qk_pend_graph = nullptr;
            cuda_ctx->qk_pend_vnorm = nullptr;
            if (vnorm != nullptr && !with_v) {
                // the pair launch does not write the V row after all: the V norm runs on its own first, as without the fold
                ggml_cuda_op_rms_norm(*cuda_ctx, const_cast<ggml_tensor *>(vnorm));
                vnorm = nullptr;
            }
            ggml_cuda_op_rms_norm_mul_rope_qk_pair(*cuda_ctx, cgraph->nodes[qi], cgraph->nodes[qi + 1], cgraph->nodes[qi + 2],
                                                   node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4],
                                                   with_v ? cgraph->nodes[i + 6] : nullptr, vnorm);
            return with_v ? 6 : 4;
        }
        if (kv_allow_v && ggml_cuda_rope_set_rows_v_ok(cgraph, i)) {
            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4],
                                                 nullptr, nullptr, cgraph->nodes[i + 6]);
            return 6;
        }
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    // GDN gate chain for the verify band: ADD(dt) -> SOFTPLUS -> MUL(a) with per-head broadcasts in one
    // kernel (decode fuses it into ssm_gate_beta).  GGML_CUDA_FUSE_GDN_GATE=0 turns it off.
    // GDN gate chain (owned by unary.cu). GGML_CUDA_FUSE_GDN_GATE=0 turns it off.
    if (const int n_gdn_gate = ggml_cuda_add_softplus_mul_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_gdn_gate;
    }

    // NOTE: RMS_NORM + SCALE is fused upstream now (ggml_cuda_op_rms_norm_scale_fused,
    // handled by the ggml_cuda_can_fuse matcher below); block 08's older separate
    // kernel (GGML_CUDA_FUSE_RMS_SCALE) was retired in the r38 re-base.

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_fusion_count(cuda_ctx->device, "RMS_NORM+MUL+ROPE+CPY");
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_fusion_count(cuda_ctx->device, "RMS_NORM+MUL+ROPE");
        if (const int j = ggml_cuda_qk_pair_k_at(cgraph, i, kv_allow_v); j > 0 && cuda_ctx->qk_pend_graph == nullptr) {
            cuda_ctx->qk_pend_graph = cgraph;
            cuda_ctx->qk_pend_i     = i;
            cuda_ctx->qk_pend_j     = j;
            cuda_ctx->qk_pend_vnorm = nullptr;
            if (ggml_cuda_rope_set_rows_v_ok(cgraph, j) && ggml_cuda_qk_pair_vnorm_ok(cgraph, i, j)) {
                cuda_ctx->qk_pend_vnorm = cgraph->nodes[i + 3];
                static const bool census_vn = [] { const char * e = getenv("GGML_CUDA_QK_PAIR_CENSUS"); return e != nullptr && atoi(e) != 0; }();
                if (census_vn) {
                    static std::set<std::string> seen;
                    if (seen.emplace(cgraph->nodes[i + 3]->name).second) {
                        GGML_LOG_INFO("VNORM FOLD %s\n", cgraph->nodes[i + 3]->name);
                    }
                }
                return 3;
            }
            return 2;
        }
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    // Layer-norm (GGML_OP_NORM) + MUL (+ ADD), upstream #32454.  This is D4's additive arm: the delivery's
    // narrow-row matcher above claims ONLY RMS_NORM on narrow rows, so the two never compete -- the delivery
    // wins where it matches (it runs ~1100 lines earlier) and upstream's general epilogue is the
    // fall-through here, exactly as r327 ships it.
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_fusion_count(cuda_ctx->device, "NORM+MUL+ADD");
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_fusion_count(cuda_ctx->device, "NORM+MUL");
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        // Muse Glimmer: the next input norm (+ Q8_1) in the same launch (norm.cu). GGML_CUDA_FUSE_NORM_PP=0: off.
        if (const int n_pp = ggml_cuda_rms_norm_post_pre_try_fuse(*cuda_ctx, cgraph, i)) {
            return n_pp;
        }
        ggml_cuda_fusion_count(cuda_ctx->device, "RMS_NORM+MUL+ADD");
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_fusion_count(cuda_ctx->device, "RMS_NORM+MUL");
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_fusion_count(cuda_ctx->device, "RMS_NORM+SCALE");
        // a second RMS_NORM + SCALE over a view of the same tensor with the same shape, strides, eps and scale (the GDN
        // q / k l2 norm), separated only by no-op nodes: both in one launch.  GGML_CUDA_DISABLE_NORM_PAIR=1: off.
        static const bool norm_pair_off = [] { const char * e = getenv("GGML_CUDA_DISABLE_NORM_PAIR"); return e != nullptr && atoi(e) != 0; }();
        // The two views can be assigned to different concurrent branch streams (GGML_CUDA_GRAPH_OPT=1).
        const bool norm_pair_allowed = !norm_pair_off && cuda_ctx->stream_context().concurrent_events.empty();
        const ggml_tensor * x0 = node->src[0];
        int j = i + 2;
        while (norm_pair_allowed && j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE ||
                cgraph->nodes[j]->op == GGML_OP_PERMUTE || cgraph->nodes[j]->op == GGML_OP_TRANSPOSE || cgraph->nodes[j]->op == GGML_OP_NONE)) {
            ++j;
        }
        if (norm_pair_allowed && j + 1 < cgraph->n_nodes && ggml_cuda_can_fuse(cgraph, j, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
            const ggml_tensor * n1 = cgraph->nodes[j];
            const ggml_tensor * x1 = n1->src[0];
            bool same = (x0->type == GGML_TYPE_F32 || x0->type == GGML_TYPE_BF16) && x0->type == x1->type &&
                        x0->view_src && x0->view_src == x1->view_src &&
                        x0->ne[0] < 1024 && memcmp(node->op_params, n1->op_params, sizeof(float)) == 0 &&
                        memcmp(cgraph->nodes[i + 1]->op_params, cgraph->nodes[j + 1]->op_params, 2 * sizeof(float)) == 0;
            for (int k = 0; same && k < 4; ++k) {
                same = x0->ne[k] == x1->ne[k] && x0->nb[k] == x1->nb[k];
            }
            // the second pair must not read the first one's output (it reads a view of the shared parent)
            same = same && x1 != cgraph->nodes[i + 1] && x1->view_src != cgraph->nodes[i + 1];
            if (same) {
                ggml_cuda_op_rms_norm_scale_pair_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[j], cgraph->nodes[j + 1]);
                return j + 1 - i;
            }
        }
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // Fuse the SSM pre-scan chain (owned by mmvq.cu). GGML_CUDA_DISABLE_SSM_PRESCAN=1 turns it off.
    if (const int n_ssm_prescan = ggml_cuda_ssm_prescan_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_ssm_prescan;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_fusion_count(cuda_ctx->device, "SSM_CONV+ADD+UNARY_SILU");
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_fusion_count(cuda_ctx->device, "SSM_CONV+UNARY_SILU");
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    // prefill hyper-connection fusions (DEFAULT ON). Bit-exact vs the unfused chain, verified on the
    // deterministic substrate with a llama_decode harness (pp + 40 greedy steps, logits hashed per
    // step: fused == unfused bit for bit at 6..1400-token prompts). FIXED 2026-09-06: the comb
    // matcher unwrapped the block_out REPEAT to its input, whose buffer the allocator had reused
    // (e.g. for hc_inject) because the standalone REPEAT ran before the fused window - the kernel
    // then read inject's data as block_out. It now reads the live REPEAT output (mul operand).
    // Opt-outs: GGML_CUDA_DISABLE_HC_FUSION=1 (all), GGML_CUDA_DISABLE_HC_MIX=1 / GGML_CUDA_DISABLE_HC_COMB=1.

    // qwen4exp hyper-connection gate GEMM + sigmoid + stream mix: when the HC gate MUL_MAT's only
    // consumer is the sigmoid that opens an hc_mix window, fold the GEMM into the mix kernel - it
    // removes the gate tensor materialization and one launch per layer.  RDNA3 (gfx1100/gfx1151) and,
    // since 2026-09-24, RDNA4 (gfx120x) - the kernel dequantizes the IQ4_NL gate weight and replays
    // the GEMM's BF16 epilogue rounding via the arch-aware `mmb_frag_t`/`mmb_wmma_bf16`/`MMB_ACC_M`
    // shim, so the fusion is bit-identical to the GEMM + sigmoid + mix chain on both.  A/B / bisect:
    // LLAMA_HC_GATEMIX=0.
    // gfx1100 is a port candidate: the gfx11 WMMA builtin is shared with gfx1151, but `gatemix` stays
    // default OFF on RDNA3_0 (mmb_arch_defaults) until a gfx1151/gfx1201 session A/Bs qwen4exp
    // end-to-end; LLAMA_HC_GATEMIX=1 is the opt-in on gfx1100.
    // qwen4exp HC gate GEMM + sigmoid + stream mix (owned by hyperconn.cu). LLAMA_HC_GATEMIX=0 off.
    if (const int n_hc_gate_mix = ggml_cuda_hc_gate_mix_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_hc_gate_mix;
    }
    // qwen4exp hyper-connection stream mix (HC_MIX, prefill): one kernel reads xn/gate once and
    // writes the [n_embd, T] mean of the gated streams.  (hc-mix surface, owner block 10.)
    if (const int n_hc_mix = ggml_cuda_hc_mix_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_hc_mix;
    }
    // qwen4exp under tensor split (prefill): DSV4_HC_POST -> RMS_NORM -> MUL(gamma) in one kernel (norm.cu),
    // bit-identical to the three kernels.  The hc_post output stays an output (the next layer's residual).
    // ggml-cuda.cu's graph optimizer keeps x / residual / post alive until the MUL; the range check below is
    // the tripwire.  GGML_CUDA_HC_POST_RMS=0 kills it, GGML_CUDA_HC_POST_RMS_DEBUG=1 logs every decision.
    //
    // The window is NOT contiguous (view/noop nodes may sit between the three op nodes), so
    // ggml_cuda_check_fusion_memory_ranges() cannot be used as-is: it walks node_idx..node_idx+node_count.
    // This is the same bespoke range check the other multi-output hc windows use (hyperconn.cu), with the two
    // rules from `INVARIANTS.md`: the SPAN of a tensor, not ggml_nbytes() (r225 -- ggml_nbytes() is the dense
    // size and understates a padded view), and no leaf is assumed immutable here (r239 -- a src in the COMPUTE
    // buffer can be a scheduler copy).
    if (node->op == GGML_OP_DSV4_HC_POST && node->src[3] == nullptr) {
        if (ggml_cuda_hc_post_rms_on()) {
            const int limit = std::min(cgraph->n_nodes, i + 16);
            int idxs[16];
            enum ggml_op ops[16];
            int n = 0;
            idxs[n] = i; ops[n++] = node->op;
            int k = i + 1;
            while (k < limit && ggml_cuda_is_view_or_noop(cgraph->nodes[k]) && !ggml_is_empty(cgraph->nodes[k])) {
                ++k;
            }
            ggml_tensor * rms = k < limit ? cgraph->nodes[k] : nullptr;
            if (rms != nullptr && rms->op == GGML_OP_RMS_NORM && rms->src[0] == node) {
                idxs[n] = k; ops[n++] = rms->op;
                int g = k + 1;
                while (g < limit && ggml_cuda_is_view_or_noop(cgraph->nodes[g]) && !ggml_is_empty(cgraph->nodes[g])) {
                    ++g;
                }
                ggml_tensor * mul = g < limit ? cgraph->nodes[g] : nullptr;
                if (mul != nullptr && mul->op == GGML_OP_MUL && (mul->src[0] == rms || mul->src[1] == rms)) {
                    idxs[n] = g; ops[n++] = mul->op;
                    const int outs[2] = { i, g };
                    const ggml_tensor * gamma = mul->src[0] == rms ? mul->src[1] : mul->src[0];
                    auto span = [](const ggml_tensor * t) {
                        size_t s = ggml_type_size(t->type);
                        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                            s += (size_t) (t->ne[d] - 1) * t->nb[d];
                        }
                        return s;
                    };
                    auto overlap = [span](const ggml_tensor * a, const ggml_tensor * b) {
                        const char * a0 = (const char *) a->data; const char * a1 = a0 + span(a);
                        const char * b0 = (const char *) b->data; const char * b1 = b0 + span(b);
                        return a0 < b1 && b0 < a1;
                    };
                    // other blocks still read x (shared by the hc rows) and residual while xn is written; the ONE
                    // allowed overlap is hc_post with residual (same (col,row,token) read-then-write by the same
                    // thread), which is why it is not listed.
                    const char * alias = overlap(mul, node->src[0])   ? "mul<-x"   :
                                         overlap(mul, node->src[1])   ? "mul<-res" :
                                         overlap(mul, node->src[2])   ? "mul<-post":
                                         overlap(mul, node)           ? "mul<-hp"  :
                                         overlap(mul, gamma)          ? "mul<-gam" :
                                         overlap(node, node->src[0])  ? "hp<-x"    :
                                         overlap(node, node->src[2])  ? "hp<-post" :
                                         overlap(node, gamma)         ? "hp<-gam"  : nullptr;
                    const bool canf = alias == nullptr && ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outs, 2);
                    // GGML_CUDA_RMS_NORM_VEC=1 makes the stock rms_norm sum squares per float4, a different order than
                    // this kernel's scalar sum (the stock path for ncols <= 4096 is the scalar 1024-thread one), so the
                    // fusion stands down and the arm keeps the reduction order the option selected.
                    if (canf && !ggml_cuda_rms_norm_vec() && ggml_cuda_op_dsv4_hc_post_rms_fused(*cuda_ctx, node, rms, mul)) {
                        if (ggml_cuda_hc_post_rms_debug()) {
                            GGML_LOG_INFO("hc-post-rms: i=%d fused=1 ncols=%lld hc=%lld tokens=%lld x=%p xn=%p\n",
                                    i, (long long) node->src[0]->ne[0], (long long) node->src[1]->ne[1],
                                    (long long) node->src[0]->ne[1], node->src[0]->data, mul->data);
                        }
                        return g - i;
                    }
                    if (ggml_cuda_hc_post_rms_debug()) {
                        GGML_LOG_INFO("hc-post-rms: i=%d declined=%s ncols=%lld tokens=%lld\n", i,
                                alias ? alias : (!canf ? "can_fuse" : ggml_cuda_rms_norm_vec() ? "rms_vec" : "shape"),
                                (long long) node->src[0]->ne[0], (long long) node->src[0]->ne[1]);
                    }
                }
            }
        }
    }
    // qwen4exp hyper-connection combine+norm fusions (owned by hyperconn.cu).
    if (const int n_hc_comb = ggml_cuda_hc_combine_norm_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_hc_comb;
    }

    // UNARY(sigmoid) -> MUL -> ADD with a per-row gate (GGML_CUDA_FUSE_SIGMOID_MUL_ADD=0: off): one kernel
    if (const int n_sig_mul_add = ggml_cuda_sigmoid_mul_add_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_sig_mul_add;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        const ggml_unary_op uop = ggml_get_unary_op(node);
        const char * label = uop == GGML_UNARY_OP_SILU    ? "UNARY+MUL_SILU" :
                             uop == GGML_UNARY_OP_SIGMOID ? "UNARY+MUL_SIGMOID" :
                                                            "UNARY+MUL_SOFTPLUS";
        ggml_cuda_fusion_count(cuda_ctx->device, label);
        ggml_tensor * mul_node = cgraph->nodes[i + 1];

        // If the product feeds a single decode matmul (directly or via a
        // no-op reshape), write its Q8_1 quantized value instead of the F32
        // output; the matmul launcher finds it via the quantize cache.
        const ggml_tensor * mm = ggml_cuda_find_mul_q8_1_matmul(cgraph, i + 1, mul_node, -1,
                (const ggml_cuda_use_counts *) cuda_ctx->use_counts_cur);
        if (mm != nullptr && !(mm->src[0] && mm->src[1] &&
                ggml_cuda_q4kw_should_use(mm->src[0], mm->src[1], mm,
                        ggml_cuda_info().devices[cuda_ctx->device].cc))) {
            ggml_cuda_op_unary_mul_q8_1(*cuda_ctx, node, mul_node, mm);
            return cgraph->nodes[i + 2] == mm ? 1 : 2;
        }

        ggml_cuda_op_unary_mul(*cuda_ctx, node, mul_node);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_fusion_count(cuda_ctx->device, "UNARY+SQR_RELU");
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // DSV4 hyper-connection post: the two scales and the sigmoid in front of the op are folded into it
    // (upstream's arm; the op itself is `ggml_cuda_op_dsv4_hc_post`, dispatched standalone otherwise).
    // When the post+rms+mul window (GGML_CUDA_HC_POST_RMS, r566) follows, leave the sigmoid/scale chain
    // standalone so the loop reaches the DSV4_HC_POST node and that three-op fusion can take it; taking
    // the post node here would pre-empt the HC_POST_RMS matcher and lose the combined post+norm pass.
    auto hc_post_rms_candidate = [&](int post_idx) -> bool {
        if (!ggml_cuda_hc_post_rms_on() || ggml_cuda_rms_norm_vec() || post_idx >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * post = cgraph->nodes[post_idx];
        if (post->op != GGML_OP_DSV4_HC_POST || post->src[3] != nullptr) {
            return false;
        }
        int k = post_idx + 1;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k]) && !ggml_is_empty(cgraph->nodes[k])) {
            ++k;
        }
        if (k >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_RMS_NORM || cgraph->nodes[k]->src[0] != post) {
            return false;
        }
        const ggml_tensor * rms = cgraph->nodes[k];
        int g = k + 1;
        while (g < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[g]) && !ggml_is_empty(cgraph->nodes[g])) {
            ++g;
        }
        return g < cgraph->n_nodes && cgraph->nodes[g]->op == GGML_OP_MUL &&
            (cgraph->nodes[g]->src[0] == rms || cgraph->nodes[g]->src[1] == rms);
    };

    if (!hc_post_rms_candidate(i + 3) && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_fusion_count(cuda_ctx->device, "SCALE+UNARY+SCALE+DSV4_HC_POST");
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (!hc_post_rms_candidate(i + 2) && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_fusion_count(cuda_ctx->device, "UNARY+SCALE+DSV4_HC_POST");
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (const int n_ffn_act = ggml_cuda_ffn_act_q8_1_try_fuse(cuda_ctx, cgraph, i)) {
        return n_ffn_act;
    }
    if (const int n_ffn_act_f32 = ggml_cuda_ffn_act_f32_try_fuse(cuda_ctx, cgraph, i)) {
        return n_ffn_act_f32;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_fusion_count(cuda_ctx->device, "SCALE+UNARY+SCALE_TANH");
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // scale -> silu/sigmoid unary (owned by unary.cu). Opt-out: GGML_CUDA_SCALE_UNARY=0.
    if (const int n_scale_unary = ggml_cuda_scale_unary_try_fuse(*cuda_ctx, cgraph, i)) {
        return n_scale_unary;
    }

    // consecutive GET_ROWS on one index tensor in one launch (last: every other matcher sees the node first)
    if (const int n_gr_batch = ggml_cuda_get_rows_batch_try_fuse(cuda_ctx, cgraph, i)) {
        return n_gr_batch;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_mul_mat_vec_q_group(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    return 0;
}

// [TAG_CONVERT_SCRATCH]
// the producer of src1: src1 itself or the source of a view/reshape of all of it
static const ggml_tensor * ggml_cuda_convert_producer(const ggml_tensor * src1) {
    if ((src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0) {
        return src1->view_src;
    }
    return src1;
}

const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_type type) {
    if (ctx.curr_stream_no != 0 || !ggml_is_contiguous(src1)) {
        return nullptr;
    }

    const ggml_tensor * producer = ggml_cuda_convert_producer(src1);
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(producer);
    if (scratch == nullptr || producer->type != src1->type || producer->data != src1->data ||
            ggml_nelements(producer) != ggml_nelements(src1) || producer->ne[0] != src1->ne[0]) {
        return nullptr;
    }

    // written in the current graph_compute call, for all rows of src1
    if (ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) != ggml_nrows(src1) ||
            ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) != type) {
        return nullptr;
    }

    return scratch->data;
}

// A fused kernel at node j can write the dst of later nodes (bias, GLU, shared expert) while it reads src1.
// Keep the scratch alive over the nodes that depend on j, so those dsts do not overlap it.
static int ggml_cuda_convert_chain_end(const ggml_cgraph * cgraph, int j) {
    constexpr int horizon = 8;

    const ggml_tensor * chain[horizon + 1] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;

    for (int k = j + 1; k < cgraph->n_nodes && k <= j + horizon; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            for (int c = 0; c < n_chain && !depends; ++c) {
                depends = node->src[s] != nullptr && (node->src[s] == chain[c] || node->src[s]->view_src == chain[c]);
            }
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }

    return end;
}

void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CONVERT_SCRATCH");
        return env == nullptr || atoi(env) != 0;
    }();

    // producers: the MUL of a fused RMS_NORM -> MUL, it writes q8_1 rows for MMVQ
    struct producer_info {
        int norm; // the RMS_NORM, the MUL is norm + 1
        int last; // the last node that may read the converted rows, -1 if none
    };
    std::unordered_map<const ggml_tensor *, producer_info> producers;

    for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        if (node->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node)) {
            continue;
        }
        // a link left from an earlier split of the same graph
        mul->extra = nullptr;

        // only checks that do not depend on the batch size, the norm kernel checks the rest
        const int64_t ne0 = mul->ne[0];
        if (!enabled || (mul->type != GGML_TYPE_F32 && mul->type != GGML_TYPE_BF16) || ne0 % QK8_1 != 0 || ne0 > 4*4096) {
            continue;
        }
        producers[mul] = { i, -1 };
    }

    if (producers.empty()) {
        return;
    }

    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        if (!ggml_is_quantized(src0->type) || !ggml_is_contiguous(src1)) {
            continue;
        }
        auto it = producers.find(ggml_cuda_convert_producer(src1));
        if (it != producers.end() && j > it->second.norm + 1 && it->first->ne[0] == src1->ne[0]) {
            it->second.last = std::max(it->second.last, ggml_cuda_convert_chain_end(cgraph, j));
        }
    }

    for (auto & [producer, info] : producers) {
        if (info.last < 0) {
            continue;
        }
        // sized for the largest MMVQ batch, so the size does not depend on the batch size
        const int64_t ne0_padded = GGML_PAD(producer->ne[0], MATRIX_ROW_PADDING);
        const size_t  nbytes     = (size_t) MMVQ_MAX_BATCH_SIZE * ne0_padded/QK8_1 * sizeof(block_q8_1);
        ggml_tensor * scratch = params->add_scratch(params->user_data, nbytes, cgraph->nodes[info.norm], cgraph->nodes[info.last]);
        const_cast<ggml_tensor *>(producer)->extra = scratch;
        scratch->extra = const_cast<ggml_tensor *>(producer);
    }
}

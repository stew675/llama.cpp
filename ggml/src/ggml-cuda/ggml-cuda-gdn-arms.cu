#include "common-context.cuh"
#include "graph.cuh"            // ggml_cuda_stream_context (the concurrent-region guard)
// The GDN family's SSM fusion arms: the conv-input fold and the conv + l2_norm + gate/beta pre-scan chain.
//
// Split out of mmvq.cu (an upstream hub) by the patch-restructure campaign, T4 / LAYER-MAP.md §5.2 item H-1:
// these are the GDN family's matchers, they were implemented in F2's hottest TU, and every symbol they touch is
// either common.cuh or one of mmvq's public entry points -- so the move is verbatim and the call is DOWNWARD
// (F3 -> F2), the direction the layer rule allows.  Nothing here is a kernel: the launches they set up stay in
// mmvq.cu behind `ggml_cuda_mul_mat_vec_q` / `ggml_cuda_op_ssm_conv_l2_gatebeta`.
#include "common.cuh"
#include "gdn-conv.cuh"              // ggml_cuda_gdn_conv_match (the pre-scan reads the conv pattern's node indices)
#include "mmvq.cuh"                 // ggml_cuda_mul_mat_vec_q, _should_fuse_mul_mat_vec_q, op_ssm_conv_l2_gatebeta,
                                    // the table-id enum + host selector, mmvq_gdn_epi_{type,m,find,log}
#include "mmvq-rdna.cuh"            // mmvq_rdna3_0_small_m_weight (self-contained; needs the enum from mmvq.cuh)
#include "ggml-cuda-gdn-arms.cuh"

#include <cstdlib>                  // getenv / atoi (the two kill switches)

// SSM conv-input fusion: the qkv_mixed MUL_MAT output feeds the last row of an interleaved
// [conv_kernel_size, channels] conv input (via view nodes and a dim-0 CONCAT); fold the concat into
// the mmvq epilogue.  Returns the number of nodes to skip (j - i), 0 otherwise.
// GGML_CUDA_DISABLE_SSM_CONV_IN=1 turns it off.
int ggml_cuda_ssm_conv_in_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_ssm_conv_in = [] { const char * e = getenv("GGML_CUDA_DISABLE_SSM_CONV_IN"); return e != nullptr && std::atoi(e); }();
    ggml_tensor * node = cgraph->nodes[i];
    if (disable_ssm_conv_in || node->op != GGML_OP_MUL_MAT || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !ggml_cuda_should_fuse_mul_mat_vec_q(node)) {
        return 0;
    }
    const int scan_end = std::min(cgraph->n_nodes, i + 8);
    for (int j = i + 1; j < scan_end; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op != GGML_OP_CONCAT || n->op_params[0] != 0) {
            continue;
        }
        if (n->type != GGML_TYPE_F32) {
            continue;
        }
        const ggml_tensor * s1 = n->src[1];
        while (s1 != nullptr && s1->view_src != nullptr) {
            s1 = s1->view_src;
        }
        if (s1 != node) {
            continue;
        }
        const ggml_tensor * s0 = n->src[0];
        while (s0 != nullptr && s0->view_src != nullptr) {
            s0 = s0->view_src;
        }
        if (s0 == nullptr || s0->op != GGML_OP_GET_ROWS || s0->type != GGML_TYPE_F32) {
            continue;
        }
        // the GDN direct conv takes this concat (decode included on RDNA4 / RDNA3_0): it reads the plain matmul output
        // and the conv state itself, so this epilogue must not consume the concat (it would skip the plain store)
        ggml_cuda_gdn_conv_match gdn_m;
        if (ggml_cuda_gdn_conv_match_at_concat(cgraph, j, gdn_m)) {
            continue;
        }
        // conv_input [cs, C] = states [(cs-1)*C] + qkv [C], dim 0
        const int64_t C = n->ne[1] * n->ne[2] * n->ne[3];
        const int64_t cs = n->ne[0];
        if (cs < 2 || n->ne[1] != s1->ne[0]) {
            continue;
        }
        const int64_t src0_elems = s0->ne[0] * s0->ne[1] * s0->ne[2];
        const int64_t src1_elems = s1->ne[0] * s1->ne[1] * s1->ne[2];
        if (src0_elems != (cs - 1) * C || src1_elems != C) {
            continue;
        }
        int out_nodes[] = { j };
        if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, j - i + 1, out_nodes, 1)) {
            continue;
        }
        // the conv states GET_ROWS must be scheduled before this matmul so the epilogue reads
        // fresh states (the read is not a graph edge)
        bool states_ready = false;
        for (int k = 0; k < i; ++k) {
            if (cgraph->nodes[k] == s0) {
                states_ready = true;
                break;
            }
        }
        if (!states_ready) {
            continue;
        }
        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.conv_input       = n;
        fusion_data.conv_states      = s0;
        fusion_data.conv_kernel_size = cs;
        ggml_cuda_mul_mat_vec_q(ctx, node->src[0], node->src[1], node->src[2], node, &fusion_data);
        return j - i;
    }
    return 0;
}

// Fuse the SSM pre-scan chain: conv+silu, l2_norm(q,k) and the gate/beta projections (decode only).
// One kernel instead of ssm_conv, l2_norm_pair and ssm_gate_beta.  Returns 15 when fused.
// GGML_CUDA_DISABLE_SSM_PRESCAN=1 turns it off.
// The decode-only conv + l2 norm + gate / beta prescan fusion at SSM_CONV node i: whether it would take the node
// (ggml_cuda_ssm_prescan_try_fuse with launch = false).  Also consulted by the GDN direct conv, which steps aside for it.
static int ggml_cuda_ssm_prescan_impl(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i);

bool ggml_cuda_ssm_prescan_match_at(const ggml_cgraph * cgraph, int i) {
    return ggml_cuda_ssm_prescan_impl(nullptr, cgraph, i) != 0;
}

int ggml_cuda_ssm_prescan_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    return ggml_cuda_ssm_prescan_impl(&ctx, cgraph, i);
}

static int ggml_cuda_ssm_prescan_impl(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_ssm_prescan = [] { const char * e = getenv("GGML_CUDA_DISABLE_SSM_PRESCAN"); return e != nullptr && std::atoi(e); }();
    ggml_tensor * node = cgraph->nodes[i];
    if (disable_ssm_prescan || node->op != GGML_OP_SSM_CONV || node->type != GGML_TYPE_F32 || node->ne[1] != 1 ||
            i + 15 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * silu     = cgraph->nodes[i + 1];
    const ggml_tensor * q_view   = cgraph->nodes[i + 2];
    const ggml_tensor * q_norm   = cgraph->nodes[i + 3];
    const ggml_tensor * k_view   = cgraph->nodes[i + 4];
    const ggml_tensor * k_norm   = cgraph->nodes[i + 5];
    const ggml_tensor * v_view   = cgraph->nodes[i + 6];
    const ggml_tensor * alpha_w  = cgraph->nodes[i + 7];
    const ggml_tensor * alpha_v  = cgraph->nodes[i + 8];
    const ggml_tensor * bias     = cgraph->nodes[i + 9];
    const ggml_tensor * softplus = cgraph->nodes[i + 10];
    const ggml_tensor * gate_mul = cgraph->nodes[i + 11];
    const ggml_tensor * gate_v   = cgraph->nodes[i + 12];
    const ggml_tensor * beta_w   = cgraph->nodes[i + 13];
    const ggml_tensor * beta_v   = cgraph->nodes[i + 14];
    const ggml_tensor * beta_sig = cgraph->nodes[i + 15];

    const bool wiring_ok =
        silu->op == GGML_OP_UNARY && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && silu->src[0] == node &&
        q_view->op == GGML_OP_VIEW && q_view->view_src == silu &&
        q_norm->op == GGML_OP_L2_NORM && q_norm->src[0] == q_view &&
        k_view->op == GGML_OP_VIEW && k_view->view_src == silu &&
        k_norm->op == GGML_OP_L2_NORM && k_norm->src[0] == k_view &&
        v_view->op == GGML_OP_VIEW && v_view->view_src == silu &&
        alpha_w->op == GGML_OP_MUL_MAT &&
        alpha_v->op == GGML_OP_RESHAPE && alpha_v->src[0] == alpha_w &&
        bias->op == GGML_OP_ADD && (bias->src[0] == alpha_v || bias->src[1] == alpha_v) &&
        softplus->op == GGML_OP_UNARY && ggml_get_unary_op(softplus) == GGML_UNARY_OP_SOFTPLUS && softplus->src[0] == bias &&
        gate_mul->op == GGML_OP_MUL && (gate_mul->src[0] == softplus || gate_mul->src[1] == softplus) &&
        gate_v->op == GGML_OP_RESHAPE && gate_v->src[0] == gate_mul &&
        beta_w->op == GGML_OP_MUL_MAT &&
        beta_v->op == GGML_OP_RESHAPE && beta_v->src[0] == beta_w &&
        beta_sig->op == GGML_OP_UNARY && ggml_get_unary_op(beta_sig) == GGML_UNARY_OP_SIGMOID && beta_sig->src[0] == beta_v &&
        alpha_w->src[1] == beta_w->src[1];

    const ggml_tensor * dt    = nullptr;
    const ggml_tensor * ssm_a = nullptr;
    if (wiring_ok) {
        if (bias->src[0] == alpha_v) {
            dt = bias->src[1];
        } else if (bias->src[1] == alpha_v) {
            dt = bias->src[0];
        }
        if (gate_mul->src[0] == softplus) {
            ssm_a = gate_mul->src[1];
        } else if (gate_mul->src[1] == softplus) {
            ssm_a = gate_mul->src[0];
        }
    }

    // the conv output is split into q [head_k_dim, n_qk_heads], k and v; the
    // channel bases and dims must match the kernel layout
    const int64_t n_qk_ch = q_view->ne[0] * q_view->ne[1];
    const bool type_ok =
        dt && ssm_a &&
        node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
        node->src[1]->ne[0] >= 2 && node->src[1]->ne[0] <= 15 &&
        q_norm->type == GGML_TYPE_F32 && k_norm->type == GGML_TYPE_F32 &&
        silu->type == GGML_TYPE_F32 &&
        alpha_w->src[0]->type == GGML_TYPE_Q8_0 && beta_w->src[0]->type == GGML_TYPE_Q8_0 &&
        alpha_w->src[1]->type == GGML_TYPE_F32 && alpha_w->src[1]->ne[1] == 1 &&
        gate_mul->type == GGML_TYPE_F32 && beta_sig->type == GGML_TYPE_F32 &&
        alpha_w->src[0]->ne[0] == beta_w->src[0]->ne[0] &&
        alpha_w->src[0]->ne[1] == beta_w->src[0]->ne[1] &&
        q_view->ne[0] == 128 && k_view->ne[0] == 128 && v_view->ne[0] == 128 &&
        q_view->ne[1] == k_view->ne[1] &&
        q_view->view_offs == 0 && k_view->view_offs == n_qk_ch*sizeof(float) &&
        v_view->view_offs == 2*n_qk_ch*sizeof(float) &&
        silu->ne[0] == 2*n_qk_ch + v_view->ne[0]*v_view->ne[1];

    if (wiring_ok && type_ok) {
        const int out_nodes[] = { i + 1, i + 3, i + 5, i + 11, i + 15 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 16, out_nodes, 5)) {
            if (ctx == nullptr) {
                return 15;
            }
            float eps;
            memcpy(&eps, q_norm->op_params, sizeof(float));
            ggml_cuda_op_ssm_conv_l2_gatebeta(*ctx,
                node->src[0], node->src[1],
                alpha_w->src[0], beta_w->src[0], alpha_w->src[1], dt, ssm_a,
                (ggml_tensor *) q_norm, (ggml_tensor *) k_norm, (ggml_tensor *) silu,
                (ggml_tensor *) gate_mul, (ggml_tensor *) beta_sig,
                q_view->ne[0], q_view->ne[1], v_view->ne[0], v_view->ne[1], eps);
            return 15;
        }
    }
    return 0;
}

// GDN gate / beta epilogue in the verify band (2..MMVQ_MAX_BATCH_SIZE tokens, RDNA4 / RDNA3_0): ssm_alpha and ssm_beta, the
// two matmuls at nodes i and i + 1 (the reorder puts the attn_gate z matmul in front of them), as one row concat launch
// with the epilogue.  Every row keeps its own dot product: the launch takes the same nwarps (K and, on RDNA3_0, the row
// count must select the same small_m for one weight and for both) and a row does not depend on the rows per block.
int ggml_cuda_gdn_epi_verify_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    // The pair can span two concurrent branch streams (GGML_CUDA_GRAPH_OPT=1): decline until they join.
    // at most 256 rows: the fused and the unfused launches both take one row per block (no block straddles the segments)
    if (!ctx.stream_context().concurrent_events.empty() || node->op != GGML_OP_MUL_MAT || i + 1 >= cgraph->n_nodes ||
            node->ne[1] < 2 || node->ne[1] > MMVQ_MAX_BATCH_SIZE || node->ne[0] > 256 ||
            !mmvq_gdn_epi_type(node->src[0]->type) || !ggml_cuda_gdn_epi_enabled()) {
        return 0;
    }
    ggml_tensor * mm[2] = { node, cgraph->nodes[i + 1] };
    const int mm_idx[2] = { i, i + 1 };
    const auto ok = [&](const ggml_tensor * t) {
        return t->op == GGML_OP_MUL_MAT && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && t->src[1] == node->src[1] && t->src[2] == nullptr &&
               t->src[0]->type == node->src[0]->type && t->src[0]->ne[0] == node->src[0]->ne[0] &&
               t->src[0]->nb[1] == node->src[0]->nb[1] && ggml_is_matrix(t->src[0]) && t->src[0]->buffer != nullptr &&
               ggml_backend_buffer_get_usage(t->src[0]->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
               t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t) && ggml_cuda_should_fuse_mul_mat_vec_q(t, true);
    };
    if (!ok(mm[0]) || !ok(mm[1]) || mm[0]->src[0] == mm[1]->src[0]) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int table_id = get_device_table_id(cc);
    if (table_id != MMVQ_PARAMETERS_RDNA4 && table_id != MMVQ_PARAMETERS_RDNA3_0 && table_id != MMVQ_PARAMETERS_RDNA3_5) {
        return 0;
    }
    const ggml_type type = node->src[0]->type;
    if (table_id == MMVQ_PARAMETERS_RDNA3_0 &&
            mmvq_rdna3_0_small_m_weight(type, mm[0]->ne[0]) != mmvq_rdna3_0_small_m_weight(type, mm[0]->ne[0] + mm[1]->ne[0])) {
        return 0;
    }
    mmvq_gdn_epi_m gm;
    const int gdn_end = mmvq_gdn_epi_find(cgraph, i, i + 1, mm, 2, mm_idx, gm);
    if (gdn_end == 0) {
        return 0;
    }
    ggml_tensor gate_c = *mm[gm.ia];
    gate_c.data = gm.gate->data;
    ggml_tensor beta_c = *mm[gm.ib];
    beta_c.data = gm.beta->data;
    ggml_cuda_mm_fusion_args_host fusion_data{};
    fusion_data.cat_x[0]     = mm[gm.ib]->src[0];
    fusion_data.cat_dst[0]   = &beta_c;
    fusion_data.gdn_dt       = gm.dt;
    fusion_data.gdn_a        = gm.a;
    fusion_data.gdn_gate_seg = 0;
    fusion_data.gdn_beta_seg = 1;
    mmvq_gdn_epi_log("verify", mm[gm.ia], (int) node->ne[1]);
    ggml_cuda_mul_mat_vec_q(ctx, mm[gm.ia]->src[0], mm[gm.ia]->src[1], nullptr, &gate_c, &fusion_data);
    return gdn_end - i;
}

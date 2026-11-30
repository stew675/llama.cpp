    ggml_tensor * node = cgraph->nodes[i];
    if (disable_ssm_conv_in || node->op != GGML_OP_MUL_MAT || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !ggml_cuda_should_fuse_mul_mat_vec_q(node)) {
        return 0;
    }
    ggml_tensor * node = cgraph->nodes[i];
    if (disable_ssm_prescan || node->op != GGML_OP_SSM_CONV || node->type != GGML_TYPE_F32 || node->ne[1] != 1 ||
            i + 15 >= cgraph->n_nodes) {
        return 0;
    }
int ggml_cuda_gdn_epi_verify_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    // The pair can span two concurrent branch streams (GGML_CUDA_GRAPH_OPT=1): decline until they join.
    // at most 256 rows: the fused and the unfused launches both take one row per block (no block straddles the segments)
    if (!ctx.stream_context().concurrent_events.empty() || node->op != GGML_OP_MUL_MAT || i + 1 >= cgraph->n_nodes ||
            !mmvq_gdn_epi_type(node->src[0]->type) || !ggml_cuda_gdn_epi_enabled()) {
        return 0;
    }
    ggml_tensor * mm[2] = { node, cgraph->nodes[i + 1] };
    const int mm_idx[2] = { i, i + 1 };
        return t->op == GGML_OP_MUL_MAT && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && t->src[1] == node->src[1] && t->src[2] == nullptr &&
               t->src[0]->type == node->src[0]->type && t->src[0]->ne[0] == node->src[0]->ne[0] &&
               t->src[0]->nb[1] == node->src[0]->nb[1] && ggml_is_matrix(t->src[0]) && t->src[0]->buffer != nullptr &&
               ggml_backend_buffer_get_usage(t->src[0]->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
    if (!ok(mm[0]) || !ok(mm[1]) || mm[0]->src[0] == mm[1]->src[0]) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int table_id = get_device_table_id(cc);
    if (table_id != MMVQ_PARAMETERS_RDNA4 && table_id != MMVQ_PARAMETERS_RDNA3_0) {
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
    ggml_cuda_mul_mat_vec_q(ctx, mm[gm.ia]->src[0], mm[gm.ia]->src[1], nullptr, &gate_c, &fusion_data);
    return gdn_end - i;
}

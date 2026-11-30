static bool ggml_cuda_rdna3_5_dense_glu_disabled() {
    if (enabled) {
        return false;
    }
}
static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    if (ggml_cuda_mm_scaled(tensor)) {
        return false;   // the weight scale is a matmul operand now, and these arms do not apply it (#405)
    }
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
}
static bool ggml_cuda_should_fuse_mul_q8_1(const ggml_tensor * mul,
                                           const ggml_tensor * mm) {
    return true;
}

    if (mrope) {
        int sections[4];
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

            return false;
void ggml_cuda_gdn_gather_index_build(const ggml_cgraph * cgraph, ggml_cuda_gdn_gather_index & idx) {
}
bool ggml_cuda_gdn_state_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx) {
}
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        const bool          is_clamp = denom->op == GGML_OP_CLAMP;
        const bool          is_bias  = denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
            args.norm = false;
            return true;
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

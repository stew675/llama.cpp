    if (enabled) {
        return false;
    }
    if (ggml_cuda_mm_scaled(tensor)) {
        return false;   // the weight scale is a matmul operand now, and these arms do not apply it (#405)
    }
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
static bool ggml_cuda_should_fuse_rope_cpy(const ggml_tensor * rope, const ggml_tensor * cpy) {
           mode == GGML_ROPE_TYPE_MROPE  || mode == GGML_ROPE_TYPE_IMROPE;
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

    if (gdn == nullptr || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    if (cache_root == nullptr) {
        return false;
    }
    if (g == idx.gathers.end() || g->second.n_gdn != 1 || g->second.n_concat != 0 || g->second.other_reader) {
        return false;
    }
    if (gdn_idx < node_idx) {
        return false;
    }

    // nothing may write the cache between the gather and the GDN
bool ggml_cuda_gdn_conv_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx) {
    if (!fuse || g == idx.gathers.end() || g->second.n_gdn != 0 || g->second.n_concat != 1 || g->second.other_reader ||
            g->second.concat < node_idx) {
        return false;
    }
        return false;
    return true;
}

        return false;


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

// bcast_row: one MUL operand may be a single contiguous row broadcast over the other's rows (the NemoChonk GDN tail's
// norm weight at verify width); only that caller passes it.
static bool ggml_cuda_should_fuse_mul_q8_1(const ggml_tensor * mul,
                                           const ggml_tensor * mm, const bool bcast_row = false) {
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
    if (!fuse || g == idx.gathers.end() || g->second.n_gdn != 0 || g->second.n_concat != 1 || g->second.other_reader ||
            g->second.concat < node_idx) {
        return false;
    }
    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    return true;
}

// A leaf (GGML_OP_NONE) src that a fusion-window alias check may ignore: it is not produced inside the window, and
// its memory cannot have been handed to a graph result.  A scheduler copy of a host weight (`--ncmoe`/`--cpu-moe`
// plus op offload) is a leaf too, but it lives in the COMPUTE buffer, and the allocator's last-use rule is computed
// on the UNFUSED graph: a fused window reads the copy before the later node that owns its output runs, so the
// allocator may already have reused the copy's memory for that output (GitHub issue #287).
    if (bias->nb[0] != ts_bias || dst->nb[0] != ts_dst) {
        return false;
    }

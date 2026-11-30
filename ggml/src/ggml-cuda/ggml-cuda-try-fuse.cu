        return false;
        return false;   // the weight scale is a matmul operand now, and these arms do not apply it (#405)
    return true;
        int sections[4];
            return false;
            return false;
            return true;
        }
        const ggml_tensor * denom   = nullptr;
static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }
        ggml_op ops[4];
        int     n = 0;
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
    constexpr int n = sizeof(ops)/sizeof(ops[0]);


    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * up   = nd[5];


    const float s[4] = {
    const float b[4] = {
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
    ggml_op ops[8];
    int     n = 0;
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
    constexpr int n = sizeof(ops)/sizeof(ops[0]);


    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cc = nd[0];

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
    const int outs[] = { i + 3, i + n - 1 };
        ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;


    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    const ggml_tensor * cur = xin->src[0]->src[0];

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        n_sub++;
    };

    int k = i;
    add_node(k++);

    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
        st_idx = k + 6;
        add_node(k);     // windows
        st_idx = k + 2;
    const int cpy_idx = st_idx;

    }
    add_node(k);
    add_node(k + 1);
    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
                add_node(k + m);
            }
                n_heads = d3->ne[1];
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    }
    add_node(k);
    add_node(k + 1);
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
            int     outs[] = { cpy_idx, k };
            add_node(k);
                n_sub--;
            }
        }
    const int outs[] = { cpy_idx, k - 1 };
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }

    ggml_cuda_short_conv_args args = {};

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
                return n;
            }
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // behind the delivery's ordering-critical early-outs above, as upstream places it behind its own.
        return n;
            const ggml_tensor * ids  = up->op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

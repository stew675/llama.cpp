// The direct GDN conv's body (gdn_conv_direct_kernel), shared with gdn_conv_gate_beta_kernel: the includer defines
// GDN_CONV_BX / GDN_CONV_BY (the conv block's x / y index) and has apply_silu, TT and fuse_norm in scope, and the
// kernel arguments under the names below.  Textual inclusion keeps the conv's code (and so its bits) the same in both.
    const int c  = GDN_CONV_BX * 256 + threadIdx.x;
    const int t0 = GDN_CONV_BY * TT;
    if (c >= C) return;
    // a deferred conv-state gather (ggml_cuda_gdn_conv_gather_deferrable): the state is the cache row itself
    if (state_ids != nullptr) {
        state += (int64_t) state_ids[0] * state_row;
    }
    // this channel's state, read before the snapshot writes below (one of them may be the write-back to that row, which is
    // why `state` is not __restrict__: snap.dst may alias it)
    float sr[3] = { 0.0f, 0.0f, 0.0f };
    if (t0 < 3) {
#pragma unroll
        for (int j = 0; j < 3; ++j) sr[j] = GDN_CONV_STATE(c, j);
    }
    const auto st = [&](int jp) { return jp == 0 ? sr[0] : (jp == 1 ? sr[1] : sr[2]); };
    // the snapshot CPYs: dst[c*3 + j] = concat[c][col + j], read straight from state / x
    if (GDN_CONV_BY == 0) {
        for (int s = 0; s < snap.n; ++s) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int jp = snap.col[s] + j;
                snap.dst[s][c * 3 + j] = (jp < 3) ? st(jp) : x[(size_t) (jp - 3) * xs + c];
            }
        }
        // the rs_replay tail store (the window form only): column j of the committed tail = [window | x] column tail_col0 + j
        for (int j = 0; j < snap.tail_n; ++j) {
            const int jp = snap.tail_col0 + j;
            snap.tail_dst[(size_t) j * C + c] = (jp < 3) ? st(jp) : x[(size_t) (jp - 3) * xs + c];
        }
    }
    float wr[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wr[j] = w[c * 4 + j];
    float xw[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { const int jp = t0 + k; xw[k] = (jp < 3) ? st(jp) : x[(size_t) (jp - 3) * xs + c]; }
    const float b = 0.0f;
    const int tend = min(T, t0 + TT);
    for (int t = t0; t < tend; ++t) {
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumf += xw[j] * wr[j];
        sumf += b;
        const float yv = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        y[(size_t) t * C + c] = yv;
        if constexpr (fuse_norm) {
            // rms_norm_scale_pair_f32<256> on a 128-column row: thread col holds 0 + x*x (threads 128..255 hold 0), the
            // warp butterfly, then warp 0 butterflies the 8 warp sums (warps 4..7 are 0, lanes 8..31 the 0 sentinel).
            // Here the head's 4 warp sums sit in lanes 0..3 and 0 in the rest: the same values in the same lanes, so the
            // same mean, scale and outputs.
            __shared__ float s_w[256/WARP_SIZE];
            const int  lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
            const bool qk   = c < 2*norm.nk*128;
            float tmp = 0.0f;
            if (qk) {
                tmp += yv * yv;
            }
            tmp = warp_reduce_sum(tmp);
            if (lane == 0) {
                s_w[warp] = tmp;
            }
            __syncthreads();
            const int half = warp / (128/WARP_SIZE);
            float val = 0.0f;
            if (lane < 256/WARP_SIZE) {
                val = lane < 128/WARP_SIZE ? s_w[half*(128/WARP_SIZE) + lane] : 0.0f;
            }
            val = warp_reduce_sum(val);
            if (qk) {
                const float mean  = val / 128;
                const float scale = rsqrtf(mean + norm.eps);
                const int   is_k  = c >= norm.nk*128;
                const int   h     = c / 128 - is_k*norm.nk;
                float * dst = is_k ? norm.dst1 : norm.dst0;
                dst[((size_t) t*norm.nk + h)*128 + c % 128] = norm.scale_out * (scale * yv);
            }
            __syncthreads();
        }
        xw[0] = xw[1]; xw[1] = xw[2]; xw[2] = xw[3];
        const int jp = t + 4; xw[3] = (jp < 3) ? st(jp) : ((jp - 3) < T ? x[(size_t) (jp - 3) * xs + c] : 0.0f);
    }

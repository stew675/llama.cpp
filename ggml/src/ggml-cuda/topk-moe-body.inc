// The body of topk_moe_cuda (topk-moe-dev.cuh), also of topk_moe_cuda_body.
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    if constexpr (router) {
        ggml_cuda_pdl_sync();   // y is the previous kernel's output (as in mul_mat_vec_f)
        if (blockIdx.x >= n_experts) {
            return;   // the grid-stall padding block (ggml_cuda_op_router_topk_moe): no logit, no count
        }
        static_assert(TOPK_MOE_ROWS_PER_BLOCK * WARP_SIZE == 256, "the router row is mul_mat_vec_f's 256-thread block");
        static_assert(r_ncols >= 1 && r_ncols <= TOPK_MOE_ROWS_PER_BLOCK, "one selection row per token column");
        constexpr int block_size = TOPK_MOE_ROWS_PER_BLOCK * WARP_SIZE;
        const int tid = threadIdx.y * WARP_SIZE + threadIdx.x;
        __shared__ float buf_iw[WARP_SIZE];
        __shared__ int   s_last;
        if (tid < WARP_SIZE) {
            buf_iw[tid] = 0.0f;
        }
        __syncthreads();
        float sumf[r_ncols] = {0.0f};
        // y column stride = the row length (contiguous y), as mul_mat_vec_f's stride_col_y2
        ggml_cuda_mmvf_dot<r_T, r_ncols, block_size, r_Ty>(r_x + (int64_t) blockIdx.x * r_stride_row, r_y, r_ncols2, r_ncols2,
                                                            tid, sumf);
        ggml_cuda_mmvf_reduce<r_ncols, block_size>(sumf, buf_iw, tid);
        // lanes 0..r_ncols-1 of warp 0 store their column's logit (mul_mat_vec_f's dst[tid*stride_col_dst + row]).
        // For r_ncols > 1 the other lanes' stores and fences precede lane 0's atomicAdd only because the wave runs in
        // lockstep (AMD; the gate admits r_ncols > 1 on RDNA3_0/RDNA3_5/RDNA4 only) -- an independent-thread-scheduling arch would need
        // a __syncwarp / __syncthreads before the atomic.
        if (tid < r_ncols) {
            ((float *) logits)[tid * n_experts + blockIdx.x] = sumf[tid];
            __threadfence();
        }
        if (tid == 0) {
            s_last = atomicAdd(r_cnt, 1) == n_experts - 1;
        }
        __syncthreads();
        if (!s_last) {
            return;
        }
        __threadfence();
        if (tid == 0) {
            *r_cnt = 0;
        }
    } else {
        GGML_UNUSED_VARS(r_x, r_y, r_ncols2, r_stride_row, r_cnt);
    }
#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = router ? (int) threadIdx.y : blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + threadIdx.x;
        // router: the other blocks wrote the logits during this launch
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ?
            (router ? GGML_CUDA_NT_LOAD(logits + expert) : logits[expert]) : -INFINITY;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + threadIdx.x;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, threadIdx.x);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();

    constexpr bool sorted_ok = !has_bias && experts_per_thread >= 2 && n_experts % WARP_SIZE == 0 &&
                               (experts_per_thread & (experts_per_thread - 1)) == 0;
    const bool use_sorted = sorted_ok && config.sorted && !config.delayed_softmax;
    if constexpr (sorted_ok) {
        if (use_sorted) {
            uint64_t key[experts_per_thread];
#pragma unroll
            for (int i = 0; i < experts_per_thread; i++) {
                key[i] = topk_moe_key(wt[i], threadIdx.x + i * WARP_SIZE);
            }
            topk_moe_sort_keys<experts_per_thread>(key);

            for (int k = 0; k < n_expert_used; k++) {
                static_assert(WARP_SIZE == 32, "five butterfly stages");
                uint64_t best = key[0];
                best = topk_moe_key_max_stage<16>(best);
                best = topk_moe_key_max_stage<8>(best);
                best = topk_moe_key_max_stage<4>(best);
                best = topk_moe_key_max_stage<2>(best);
                best = topk_moe_key_max_stage<1>(best);

                if (key[0] == best) {
#pragma unroll
                    for (int i = 0; i < experts_per_thread - 1; i++) {
                        key[i] = key[i + 1];
                    }
                    key[experts_per_thread - 1] = 0;   // below every candidate key
                }

                const float max_val    = topk_moe_key_val(best);
                const int   max_expert = topk_moe_key_expert(best);

                if ((k & (WARP_SIZE - 1)) == threadIdx.x) {
                    output_weights[k / WARP_SIZE] = max_val;
                }

                if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
                    ids[k] = max_expert;
                    if (config.with_norm) {
                        wt_sum += max_val;
                    }
                }
            }
        }
    }

    for (int k = 0; k < (use_sorted ? 0 : n_expert_used); k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

            static_assert(WARP_SIZE == 32, "five butterfly stages");
            topk_moe_argmax_stage_bias<16>(max_val, max_val_s, max_expert);
            topk_moe_argmax_stage_bias<8>(max_val, max_val_s, max_expert);
            topk_moe_argmax_stage_bias<4>(max_val, max_val_s, max_expert);
            topk_moe_argmax_stage_bias<2>(max_val, max_val_s, max_expert);
            topk_moe_argmax_stage_bias<1>(max_val, max_val_s, max_expert);

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                selection_wt[max_expert / warp_size] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

            static_assert(WARP_SIZE == 32, "five butterfly stages");
            topk_moe_argmax_stage<16>(max_val, max_expert);
            topk_moe_argmax_stage<8>(max_val, max_expert);
            topk_moe_argmax_stage<4>(max_val, max_expert);
            topk_moe_argmax_stage<2>(max_val, max_expert);
            topk_moe_argmax_stage<1>(max_val, max_expert);

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                wt[max_expert / warp_size] = -INFINITY;
            }
        }

        if ((k & (warp_size - 1)) == threadIdx.x) {
            output_weights[k / warp_size] = max_val;
        }

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        if (n_expert_used <= TOPK_MOE_SUM_ROWS_SHORT_NCOLS) {
            // The generic sum_rows takes reduce_rows_f32_short at this width: a SEQUENTIAL accumulation,
            // `sum = 0; for i < ncols: sum += x[i]`.  A warp butterfly is a different association order and
            // differs by ULPs -- and the top-k turns a ULP into a different expert at a near-tie, which is
            // what made this fold change the model output (TODO #464).  Lane j holds the weight of selection j
            // in output_weights[0] (every k < WARP_SIZE writes index 0), so reading the lanes in selection
            // order reproduces the chain's accumulation order exactly.
            float seq = 0.0f;
            for (int j = 0; j < n_expert_used; j++) {
                seq += ggml_cuda_shfl(output_weights[0], j, warp_size);
            }
            wt_sum = seq;
        } else if (n_expert_used <= WARP_SIZE) {
            // reduce_rows_f32 (above the short width): one element per lane, then block_reduce<SUM> -- over
            // this width that is warp_reduce_sum over lanes 0..n_expert_used-1 with zeros above these
            wt_sum = warp_reduce_sum(threadIdx.x < n_expert_used ? output_weights[0] : 0.f);
        } else {
            wt_sum = warp_reduce_sum(wt_sum);
        }
        // upstream's additive norm bias (SCALE(sum, 1, bias) instead of CLAMP).  The delivery's
        // reduction order and its division below are unchanged: the bias arm makes the denominator
        // sum + bias, which is what the unfused chain computes (0.0f on the CLAMP arm, so exact)
        wt_sum = max(wt_sum, clamp_val) + config.norm_bias;
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            float w = output_weights[i];
            if (config.with_norm) {
                w = w / wt_sum; // generic div (weights / weights_sum), not a reciprocal multiply
            }
            weights[idx] = w * scale_val;
        }
    }

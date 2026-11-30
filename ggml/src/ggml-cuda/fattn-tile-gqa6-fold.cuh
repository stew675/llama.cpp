    const int blocks_per_wave = nsm * max_blocks_per_sm;
    const auto pick_parallel_blocks = [&](const int limit) {
        int pb = std::min(max_blocks_per_sm, limit);
        int nwaves_best = 0;
        int efficiency_percent_best = 0;
        for (int parallel_blocks_test = pb; parallel_blocks_test <= limit; ++parallel_blocks_test) {
            const int nblocks_total = ntiles_dst_eff * parallel_blocks_test;
            const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
            const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);
            if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                break;
            }
            if (efficiency_percent > efficiency_percent_best) {
                nwaves_best = nwaves;
                efficiency_percent_best = efficiency_percent;
                pb = parallel_blocks_test;
            }
        }
        return pb;
    };
    static const bool split_const = [] {
        const char * e = getenv("GGML_CUDA_FA_SPLIT_CONST");
        return e == nullptr || atoi(e) != 0;
    }();
    const int limit = split_const ? blocks_per_wave : ntiles_KV;
    return std::min(pick_parallel_blocks(limit), ntiles_KV);
}

// Function that performs a single iteration in for the KQ matrix multiplication:
    for (int k_KQ_0 = 0; k_KQ_0 < DKQ - nbatch_K_last; k_KQ_0 += nbatch_K) {
        flash_attn_tile_gqa6_fold_iter_KQ<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap, oob_check, type_KV, fold_gqa6>(
            Qg_base, q_row, Q_tmp, K_h2, KV_tmp, stride_K2, k_VKQ_0, k_VKQ_sup, k_KQ_0, KQ_acc, kv_q8, warp_valid);
    }
    if (nbatch_K_last > 0) {
        flash_attn_tile_gqa6_fold_iter_KQ<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K_last, use_logit_softcap, oob_check, type_KV, fold_gqa6>(
            Qg_base, q_row, Q_tmp, K_h2, KV_tmp, stride_K2, k_VKQ_0, k_VKQ_sup, k_KQ_0, KQ_acc, kv_q8, warp_valid);
    }

    // Overflow-driven trigger for the F16 VKQ accumulator (see fattn_limit_KQ_sum).  Scan the
    // accumulator only when the row sum is already past the coarse gate; normal prefill never scans.
    bool vkq_near_overflow = false;
#ifdef FAST_FP16_AVAILABLE
    if constexpr (std::is_same_v<T_acc, half2>) {
        bool need_scan = false;
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            if (warp_size*KQ_sum[jc0] > FATTN_KQ_SCAN_MIN) {
                need_scan = true;
            }
        }
        if (need_scan) {
            float vmax = 0.0f;
#pragma unroll
            for (int i = 0; i < cpw * ((DVp/2)/warp_size); ++i) {
                const float2 v = __half22float2(VKQ[i]);
                vmax = fmaxf(vmax, fmaxf(fabsf(v.x), fabsf(v.y)));
            }
            vmax = warp_reduce_max<warp_size>(vmax);
            vkq_near_overflow = vmax > FATTN_VKQ_HALF_LIMIT;
        }
    }
#endif

    // Apply logit softcap + mask, update KQ_max:
__launch_bounds__(fold_gqa6 ? 256 : ggml_cuda_fattn_tile_get_nthreads(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, DKQ, DV, ncols1*ncols2),
                       ggml_cuda_fattn_tile_get_occupancy(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, DKQ, DV, ncols1*ncols2))
static __global__ void flash_attn_tile_gqa6_fold(
        const float * sinks_ptr,
        const fattn_bias_indexed bias) {
    const half   * GGML_CUDA_RESTRICT mask   = mask_ptr;
    const float  * GGML_CUDA_RESTRICT sinks  = sinks_ptr;
    // Fully-masked KV-group bitmap (issue #48): batch-wide on the derived path (mask == nullptr),
    // per query tile on the packed path.  See launch_fattn.
    GGML_UNUSED(bias);

    // Skip unused kernel variants for faster compilation:

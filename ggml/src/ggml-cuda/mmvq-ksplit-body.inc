// The body of mul_mat_vec_q_ksplit (mmvq.cu), also the body of mul_mat_vec_q_ksplit_body for the mixed-type row
// concat.  It is included into both rather than having the kernel call the device function: inlined as a function,
// the body compiles differently in the multi-column kernels (gfx1201: fewer VGPRs, longer code), which cost 6-7 %
// of MTP decode there.
// MMVQ_KSPLIT_BLOCK_X: the block's index in its own grid (the router + topk co-launch, mul_mat_vec_q_ksplit_router_topk,
// runs the down rows after the router blocks).
#ifndef MMVQ_KSPLIT_BLOCK_X
#define MMVQ_KSPLIT_BLOCK_X blockIdx.x
#define MMVQ_KSPLIT_BLOCK_X_DEFAULT
#endif
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst_v = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq_dense<q4_0_vdr4>(type, get_device_table_id());
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps_weight(type, ncols_dst, table_id, long_k, small_m);
    constexpr int rows_per_cuda_block = rows_per_block > 0 ? rows_per_block : calc_rows_per_block_weight(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda<q4_0_vdr4>(type);

    const     int tid = nwarps > 1 ? warp_size*threadIdx.y + threadIdx.x : threadIdx.x;
#if defined(RDNA4)
    __shared__ uint32_t iq3s_grid_sh[type == GGML_TYPE_IQ3_S ? 512 : 1];
    if constexpr (type == GGML_TYPE_IQ3_S) {
#pragma unroll
        for (int g_idx = tid; g_idx < 512; g_idx += nwarps * warp_size) {
            iq3s_grid_sh[g_idx] = iq3s_grid[g_idx];
        }
        __syncthreads();
    }
#endif
    // nrows_loop > 0 (row_loop types only): a smaller grid walks the rows, block b taking row group b, b + gridDim.x, ...
    // (groups of rows_per_cuda_block rows; see GGML_MMVQ_RDNA4_DECODE_GRID). Each row is still one warp's unchanged dot
    // product. For every other
    // instantiation the loop body runs once.
    constexpr bool row_loop = mmvq_decode_grid_loop_type(type) && ncols_dst == 1 && rows_per_cuda_block <= 2 && nwarps == 1;
    for (int row0_g = rows_per_cuda_block*(MMVQ_KSPLIT_BLOCK_X); ; row0_g += rows_per_cuda_block*gridDim.x) {
    if (nrows_loop != 0 && uint32_t(row0_g) >= nrows_loop) {
        break;   // a padding block (ggml_cuda_grid_stall_pad) or a row loop past the end
    }
    dst_v = dst_ptr;
    ggml_type dst_type_eff = type_dst;
    int row0 = row0_g;
    [[maybe_unused]] int gdn_seg = 0;   // the row concat segment of this block (GDN epilogue)
    if constexpr (row_cat) {
        vx = vx_ptr;
        // row concat: the rows of the appended weights (segment boundaries are multiples of rows_per_cuda_block)
        if (fusion.cat_dst[1] != nullptr && uint32_t(row0) >= fusion.cat_row[1]) {
            vx    = fusion.cat_x[1];
            dst_v = fusion.cat_dst[1];
            dst_type_eff = fusion.cat_dst_type[1];
            row0 -= fusion.cat_row[1];
            gdn_seg = 2;
            if constexpr (ncols_dst > 1 && (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0)) {
                stride_col_dst = fusion.cat_stride_col_dst[1];
            }
        } else if (fusion.cat_dst[0] != nullptr && uint32_t(row0) >= fusion.cat_row[0]) {
            vx    = fusion.cat_x[0];
            dst_v = fusion.cat_dst[0];
            dst_type_eff = fusion.cat_dst_type[0];
            row0 -= fusion.cat_row[0];
            gdn_seg = 1;
            if constexpr (ncols_dst > 1 && (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0)) {
                stride_col_dst = fusion.cat_stride_col_dst[0];
            }
        }
    }
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst_v = fusion.shared_dst;
        dst_type_eff = fusion.shared_dst_type;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    channel_x  = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    bool use_dst_gate = false;
    bool use_conv_input = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const void * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    [[maybe_unused]] const void * dst_gate = nullptr;
    [[maybe_unused]] float * conv_input = nullptr;
    [[maybe_unused]] const float * conv_states = nullptr;
    [[maybe_unused]] int conv_kernel_size = 0;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        use_dst_gate  = fusion.dst_gate != nullptr && use_gate;
        if (use_dst_gate) {
            dst_gate = fusion.dst_gate;
        }
        use_conv_input = fusion.conv_input != nullptr && fusion.conv_states != nullptr;
        if (use_conv_input) {
            conv_input       = (float *) fusion.conv_input;
            conv_states      = (const float *) fusion.conv_states;
            conv_kernel_size = fusion.conv_kernel_size;
        }
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
        // Per-token scale (MoE down x topk weights). Indexed by channel_dst.
        if (fusion.x_scale_channel_dst) {
            use_scale = true;
            x_scale   = (const float *) fusion.x_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            if (use_bias) {
                const int64_t bias_base = int64_t(sample_dst) * stride_sample_dst +
                                          int64_t(channel_bias) * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = ggml_cuda_load_f32(x_bias, fusion.x_bias_type,
                        bias_base + int64_t(j) * stride_col_dst + threadIdx.x);
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_scale) {
                x_scales = fusion.x_scale_channel_dst ? x_scale[channel_dst] : x_scale[ids ? channel_x : 0];
            }
            if (use_gate_scale) {
                gate_scales = gate_scale[ids ? channel_x : 0];
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#if defined(RDNA4)
        if constexpr (type == GGML_TYPE_IQ3_S) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const block_iq3_s * bq3 = (const block_iq3_s *) vx + (kbx_offset + i*stride_row_x + kbx);
                const int2      qs_packed = make_int2(get_int_b2(bq3->qs, kqs + 0), get_int_b2(bq3->qs, kqs + 1));
                const uint8_t * qs        = (const uint8_t *) &qs_packed;
                const int       qh        = bq3->qh[kqs/2];
                const int       signs_packed_32 = get_int_b2(bq3->signs, kqs/2);
                const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

                int w[8];
#pragma unroll
                for (int l0 = 0; l0 < 8; l0 += 2) {
                    const uint32_t g0 = iq3s_grid_sh[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                    const uint32_t g1 = iq3s_grid_sh[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
                    w[l0 + 0] = apply_ksigns(g0, signs_packed_8[l0/2], 0);
                    w[l0 + 1] = apply_ksigns(g1, signs_packed_8[l0/2], 4);
                }
                const int   scale_i = 1 + 2*((bq3->scales[kqs/4] >> ((kqs << 1) & 0x04)) & 0x0F);
                const float d_w     = __half2float(bq3->d);

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const block_q8_1 * bq8 = &y[j*stride_col_y + kby + kqs/2];
                    int sumi = 0;
#pragma unroll
                    for (int l0 = 0; l0 < 8; ++l0) {
                        const int u = get_int_b4(bq8->qs, l0);
                        sumi = ggml_cuda_dp4a(w[l0], u, sumi);
                    }
                    sumi = ggml_cuda_mul_small(sumi, scale_i);
                    const float d = d_w * __low2float(bq8->ds);
                    tmp[j][i] += d * sumi;
                }

                if constexpr (has_fusion) {
                    if (use_gate) {
                        const block_iq3_s * bg3 = (const block_iq3_s *) vgate + (kbx_offset + i*stride_row_x + kbx);
                        const int2      gqs_packed = make_int2(get_int_b2(bg3->qs, kqs + 0), get_int_b2(bg3->qs, kqs + 1));
                        const uint8_t * gqs        = (const uint8_t *) &gqs_packed;
                        const int       gqh        = bg3->qh[kqs/2];
                        const int       gsigns_32  = get_int_b2(bg3->signs, kqs/2);
                        const uint8_t * gsigns_8   = (const uint8_t *) &gsigns_32;

                        int wg[8];
#pragma unroll
                        for (int l0 = 0; l0 < 8; l0 += 2) {
                            const uint32_t g0 = iq3s_grid_sh[gqs[l0 + 0] | ((gqh << (8 - l0)) & 0x100)];
                            const uint32_t g1 = iq3s_grid_sh[gqs[l0 + 1] | ((gqh << (7 - l0)) & 0x100)];
                            wg[l0 + 0] = apply_ksigns(g0, gsigns_8[l0/2], 0);
                            wg[l0 + 1] = apply_ksigns(g1, gsigns_8[l0/2], 4);
                        }
                        const int   gscale_i = 1 + 2*((bg3->scales[kqs/4] >> ((kqs << 1) & 0x04)) & 0x0F);
                        const float gd_w     = __half2float(bg3->d);

#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            const block_q8_1 * bq8 = &y[j*stride_col_y + kby + kqs/2];
                            int sumi = 0;
#pragma unroll
                            for (int l0 = 0; l0 < 8; ++l0) {
                                const int u = get_int_b4(bq8->qs, l0);
                                sumi = ggml_cuda_dp4a(wg[l0], u, sumi);
                            }
                            sumi = ggml_cuda_mul_small(sumi, gscale_i);
                            const float d = gd_w * __low2float(bq8->ds);
                            tmp_gate[j][i] += d * sumi;
                        }
                    }
                }
            }
        } else
#endif
        {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#ifdef MMVQ_KSPLIT_Y_X2_HALF
                // vy_ptr holds block_q8_1x2_half, one per block_q8_1 (mul_mat_vec_q_ksplit_x2_half)
                tmp[j][i] += vec_dot_q4_K_q8_1x2_half(
                    vx, (const block_q8_1x2_half *) vy + j*stride_col_y + kby, kbx_offset + i*stride_row_x + kbx, kqs);
#else
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
#endif
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if constexpr (nwarps > 1) {
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
    }

    const int64_t dst_offset = int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst + row0;
    auto dst_store = [&](const int64_t idx, const float v) {
        switch (dst_type_eff) {
            case GGML_TYPE_F32:
                ((float *) dst_v)[idx] = v;
                break;
            case GGML_TYPE_BF16:
                ((nv_bfloat16 *) dst_v)[idx] = ggml_cuda_cast<nv_bfloat16>(v);
                break;
            default:
                __trap();
        }
    };

    // Llama-Frankenstein R1: without fusion, reduce all ncols_dst*rows_per_cuda_block partial sums at once by
    // recursive halving instead of one butterfly per output (8 tokens x 4 rows: 31 lane exchanges instead of 160).
    // Every output is summed by the same pairing tree (lane ^ 16, ^ 8, ... ^ 1, own value first) as
    // warp_reduce_sum, only in a different lane, so the results are bit-identical.
    // One-wave blocks only: in the 8-wave Q8_0 short-K block the gathering warp's serial halving steps were
    // slower on small grids (gpt-oss k/v, 512 rows x 6 tokens: 6.7 -> 11.1 us per launch).
    constexpr int lf_nval = ncols_dst*rows_per_cuda_block;
    if constexpr (!has_fusion && nwarps == 1 && lf_nval >= 2 && lf_nval <= warp_size) {
        float lf_v[lf_nval];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                float t = tmp[j][i];
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    t += tmp_shared[l][j][i][threadIdx.x];
                }
                lf_v[j*rows_per_cuda_block + i] = t;
            }
        }
        const float lf_sum = ggml_cuda_lf_reduce_scatter<lf_nval, warp_size>(lf_v);
        constexpr int lf_lanes = warp_size / ggml_cuda_lf_pow2_ceil(lf_nval); // lanes holding the same output
        const int lf_idx = threadIdx.x / lf_lanes;
        if (threadIdx.x % lf_lanes == 0 && lf_idx < lf_nval) {
            const int j = lf_idx / rows_per_cuda_block;
            const int i = lf_idx % rows_per_cuda_block;
            if (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst) {
                if constexpr (gdn_epi) {
                    dst_store(dst_offset + int64_t(j)*stride_col_dst + i, mmvq_gdn_epi(lf_sum, gdn_seg, row0 + i, fusion));
                } else {
                    dst_store(dst_offset + int64_t(j)*stride_col_dst + i, lf_sum);
                }
            }
        }
    } else {
    // sum up partial sums and write back result
    #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
    #pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
    #pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }
                tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                float result_val = 0.0f;
                if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                    result_val = tmp[j][i];
                    if constexpr (has_fusion) {
                        if (use_scale) {
                            if (fusion.x_scale_channel_dst && dst_type_eff == GGML_TYPE_BF16) {
                                result_val = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(result_val));
                            }
                            result_val *= x_scales;
                        }
                        result_val += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            if (use_dst_gate) {
                                // separate output: write the gate result to its own destination
                                const int64_t gidx = dst_offset + int64_t(j)*stride_col_dst + i;
                                if (fusion.dst_gate_type == GGML_TYPE_BF16) {
                                    ((nv_bfloat16 *) dst_gate)[gidx] = ggml_cuda_cast<nv_bfloat16>(gate_value);
                                } else {
                                    ((float *) dst_gate)[gidx] = gate_value;
                                }
                            } else {
                                switch (active_glu) {
                                    case GGML_GLU_OP_SWIGLU:
                                        result_val *= ggml_cuda_op_silu_single(gate_value);
                                        break;
                                    case GGML_GLU_OP_GEGLU:
                                        result_val *= ggml_cuda_op_gelu_single(gate_value);
                                        break;
                                    case GGML_GLU_OP_SWIGLU_OAI:
                                        result_val = ggml_cuda_op_swiglu_oai_single(gate_value, result_val);
                                        break;
                                    case GGML_GLU_OP_SWIGLU_CLAMP:
                                        result_val = ggml_cuda_op_swiglu_clamp_single(gate_value, result_val, glu_limit);
                                        break;
                                    default:
                                        result_val = result_val * gate_value;
                                        break;
                                }
                            }
                        }
                    }
                }
                if (use_conv_input) {
                    // interleaved conv input: [state0, state1, ..., state_{cs-2}, result] per
                    // channel. conv_input [cs, C] has nb1 = cs floats, conv_states [(cs-1), C]
                    // has nb1 = cs-1 floats. Spread the 4 writes over threads 0..cs-1.
                    const float r_bcast = ggml_cuda_shfl(result_val, i, warp_size);
                    const int c = row0 + i;
                    const int cs = conv_kernel_size;
                    if (threadIdx.x < cs) {
                        const int k = threadIdx.x;
                        const float v = k < cs - 1 ? conv_states[(cs-1)*c + k] : r_bcast;
                        conv_input[cs*c + k] = v;
                    }
                } else if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                    if constexpr (gdn_epi) {
                        dst_store(dst_offset + int64_t(j)*stride_col_dst + i, mmvq_gdn_epi(result_val, gdn_seg, row0 + i, fusion));
                    } else {
                        dst_store(dst_offset + int64_t(j)*stride_col_dst + i, result_val);
                    }
                }
            }
        }
    }

    // Dense 1-token fused gate/up + GLU: publish the GLU output as Q8_1 for the next dense MUL_MAT.
    // Each block adds its valid rows to the 32-row group counter; the completing block quantizes the group
    // with one warp (same arithmetic as quantize_q8_1 / the MoE glu_q8 epilogue) and resets the counter.
    if constexpr (has_fusion && ncols_dst == 1 && QK8_1 % rows_per_cuda_block == 0) {
        if (warp_size == 32 && !ids && use_gate && !use_dst_gate && fusion.glu_q8 != nullptr &&
                channel_dst == 0 && sample_dst == 0 && dst_type_eff == GGML_TYPE_F32) {
            const int nrows = (int) stride_col_dst;
            if (row0 >= 0 && row0 < nrows) {
                const uint32_t rows_valid = (uint32_t) ((nrows - row0) < rows_per_cuda_block ? (nrows - row0) : rows_per_cuda_block);
                const int g = row0 / QK8_1;
                const int nblk = nrows / QK8_1;
                const int ystr = (int) fusion.glu_q8_stride_channel;
                int * cnt = fusion.glu_q8_cnt + g;
                __syncwarp();
                __threadfence();
                int prev = 0;
                if (threadIdx.x == 0) {
                    prev = atomicAdd(cnt, (int) rows_valid);
                }
                prev = ggml_cuda_shfl(prev, 0, 32);
                if (prev + (int) rows_valid == QK8_1) {
                    __threadfence();
                    if (threadIdx.x < QK8_1) {
                        const int64_t qidx = int64_t(g)*QK8_1 + threadIdx.x;
                        const float xi = ((const float *) dst_v)[qidx];
                        float amax = fabsf(xi);
                        amax = warp_reduce_max<QK8_1>(amax);
                        const float d = amax / 127.0f;
                        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                        const float sum = d * warp_reduce_sum<QK8_1, true>((int) q);
                        block_q8_1 * y = fusion.glu_q8 + g;
                        y->qs[threadIdx.x] = q;
                        if (threadIdx.x == 0) {
                            y->ds = make_half2(d, sum);
                            *cnt = 0;
                        }
                        if (g == nblk - 1 && ystr > nblk) {
                            char * pad0 = (char *) (fusion.glu_q8 + nblk);
                            char * pad1 = (char *) (fusion.glu_q8 + ystr);
                            for (char * p = pad0 + threadIdx.x; p < pad1; p += QK8_1) {
                                *p = 0;
                            }
                        }
                    }
                }
            }
        }
    }
    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, use_dst_gate, use_conv_input, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate, dst_gate, conv_input, conv_states, conv_kernel_size);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
    if constexpr (!row_loop) {
        GGML_UNUSED(nrows_loop);
        break;
    } else {
        if (uint32_t(row0_g) + rows_per_cuda_block*gridDim.x >= nrows_loop) {
            break;
        }
    }
    }
#ifdef MMVQ_KSPLIT_BLOCK_X_DEFAULT
#undef MMVQ_KSPLIT_BLOCK_X
#undef MMVQ_KSPLIT_BLOCK_X_DEFAULT
#endif

#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "mmvq-moe.cuh"
#include "quantize-types.cuh"
#include "mmvq-vecdot.cuh"
#include "mmvq.cuh"
#include "moe-expert-cache.h"
#include "moe-cpu-pool.h"
#include "unary.cuh"
#include "convert.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>

static __device__ __forceinline__ void mul_mat_vec_q_moe_red_dst_step(
        const ggml_cuda_mm_fusion_args_device & fusion,
        const void * __restrict__               dst,
        const ggml_type                         dst_type,
        const uint32_t                          stride_channel_dst,
        const uint32_t                          nchannels_dst,
        const int                               row0,
        const int                               rows_valid) {
    int * cnt = fusion.red_cnt + blockIdx.x;
    __threadfence();
    int prev = 0;
    if (threadIdx.x == 0) {
        prev = atomicAdd(cnt, 1);
    }
    prev = ggml_cuda_shfl(prev, 0, 32);
    if (prev == (int) nchannels_dst - 1) {
        __threadfence();
        if ((int) threadIdx.x < rows_valid) {
            const int   r  = row0 + threadIdx.x;
            const float s0 = fusion.red_scale != nullptr ? fusion.red_scale[0] : 1.0f;
            const float * ws_e = fusion.red_wscale;
            const bool    ws_by_id = fusion.red_wscale_per_expert;
            auto wscale_at = [&](int e) -> float {
                if (ws_e == nullptr) return 1.0f;
                if (!ws_by_id) return ws_e[0];
                const int32_t id = fusion.red_ids[e*fusion.red_ids_stride];
                return id >= 0 ? ws_e[id] : 1.0f;
            };
            if (fusion.red_dst_type == GGML_TYPE_BF16) {
                // BF16 activation stream: the down matmul rounded its result to BF16 (dst), then the graph's MUL
                // rounds each expert product to BF16 and the ADD chain either sums in F32 with one final BF16
                // store (fused_add) or rounds after every add.
                auto term_at = [&](int e) -> float {
                    const float x = ggml_cuda_load_f32(dst, dst_type, int64_t(e)*stride_channel_dst + r);
                    return ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(x * fusion.red_w[e]));
                };
                float sum = term_at(0);
                for (int e = 1; e < (int) nchannels_dst; ++e) {
                    const float t = term_at(e);
                    sum = fusion.red_bf16_add_fused ? sum + t
                                                    : ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(sum + t));
                }
                ((nv_bfloat16 *) fusion.red_dst)[r] = ggml_cuda_cast<nv_bfloat16>(sum);
            } else if (!fusion.red_contract) {
#pragma clang fp contract(off)
                float sum = ((ggml_cuda_load_f32(dst, dst_type, r) * wscale_at(0)) * s0) * fusion.red_w[0];
                for (int e = 1; e < (int) nchannels_dst; ++e) {
                    const float s = fusion.red_scale != nullptr ? fusion.red_scale[e] : 1.0f;
                    sum += ((ggml_cuda_load_f32(dst, dst_type, int64_t(e)*stride_channel_dst + r) * wscale_at(e)) * s) * fusion.red_w[e];
                }
                fusion.red_dst[r] = sum;
            } else {
                float sum = ((ggml_cuda_load_f32(dst, dst_type, r) * wscale_at(0)) * s0) * fusion.red_w[0];
                for (int e = 1; e < (int) nchannels_dst; ++e) {
                    const float s = fusion.red_scale != nullptr ? fusion.red_scale[e] : 1.0f;
                    sum += ((ggml_cuda_load_f32(dst, dst_type, int64_t(e)*stride_channel_dst + r) * wscale_at(e)) * s) * fusion.red_w[e];
                }
                fusion.red_dst[r] = sum;
            }
        }
        if (threadIdx.x == 0) {
            *cnt = 0;
        }
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// The block is (warp_size, ncols_dst) and ncols_dst spans the whole decode/verify band, and this
// kernel is the one that keeps the band on a single accumulation order (see the has_ids branch in
// mul_mat_vec_q_switch_ncols_dst), so its launch bound must cover the band rather than the per-type
// cap -- otherwise a launch with ncols_dst > cap fails outright.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(MMVQ_MOE_MAX_BATCH_SIZE*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        void * dst_ptr, const ggml_type type_dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride, const uint32_t nchannels_dst,
        const void * cold_base, const uint32_t n_res_cold,
        const uint32_t cold_channel_stride, const uint32_t cold_row_stride,
        const void * cold_gate_base, const uint32_t cold_gate_n_res,
        const uint32_t cold_gate_channel_stride, const uint32_t cold_gate_row_stride,
        const int32_t * __restrict__ cpu_up_ids,
        const int32_t * __restrict__ cpu_gate_ids,
        const uint32_t cpu_ids_stride,
        const uint32_t * __restrict__ cpu_fb_flag) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst_v = dst_ptr;
    float         * GGML_CUDA_RESTRICT dst = (float *) dst_ptr;
    ggml_type       dst_type_eff = type_dst;
    auto dst_store = [&](const int64_t idx, const float v) {
        switch (dst_type_eff) {
            case GGML_TYPE_F32:
                dst[idx] = v;
                break;
            case GGML_TYPE_BF16:
                ((nv_bfloat16 *) dst_v)[idx] = ggml_cuda_cast<nv_bfloat16>(v);
                break;
            default:
                __trap();
        }
    };

    // wip/moe-cpu-overlap B2 R2 (P3-1): conditional GPU true fallback mode. Primary launches pass
    // cpu_fb_flag == nullptr and take zero extra work; fallback launches read the device-local VRAM
    // flag ONCE per block with threadIdx.x == 0 (plain cached load) and broadcast it via __shared__
    // (zero PCIe traffic, zero system-scope atomics; wait_acc_kernel wrote the flag earlier on the
    // same stream so GPU stream ordering guarantees coherence). Healthy passes (flag == 0) return
    // immediately. Only the CPU-miss-pool qtypes can ever receive a non-null flag, so every other
    // type compiles the fallback branch out completely (zero extra code for those instantiations).
    constexpr bool kCpuPoolType = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K ||
                                  type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ3_S ||
                                  type == GGML_TYPE_IQ2_S;
    bool fb_active = false;
    if constexpr (kCpuPoolType) {
        if (cpu_fb_flag != nullptr) {
            __shared__ uint32_t s_fb_flag;
            if (threadIdx.x == 0 && threadIdx.y == 0) {
                s_fb_flag = *cpu_fb_flag;
            }
            __syncthreads();
            if (s_fb_flag != MOE_FB_GPU_COLD) {
                return;
            }
            fb_active = true;
        }
    }
    const bool fb_mode = kCpuPoolType && fb_active;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type, true);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type, true);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (float *) fusion.shared_dst;
        dst_v = fusion.shared_dst;
        dst_type_eff = fusion.shared_dst_type;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
        // Per-(expert, token) MoE scale (down x topk weights). Indexed by
        // channel_dst + token_idx*nchannels_dst, one scalar per (expert, token).
        if (fusion.x_scale_channel_dst) {
            x_scale = (const float *) fusion.x_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    if (row0 >= (int) nrows_x) {
        return;   // the padding block of ggml_cuda_grid_stall_pad (never block 0)
    }
    const int      blocks_per_row_x = ncols_x / qk;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    const int rows_left  = row0 < (int) nrows_x ? (int) nrows_x - row0 : 0;
    const int rows_valid = rows_left < c_rows_per_block ? rows_left : c_rows_per_block;

    ggml_cuda_pdl_sync();

    // wip/moe-cpu-overlap B2: resolved per-lane weight table geometry for both the normal remap path
    // and the fault/timeout GPU true fallback path.
    const void *   vx_use               = nullptr;
    uint32_t       channel_x            = 0u;
    uint32_t       stride_channel_x_use = 0u;
    uint32_t       stride_row_x_use     = 0u;
    const void *   vgate_use            = nullptr;
    uint32_t       gate_channel_x       = 0u;
    uint32_t       gate_channel_x_st    = 0u;
    uint32_t       gate_row_x_st        = 0u;
    uint32_t       bias_channel_up      = 0u;
    uint32_t       bias_channel_gate    = 0u;

    if (fb_mode) {
        // wip/moe-cpu-overlap B2 R2 (P0-1/P2-3): only lanes delegated to the CPU pool (cpu_ids
        // entry >= 0 on either side) are recomputed on GPU. Lanes with negative entries on both
        // sides were already computed by the primary launch: return without touching dst,
        // fusion.red_cnt or fusion.glu_q8_cnt. Lane resolution is shared with the unit tests via
        // moe_cpu_fallback_resolve_glu_lane() in moe-cpu-pool-plan.h.
        if (shared_expert) {
            return;   // shared lane was already computed by the primary launch
        }
        if (cpu_up_ids == nullptr || cold_base == nullptr) {
            return;
        }
        if constexpr (has_fusion) {
            if (use_gate && cold_gate_base == nullptr) {
                return;
            }
        }
        const int32_t enc_up = cpu_up_ids[channel_dst + token_idx * cpu_ids_stride];
        int32_t enc_gate        = -1;
        int32_t primary_up_id   = -1;
        int32_t primary_gate_id = -1;
        if constexpr (has_fusion) {
            if (use_gate) {
                if (cpu_gate_ids == nullptr) {
                    return;
                }
                enc_gate = cpu_gate_ids[channel_dst + token_idx * cpu_ids_stride];
                if (enc_up >= 0 && enc_gate < 0) {
                    // Gate was not masked to -1: read its primary remapped id (>= 0).
                    primary_gate_id = ((const int32_t *) fusion.gate_ids)[channel_dst + token_idx * fusion.gate_ids_stride];
                }
            }
        }
        if constexpr (has_fusion) {
            if (use_gate && enc_up < 0 && enc_gate >= 0) {
                // Up was not masked to -1: read its primary remapped id (>= 0).
                primary_up_id = ids[channel_dst + token_idx * ids_stride];
            }
        }
        moe_cpu_fallback_lane_in lin{};
        lin.enc_up             = enc_up;
        lin.enc_gate           = enc_gate;
        lin.use_gate           = false;
        if constexpr (has_fusion) {
            lin.use_gate = use_gate;
        }
        lin.primary_up_id      = primary_up_id;
        lin.primary_gate_id    = primary_gate_id;
        lin.has_cold_base      = (cold_base != nullptr);
        lin.has_cold_gate_base = (cold_gate_base != nullptr);
        lin.n_res_cold         = n_res_cold;
        lin.cold_gate_n_res    = cold_gate_n_res;
        const moe_cpu_fallback_lane_out lo = moe_cpu_fallback_resolve_glu_lane(lin);
        if (!lo.active) {
            return;
        }
        vx_use               = lo.up_cold ? cold_base : vx;
        channel_x            = lo.up_idx;
        stride_channel_x_use = lo.up_cold ? cold_channel_stride : stride_channel_x;
        stride_row_x_use     = (lo.up_cold && cold_row_stride != 0) ? cold_row_stride : stride_row_x;
        bias_channel_up      = lo.up_bias_idx;
        if constexpr (has_fusion) {
            if (use_gate) {
                vgate_use         = lo.gate_cold ? cold_gate_base : vgate;
                gate_channel_x    = lo.gate_idx;
                gate_channel_x_st = lo.gate_cold ? cold_gate_channel_stride : stride_channel_x;
                gate_row_x_st     = (lo.gate_cold && cold_gate_row_stride != 0) ? cold_gate_row_stride : stride_row_x;
                bias_channel_gate = lo.gate_bias_idx;
            }
        }
    } else {
    // The shared-expert lane reads its own table at channel 0; its routing id is not in `ids`,
    // so the cache slot lookup and the UVA cold seam apply to the routed lanes only.
    const int32_t raw_id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (raw_id < 0) {
        // A negative id skips the slot: its dst rows are zero and no expert table is read.
        // When red_dst is armed, still participate in the red_cnt barrier so *cnt reaches
        // nchannels_dst and resets to 0; wait_acc_kernel recomputes red_dst after CPU rows.
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst_store(int64_t(channel_dst)*stride_channel_dst + int64_t(token_idx)*stride_col_dst + row0 + threadIdx.x, 0.0f);
        }
        if constexpr (has_fusion) {
            if (warp_size == 32 && fusion.red_dst != nullptr && !shared_expert) {
                mul_mat_vec_q_moe_red_dst_step(fusion, dst_v, dst_type_eff, stride_channel_dst, nchannels_dst, row0, rows_valid);
            }
        }
        return;
    }
    int32_t raw_gate_id = raw_id;
    if constexpr (has_fusion) {
        if (use_gate && !shared_expert) {
            raw_gate_id = ((const int32_t *) fusion.gate_ids)[channel_dst + token_idx * fusion.gate_ids_stride];
        }
        if (use_gate && raw_gate_id < 0) {
            // Symmetric invariant to raw_id < 0: return before the glu_q8 publish/counter update; the
            // fused delivery graph never emits a negative gate id while glu_q8 is armed.
            if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
                dst_store(int64_t(channel_dst)*stride_channel_dst + int64_t(token_idx)*stride_col_dst + row0 + threadIdx.x, 0.0f);
            }
            return;
        }
    }
    // The cache serves the routed lane through a materialized slot-remapped id (or the raw id for an
    // identity table); the shared-expert lane reads its own table at channel 0.
    const uint32_t channel_x_raw = (uint32_t) raw_id;
    // Phase 1b/3 UVA cold read.  An id >= n_res_cold is not a VRAM slot but host expert `id - n_res_cold`,
    // read in place from the pinned host alias.  The host geometry (per-expert stride `cold_channel_stride`,
    // per-row stride `cold_row_stride`) is returned by `moe_cache_get_cold`: for an unsplit or contiguous
    // axis-1 slice the row stride matches the arena (`cold_row_stride == 0`), while a strided axis-0 slice
    // uses the host pitch.  The default (cold_base == nullptr, n_res_cold == 0) leaves the resident-only
    // 1a contract untouched.
    const bool     cold      = !shared_expert && cold_base != nullptr && channel_x_raw >= n_res_cold;
    vx_use                  = cold ? cold_base : vx;
    channel_x               = shared_expert ? 0u : (cold ? (channel_x_raw - n_res_cold) : channel_x_raw);
    stride_channel_x_use    = cold ? cold_channel_stride : stride_channel_x;
    stride_row_x_use        = (cold && cold_row_stride != 0) ? cold_row_stride : stride_row_x;
    bias_channel_up         = channel_x;
    // The fused gate lane is a separate expert table with its own remapped id, slot count, and host
    // geometry, so resolve it independently of the up lane.
    const uint32_t gate_channel_x_raw = (uint32_t) raw_gate_id;
    const bool     gate_cold        = !shared_expert && cold_gate_base != nullptr && gate_channel_x_raw >= cold_gate_n_res;
    vgate_use         = gate_cold ? cold_gate_base : vgate;
    gate_channel_x    = shared_expert ? 0u : (gate_cold ? (gate_channel_x_raw - cold_gate_n_res) : gate_channel_x_raw);
    gate_channel_x_st = gate_cold ? cold_gate_channel_stride : stride_channel_x;
    gate_row_x_st     = (gate_cold && cold_gate_row_stride != 0) ? cold_gate_row_stride : stride_row_x;
    if constexpr (has_fusion) {
        bias_channel_gate = bias_channel_up;
    }
    }
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset      = channel_x*stride_channel_x_use + row0*stride_row_x_use;
    const int kbx_offset_gate = gate_channel_x*gate_channel_x_st + row0*gate_row_x_st;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    // split (row, kblock) items across the 8 thread groups: the K-split loop
    // leaves most groups idle on short-K MoE GEMMs (down K=512 -> 2 K-blocks)
    //
    // Row-loop clamp: the last row-block may hold fewer than `c_rows_per_block` valid rows, but the loop
    // below used to read all of them (only the write was guarded).  The dead loads walk `rpb - rem` rows
    // past the expert's last row -- into the next expert, and off the end of the tensor for the last
    // expert of the last host tensor (a cold read sources the pinned master in place).  Clamping the item
    // count skips them and leaves the valid-row accumulation order unchanged.
    const int n_items    = rows_valid * blocks_per_row_x;
    const int n_groups = warp_size / (qi/vdr);
    const int kqs      = vdr * (threadIdx.x % (qi/vdr));
#if defined(RDNA2) || defined(RDNA4)
    // RDNA2/RDNA4: the item loop below costs a divide per (row, K-block) item and keeps one dot product in flight.
    // Walk the K-blocks with the rows of the block side by side instead.  A thread group g takes the items
    // it == g (mod n_groups), so in row i it takes the K-blocks kbx == g - i*blocks_per_row_x (mod n_groups), in
    // rising order: each row's partial sum is built from the same K-blocks in the same order as the item loop
    // builds it, so the result is bit-identical.  GGML_CUDA_MOE_ROWS_ABREAST=0: off.
    const bool rows_abreast = fusion.moe_rows_abreast;
#else
    constexpr bool rows_abreast = false;
#endif
    static_assert((n_groups & (n_groups - 1)) == 0, "the thread group count must be a power of two");
    if (rows_abreast && blocks_per_row_x % n_groups == 0) {
        // every row keeps the same K-blocks: one y block serves all rows
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += n_groups) {
            const int kby = kbx * (qk/QK8_1);
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if (i < rows_valid) {
                    tmp[i] += vec_dot_q_cuda(vx_use, &y[kby], kbx_offset + i*stride_row_x_use + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q_cuda(vgate_use, &y[kby], kbx_offset_gate + i*gate_row_x_st + kbx, kqs);
                        }
                    }
                }
            }
        }
    } else if (rows_abreast && type != GGML_TYPE_IQ2_XS) {
        // the group's first K-block shifts from row to row; a row past the last valid one gets none
        // (IQ2_XS stays on the item loop here: its two items in flight are faster, k=2560 n=1 15.6 vs 16.5 us)
        const int g = threadIdx.x / (qi/vdr);
        int kb0[c_rows_per_block];
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            kb0[i] = i < rows_valid ? ((g - i*blocks_per_row_x) & (n_groups - 1)) : blocks_per_row_x;
        }
        for (int k0 = 0; k0 < blocks_per_row_x; k0 += n_groups) {
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                const int kbx = kb0[i] + k0;
                if (kbx < blocks_per_row_x) {
                    const int kby = kbx * (qk/QK8_1);
                    tmp[i] += vec_dot_q_cuda(vx_use, &y[kby], kbx_offset + i*stride_row_x_use + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q_cuda(vgate_use, &y[kby], kbx_offset_gate + i*gate_row_x_st + kbx, kqs);
                        }
                    }
                }
            }
        }
    } else {
    // IQ2_XS is ALU/latency bound here: two items in flight per thread (-9 %); the other types lose from it
#pragma unroll type == GGML_TYPE_IQ2_XS ? 2 : 1
    for (int it = threadIdx.x / (qi/vdr); it < n_items; it += n_groups) {
        const int i   = it / blocks_per_row_x;
        const int kbx = it % blocks_per_row_x;
        const int kby = kbx * (qk/QK8_1);
        tmp[i] += vec_dot_q_cuda(vx_use, &y[kby], kbx_offset + i*stride_row_x_use + kbx, kqs);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] += vec_dot_q_cuda(vgate_use, &y[kby], kbx_offset_gate + i*gate_row_x_st + kbx, kqs);
            }
        }
    }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        // upstream ec3dac264: row 0's sum is consumed by lane 0 only, rows > 0 by their own lane
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = bias_channel_up*stride_channel_dst + row0 + threadIdx.x;
            const uint32_t bias_idx_gate = bias_channel_gate*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (fusion.x_scale_channel_dst) {
                if (dst_type_eff == GGML_TYPE_BF16) {
                    result = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(result));
                }
                result *= x_scale[channel_dst + token_idx * nchannels_dst];
            }
            if (x_bias) {
                result += ggml_cuda_load_f32(fusion.x_bias, fusion.x_bias_type, bias_idx);
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx_gate];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst_store(int64_t(channel_dst)*stride_channel_dst + int64_t(token_idx)*stride_col_dst + row0 + threadIdx.x, result);
    }

    // MoE down + weighted reduction (fusion.red_dst, 1 token, no shared lane): each expert lane of a row block counts in; the
    // last one sums the block's rows over the experts as moe_weighted_reduction does (same order, same expression).
    // B2 fallback mode skips the red_cnt barrier here (non-delegated lanes returned early); the host
    // launches moe_cpu_pool_fallback_red_dst right after a fallback launch instead.
    if constexpr (has_fusion) {
        if (!fb_mode && warp_size == 32 && fusion.red_dst != nullptr && !shared_expert) {
            mul_mat_vec_q_moe_red_dst_step(fusion, dst_v, dst_type_eff, stride_channel_dst, nchannels_dst, row0, rows_valid);
        }
    }

    // GLU output -> Q8_1 for the down projection (fusion.glu_q8, 1 token, routed lanes): the 32 rows of a Q8_1 block come from
    // 32/rpb blocks, so each block adds its rows to the (slot, group) counter and the block that completes the group quantizes
    // it with one warp exactly as quantize_q8_1 does (same 32-lane reductions and rounding), then resets the counter.
    if constexpr (has_fusion) {
        if (warp_size == 32 && use_gate && (shared_expert ? fusion.shared_glu_q8 != nullptr : fusion.glu_q8 != nullptr)) {
            const int g = row0 / QK8_1;
            // the shared lane counts after the routed lanes (its channel_dst is 0, like the first routed lane's)
            const uint32_t lane = shared_expert ? gridDim.y - 1 : channel_dst;
            int * cnt = fusion.glu_q8_cnt + lane*(nrows_x/QK8_1) + g;
            __threadfence();
            int prev = 0;
            if (threadIdx.x == 0) {
                prev = atomicAdd(cnt, rows_valid);
            }
            prev = ggml_cuda_shfl(prev, 0, 32);
            if (prev + rows_valid == QK8_1) {
                __threadfence();
                if (threadIdx.x < QK8_1) {
                    const int64_t qidx = int64_t(channel_dst)*stride_channel_dst + int64_t(g)*QK8_1 + threadIdx.x;
                    const float xi = ggml_cuda_load_f32(dst_v, dst_type_eff, qidx);
                    float amax = fabsf(xi);
                    amax = warp_reduce_max<QK8_1>(amax);
                    const float  d = amax / 127.0f;
                    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                    // d * (sum of the quantized values), as quantize_q8_1 stores it since upstream 8fc037672 (#31247)
                    const float  sum = d * warp_reduce_sum<QK8_1, true>((int) q);
                    block_q8_1 * ybase  = shared_expert ? fusion.shared_glu_q8 : fusion.glu_q8 + channel_dst*fusion.glu_q8_stride_channel;
                    const uint32_t ystr = shared_expert ? fusion.shared_glu_q8_stride : fusion.glu_q8_stride_channel;
                    block_q8_1 * y = ybase + g;
                    y->qs[threadIdx.x] = q;
                    if (threadIdx.x == 0) {
                        y->ds = make_half2(d, sum);
                        *cnt = 0;
                    }
                    // The row's padding blocks (its length padded to MATRIX_ROW_PADDING) are written as zeros, exactly as
                    // quantize_q8_1 writes them: the cache arena is reused across graphs, so a padded-row reader must not
                    // find stale blocks.  Only the block that completes the row's last group does it, and it owns the row.
                    if (g == (int) (nrows_x/QK8_1) - 1 && ystr > nrows_x/QK8_1) {
                        char * pad0 = (char *) (ybase + nrows_x/QK8_1);
                        char * pad1 = (char *) (ybase + ystr);
                        for (char * p = pad0 + threadIdx.x; p < pad1; p += QK8_1) {
                            *p = 0;
                        }
                    }
                }
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale,
                         bias_channel_up, bias_channel_gate);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

// Lean exact Q4_0 MoE decode kernel: the resident F32 no-fusion (gate_up) and red_dst-fold (down)
// cases of mul_mat_vec_q_moe on RDNA4, with the same VDR-2 rows-abreast arithmetic and warp
// reduction.  It drops the cold/CPU-pool/fusion branches the generic kernel carries.
template <int RPB, bool RED_FOLD>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_moe_q4_0_lean(
        const void * GGML_CUDA_RESTRICT vx_ptr, const void * GGML_CUDA_RESTRICT vy_ptr,
        const int32_t * GGML_CUDA_RESTRICT ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * GGML_CUDA_RESTRICT dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nchannels_dst) {
    constexpr int qk = QK4_0;
    constexpr int qi = QI4_0;
    constexpr int vdr = VDR_Q4_0_Q8_1_MMVQ;
    constexpr int warp_size = 32;
    const int lane  = threadIdx.x;
    const int row0  = RPB*(int) blockIdx.x;
    if (row0 >= (int) nrows_x) {
        return;
    }
    const int rows_valid = min(RPB, (int) nrows_x - row0);
    const int blocks_per_row_x = ncols_x / qk;
    const uint32_t channel_dst = blockIdx.y;

    ggml_cuda_pdl_sync();
    const int32_t raw_id = ids_ptr[channel_dst];
    if (raw_id < 0) {
        if (lane < RPB && row0 + lane < (int) nrows_x) {
            dst[int64_t(channel_dst)*stride_channel_dst + row0 + lane] = 0.0f;
        }
        if constexpr (RED_FOLD) {
            mul_mat_vec_q_moe_red_dst_step(fusion, dst, GGML_TYPE_F32, stride_channel_dst, nchannels_dst, row0, rows_valid);
        }
        return;
    }
    const uint32_t channel_x = (uint32_t) raw_id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) + channel_y*stride_channel_y;
    const int kbx_offset = (int) (channel_x*stride_channel_x + (uint32_t) row0*stride_row_x);

    static_assert(RPB == 2 || RPB == 4 || RPB == 8, "lean Q4_0 MoE: even rows per block");
    float tmp[RPB];
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
        tmp[i] = 0.0f;
    }
    const int n_groups = warp_size / (qi/vdr);
    const int g        = lane / (qi/vdr);
    const int kqs      = vdr * (lane % (qi/vdr));
    // Flatten each two-row pair's (row, K-block) items across the warp's thread groups instead of
    // walking each row's K-blocks separately.  The shift uses the row's PARITY (q), matching the
    // RPB=2 mapping for every absolute row (row0 is even for any even RPB): row i's K-blocks still
    // go to group (g - (i&1)*blocks_per_row_x) mod n_groups in rising order, so every lane's partial
    // sum for every row and the warp reduction are unchanged (bit-identical).  The old per-row k0
    // loop left up to a third of the groups idle in its last round whenever blocks_per_row_x is not
    // a multiple of n_groups (the Gemma4 MoE down K=704: 22 blocks, 16 groups -> 22/32 used); the
    // flattened pair gives 44/48 on down and 176/176 on gate_up (K=2816).
#pragma unroll
    for (int p = 0; p < RPB; p += 2) {
        const int rows_p   = rows_valid - p;
        if (rows_p <= 0) {
            break;
        }
        const int n_rows_p = rows_p >= 2 ? 2 : rows_p;
        const int n_items  = n_rows_p * blocks_per_row_x;
        int it = g;
        if (it >= n_items) {
            continue;
        }
        int q   = 0;
        int kbx = it;
        while (kbx >= blocks_per_row_x) {
            kbx -= blocks_per_row_x;
            ++q;
        }
        for (;;) {
            const int kby = kbx * (qk/QK8_1);
            const float v = vec_dot_q4_0_q8_1(vx_ptr, &y[kby], kbx_offset + (p + q)*stride_row_x + kbx, kqs);
            if (q == 0) {
                tmp[p] += v;
            } else {
                tmp[p + 1] += v;
            }
            it += n_groups;
            if (it >= n_items) {
                break;
            }
            kbx += n_groups;
            while (kbx >= blocks_per_row_x) {
                kbx -= blocks_per_row_x;
                ++q;
            }
        }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
    }
    if (lane < RPB && row0 + lane < (int) nrows_x) {
        dst[int64_t(channel_dst)*stride_channel_dst + row0 + lane] = tmp[lane];
    }
    if constexpr (RED_FOLD) {
        mul_mat_vec_q_moe_red_dst_step(fusion, dst, GGML_TYPE_F32, stride_channel_dst, nchannels_dst, row0, rows_valid);
    }
}

// Lean exact Q4_0 MoE down + weighted-reduction fold, all selected experts in one warp: each block
// computes its row pair for every routed expert and accumulates the weighted sum in registers, so
// the intermediate [n_embd, n_expert_used] tensor is never reduced by a counter/fence pass.  Each
// expert's row dot product uses the same group mapping and warp reduction as
// mul_mat_vec_q_moe_q4_0_lean<2,true> and the sum replays mul_mat_vec_q_moe_red_dst_step's
// e=0..n-1 order and rounding (bit-identical).
template <int RPB>
__launch_bounds__(32, 1)
static __global__ void mul_mat_vec_q_moe_q4_0_lean_weighted(
        const void * GGML_CUDA_RESTRICT vx_ptr, const void * GGML_CUDA_RESTRICT vy_ptr,
        const int32_t * GGML_CUDA_RESTRICT ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * GGML_CUDA_RESTRICT dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nchannels_dst) {
    static_assert(RPB == 2, "lean weighted Q4_0 MoE: two rows per block");
    constexpr int qk = QK4_0;
    constexpr int qi = QI4_0;
    constexpr int vdr = VDR_Q4_0_Q8_1_MMVQ;
    constexpr int warp_size = 32;
    const int lane  = threadIdx.x;
    const int row0  = RPB*(int) blockIdx.x;
    if (row0 >= (int) nrows_x) {
        return;
    }
    const int rows_valid = min(RPB, (int) nrows_x - row0);
    const int blocks_per_row_x = ncols_x / qk;
    const int n_groups = warp_size / (qi/vdr);
    const int g        = lane / (qi/vdr);
    const int kqs      = vdr * (lane % (qi/vdr));

    ggml_cuda_pdl_sync();

    float out0 = 0.0f;
    float out1 = 0.0f;
    bool  first = true;
    for (uint32_t e = 0; e < nchannels_dst; ++e) {
        const int32_t raw_id = ids_ptr[e];
        float v0 = 0.0f;
        float v1 = 0.0f;
        if (raw_id >= 0) {
            const uint32_t channel_x = (uint32_t) raw_id;
            const uint32_t channel_y = fastmodulo(e, nchannels_y);
            const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) + channel_y*stride_channel_y;
            const int kbx_offset = (int) (channel_x*stride_channel_x + (uint32_t) row0*stride_row_x);
            float t0 = 0.0f;
            float t1 = 0.0f;
            const int n_items = rows_valid * blocks_per_row_x;
            int it = g;
            if (it < n_items) {
                int q   = 0;
                int kbx = it;
                while (kbx >= blocks_per_row_x) {
                    kbx -= blocks_per_row_x;
                    ++q;
                }
                for (;;) {
                    const int kby = kbx * (qk/QK8_1);
                    const float v = vec_dot_q4_0_q8_1(vx_ptr, &y[kby], kbx_offset + q*stride_row_x + kbx, kqs);
                    if (q == 0) {
                        t0 += v;
                    } else {
                        t1 += v;
                    }
                    it += n_groups;
                    if (it >= n_items) {
                        break;
                    }
                    kbx += n_groups;
                    while (kbx >= blocks_per_row_x) {
                        kbx -= blocks_per_row_x;
                        ++q;
                    }
                }
            }
            v0 = warp_reduce_sum<warp_size, true>(t0);
            v1 = warp_reduce_sum<warp_size>(t1);
        }
        if (lane < RPB && row0 + lane < (int) nrows_x) {
            dst[int64_t(e)*stride_channel_dst + row0 + lane] = lane == 0 ? v0 : v1;
        }
        const float * ws_e = fusion.red_wscale;
        const float   ws   = ws_e == nullptr ? 1.0f :
            (!fusion.red_wscale_per_expert ? ws_e[0] :
             (fusion.red_ids[e*fusion.red_ids_stride] >= 0 ? ws_e[fusion.red_ids[e*fusion.red_ids_stride]] : 1.0f));
        const float s = fusion.red_scale != nullptr ? fusion.red_scale[e] : 1.0f;
        const float w = fusion.red_w[e];
        if (!fusion.red_contract) {
#pragma clang fp contract(off)
            if (first) {
                out0 = (v0 * ws) * s * w;
                out1 = (v1 * ws) * s * w;
            } else {
                out0 += (v0 * ws) * s * w;
                out1 += (v1 * ws) * s * w;
            }
        } else {
            if (first) {
                out0 = (v0 * ws) * s * w;
                out1 = (v1 * ws) * s * w;
            } else {
                out0 += (v0 * ws) * s * w;
                out1 += (v1 * ws) * s * w;
            }
        }
        first = false;
    }
    if (lane < RPB && row0 + lane < (int) nrows_x) {
        fusion.red_dst[row0 + lane] = lane == 0 ? out0 : out1;
    }
}

template <ggml_type type>
void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst, const ggml_type type_dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    // Phase 1b/3 UVA cold seam.  The slot-remap consumer redirects the op's `src0` to the cache arena, so
    // `vx` IS the arena base here; look the table up by it and, when it serves cold experts
    // (MOE_EXPERT_CACHE_COLD=uva), pass the pinned host alias + resident slot count + host geometry to the
    // kernel.  The default lookup misses and the kernel gets (nullptr, 0, 0, 0): the resident-only 1a
    // contract, unchanged.  The fused gate lane is a different table/arena, so resolve its cold geometry
    // too (without it the fused kernel would index the compact gate arena with a cold (host) expert id).
    void *  cold_base  = nullptr;
    int64_t n_res_cold = 0;
    size_t  cold_channel_bytes = 0;
    size_t  cold_row_bytes     = 0;
    void *  cold_gate_base     = nullptr;
    int64_t cold_gate_n_res    = 0;
    size_t  cold_gate_channel_bytes = 0;
    size_t  cold_gate_row_bytes     = 0;
    if (moe_cache_enabled()) {
        (void) moe_cache_get_cold(vx, &cold_base, &n_res_cold, &cold_channel_bytes, &cold_row_bytes);
        if (fusion.gate != nullptr) {
            (void) moe_cache_get_cold(fusion.gate, &cold_gate_base, &cold_gate_n_res,
                                      &cold_gate_channel_bytes, &cold_gate_row_bytes);
        }
    }
    GGML_ASSERT(fusion.gate == nullptr || fusion.gate_ids != nullptr);
    // The kernel indexes in type-block units; the cold geometry is reported in bytes.
    const size_t   ts = ggml_type_size(type);
    const uint32_t cold_channel_stride      = cold_channel_bytes      > 0 ? (uint32_t) (cold_channel_bytes      / ts) : 0;
    const uint32_t cold_row_stride          = cold_row_bytes          > 0 ? (uint32_t) (cold_row_bytes          / ts) : 0;
    const uint32_t cold_gate_channel_stride = cold_gate_channel_bytes > 0 ? (uint32_t) (cold_gate_channel_bytes / ts) : 0;
    const uint32_t cold_gate_row_stride     = cold_gate_row_bytes     > 0 ? (uint32_t) (cold_gate_row_bytes     / ts) : 0;

    // rows_per_block scaled for short-K expert GEMMs: the item-split loop in
    // mul_mat_vec_q_moe spreads (row, kblock) items over the 8 thread groups,
    // so pick rows_per_block to fill them (e.g. the down K=512 -> rpb=4).
    const int blocks_per_row_x = ncols_x / ggml_cuda_type_traits<type>::qk;
    int rpb = 2;
    if (blocks_per_row_x > 0 && blocks_per_row_x < 8) {
        rpb = std::min((8 + blocks_per_row_x - 1) / blocks_per_row_x, 8);
    }
    // mul_mat_vec_q_moe is only instantiated for RPB 2/4/8, and nblocks_rows below must be sized with
    // the value the kernel actually launches with.  ceil(8/blocks_per_row_x) is 3 for
    // blocks_per_row_x == 3 (k == 3*qk), which armed the grid for RPB 3 and then fell through the
    // switch to the RPB 2 default: only the first 2/3 of the rows were computed and the rest of the
    // output was left unwritten (test-backend-ops MUL_MAT_ID, m=64/n=16/k=96, ERR ~0.5).  Snap to a
    // supported value before sizing the grid.
    if (rpb != 4 && rpb != 8) {
        rpb = 2;
    }
    // RDNA4: a short-K expert GEMM (fewer than 8 K-blocks per row, e.g. the Flash-Next down projection split under
    // -sm tensor, K = 320) gives each lane at most one dot product at 2 rows per block, so the warps are too short
    // to stream: 8 rows per block measured q2_0 43.0 -> 29.8 us per 4-token verify call (gfx1201, 16/32 rows were
    // slower again: one full-warp reduction per row), same greedy output.  GGML_CUDA_MOE_RPB_SHORT=0 restores the
    // ceil(8 / K-blocks) rule; 2/4/8 force a value.
    if (blocks_per_row_x > 0 && blocks_per_row_x < 8) {
        static const int rpb_env = [] { const char * e = getenv("GGML_CUDA_MOE_RPB_SHORT"); return e ? atoi(e) : -1; }();
        if (rpb_env == 2 || rpb_env == 4 || rpb_env == 8) {
            rpb = rpb_env;
        } else if (rpb_env != 0 && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
            rpb = 8;
        }
    }
    // RDNA3_0, K of 8+ blocks: 4 rows per block while that still leaves >= 32 blocks per multiprocessor (HIP counts WGPs, 48 on a
    // 7900 XTX), so each wave streams twice the rows for the same y load and warp reduction.  gfx1100: Qwen3-30B-A3B gate/up
    // (768 rows x 8 experts) 24.1 -> 19.2 us; Qwen3.6-35B-A3B gate/up (512 rows x 9) stays at 2 (4 measured 15.4 -> 17.3 us).
    // Bit-identical: with blocks_per_row_x % n_groups == 0 every row keeps its K-blocks in the same thread group and order, and
    // the per-row warp reduction does not depend on rows per block.  GGML_CUDA_MOE_RPB_WIDE=0: off.
    static const bool wide_on = [] { const char * e = getenv("GGML_CUDA_MOE_RPB_WIDE"); return e == nullptr || atoi(e) != 0; }();
    const int dev = ggml_cuda_get_device();
    const int n_groups = warp_size / (ggml_cuda_type_traits<type>::qi / get_vdr_mmvq(type, true));
    const int64_t nch = nchannels_dst + (fusion.shared_up != nullptr);
    if (wide_on && rpb == 2 && blocks_per_row_x >= 8 && n_groups > 0 && blocks_per_row_x % n_groups == 0 &&
            GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[dev].cc) &&
            ((int64_t) nrows_x + 3) / 4 * nch >= 32 * (int64_t) ggml_cuda_info().devices[dev].nsm) {
        rpb = 4;
    }
    // The down + weighted reduction fold costs one counter atomic per block: 8 rows per block quarters them.  Bit-identical
    // under the same rule as above, or when n_groups <= 2 (even rows per block keep each row's group assignment).
    // RDNA4: 4 rows per block where 8 would leave fewer than 32 blocks per multiprocessor (HIP counts WGPs, 32 on an R9700):
    // NemoChonk-Nano's MXFP4 down (768 rows x 10 experts, 64 K-blocks) goes from 960 to 1920 blocks.
    // GGML_CUDA_MOE_RED_RPB=2/4/8 forces a value (0: the rule without the RDNA4 step).
    if (fusion.red_dst != nullptr && rpb == 2 && n_groups > 0 && (blocks_per_row_x % n_groups == 0 || n_groups <= 2)) {
        static const int red_rpb = [] { const char * e = getenv("GGML_CUDA_MOE_RED_RPB"); return e ? atoi(e) : -1; }();
        if (red_rpb == 2 || red_rpb == 4 || red_rpb == 8) {
            rpb = red_rpb;
        } else if (red_rpb != 0 && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[dev].cc) &&
                ((int64_t) nrows_x + 7) / 8 * nch < 32 * (int64_t) ggml_cuda_info().devices[dev].nsm) {
            rpb = 4;
        } else {
            rpb = 8;
        }
    }
    const int64_t nblocks_rows = (nrows_x + rpb - 1) / rpb;
    // Upstream's fused shared-expert lane is the last blockIdx.y column.
    dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    if (ggml_cuda_grid_stall_pad(block_nums, block_dims, "mul_mat_vec_q_moe")) {
        block_nums.x++;   // the kernel returns for row0 >= nrows_x
    }
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.x_scale_channel_dst ||
                            fusion.red_dst != nullptr;

    // RDNA2: rows side by side in the kernel's K loop (see mul_mat_vec_q_moe).  GGML_CUDA_MOE_ROWS_ABREAST=0: off.
    static const bool rows_abreast_on = [] { const char * e = getenv("GGML_CUDA_MOE_ROWS_ABREAST"); return e == nullptr || atoi(e) != 0; }();
    ggml_cuda_mm_fusion_args_device fusion_k = fusion;
    fusion_k.moe_rows_abreast = rows_abreast_on && (GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[dev].cc) || GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[dev].cc));

    const auto launch_raw = [&](auto rpb_c, auto fusion_c,
                                const void * vx_a, const void * vy_a, const int32_t * ids_a,
                                const ggml_cuda_mm_fusion_args_device & fus_a,
                                const uint32_t ids_stride_a,
                                const int32_t * cpu_up_ids_a, const int32_t * cpu_gate_ids_a,
                                const uint32_t cpu_ids_stride_a, const uint32_t * fb_flag_a) {
        constexpr int  RPB   = decltype(rpb_c)::value;
        constexpr bool CFUSE = decltype(fusion_c)::value;
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, RPB, CFUSE>, launch_params,
            vx_a, vy_a, ids_a, fus_a, dst, type_dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride_a, nchannels_dst,
            cold_base, (uint32_t) n_res_cold, cold_channel_stride, cold_row_stride,
            cold_gate_base, (uint32_t) cold_gate_n_res, cold_gate_channel_stride, cold_gate_row_stride,
            cpu_up_ids_a, cpu_gate_ids_a, cpu_ids_stride_a, fb_flag_a);
    };
    const auto launch = [&](auto rpb_c, auto fusion_c) {
        launch_raw(rpb_c, fusion_c, vx, vy, ids, fusion_k, ids_stride, nullptr, nullptr, 0u, nullptr);
    };
    const auto launch_rpb = [&](auto rpb_c) {
        if (has_fusion) {
            launch(rpb_c, std::true_type{});
        } else {
            launch(rpb_c, std::false_type{});
        }
    };
    // CPU-miss expert pool (Q4_K, Q6_K, Q8_0, IQ3_S, IQ2_S): when active on this overflow table, bracket
    // mul_mat_vec_q_moe with the 1-block mapped-memory publish and wait-and-accumulate kernels so
    // host AVX2/scalar workers compute CPU-delegated misses concurrently with GPU VRAM-hit experts.
    moe_cpu_pool_launch_ctx cpu_lctx{};
    const int32_t *  cpu_fb_up_ids   = nullptr;
    const int32_t *  cpu_fb_gate_ids = nullptr;
    const uint32_t * dirty_fb_flag   = nullptr;
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 ||
                  type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S) {
        const bool any_dirty = moe_cpu_pool_any_dirty_cpu_ids();
        const bool dev_needs_cpu_lookup = any_dirty ||
            (moe_cpu_pool_any_active() && moe_cpu_pool_device_active(dev) && !moe_cpu_pool_steady_dma_only(dev));
        if (dev_needs_cpu_lookup && moe_cache_enabled()) {
            const bool expect_glu = (fusion.gate != nullptr);
            const bool unsupported_glu_mod = expect_glu &&
                (fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                 fusion.gate_scale != nullptr || fusion.x_scale_channel_dst);
            moe_cpu_pool_table_desc up_desc{};
            moe_cpu_pool_table_desc gate_desc{};
            const bool have_up   = moe_cache_get_cpu_pool_table(vx, &up_desc);
            const bool have_gate = expect_glu && moe_cache_get_cpu_pool_table(fusion.gate, &gate_desc);
            if ((have_up && up_desc.active) || (have_gate && gate_desc.active)) {
                // wip/moe-cpu-overlap B2: delegate an op only when every delegated lane has a true GPU
                // fallback source (cold_base for the up table and, when fused, the gate table, plus the
                // cpu_ids buffers the conditional fallback decode reads).
                const bool can_gpu_fallback = (cold_base != nullptr) &&
                                              (!expect_glu || cold_gate_base != nullptr);
                const bool can_v8_l3_fallback = (have_up && up_desc.l3_eligible) &&
                                                (!expect_glu || (have_gate && gate_desc.l3_eligible));
                const bool have_fb_ids = have_up && up_desc.cpu_ids_dev != nullptr &&
                                         (!expect_glu || (have_gate && gate_desc.cpu_ids_dev != nullptr));
                if ((!can_gpu_fallback && !can_v8_l3_fallback) || !have_fb_ids) {
                    // wip/moe-cpu-overlap B2 R2 (P1-1): this can only fire after remap masking; skipping
                    // publish/wait here would leave delegated -1 rows at 0.0f. Fail closed: mark the
                    // device faulted (graph invalidation) so subsequent passes run pure GPU.
                    const int fdev = (have_up && up_desc.device >= 0)
                            ? up_desc.device
                            : ((have_gate && gate_desc.device >= 0) ? gate_desc.device : ggml_cuda_get_device());
                    static bool warned_no_fallback = false;
                    if (!warned_no_fallback) {
                        warned_no_fallback = true;
                        GGML_LOG_ERROR("moe_cpu_pool: fail-closed on MoE op: GPU fallback unavailable after "
                                       "remap masking (cold_base=%s, cold_gate_base=%s, cpu_ids=%s); "
                                       "marking device fault\n",
                                       cold_base != nullptr ? "ok" : "null",
                                       (!expect_glu || cold_gate_base != nullptr) ? "ok" : "null",
                                       have_fb_ids ? "ok" : "missing");
                    }
                    moe_cpu_pool_mark_device_fault(fdev, "delegated MoE op lacks GPU fallback cold_base/cpu_ids");
                } else if (!have_up) {
                    moe_cpu_pool_mark_device_fault(gate_desc.device, "fused GLU active gate without up_desc");
                } else {
                    cpu_lctx = moe_cpu_pool_publish(
                            up_desc,
                            have_gate ? &gate_desc : nullptr,
                            expect_glu,
                            unsupported_glu_mod,
                            vy,
                            ncols_x,
                            nrows_x,
                            (uint32_t) nchannels_dst,
                            ncols_dst,
                            nchannels_y.z,
                            stride_channel_y,
                            stride_col_y,
                            fusion.glu_op,
                            fusion.glu_limit,
                            (void *) stream);
                    if (cpu_lctx.active) {
                        cpu_fb_up_ids   = up_desc.cpu_ids_dev;
                        cpu_fb_gate_ids = expect_glu ? gate_desc.cpu_ids_dev : nullptr;
                    }
                }
            }
            const bool dirty_masked = (have_up && up_desc.cpu_ids_dirty) ||
                                      (have_gate && gate_desc.cpu_ids_dirty);
            if (!cpu_lctx.active && dirty_masked) {
                const bool can_gpu_fallback = (cold_base != nullptr) &&
                                              (!expect_glu || cold_gate_base != nullptr);
                const bool have_fb_ids = have_up && up_desc.cpu_ids_dev != nullptr &&
                                         (!expect_glu || (have_gate && gate_desc.cpu_ids_dev != nullptr));
                const int fdev = (have_up && up_desc.device >= 0)
                        ? up_desc.device
                        : ((have_gate && gate_desc.device >= 0) ? gate_desc.device : ggml_cuda_get_device());
                const uint32_t * always_fb = (can_gpu_fallback && have_fb_ids)
                        ? moe_cpu_pool_always_fallback_flag_dev(fdev)
                        : nullptr;
                const moe_cpu_pool_compute_dispatch_mode dmode = moe_cpu_pool_resolve_compute_dispatch(
                        /*publish_succeeded=*/false, dirty_masked, can_gpu_fallback,
                        have_fb_ids, always_fb != nullptr);
                if (dmode == MOE_CPU_DISPATCH_DIRTY_GPU_FALLBACK) {
                    dirty_fb_flag   = always_fb;
                    cpu_fb_up_ids   = up_desc.cpu_ids_dev;
                    cpu_fb_gate_ids = expect_glu ? gate_desc.cpu_ids_dev : nullptr;
                    moe_cpu_pool_note_dirty_fallback(fdev, (void *) stream);
                } else if (dmode == MOE_CPU_DISPATCH_FAIL_CLOSED_FAULT) {
                    moe_cpu_pool_mark_device_fault(fdev, "dirty cpu_ids_dev without GPU fallback flag/cold_base");
                }
            }
        }
    }

    if constexpr (type == GGML_TYPE_Q4_0) {
        const bool lean_ok = type_dst == GGML_TYPE_F32 && ncols_dst == 1 &&
            ids != nullptr && cold_base == nullptr && cold_gate_base == nullptr &&
            !cpu_lctx.active && cpu_fb_up_ids == nullptr && rpb == 2 &&
            fusion_k.moe_rows_abreast &&
            fusion.gate == nullptr && fusion.gate_ids == nullptr && fusion.shared_up == nullptr &&
            fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
            fusion.x_scale == nullptr && fusion.gate_scale == nullptr && !fusion.x_scale_channel_dst &&
            fusion.glu_q8 == nullptr && fusion.shared_glu_q8 == nullptr &&
            fusion.dst_gate == nullptr && fusion.conv_input == nullptr &&
            (fusion.red_dst == nullptr || fusion.red_dst_type == GGML_TYPE_F32);
        if (lean_ok) {
            if (fusion.red_dst != nullptr) {
                dim3 w_block_nums(block_nums.x, 1, 1);
                const ggml_cuda_kernel_launch_params w_lp = ggml_cuda_kernel_launch_params(w_block_nums, block_dims, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_q4_0_lean_weighted<2>, w_lp,
                    vx, vy, ids, fusion_k, (float *) dst,
                    (uint32_t) ncols_x, nchannels_y, (uint32_t) nrows_x,
                    (uint32_t) stride_row_x, (uint32_t) stride_channel_x,
                    (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                    (uint32_t) nchannels_dst);
            } else {
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_q4_0_lean<2, false>, launch_params,
                    vx, vy, ids, fusion_k, (float *) dst,
                    (uint32_t) ncols_x, nchannels_y, (uint32_t) nrows_x,
                    (uint32_t) stride_row_x, (uint32_t) stride_channel_x,
                    (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                    (uint32_t) nchannels_dst);
            }
            return;
        }
    }
    switch (rpb) {
        case 2:  launch_rpb(std::integral_constant<int, 2>{});  break;
        case 4:  launch_rpb(std::integral_constant<int, 4>{});  break;
        case 8:  launch_rpb(std::integral_constant<int, 8>{});  break;
        default: launch_rpb(std::integral_constant<int, 2>{});  break;
    }

    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 ||
                  type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S) {
        if (cpu_lctx.active || dirty_fb_flag != nullptr) {
            moe_cpu_pool_fusion_args cpu_fargs{};
            if (cpu_lctx.active) {
                cpu_fargs.glu_q8                = fusion.glu_q8;
                cpu_fargs.glu_q8_stride_channel = fusion.glu_q8_stride_channel;
                cpu_fargs.red_dst               = fusion.red_dst;
                cpu_fargs.red_w                 = fusion.red_w;
                cpu_fargs.red_scale             = fusion.red_scale;
                cpu_fargs.red_wscale            = fusion.red_wscale;
                cpu_fargs.red_ids               = fusion.red_ids;
                cpu_fargs.red_ids_stride        = fusion.red_ids_stride;
                cpu_fargs.red_wscale_per_expert = fusion.red_wscale_per_expert;
                cpu_fargs.red_contract          = fusion.red_contract;
                moe_cpu_pool_wait_and_accumulate(
                        cpu_lctx,
                        (float *) dst,
                        (const float *) fusion.x_bias,
                        (const float *) fusion.x_scale,
                        fusion.x_scale_channel_dst,
                        nrows_x,
                        (uint32_t) nchannels_dst,
                        ncols_dst,
                        stride_channel_dst,
                        stride_col_dst,
                        cpu_fargs,
                        (void *) stream);
            }

            // wip/moe-cpu-overlap B2 R2 (P0-1) + v8: launch conditional GPU fallback ONLY when
            // cold_base is non-null (L2-backed); when fb_flag == MOE_FB_HOST_RESCUE (2u), the
            // GPU fallback kernel returns immediately and v8 Host Sync-Rescue handles recovery.
            const uint32_t * fb_flag = cpu_lctx.active ? cpu_lctx.fallback_flag_dev : dirty_fb_flag;
            const bool can_launch_gpu_fb = (cold_base != nullptr) &&
                                           (fusion.gate == nullptr || cold_gate_base != nullptr);
            if (can_launch_gpu_fb && fb_flag != nullptr && cpu_fb_up_ids != nullptr) {
                const uint32_t cpu_ids_stride_fb = (uint32_t) nchannels_dst;
                const auto launch_fb = [&](auto rpb_c, auto fusion_c) {
                    launch_raw(rpb_c, fusion_c, vx, vy, ids, fusion_k, ids_stride,
                               cpu_fb_up_ids, cpu_fb_gate_ids, cpu_ids_stride_fb, fb_flag);
                };
                const auto launch_fb_rpb = [&](auto rpb_c) {
                    if (has_fusion) {
                        launch_fb(rpb_c, std::true_type{});
                    } else {
                        launch_fb(rpb_c, std::false_type{});
                    }
                };
                switch (rpb) {
                    case 2:  launch_fb_rpb(std::integral_constant<int, 2>{});  break;
                    case 4:  launch_fb_rpb(std::integral_constant<int, 4>{});  break;
                    case 8:  launch_fb_rpb(std::integral_constant<int, 8>{});  break;
                    default: launch_fb_rpb(std::integral_constant<int, 2>{});  break;
                }
                if (fusion.red_dst != nullptr && ncols_dst == 1u) {
                    moe_cpu_pool_fallback_red_dst(
                            fb_flag,
                            fusion.red_dst,
                            (const float *) dst,
                            fusion.red_w,
                            fusion.red_scale,
                            fusion.red_wscale,
                            fusion.red_ids,
                            fusion.red_ids_stride,
                            fusion.red_wscale_per_expert,
                            fusion.red_contract,
                            nrows_x,
                            (uint32_t) nchannels_dst,
                            stride_channel_dst,
                            (void *) stream);
                }
            }
            bool v8_active_needs_dirty_rescue = false;
            if (cpu_lctx.active && cpu_lctx.has_l3_eligible && cpu_lctx.has_l3_lanes && !cpu_lctx.capturing) {
                v8_active_needs_dirty_rescue = !moe_cpu_pool_v8_check_or_rescue(
                        cpu_lctx,
                        (float *) dst,
                        (const float *) fusion.x_bias,
                        (const float *) fusion.x_scale,
                        fusion.x_scale_channel_dst,
                        nrows_x,
                        (uint32_t) nchannels_dst,
                        ncols_dst,
                        stride_channel_dst,
                        stride_col_dst,
                        cpu_fargs,
                        (void *) stream);
            }
            if (v8_active_needs_dirty_rescue || (!cpu_lctx.active && dirty_fb_flag != nullptr)) {
                const bool expect_glu_d = (fusion.gate != nullptr);
                moe_cpu_pool_table_desc up_d{};
                moe_cpu_pool_table_desc gt_d{};
                const bool h_up_d = moe_cache_get_cpu_pool_table(vx, &up_d);
                const bool h_gt_d = expect_glu_d && moe_cache_get_cpu_pool_table(fusion.gate, &gt_d);
                const bool has_dirty_ids =
                    (up_d.cpu_ids_dirty && up_d.cpu_ids_dev != nullptr) ||
                    (expect_glu_d && gt_d.cpu_ids_dirty && gt_d.cpu_ids_dev != nullptr);
                const bool staged_has_l3 =
                    up_d.cpu_ids_has_l3 || (expect_glu_d && gt_d.cpu_ids_has_l3);
                if (h_up_d && (!expect_glu_d || h_gt_d) &&
                    moe_cpu_v8_should_run_dirty_l3_rescue(
                        v8_active_needs_dirty_rescue,
                        (!cpu_lctx.active && dirty_fb_flag != nullptr),
                        has_dirty_ids,
                        staged_has_l3,
                        moe_cpu_pool_v8_l3_enabled())) {
                    moe_cpu_pool_fusion_args dfargs{};
                    dfargs.glu_q8                = fusion.glu_q8;
                    dfargs.glu_q8_stride_channel = fusion.glu_q8_stride_channel;
                    dfargs.red_dst               = fusion.red_dst;
                    dfargs.red_w                 = fusion.red_w;
                    dfargs.red_scale             = fusion.red_scale;
                    dfargs.red_wscale            = fusion.red_wscale;
                    dfargs.red_ids               = fusion.red_ids;
                    dfargs.red_ids_stride        = fusion.red_ids_stride;
                    dfargs.red_wscale_per_expert = fusion.red_wscale_per_expert;
                    dfargs.red_contract          = fusion.red_contract;
                    moe_cpu_pool_v8_rescue_dirty_l3(
                            up_d,
                            expect_glu_d ? &gt_d : nullptr,
                            expect_glu_d,
                            vy,
                            ncols_x,
                            nrows_x,
                            (uint32_t) nchannels_dst,
                            ncols_dst,
                            stride_channel_y,
                            stride_col_y,
                            nchannels_y.z,
                            (float *) dst,
                            (const float *) fusion.x_bias,
                            (const float *) fusion.x_scale,
                            fusion.x_scale_channel_dst,
                            stride_channel_dst,
                            stride_col_dst,
                            fusion.glu_op,
                            fusion.glu_limit,
                            dfargs,
                            (void *) stream,
                            v8_active_needs_dirty_rescue);
                }
            }
        }
    }
}

// The dense dispatch (mmvq.cu) instantiates the surrounding per-type switch, so every
// type it can reach must have its MoE launch specialization available here.
#define GGML_CUDA_MMVQ_MOE_INSTANTIATE(TYPE) \
    template void mul_mat_vec_q_moe_launch<TYPE>( \
        const void *, const void *, const int32_t *, const ggml_cuda_mm_fusion_args_device, void *, const ggml_type, \
        const uint32_t, const uint3, const uint32_t, const uint32_t, const uint32_t, const uint32_t, \
        const uint32_t, const uint32_t, const uint32_t, const uint32_t, const uint32_t, const int, \
        const int, cudaStream_t);
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q1_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q2_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q4_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q4_1)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q5_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q5_1)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q8_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_MXFP4)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_NVFP4)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q2_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q3_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q4_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q5_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_Q6_K)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ2_XXS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ2_XS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ2_S)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ3_XXS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ1_S)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ1_M)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ4_NL)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ4_XS)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_IQ3_S)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_TQ1_0)
GGML_CUDA_MMVQ_MOE_INSTANTIATE(GGML_TYPE_TQ2_0)
#undef GGML_CUDA_MMVQ_MOE_INSTANTIATE

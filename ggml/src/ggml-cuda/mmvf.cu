#include "ggml.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "graph.cuh"            // ggml_cuda_stream_context (the concurrent-region guard)
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "hc-mix.cuh"
#include "fusion-predicates.cuh"   // ggml_cuda_sigmoid_mul_add_fusable (F2, shared with unary.cu)

#include "mmb.cuh"
#include "mmf.cuh"
#include "convert.cuh"
#include "fwht.cuh"

static __device__ __forceinline__ float2 mmvf_load_fp8x2(const ggml_fp8_e4m3_t * x, const int col2) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ggml_cuda_cast<float2>(reinterpret_cast<const __nv_fp8x2_e4m3 *>(x)[col2]);
#else
    return make_float2(ggml_cuda_cast<float>(x[2*col2]), ggml_cuda_cast<float>(x[2*col2 + 1]));
#endif
}

// mul_mat_vec_f's block size for a row of ncols values: the fewest iterations of 2 values per thread, up to 256 threads
// (128 on AMD before RDNA1).  Also replayed by hc-mix.cu's shared-expert gate fold, which must match this launch.
int64_t ggml_cuda_mmvf_block_size(const int64_t ncols, const int cc, const int warp_size) {
    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if (cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }
    return block_size_best;
}

// unary.cu's op_sigmoid, for the shared-expert gate epilogue
static __device__ __forceinline__ float mmvf_op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// T_y is upstream's src1 type (F32 or BF16, 09c141064).  It is APPENDED after the delivery's fusion
// flags so those keep their argument positions; the delivery's fused arms (gate_beta, sig_mul_add) and
// the vb kernel read src1 as scalars and are never instantiated with T_y = nv_bfloat16 (D105/T-33).
template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false,
          bool gate_beta = false, bool sig_mul_add = false, typename T_y = float>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const T_y * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, const int nrows, const ggml_type type_dst) {
    static_assert(std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> &&
        (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, ggml_fp8_e4m3_t> || std::is_same_v<T, float>)),
        "a BF16 src1 needs BF16, FP8 or F32 weights");
    static_assert(std::is_same_v<T_y, float> || (!sig_mul_add && (!gate_beta || std::is_same_v<T, nv_bfloat16>)),
                  "the delivery's fused mmvf arms are F32-only except gate_beta on BF16 weights");
    using T_y2 = std::conditional_t<std::is_same_v<T_y, nv_bfloat16>, nv_bfloat162, float2>; // a pair of src1 values

    // gate_beta: the second half of the rows is the beta projection (own weights and output, same shapes)
    const bool gb_beta = gate_beta && (int) blockIdx.x >= fusion.gb_nrows;
    const T       * GGML_CUDA_RESTRICT x   = gb_beta ? (const T *) fusion.gb_x2 : x_ptr;
    const T_y     * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst_v = gb_beta ? (void *) fusion.gb_dst2 : dst_ptr;
    auto dst_store = [&](const int64_t idx, const float v) {
        switch (type_dst) {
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
    if ((int) blockIdx.x >= (sig_mul_add ? fusion.sma_nblk : nrows)) {
        return;   // the padding block of a HIP launch moved off a stalling grid size (see the launch)
    }
    // sig_mul_add: one weight row, computed by every block (the same code, so the same bits)
    const int row         = sig_mul_add ? 0 : (gb_beta ? (int) blockIdx.x - fusion.gb_nrows : (int) blockIdx.x);
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    int64_t dst_offset = int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst_offset += int64_t(token_idx)*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const void * x_bias = nullptr;
    int64_t x_bias_base = 0;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            use_scale = fusion.x_scale != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
        }
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = fusion.x_bias;
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
        if (use_scale) {
            x_scale = static_cast<const float *>(fusion.x_scale);
        }
        if (use_gate_scale) {
            gate_scale = static_cast<const float *>(fusion.gate_scale);
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias_base += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
    }

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if (channel_x >= 0) {
        if constexpr (!has_fusion && std::is_same_v<T_y, float> && (std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>)) {
            // the plain dot, shared with the router + topk-moe fold (mmvf.cuh)
            ggml_cuda_mmvf_dot<T, ncols_dst, block_size>(x, y, ncols2, stride_col_y2, tid, sumf);
        } else if constexpr (std::is_same_v<T, float> && std::is_same_v<T_y, nv_bfloat16>) {
            // F32 weights with a direct BF16 src1 (dense router/shared-gate F32 weights under --act-type bf16):
            // the exact same mad/reduction as the F32 src1 arm, the y values widened from BF16 (lossless).
            const T_y2  * y2 = (const T_y2 *) y;
            const float2 * x2 = (const float2 *) x;
            [[maybe_unused]] const float2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const float2 *) gate_x;
                }
            }
#pragma unroll 4
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = x2[col2];
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
                (void) 0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, float>) {
            const float2 * y2 = (const float2 *) y;
            const float2 * x2 = (const float2 *) x;
            [[maybe_unused]] const float2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const float2 *) gate_x;
                }
            }

#pragma unroll 4
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = x2[col2];
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
                (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            const float2 * y2 = (const float2 *) y;
            const half2 * x2 = (const half2 *) x;
            [[maybe_unused]] const half2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const half2 *) gate_x;
                }
            }

            if (std::is_same_v<type_acc, float>) {
                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const float2 tmpx = __half22float2(x2[col2]);
                    float2 tmpx_gate = make_float2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = __half22float2(gate_x2[col2]);
                        }
                    }
                    (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                        ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                            }
                        }
                    }
                }
            } else {
#ifdef FP16_AVAILABLE
                half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
                half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const half2 tmpx = x2[col2];
                    half2 tmpx_gate = make_half2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = gate_x2[col2];
                        }
                    }
                    (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                            }
                        }
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
                }

                if constexpr (has_fusion) {
                    if (use_gate) {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                        }
                    }
                }
#else
                NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
            }
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            const T_y2 * y2 = (const T_y2 *) y;
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
            const int * x2 = (const int *) x;
            const int * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const int *) gate_x;
                }
            }
#pragma unroll 4
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const int tmpx = x2[col2];
                int tmpx_gate = 0;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                    const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                    ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                            const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                            ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                        }
                    }
                }
            }
#else
            const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
            [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const nv_bfloat162 *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const nv_bfloat162 tmpx = x2[col2];
                [[maybe_unused]] nv_bfloat162 tmpx_gate;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
                (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
#endif
        } else if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            const T_y2 * y2 = (const T_y2 *) y;
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = mmvf_load_fp8x2(x, col2);
                [[maybe_unused]] float2 tmpx_gate = {};
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = mmvf_load_fp8x2(gate_x, col2);
                    }
                }
                (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx, tmpy);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate, tmpy);
                        }
                    }
                }
            }
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }

    ggml_cuda_pdl_lc();
    // no fusion, several warps: the reduction shared with the router + topk-moe fold (mmvf.cuh); multi-token, one
    // cross-warp exchange for all columns instead of two barriers per column. Per column the arithmetic is unchanged:
    // the warp butterfly, then warp 0 butterflies the per-warp sums (0 past nwarps).
    constexpr bool batched_reduce = !has_fusion && block_size > warp_size;
    if constexpr (batched_reduce) {
        ggml_cuda_mmvf_reduce<ncols_dst, block_size>(sumf, buf_iw, tid);
    }
#pragma unroll
    for (int j = 0; j < (batched_reduce ? 0 : ncols_dst); ++j) {
        sumf[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            // one write per warp
            if (tid % warp_size == 0) {
                buf_iw[tid/warp_size] = sumf[j];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        buf_iw_gate[tid/warp_size] = sumf_gate[j];
                    }
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if constexpr (sig_mul_add) {
        // sigmoid_mul_add_f32 (unary.cu) on the gate the plain kernel would store: the same op_sigmoid of the same
        // value, the product rounded before the add.  This block's slice of every token's row.
        __shared__ float s_sig[ncols_dst];
        if (tid < ncols_dst) {
            s_sig[tid] = mmvf_op_sigmoid(sumf[tid]);
        }
        __syncthreads();
        const int i = (int) blockIdx.x * block_size + tid;
        if (i < fusion.sma_ne0) {
#pragma unroll
            for (int t = 0; t < ncols_dst; ++t) {
#pragma clang fp contract(off)
                fusion.sma_dst[t*fusion.sma_dst_s1 + i] = fusion.sma_y[t*fusion.sma_y_s1 + i] + fusion.sma_x[t*fusion.sma_x_s1 + i] * s_sig[t];
            }
        }
        return;
    }
    if (tid >= ncols_dst) {
        return;
    }
    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (ids && channel_x < 0) {
            dst_store(dst_offset + int64_t(tid)*stride_col_dst + row, 0.0f);
            return;
        }
        if (use_scale) {
            value *= x_scale[ids ? channel_x : 0];
        }
        if (use_bias) {
            value += ggml_cuda_load_f32(x_bias, fusion.x_bias_type, x_bias_base + int64_t(tid)*stride_col_dst + row);
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_scale) {
                gate_value *= gate_scale[ids ? channel_x : 0];
            }
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                default:
                    break;
            }
        }
    }

    if constexpr (gate_beta) {
        if (!gb_beta) {
            // add_softplus_mul_bcast_f32 (unary.cu) on the value the plain kernel would store: bit-identical.
            // `log1pf(expf(x))`, NOT `logf(1.0f + expf(x))` -- the latter is a different rounding and the chain
            // this epilogue replaces uses `op_softplus` (issue #265; the Q8_0 sibling in mmvq.cu).
            const float xb = value + fusion.gb_dt[row];
            value = ((xb > 20.0f) ? xb : log1pf(expf(xb))) * fusion.gb_a[row];
        } else if (fusion.gb_beta_sig) {
            value = mmvf_op_sigmoid(value);   // unary.cu's op_sigmoid of the stored value
        }
    }

    dst_store(dst_offset + int64_t(tid)*stride_col_dst + row, value);

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, glu_op, glu_limit, gate_x, x_bias, gate_bias,
            x_scale, gate_scale, sumf_gate);
    }
    if constexpr (!std::is_same_v<T, ggml_fp8_e4m3_t>) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale);
    }
}

// Short rows (few K iterations per thread) waste most of a multi-warp block on the cross-warp reduction and launch
// 5..8 waves per row. This kernel gives each row one warp that plays the vblock threads of mul_mat_vec_f: lane l
// accumulates virtual threads l, l + warp_size, ... in their own registers, in the same K order; each virtual warp's
// sum is the same butterfly, and the per-warp sums are combined by the same butterfly (0 past the virtual warps).
// So every output is bit-identical to mul_mat_vec_f<T, float, ncols_dst, vblock> (no fusion, no ids).
// Warp w of block b takes rows (b*rows_per_block + w) + k*gridDim.x*rows_per_block.
template <typename T, int ncols_dst, int vblock, int rows_per_block>
__launch_bounds__(rows_per_block*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_f_vb(
        const T * x_ptr, const float * y_ptr, void * dst_ptr, const int ncols2, const int nrows,
        const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const ggml_type type_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nv        = vblock / warp_size;
    // `vblock` is this fast path's VIRTUAL thread count -- a 32-multiple (64..256) -- and the kernel is only ever
    // LAUNCHED on a 32-wide wave: the dispatch in ggml_cuda_mul_mat_vec_f tests the physical warp size
    // (`GGML_CUDA_CC_IS_RDNA4(cc) && warp_size == 32`) alongside niter_best, the row count and the fusion state.
    // The assert must therefore not relate vblock to THIS TU's wave width: the file is compiled once per
    // AMDGPU_TARGET, so on a 64-wide wave (CDNA: gfx908/90a/942/950) `96/160/224 % 64 != 0` and `nv == 1` failed
    // the instantiation for an arm that is already unreachable there -- which is what stopped the 15-arch image
    // matrix (issue #404) at the first gfx908 compile (2026-12-01).  Expressing the invariant on vblock alone
    // keeps the fast path compiled for every arch (it is genuinely reachable only on RDNA4/wave32) and keeps the
    // wave32 requirement where it is enforced: the launch predicate, which reads the device.
    static_assert(vblock % 32 == 0, "bad vblock (a 32-multiple: the RDNA4 fast path's virtual-thread count)");

    const int lane        = threadIdx.x % warp_size;
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);

    ggml_cuda_pdl_sync();
    const float2 * y2 = (const float2 *) (y_ptr + int64_t(sample_dst)*stride_sample_y + channel_dst*stride_channel_y);
    const int64_t dst_offset = int64_t(sample_dst)*stride_sample_dst + channel_dst*stride_channel_dst;
    auto dst_store = [&](const int64_t idx, const float v) {
        switch (type_dst) {
            case GGML_TYPE_F32:
                ((float *) dst_ptr)[idx] = v;
                break;
            case GGML_TYPE_BF16:
                ((nv_bfloat16 *) dst_ptr)[idx] = ggml_cuda_cast<nv_bfloat16>(v);
                break;
            default:
                __trap();
        }
    };

    for (int row = blockIdx.x*rows_per_block + threadIdx.x/warp_size; row < nrows; row += gridDim.x*rows_per_block) {
        const T * x = x_ptr + int64_t(sample_x)*stride_sample_x + channel_x*stride_channel_x + int64_t(row)*stride_row;

        float sumf[nv][ncols_dst];
#pragma unroll
        for (int v = 0; v < nv; ++v) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[v][j] = 0.0f;
            }
        }

#pragma unroll
        for (int v = 0; v < nv; ++v) {
            if constexpr (std::is_same_v<T, float>) {
                const float2 * x2 = (const float2 *) x;
#pragma unroll 4
                for (int col2 = v*warp_size + lane; col2 < ncols2; col2 += vblock) {
                    const float2 tmpx = x2[col2];
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        ggml_cuda_mad(sumf[v][j], tmpx.x, tmpy.x);
                        ggml_cuda_mad(sumf[v][j], tmpx.y, tmpy.y);
                    }
                }
            } else {
                static_assert(std::is_same_v<T, nv_bfloat16>, "mul_mat_vec_f_vb: F32 and BF16 only");
                const int * x2 = (const int *) x;
#pragma unroll 4
                for (int col2 = v*warp_size + lane; col2 < ncols2; col2 += vblock) {
                    const int tmpx = x2[col2];
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                        const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                        ggml_cuda_mad(sumf[v][j], tmpx0, tmpy.x);
                        ggml_cuda_mad(sumf[v][j], tmpx1, tmpy.y);
                    }
                }
            }
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float total = 0.0f;
#pragma unroll
            for (int v = 0; v < nv; ++v) {
                const float wsum = warp_reduce_sum<warp_size>(sumf[v][j]);
                total = lane == v ? wsum : total;
            }
            total = warp_reduce_sum<warp_size>(total);
            if (lane == j) {
                dst_store(dst_offset + int64_t(j)*stride_col_dst + row, total);
            }
        }
    }
    ggml_cuda_pdl_lc();
}

#if !defined(GGML_USE_HIP)
// one warp per row at niter == 1; lane 0 replays mul_mat_vec_f's cross-warp reduction, so results are bitwise equal
template <int nw>
static __global__ void mul_mat_vec_f_bf16_warp_rows(
        const nv_bfloat16 * x_ptr, const float * y_ptr, const float * x_bias, float * dst_ptr,
        const int ncols2, const int nrows, const int stride_row) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "the replayed butterfly assumes 32 lanes");
    static_assert(nw >= 2 && nw <= 8, "the replayed butterfly covers at most 8 warps");

    const nv_bfloat16 * GGML_CUDA_RESTRICT x   = x_ptr;
    const float       * GGML_CUDA_RESTRICT y   = y_ptr;
    float             * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int row  = blockIdx.x*(blockDim.x/warp_size) + threadIdx.x/warp_size;
    const int lane = threadIdx.x % warp_size;

    ggml_cuda_pdl_sync();
    if (row >= nrows) {
        return;
    }

    const nv_bfloat162 * x2 = (const nv_bfloat162 *) (x + int64_t(row)*stride_row);
    const float2       * y2 = (const float2 *) y;

    float sumw[nw];
#pragma unroll
    for (int w = 0; w < nw; ++w) {
        float sumf = 0.0f;
        const int col2 = w*warp_size + lane;
        if (col2 < ncols2) {
            const nv_bfloat162 tmpx = x2[col2];
            const float2       tmpy = y2[col2];
            ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
        }
        sumw[w] = sumf;
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int w = 0; w < nw; ++w) {
        sumw[w] = warp_reduce_sum<warp_size, true>(sumw[w]);
    }

    if (lane != 0) {
        return;
    }

    // replays warp_reduce_sum over mul_mat_vec_f's buf_iw: offsets 16 and 8 add the zero lanes (+ 0.0f keeps signed zeros equal), offsets 4, 2 and 1 combine the warp sums
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = ((j < nw ? sumw[j] : 0.0f) + 0.0f) + 0.0f;
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        float t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            t[j] = v[j] + v[j ^ offset];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = t[j];
        }
    }

    float value = v[0];
    if (x_bias) {
        value += x_bias[row];
    }
    dst[row] = value;
}
#endif // !defined(GGML_USE_HIP)

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false, typename T_y = float>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const int nrows, const cudaStream_t stream, const ggml_type type_dst) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    if (fusion.sma_dst != nullptr) {
        if constexpr (!is_multi_token_id && std::is_same_v<type_acc, float> && std::is_same_v<T_y, float>) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, false, false, true, float>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows, type_dst);
            return;
        }
        GGML_ABORT("fatal error");
    }

    if (fusion.gb_x2 != nullptr) {
        if constexpr (!is_multi_token_id && (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, float>) && std::is_same_v<type_acc, float> &&
                      (std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> && std::is_same_v<T, nv_bfloat16>))) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, false, true, false, T_y>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows, type_dst);
            return;
        }
        GGML_ABORT("fatal error");
    }

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id, false, false, T_y>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows, type_dst);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id, false, false, T_y>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, nrows, type_dst);

}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false, typename T_y = float>
void launch_mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream, const ggml_type type_dst) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    const int64_t block_size_best = ggml_cuda_mmvf_block_size(ncols, ggml_cuda_info().devices[device].cc, warp_size);
    const int64_t niter_best      = (ncols + 2*block_size_best - 1) / (2*block_size_best);

#if !defined(GGML_USE_HIP)
    if constexpr (ncols_dst == 1 && !is_multi_token_id && std::is_same_v<T, nv_bfloat16> && std::is_same_v<T_y, float>) {
    if (type_dst == GGML_TYPE_F32)
        // short BF16 rows (e.g. a vocab-wide projection of a small rank): one warp per row instead of a block-wide reduction through shared memory
        if (warp_size == 32 && !ids && niter_best == 1 && block_size_best > warp_size && nchannels_dst == 1 && nsamples_or_ntokens == 1 &&
                !fusion.gate && !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale) {
            constexpr int rows_per_block = 8;
            const ggml_cuda_kernel_launch_params launch_params = {
                dim3((nrows + rows_per_block - 1) / rows_per_block, 1, 1), dim3(rows_per_block*warp_size, 1, 1), 0, stream};
            const float * x_bias = (const float *) fusion.x_bias;
            switch (block_size_best / warp_size) {
                case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<2>, launch_params, x, y, x_bias, (float *) dst, ncols/2, nrows, stride_row); return;
                case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<3>, launch_params, x, y, x_bias, (float *) dst, ncols/2, nrows, stride_row); return;
                case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<4>, launch_params, x, y, x_bias, (float *) dst, ncols/2, nrows, stride_row); return;
                case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<5>, launch_params, x, y, x_bias, (float *) dst, ncols/2, nrows, stride_row); return;
                case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<6>, launch_params, x, y, x_bias, (float *) dst, ncols/2, nrows, stride_row); return;
                case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<7>, launch_params, x, y, x_bias, (float *) dst, ncols/2, nrows, stride_row); return;
                case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<8>, launch_params, x, y, x_bias, (float *) dst, ncols/2, nrows, stride_row); return;
                default: break;
            }
        }
    }
#endif // !defined(GGML_USE_HIP)

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

#if defined(GGML_USE_HIP)
    // RDNA4, short F32/BF16 rows (one K iteration per thread, K <= 512) and many of them: one warp per row through
    // mul_mat_vec_f_vb (bit-identical), 4 rows per block, at most 1792 warps in flight (the grid-size stall, see
    // GGML_MMVQ_RDNA4_DECODE_GRID). gfx1201 sweep (K 192..512 x 3072..10240 rows x 1..8 tokens): -1..-69 % while
    // (block_size/warp_size) * ncols_dst <= 36, losing up to 17 % above that; fewer rows lose up to 37 %.
    // E.g. the 10240 x 320 BF16 hyper-connection up-projection of Flash-Next GSQ: 23.6 -> 14.1 us per token.
    // mul_mat_vec_f_vb reads src1 as a float pair (F32 src1 only, D105/T-33), so a BF16 src1 keeps the
    // regular mul_mat_vec_f it can actually serve -- this is a declined optimisation, not a silent path.
    if constexpr (!is_multi_token_id && std::is_same_v<T_y, float> &&
            (std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>) && std::is_same_v<type_acc, float>) {
        constexpr int vb_rpb = 4;
        constexpr int vb_max_warps = 1792;
        if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) && warp_size == 32 && ids == nullptr && !has_fusion &&
            fusion.gb_x2 == nullptr && fusion.sma_dst == nullptr &&
            niter_best == 1 && nrows >= 3072 && (block_size_best/warp_size)*ncols_dst <= 36) {
            const int64_t nblk = (nrows + vb_rpb - 1) / vb_rpb;
            const dim3 vb_nums(std::min<int64_t>(nblk, vb_max_warps/vb_rpb), nchannels_dst, nsamples_or_ntokens);
            const ggml_cuda_kernel_launch_params vb_params = {vb_nums, dim3(vb_rpb*warp_size, 1, 1), 0, stream};
            const auto vb_launch = [&](auto vb_tag) {
                constexpr int c_vb = decltype(vb_tag)::value;
                if constexpr ((c_vb/32)*ncols_dst <= 36) {
                    ggml_cuda_kernel_launch(mul_mat_vec_f_vb<T, ncols_dst, c_vb, vb_rpb>, vb_params,
                        x, y, dst, (int) (ncols/2), (int) nrows, (int) stride_row, (int) (stride_col_y/2), (int) stride_col_dst,
                        channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
                        sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst, type_dst);
                } else {
                    GGML_ABORT("fatal error");
                }
            };
            switch (block_size_best) {
                case  64: vb_launch(std::integral_constant<int,  64>{}); return;
                case  96: vb_launch(std::integral_constant<int,  96>{}); return;
                case 128: vb_launch(std::integral_constant<int, 128>{}); return;
                case 160: vb_launch(std::integral_constant<int, 160>{}); return;
                case 192: vb_launch(std::integral_constant<int, 192>{}); return;
                case 224: vb_launch(std::integral_constant<int, 224>{}); return;
                case 256: vb_launch(std::integral_constant<int, 256>{}); return;
                default: break;
            }
        }
    }
#endif // defined(GGML_USE_HIP)

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
    if (fusion.sma_dst != nullptr) {
        // one block per block_size-wide slice of the gated rows, each computing the (single) gate row
        GGML_ASSERT(nrows == 1 && nchannels_dst == 1 && nsamples_or_ntokens == 1);
        fusion_launch.sma_nblk = (int) ((fusion.sma_ne0 + block_size_best - 1) / block_size_best);
        block_nums.x = fusion_launch.sma_nblk;
    }
    // 8 padding block rows, not one: a 512-row F32 GEMV (the 512-expert router) at 513 blocks of 256 still stalls on
    // about half the launches on gfx1201 (10 vs 21 us in a standalone repro; a pad sweep: +1 and +2 are
    // shape-dependent, +8 clean).  GGML_CUDA_MMVF_STALL_PAD=1: the one-block pad; =0: no pad at this site.
    static const int mmvf_pad = [] { const char * e = getenv("GGML_CUDA_MMVF_STALL_PAD"); return e == nullptr ? 8 : (atoi(e) < 0 ? 0 : atoi(e)); }();
    if (mmvf_pad > 0 && ggml_cuda_grid_stall_pad(block_nums, block_dims, "mul_mat_vec_f", (int64_t) mmvf_pad * block_nums.y * block_nums.z)) {
        block_nums.x += mmvf_pad;   // the kernel returns for row >= nrows (sma_nblk)
    }
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id, T_y>
                (x, y, ids, fusion_launch, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, nrows, stream, type_dst);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id, T_y>
                (x, y, ids, fusion_launch, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, nrows, stream, type_dst);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id, T_y>
                (x, y, ids, fusion_launch, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, nrows, stream, type_dst);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id, T_y>
                (x, y, ids, fusion_launch, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, nrows, stream, type_dst);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id, T_y>
                (x, y, ids, fusion_launch, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, nrows, stream, type_dst);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id, T_y>
                (x, y, ids, fusion_launch, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, nrows, stream, type_dst);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id, T_y>
                (x, y, ids, fusion_launch, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, nrows, stream, type_dst);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id, T_y>
                (x, y, ids, fusion_launch, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, nrows, stream, type_dst);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T, typename type_acc, typename T_y>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream, const ggml_type type_dst) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream, type_dst);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream, type_dst);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 9:
            launch_mul_mat_vec_f_cuda<T, type_acc, 9>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 10:
            launch_mul_mat_vec_f_cuda<T, type_acc, 10>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 11:
            launch_mul_mat_vec_f_cuda<T, type_acc, 11>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 12:
            launch_mul_mat_vec_f_cuda<T, type_acc, 12>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 13:
            launch_mul_mat_vec_f_cuda<T, type_acc, 13>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 14:
            launch_mul_mat_vec_f_cuda<T, type_acc, 14>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 15:
            launch_mul_mat_vec_f_cuda<T, type_acc, 15>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 16:
            launch_mul_mat_vec_f_cuda<T, type_acc, 16>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 17:
            launch_mul_mat_vec_f_cuda<T, type_acc, 17>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 18:
            launch_mul_mat_vec_f_cuda<T, type_acc, 18>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 19:
            launch_mul_mat_vec_f_cuda<T, type_acc, 19>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 20:
            launch_mul_mat_vec_f_cuda<T, type_acc, 20>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 21:
            launch_mul_mat_vec_f_cuda<T, type_acc, 21>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 22:
            launch_mul_mat_vec_f_cuda<T, type_acc, 22>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 23:
            launch_mul_mat_vec_f_cuda<T, type_acc, 23>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 24:
            launch_mul_mat_vec_f_cuda<T, type_acc, 24>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 25:
            launch_mul_mat_vec_f_cuda<T, type_acc, 25>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 26:
            launch_mul_mat_vec_f_cuda<T, type_acc, 26>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 27:
            launch_mul_mat_vec_f_cuda<T, type_acc, 27>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 28:
            launch_mul_mat_vec_f_cuda<T, type_acc, 28>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 29:
            launch_mul_mat_vec_f_cuda<T, type_acc, 29>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 30:
            launch_mul_mat_vec_f_cuda<T, type_acc, 30>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 31:
            launch_mul_mat_vec_f_cuda<T, type_acc, 31>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        case 32:
            launch_mul_mat_vec_f_cuda<T, type_acc, 32>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream, type_dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template<typename T, typename T_y>
static void mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream, const ggml_type type_dst) {

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_UNDEFINED) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, type_dst);
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion, const ggml_cuda_mm_fusion_args_device * gb) {
    // a BF16 src1 for BF16, FP8 and (dense, plain) F32 weights
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 ||
                       (src1->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3 ||
                                                         (src0->type == GGML_TYPE_F32 && gb == nullptr))));
    // the shared-expert gate/beta arms read src1 as scalar floats; the merged gate/beta rows also take BF16
    // on BF16 weights (the same dot loop, T_y = BF16)
    GGML_ASSERT(gb == nullptr || src1->type == GGML_TYPE_F32 ||
                (src1->type == GGML_TYPE_BF16 && src0->type == GGML_TYPE_BF16));
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) src0->data % alignof(uint16_t) == 0);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // the fused GLU path gets the GLU node as dst, which carries no matmul precision, so it accumulates in F32
    const enum ggml_prec prec = fast_fp16_available(cc) && !(fusion && fusion->gate) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        // MMVF expert tables are type-pinned need_full identity-only tables: a separate gate-lane
        // remap must never reach this path.  It may only be null or point at the same ids buffer.
        GGML_ASSERT(fusion->gate_ids == nullptr || fusion->gate_ids == ids ||
                    (ids != nullptr && fusion->gate_ids->data == ids->data));
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_F8_E4M3);
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                        (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) fusion->gate->data % alignof(uint16_t) == 0);
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }
    if (gb && gb->sma_dst) {
        GGML_ASSERT(!fusion && !ids && gb->gb_x2 == nullptr && ne01 == 1);
        fusion_local.sma_x      = gb->sma_x;
        fusion_local.sma_y      = gb->sma_y;
        fusion_local.sma_dst    = gb->sma_dst;
        fusion_local.sma_ne0    = gb->sma_ne0;
        fusion_local.sma_x_s1   = gb->sma_x_s1;
        fusion_local.sma_y_s1   = gb->sma_y_s1;
        fusion_local.sma_dst_s1 = gb->sma_dst_s1;
    } else if (gb) {
        GGML_ASSERT(!fusion && !ids && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32) && gb->gb_nrows == ne01);
        fusion_local.gb_x2    = gb->gb_x2;
        fusion_local.gb_dst2  = gb->gb_dst2;
        fusion_local.gb_dt    = gb->gb_dt;
        fusion_local.gb_a     = gb->gb_a;
        fusion_local.gb_nrows = gb->gb_nrows;
        fusion_local.gb_beta_sig = gb->gb_beta_sig;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, gb && gb->gb_x2 ? 2*ne01 : ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                    ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream(), dst->type);
                break;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, gb && gb->gb_x2 ? 2*ne01 : ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream(), dst->type);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream(), dst->type);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, gb && gb->gb_x2 ? 2*ne01 : ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream(), dst->type);
                break;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, gb && gb->gb_x2 ? 2*ne01 : ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream(), dst->type);
        } break;
        case GGML_TYPE_F8_E4M3: {
            const ggml_fp8_e4m3_t * src0_d = (const ggml_fp8_e4m3_t *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03, ne3, s03, s13, s3, ids_stride, prec, ctx.stream(), dst->type);
                break;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03, s13, s3, ids_stride, prec, ctx.stream(), dst->type);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream, dst->type);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream, dst->type);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream, dst->type);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, const ggml_tensor * src1, int cc, int warp_size, int64_t ne11, bool mul_mat_id, int64_t nchannels_y) {
    const ggml_type type_src0 = src0->type;
    const ggml_type type_src1 = src1->type;
    const int64_t * src0_ne = src0->ne;
    const size_t * src0_nb = src0->nb;

    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type_src0);
    if (src0_nb[0] != ts) {
        return false;
    }

    // both sources are read two elements at a time
    if (!ggml_cuda_is_aligned(src0, 2*ts) || !ggml_cuda_is_aligned(src1, 2*ggml_type_size(type_src1))) {
        return false;
    }

    // MMVF reads a BF16 src1 for BF16, FP8 and F32 weights (F32 weights: the plain dot only)
    if (type_src1 == GGML_TYPE_BF16 && type_src0 != GGML_TYPE_BF16 && type_src0 != GGML_TYPE_F8_E4M3 && type_src0 != GGML_TYPE_F32) {
        return false;
    }

    if (mul_mat_id) {
        // FP8 experts on all GPUs, F32/F16/BF16 experts on AMD, and BF16 experts with a BF16 src1, which MMF can not read
        // (with an F32 src1 NVIDIA takes MMF where it supports the experts, otherwise the sorted fallback)
        switch (type_src0) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:
                return ne11 <= MMVF_MAX_BATCH_SIZE && (GGML_CUDA_CC_IS_AMD(cc) || type_src1 == GGML_TYPE_BF16);
            case GGML_TYPE_F8_E4M3:
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            default:
                return false;
        }
    }

    const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
    const bool src0_mmf   = src0_small && ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false);

    // MMF uses 32 rows per block, so a matrix with few rows leaves most SMs idle: with a long K, MMVF (one block per row) is faster at small batch sizes while rows x batch is small relative to the SM count
    // F32 only when src0 and src1 are 2D, because the budget does not count channels
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && src0_mmf && src0_ne[0] >= 1024 &&
            (type_src0 == GGML_TYPE_BF16 || (type_src0 == GGML_TYPE_F32 && src0_ne[2]*src0_ne[3] == 1 && nchannels_y == 1))) {
        const bool    blackwell = cc >= GGML_CUDA_CC_BLACKWELL;
        const int     nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        // F32 MMF runs as TF32 at half the BF16 MMA rate, so F32 keeps the 8-column limit below cc 12.0 too (measured on an RTX 3090 Ti)
        const int64_t max_ncols = (blackwell || type_src0 == GGML_TYPE_F32) ? MMVF_MAX_BATCH_SIZE : 5;
        const int64_t max_k     = blackwell ? 6144 : 4096;
        if (ne11 <= max_ncols && src0_ne[1]*ne11*256 <= nsm*std::min(src0_ne[0], max_k)) {
            return true;
        }
    }

    switch (type_src0) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !src0_mmf) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !src0_mmf) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F8_E4M3:
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        default:
            return false;
    }
}

// GDN gate/beta with BF16 projections (qwen4exp), decode and verify band (GGML_CUDA_FUSE_GATE_BETA_BF16=0: off); also F32
// projections (e.g. unsloth UD-IQ4_XS stores ssm_alpha/ssm_beta F32; GGML_CUDA_FUSE_GATE_BETA_F32=0: off) -- the same kernel
// with T = float, each row the plain F32 mul_mat_vec_f instantiation, the epilogue add_softplus_mul_bcast_f32's arithmetic:
//   gate = softplus(alpha_w x + dt) * a, beta = beta_w x (the sigmoid stays for the GATED_DELTA_NET fusion).
// One mul_mat_vec_f launch computes both projections (alpha rows, then beta rows) and applies the gate chain to the
// alpha rows before the store.  Each row runs the instantiation the unfused MUL_MAT would take, so both outputs are
// bit-identical.  The Q8_0 pair is ggml_cuda_gate_beta_verify_try_fuse (mmvq.cu) and the K-quant pair is the row
// concat's epilogue there (mmvq_gdn_epi_find).  Returns 7 when fused, 0 otherwise.
int ggml_cuda_gate_beta_bf16_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                      ggml_cuda_gate_beta_f32_rows * defer) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_FUSE_GATE_BETA_BF16"); return e == nullptr || atoi(e) != 0; }();
    static const bool fuse_f32 = [] { const char * e = getenv("GGML_CUDA_FUSE_GATE_BETA_F32"); return e == nullptr || atoi(e) != 0; }();
    // The pair can span two concurrent branch streams (GGML_CUDA_GRAPH_OPT=1): decline until they join.
    if (!(fuse || fuse_f32) || !ctx.stream_context().concurrent_events.empty() || i + 7 >= cgraph->n_nodes ||
            cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_op ops[8] = {
        GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE
    };
    const int out_nodes[] = { i + 5, i + 7 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 8, ops, out_nodes, 2)) {
        return 0;
    }
    ggml_tensor * alpha_w  = cgraph->nodes[i];
    ggml_tensor * alpha_v  = cgraph->nodes[i + 1];
    ggml_tensor * bias     = cgraph->nodes[i + 2];
    ggml_tensor * softplus = cgraph->nodes[i + 3];
    ggml_tensor * gate_mul = cgraph->nodes[i + 4];
    ggml_tensor * beta_w   = cgraph->nodes[i + 6];
    ggml_tensor * beta_v   = cgraph->nodes[i + 7];
    if (alpha_v->src[0] != alpha_w || softplus->src[0] != bias || cgraph->nodes[i + 5]->src[0] != gate_mul ||
            beta_v->src[0] != beta_w || alpha_w->src[1] != beta_w->src[1] ||
            ggml_get_unary_op(softplus) != GGML_UNARY_OP_SOFTPLUS) {
        return 0;
    }
    const ggml_tensor * dt    = bias->src[0] == alpha_v ? bias->src[1] : (bias->src[1] == alpha_v ? bias->src[0] : nullptr);
    const ggml_tensor * ssm_a = gate_mul->src[0] == softplus ? gate_mul->src[1] : (gate_mul->src[1] == softplus ? gate_mul->src[0] : nullptr);
    const ggml_tensor * wa = alpha_w->src[0];
    const ggml_tensor * wb = beta_w->src[0];
    const ggml_tensor * y  = alpha_w->src[1];
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int64_t nr    = wa->ne[1];
    const bool pair_ok = (fuse && wa->type == GGML_TYPE_BF16 && wb->type == GGML_TYPE_BF16) ||
                         (fuse_f32 && wa->type == GGML_TYPE_F32 && wb->type == GGML_TYPE_F32);
    if (!dt || !ssm_a || !pair_ok || y->type != GGML_TYPE_F32 ||
            wa->view_src || wb->view_src || wa->ne[0] != wb->ne[0] || nr != wb->ne[1] || !ggml_are_same_stride(wa, wb) ||
            wa->ne[2] != 1 || wa->ne[3] != 1 || y->ne[2] != 1 || y->ne[3] != 1 ||
            y->ne[1] < 1 || y->ne[1] > MMVF_MAX_BATCH_SIZE || nr >= 3072 ||
            alpha_w->type != GGML_TYPE_F32 || beta_w->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
            softplus->type != GGML_TYPE_F32 || gate_mul->type != GGML_TYPE_F32 ||
            dt->type != GGML_TYPE_F32 || ssm_a->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dt) || !ggml_is_contiguous(ssm_a) || dt->ne[0] != nr || ssm_a->ne[0] != nr ||
            ggml_nelements(dt) != nr || ggml_nelements(ssm_a) != nr ||
            !ggml_is_contiguous(alpha_w) || !ggml_is_contiguous(beta_w) || !ggml_is_contiguous(gate_mul) ||
            !ggml_are_same_shape(alpha_w, beta_w) || ggml_nelements(gate_mul) != ggml_nelements(alpha_w) ||
            gate_mul->ne[0] != nr || alpha_w->ne[0] != nr ||
            ggml_cuda_op_mul_mat_use_fwht(alpha_w) || ggml_cuda_op_mul_mat_use_fwht(beta_w) ||
            // D105/T-33: the beta arm reads src1 as scalar floats
            y->type != GGML_TYPE_F32 ||
            !ggml_cuda_should_use_mmvf(wa, y, cc, warp_size, y->ne[1], /*mul_mat_id =*/ false) ||
            !ggml_cuda_should_use_mmvf(wb, y, cc, warp_size, y->ne[1], /*mul_mat_id =*/ false)) {
        return 0;
    }
    if (defer != nullptr) {
        // the launch below for the F32 pair: mul_mat_vec_f<float, float, y->ne[1], 256, false, false, true> on a 32-wide warp
        // (the vb arm never takes a gate / beta launch), the projection's flat shape [nr, T] as dst
        const int64_t s_y = y->nb[1] / sizeof(float);
        const int64_t s_d = alpha_w->nb[1] / sizeof(float);
        if (wa->type != GGML_TYPE_F32 || warp_size != 32 || y->ne[1] > 4 || wa->ne[0] % 2 != 0 || s_y % 2 != 0 ||
                (wa->nb[1] / sizeof(float)) % 2 != 0 || ggml_cuda_mmvf_block_size(wa->ne[0], cc, warp_size) != 256) {
            return 0;
        }
        defer->x_alpha        = (const float *) wa->data;
        defer->x_beta         = (const float *) wb->data;
        defer->y              = (const float *) y->data;
        defer->dst_alpha      = (float *) gate_mul->data;
        defer->dst_beta       = (float *) beta_w->data;
        defer->dt             = (const float *) dt->data;
        defer->a              = (const float *) ssm_a->data;
        defer->nrows          = (int) nr;
        defer->ncols2         = (int) (wa->ne[0] / 2);
        defer->ncols_dst      = (int) y->ne[1];
        defer->stride_row     = (int) (wa->nb[1] / sizeof(float));
        defer->stride_col_y2  = (int) (s_y / 2);
        defer->stride_col_dst = (int) s_d;
        return 7;
    }
    ggml_cuda_mm_fusion_args_device gb{};
    gb.gb_x2    = wb->data;
    gb.gb_dst2  = (float *) beta_w->data;
    gb.gb_dt    = (const float *) dt->data;
    gb.gb_a     = (const float *) ssm_a->data;
    gb.gb_nrows = (int) nr;
    // Launch with the projection's own shape, not the gate MUL's.  The launch takes its column count from
    // dst->ne[1] and its channel count from dst->ne[2], but with more than one sequence the unfused chain's
    // shapes are [nr, n_seq_tokens, n_seqs] for the gate MUL (and for the beta store) while the projections
    // and y are flat [nr, n_tokens] / [ne10, n_tokens].  Taking the gate MUL's dst, a multi-sequence decode
    // (e.g. 2 sequences x 1 token: dst [nr, 1, 2] against y [ne10, 2], one channel) would run the beta rows
    // once per channel and write every channel from y's first n_seq_tokens columns - i.e. sequences 1..n-1
    // got sequence 0's alpha/beta gates (issue #204).  Both tensors are contiguous with the same element
    // count (checked above), so the projection's shape is the same memory, written flat.
    ggml_tensor dst_flat = *alpha_w;
    dst_flat.data = gate_mul->data;
    // GGML_CUDA_GDN_EPI_LOG=1: one line the first time each band of this fusion runs (proves the fusion fires; the
    // K-quant sibling in mmvq.cu uses the same prefix and the same decode/verify split).
    {
        static const bool on = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
        static bool       seen[2] = { false, false };
        const int         band    = y->ne[1] > 1;
        if (on && !seen[band]) {
            seen[band] = true;
            fprintf(stderr, "gdn_epi: gate_beta %s %s rows %d K %d tokens %d\n", band ? "verify" : "decode",
                    ggml_type_name(wa->type), (int) nr, (int) wa->ne[0], (int) y->ne[1]);
        }
    }
    ggml_cuda_mul_mat_vec_f(ctx, wa, y, nullptr, &dst_flat, nullptr, &gb);
    return 7;
}

// The qwen4exp shared-expert gate: MUL_MAT(w [K, 1], y) -> UNARY(sigmoid) -> MUL(ffn_shexp, .) -> ADD(moe_out, .), i.e.
// ffn_out = moe_out + ffn_shexp * sigmoid(w . y), two launches (the gate GEMV and sigmoid_mul_add_f32) -> one: the GEMV
// launch the MUL_MAT takes on its own (same instantiation, ncols_dst, block size) whose blocks each recompute the one gate
// row and apply sigmoid_mul_add_f32's arithmetic to their slice.  Bit-identical.  The gate value, the sigmoid and the
// product are only read by the next node, so none is stored; the output must not overlap what other blocks still read
// (the GEMV input y and the weight).  Decode / verify band.  GGML_CUDA_FUSE_SHEXP_GATE_SIGMOID=0: off.
int ggml_cuda_shexp_gate_sigmoid_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_FUSE_SHEXP_GATE_SIGMOID"); return e == nullptr || atoi(e) != 0; }();
    if (!fuse || i + 3 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    ggml_tensor * gate = cgraph->nodes[i];
    ggml_tensor * sig  = cgraph->nodes[i + 1];
    ggml_tensor * mul  = cgraph->nodes[i + 2];
    ggml_tensor * add  = cgraph->nodes[i + 3];
    const bool f32_chain  = sig->op == GGML_OP_UNARY && sig->src[0] == gate && ggml_cuda_sigmoid_mul_add_fusable(sig, mul, add);
    const bool bf16_chain = sig->op == GGML_OP_UNARY && sig->src[0] == gate && ggml_cuda_sigmoid_mul_add_fusable_bf16(sig, mul, add);
    if (!f32_chain && !bf16_chain) {
        return 0;
    }
    const ggml_tensor * w = gate->src[0];
    const ggml_tensor * y = gate->src[1];
    const ggml_tensor * x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * r = add->src[0] == mul ? add->src[1] : add->src[0];
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int64_t nt    = y->ne[1];
    if (w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || w->view_src || !ggml_is_contiguous(w) ||
            (w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F32) ||   // F16 may take a half accumulator here (not fused)
            ggml_cuda_mmb_supported_mm(w, y, gate) ||
            (bf16_chain ? (w->type != GGML_TYPE_F32 || y->type != GGML_TYPE_BF16) : y->type != GGML_TYPE_F32) ||
            y->ne[2] != 1 || y->ne[3] != 1 || nt < 1 || nt > MMVF_MAX_BATCH_SIZE ||
            gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) || gate->ne[0] != 1 || gate->ne[1] != nt ||
            mul->ne[1] != nt || add->ne[0] > INT_MAX ||
            ggml_cuda_op_mul_mat_use_fwht(gate) ||
            // D105/T-33: the gate/sigmoid arm reads src1 as scalar floats (y->type is F32 above)
            !ggml_cuda_should_use_mmvf(w, y, cc, warp_size, nt, /*mul_mat_id =*/ false)) {
        return 0;
    }
    // the gate, the sigmoid and the product are not stored: nothing else may read them
    const auto uses = [&](const ggml_tensor * t) {
        int n = 0;
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = cgraph->nodes[j]->src[s];
                n += src != nullptr && (src == t || src->view_src == t);
            }
        }
        return n;
    };
    if ((gate->flags & GGML_TENSOR_FLAG_OUTPUT) || (sig->flags & GGML_TENSOR_FLAG_OUTPUT) || (mul->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            uses(gate) != 1 || uses(sig) != 1 || uses(mul) != 1) {
        return 0;
    }
    const auto disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
    };
    if (!disjoint(add, y) || !disjoint(add, w)) {
        return 0;
    }
    // qwen4exp: the ADD is the block_out of a fused combine+mix, which computes it instead (hc-mix.cu)
    if (const int n_fold = ggml_cuda_hc_shexp_fold_try_fuse(ctx, cgraph, i)) {
        return n_fold;
    }
    if (bf16_chain) {
        return 0;   // without the combine+mix fold the chain's sigmoid_mul_add_bf16 handles it
    }
    ggml_cuda_mm_fusion_args_device sa{};
    sa.sma_x      = (const float *) x->data;
    sa.sma_y      = (const float *) r->data;
    sa.sma_dst    = (float *) add->data;
    sa.sma_ne0    = (int) add->ne[0];
    sa.sma_x_s1   = x->nb[1] / sizeof(float);
    sa.sma_y_s1   = r->nb[1] / sizeof(float);
    sa.sma_dst_s1 = add->nb[1] / sizeof(float);
    ggml_cuda_mul_mat_vec_f(ctx, w, y, nullptr, gate, nullptr, &sa);
    return 3;
}

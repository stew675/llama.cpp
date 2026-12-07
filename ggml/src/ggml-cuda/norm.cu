#include "q4k-strips.cuh"
#include "ggml-backend-impl.h"
#include "common-context.cuh"
#include "graph.cuh"            // ggml_cuda_stream_context (the concurrent-region guard)
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "norm.cuh"
#include "convert.cuh"
#include "mmb.cuh"
#include "mmvq.cuh"
#include "mm.cuh"
#include "mmq-few.cuh"
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <string>
#include "common-rdna-host.cuh"
#include "unary.cuh"               // ggml_cuda_op_silu_single (WIP STEP 6 bit 9 GDP tail)

// RNE f32 -> bf16, bit-identical to mmb.cu's mmb_f2bf (used to emit the HC normalized stream's
// BF16 copy from the producer so the following MMB GEMM can skip its own conversion pass).
static __device__ __forceinline__ uint16_t norm_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Explicitly rounded mul/add for the DSV4_HC_POST sum: the unfused chain stores the MUL and ADD
// separately, so the fused kernel must round each product before adding it (no FMA contraction).
#if defined(__HIP_PLATFORM_AMD__)
static __device__ __forceinline__ float norm_mul_rn(const float a, const float b) {
    float r;
    asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

static __device__ __forceinline__ float norm_add_rn(const float a, const float b) {
    float r;
    asm("v_add_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
#else
static __device__ __forceinline__ float norm_mul_rn(const float a, const float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ float norm_add_rn(const float a, const float b) { return __fadd_rn(a, b); }
#endif

template <int block_size, bool do_multiply = false, bool do_add = false>
static __global__ void __launch_bounds__(block_size, 1) norm_f32(const float * x,
                                float *       dst,
                                const int     ncols,
                                const int     nchannels,
                                const int     nsamples,
                                const int64_t stride_row,
                                const int64_t stride_channel,
                                const int64_t stride_sample,
                                const float   eps,
                                const float * mul,
                                const float * add) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                float v = (xc[col] - mean) * inv_std;
                if constexpr (do_multiply) {
                    v *= mul[col];
                }
                if constexpr (do_add) {
                    v += add[col];
                }
                dstc[col] = v;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void __launch_bounds__(block_size, 1) group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// converted copy of dst, see [TAG_CONVERT_SCRATCH]; strides in blocks
template <typename T_convert>
struct rms_norm_convert_dst {
    T_convert * data           = nullptr;
    int64_t     stride_row     = 0;
    int64_t     stride_channel = 0;
    int64_t     stride_sample  = 0;
};

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
// T_convert block_q8_1: also write dst as q8_1 rows in the MMVQ src1 layout, same bits as quantize_q8_1
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float, bool has_dst16 = false, typename T_convert = void>
static __global__ void __launch_bounds__(block_size, 1) rms_norm_f32(const T *     x,
                                    T *           dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f,
                                    uint16_t *    dst16                = nullptr,
                                    bool          store_f32            = true,
                                    const rms_norm_convert_dst<T_convert> convert = {}) {
    constexpr bool do_convert = !std::is_void_v<T_convert>;
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");
    static_assert(!do_convert || std::is_same_v<T_convert, block_q8_1>, "only q8_1 conversion is supported");
    static_assert(!do_convert || (do_vec && block_size % 8 == 0), "q8_1 output needs the vec path, 8 lanes per block");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            T       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            // MMB BF16 streams (block 08): the norm may write a bf16 copy in place of / next to the
            // f32 output (dst16 + store_f32).  Specialized via has_dst16 so the standard path
            // (dst16 == nullptr && store_f32) compiles with zero extra branch/VGPR overhead.
            [[maybe_unused]] uint16_t * dst16c = nullptr;
            if constexpr (has_dst16) {
                if (dst16 != nullptr) {
                    dst16c = dst16 + ((sample*nchannels + channel)*nrows + row)*ncols;
                }
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                [[maybe_unused]] const float4 * mul4 = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                        if constexpr (do_multiply) {
                            const float4 m = mul4[i];
                            r.x *= m.x;
                            r.y *= m.y;
                            r.z *= m.z;
                            r.w *= m.w;
                        }
                        if constexpr (do_add) {
                            const float4 a = rms_norm_load4(addc, i);
                            r.x += a.x;
                            r.y += a.y;
                            r.z += a.z;
                            r.w += a.w;
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        if constexpr (has_dst16) {
                            if (store_f32) {
                                rms_norm_store4(dstc, i, r);
                            }
                            if (dst16c != nullptr) {
                                dst16c[4*i + 0] = norm_f2bf(r.x);
                                dst16c[4*i + 1] = norm_f2bf(r.y);
                                dst16c[4*i + 2] = norm_f2bf(r.z);
                                dst16c[4*i + 3] = norm_f2bf(r.w);
                            }
                        } else {
                            rms_norm_store4(dstc, i, r);
                        }
                        if constexpr (do_convert) {
                            xs[k] = r;
                        }
                    }
                }

                if constexpr (do_convert) {
                    block_q8_1 * q8c = convert.data + sample*convert.stride_sample + channel*convert.stride_channel + row*convert.stride_row;

                    // one q8_1 block = 8 float4 on 8 consecutive lanes; ncols4 % 8 == 0, so a group agrees on i < ncols4
#pragma unroll
                    for (int k = 0; k < vpt; k++) {
                        const int  i     = tid + k*block_size;
                        const bool valid = i < ncols4;

                        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (valid) {
                            // quantize the value after the cast to T
                            v = make_float4(ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].x)), ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].y)),
                                            ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].z)), ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].w)));
                        }

                        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                        amax = warp_reduce_max<8>(amax);

                        const float d = amax / 127.0f;
                        const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
                        const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
                        const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
                        const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

                        const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

                        if (valid) {
                            block_q8_1 * b = q8c + i/8;
                            char4 qv;
                            qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                            ((char4 *) b->qs)[i % 8] = qv;
                            if (i % 8 == 0) {
                                b->ds = make_half2(d, d * sum);
                            }
                        }
                    }

                    // zero padding blocks, as quantize_q8_1 writes them
                    for (int ib = ncols/QK8_1 + tid; ib < GGML_PAD(ncols, MATRIX_ROW_PADDING)/QK8_1; ib += block_size) {
                        block_q8_1 * b = q8c + ib;
#pragma unroll
                        for (int j = 0; j < QK8_1/4; ++j) {
                            ((int *) b->qs)[j] = 0;
                        }
                        b->ds = make_half2(0.0f, 0.0f);
                    }
                }
            }
#if defined(RDNA2) || defined(RDNA3) || defined(RDNA4)
            else if constexpr (vpt > 1) {
                float tmp = 0.0f;

                // RDNA2 (default) and RDNA3/RDNA4 (WIP STEP 6 bit 7 only): this branch is compiled in the RDNA2,
                // RDNA3 and RDNA4 device passes and nowhere else.  The host dispatch takes it on RDNA2 by default
                // and on RDNA3/RDNA4 only under the WIP switch (never by accident).  ncols <= vpt*WARP_SIZE is the
                // caller's contract: the only launch that reaches here is RMS_NORM_LAUNCH(32, 4, false), and
                // rms_norm_f32_dispatch only takes it for ncols <= 128.
                //
                // Narrow form of the strided scalar reduction for ncols <= vpt*WARP_SIZE: one warp stands in
                // for the vpt warps of a (vpt*WARP_SIZE)-thread launch.  Lane `tid` owns the threads
                // tid + k*WARP_SIZE of that launch, each of which holds at most one column.  Every stand-in
                // warp is reduced with the same butterfly, and the per-warp sums are then added in the order
                // block_reduce's cross-warp butterfly adds them (the 5-step warp butterfly over lanes 0..31,
                // of which only xor 2 and xor 1 carry a non-zero term -- every higher lane holds +0), i.e.
                // (s0+s2)+(s1+s3).  The result is bit-identical to RMS_NORM_LAUNCH(128, 1, false) and
                // RMS_NORM_LAUNCH(256, 1, false) at these widths, so the default grouping
                // (ggml_cuda_rms_norm_vec() in common.cuh) is unchanged.  The lane keeps its columns in
                // registers, so the row is read once.
                // The match was checked byte-for-byte on gfx1030 (ROCm 7.14), f32 and bf16, ncols 1..128.
                // It relies on the compiler contracting `x*x` into the first butterfly add exactly as it
                // does in the wide form: writing the square as fmaf(x, x, 0.0f) changes the output bits.
                // Re-check after touching the next two loops or the compiler.
                static_assert(block_size == WARP_SIZE && vpt == 4, "narrow scalar rms_norm is one warp standing in for four");

                // one output column: v from the row's scale and the column's input, then the store(s);
                // the same expressions as the wide form's loop below
                const auto emit = [&](const int col, const float xi, const float scale) {
                    float v;
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        v = scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]);
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        v = scale * xi * mulc[mul_col];
                    } else if constexpr (do_scale) {
                        v = scale_out * (scale * xi);
                    } else {
                        v = scale * xi;
                    }
                    if constexpr (has_dst16) {
                        if (store_f32) {
                            dstc[col] = ggml_cuda_cast<T>(v);
                        }
                        if (dst16c != nullptr) {
                            dst16c[col] = norm_f2bf(v);
                        }
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(v);
                    }
                };
                float xk[4];
                float part[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int col = tid + k*WARP_SIZE;
                    xk[k]   = 0.0f;
                    part[k] = 0.0f;
                    if (col < ncols) {
                        xk[k]   = ggml_cuda_cast<float>(xc[col]);
                        part[k] = xk[k] * xk[k];
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    part[k] = warp_reduce_sum(part[k]);
                }
                tmp = (part[0] + part[2]) + (part[1] + part[3]);

                // same two statements as the wide form
                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int col = tid + k*WARP_SIZE;
                    if (col < ncols) {
                        emit(col, xk[k], scale);
                    }
                }
            }
#endif // defined(RDNA2) || defined(RDNA3) || defined(RDNA4)
            else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    float v;
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        v = scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]);
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        v = scale * xi * mulc[mul_col];
                    } else if constexpr (do_scale) {
                        v = scale_out * (scale * xi);
                    } else {
                        v = scale * xi;
                    }
                    if constexpr (has_dst16) {
                        if (store_f32) {
                            dstc[col] = ggml_cuda_cast<T>(v);
                        }
                        if (dst16c != nullptr) {
                            dst16c[col] = norm_f2bf(v);
                        }
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(v);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// Two RMS_NORM + SCALE pairs in one launch (the GDN q and k l2 norms of build_gdn_l2_norm): blocks [0, nrows) take
// (x0, dst0), blocks [nrows, 2*nrows) take (x1, dst1).  The per-row body is rms_norm_f32<block_size, false, false, true>'s
// (same reduction, same `scale_out * (scale * x)`), then the scale_f32 step `s * v + b`; for a BF16 stream the norm
// output is rounded to BF16 before the scale, as the two separate BF16 launches round it, so each output is
// bit-identical to its own pair of launches.
template <int block_size, typename T>
static __global__ void rms_norm_scale_pair_typed(const T * x0, T * dst0, const T * x1, T * dst1,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const float eps, const float scale_out) {
    ggml_cuda_pdl_lc();
    if ((int) blockIdx.x >= 2*nrows) {
        return;   // a padding block (ggml_cuda_grid_stall_pad, issue #273)
    }
    const int  pair = blockIdx.x >= nrows;
    const int  row  = blockIdx.x - pair*nrows;
    const int  tid  = threadIdx.x;
    const T * x   = pair ? x1   : x0;
    T       * dst = pair ? dst1 : dst0;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            T       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = ggml_cuda_cast<float>(xc[col]);
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float mean = tmp / ncols;
            const float scale = rsqrtf(mean + eps);

            for (int col = tid; col < ncols; col += block_size) {
                const float v  = scale * ggml_cuda_cast<float>(xc[col]);
                const T     vr = ggml_cuda_cast<T>(v);
                dstc[col] = ggml_cuda_cast<T>(scale_out * ggml_cuda_cast<float>(vr));
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

// rms_norm followed by ggml_scale (build_gdn_l2_norm: the GDN q/k l2 norm).  The norm output is
// rounded exactly as rms_norm_f32 writes it, and the scale is applied as scale_f32 does
// (s * v + b), so the result is bit-identical to the two kernels it replaces.
template <int block_size, typename T>
static __global__ void rms_norm_scale_typed(const T * x, T * dst, const int ncols, const int64_t stride_row,
        const int64_t stride_channel, const int64_t stride_sample, const float eps, const float s, const float b) {
    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample  = blockIdx.z;
    const int tid     = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = ggml_cuda_cast<float>(x[col]);
        tmp += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        const float v  = scale * ggml_cuda_cast<float>(x[col]);
        const T     vr = ggml_cuda_cast<T>(v);
        dst[col] = ggml_cuda_cast<T>(s * ggml_cuda_cast<float>(vr) + b);
    }
}

template <int block_size>
static __global__ void __launch_bounds__(block_size, 1) rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void __launch_bounds__(block_size, 1) l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// l2_norm with an optional per-column weight before it and SCALE (+ an optional MUL by a per-channel/sample factor) after it,
// with the reduction of l2_norm_f32
template <int block_size, bool has_w, bool has_f, bool has_kv = false>
static __global__ void __launch_bounds__(block_size, 1) l2_clip_f32(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias,
        const ggml_cuda_l2_clip_kv kv) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * wc   = has_w ? w + sample*w_stride_sample + channel*w_stride_channel + row*w_stride_row : nullptr;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
            const float fc = has_f ? f[sample*f_stride_sample + channel*f_stride_channel] : 1.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                const float yi = scale*(l2*xi) + bias;
                dstc[col] = has_f ? yi*fc : yi;
                if constexpr (has_kv) {
                    // channel is the token, row the head: r is the position in the token's cache row
                    const int64_t r = (int64_t) row*ncols + col;
                    // the stored value, read back: clang may contract the store's yi into an FMA and round a second use
                    // of the expression separately, and k_set_rows casts what dst holds
                    kv.k[kv.k_idx[channel]*kv.k_s1 + r] = ggml_cuda_cast<half>(*(volatile const float *) &dstc[col]);
                    kv.v[kv.v_idx[channel]*kv.v_s1 + r] = ggml_cuda_cast<half>(kv.v_src[(int64_t) channel*nrows*ncols + r]);
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <bool do_multiply = false, bool do_add = false>
static void norm_f32_cuda(const float * x,
                          float *       dst,
                          const int     ncols,
                          const int     nrows,
                          const int     nchannels,
                          const int     nsamples,
                          const int64_t stride_row,
                          const int64_t stride_channel,
                          const int64_t stride_sample,
                          const float   eps,
                          cudaStream_t  stream,
                          const float * mul = nullptr,
                          const float * add = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (do_multiply && ncols <= 2048) {
        const dim3 block_dims(256, 1, 1);
        norm_f32<256, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else if (!do_multiply && ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, do_multiply, do_add><<<blocks_num, block_dims, 0, stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        if (rdna2_plain && dst16 == nullptr && store_f32) { \
            ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add, false, T_convert>, launch_params, \
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
                mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
                add, add_stride_row, add_stride_channel, add_stride_sample, \
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out, dst16, store_f32, convert); \
        } else { \
            ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add, true, T_convert>, launch_params, \
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
                mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
                add, add_stride_row, add_stride_channel, add_stride_sample, \
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out, dst16, store_f32, convert); \
        } \
    } while (0)

// WIP STEP 6 bit 7 (LLAMA_NEMOCHONK_STEP6 & 128): allow the one-warp narrow rms_norm form on RDNA3/RDNA4
// (same reduction tree as the 256-thread scalar launch, checked bit-identical by the campaign oracles).
static bool nmx_rms_norm_narrow_step6() {
    return (ggml_cuda_nemochonk_step6_mode() & 128) != 0;
}

static bool nmx_step6_prefill_norm_census_on();
static std::atomic<long long> g_nmx_rms_narrow[GGML_CUDA_MAX_DEVICES], g_nmx_rms_small[GGML_CUDA_MAX_DEVICES];

static void nmx_rms_norm_narrow_report() {
    if (!nmx_step6_prefill_norm_census_on()) {
        return;
    }
    for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
        if (g_nmx_rms_narrow[d].load() || g_nmx_rms_small[d].load()) {
            GGML_LOG_INFO("NEMOCHONK_STEP6_RMS_NORM dev=%d narrow=%lld small_wide=%lld\n",
                d, (long long) g_nmx_rms_narrow[d].load(), (long long) g_nmx_rms_small[d].load());
        }
    }
}

static void nmx_rms_norm_narrow_account(const bool narrow, const int ncols) {
    if (ncols > 128 || !nmx_step6_prefill_norm_census_on()) {
        return;
    }
    const int dev = ggml_cuda_get_device();
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    static const bool armed = [] { atexit(nmx_rms_norm_narrow_report); return true; }();
    (void) armed;
    if (narrow) {
        g_nmx_rms_narrow[dev].fetch_add(1, std::memory_order_relaxed);
    } else {
        g_nmx_rms_small[dev].fetch_add(1, std::memory_order_relaxed);
    }
}

// returns false (and launches nothing) only with T_convert when the row does not take the vec path
template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, typename T_convert = void, typename T>
static bool rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   T * dst,       const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f,
        uint16_t * dst16 = nullptr, const bool store_f32 = true,
        const rms_norm_convert_dst<T_convert> convert = {}) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    const T     * x   = (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // RDNA2 only (r334, PR #338 -> folded into block 08): the kernel specialization without the dst16
    // branch, and the one-warp launch for ncols <= 128.  Every other arch takes exactly the launches it
    // took before -- the narrow kernel branch is compiled only in the RDNA2/RDNA3/RDNA4 device passes, and
    // this flag is once per launch (the same device query the FA launchers make).  gfx1030 is the arch the
    // narrow form was byte-compared on; RDNA3/RDNA4 reach it only under the WIP STEP 6 bit 7 switch, which
    // the NemoChonk campaign verified bit-identical (0.000000 logits / same text / KLD pass).
    const int cc_narrow = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool rdna2_plain = GGML_CUDA_CC_IS_RDNA2(cc_narrow);
    const bool nmx_narrow = !rdna2_plain && nmx_rms_norm_narrow_step6() &&
        (GGML_CUDA_CC_IS_RDNA3(cc_narrow) || GGML_CUDA_CC_IS_RDNA4(cc_narrow));

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here.
    // `vec` is the float4 grouping ggml-org/llama.cpp#29720 introduced; it is opt-in (issue #229) so that the
    // delivery's default reduction stays the one every MTP number and every fused norm kernel is built on --
    // see ggml_cuda_rms_norm_vec() in common.cuh.  The alignment test is upstream's type-aware one (4*sizeof(T)),
    // so a BF16 destination only needs 8-byte alignment.
    bool vec = ggml_cuda_rms_norm_vec() && ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(T))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }

    const int n4 = ncols / 4;
    if constexpr (!std::is_void_v<T_convert>) {
        if (!vec || ncols % QK8_1 != 0 || n4 > 4096) {
            return false;
        }
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            RMS_NORM_LAUNCH(1024, 1, true);
        } else {
            RMS_NORM_LAUNCH(1024, 4, true);
        }
        return true;
    } else if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            if constexpr (std::is_same_v<T, nv_bfloat16>) {
                // an SM with 1536 threads holds only one 1024-thread block, too few BF16 loads in flight
                RMS_NORM_LAUNCH(512,  2, true);
            } else {
                RMS_NORM_LAUNCH(1024, 1, true);
            }
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if ((rdna2_plain || nmx_narrow) && ncols <= 128) {
        // one warp per row, same reduction tree as the 128- and 256-thread launches (see the kernel);
        // GGML_CUDA_RMS_NORM_NARROW=0 is the A/B switch back to the 128-thread launch
        static const bool narrow = [] {
            const char * e = getenv("GGML_CUDA_RMS_NORM_NARROW");
            return e == nullptr || atoi(e) != 0;
        }();
        if (narrow) {
            nmx_rms_norm_narrow_account(true, ncols);
            RMS_NORM_LAUNCH(32,   4, false);
        } else {
            nmx_rms_norm_narrow_account(false, ncols);
            RMS_NORM_LAUNCH(128,  1, false);
        }
    } else if (ncols < 1024) {
        nmx_rms_norm_narrow_account(false, ncols);
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
    return true;
}
#undef RMS_NORM_LAUNCH

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f, uint16_t * dst16 = nullptr, const bool store_f32 = true) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out, dst16, store_f32);
}

// with convert.data set: launches only if the q8_1 rows can be written too, returns whether it launched
template <typename T>
static bool rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream,
                                  uint16_t *     dst16 = nullptr,
                                  bool           store_f32 = true,
                                  const rms_norm_convert_dst<block_q8_1> & convert = {}) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        GGML_ASSERT(convert.data == nullptr);
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream, 1.0f, dst16, store_f32);
        return true;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (convert.data != nullptr) {
        GGML_ASSERT(add_t == nullptr);
        return rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false, float, block_q8_1>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream, 1.0f, dst16, store_f32, convert);
    }

    if (add_t == nullptr) {
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream, 1.0f, dst16, store_f32);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream, 1.0f, dst16, store_f32);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream, 1.0f, dst16, store_f32);
        }
    }
    return true;
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

// Fused pair of L2 norms over two views of the same tensor (e.g. the SSM
// conv output q/k slices). Grid: (2*nrows, nchannels, nsamples). The second
// half of gridDim.x operates on the second input.
template <int block_size>
static __global__ void l2_norm_pair_f32(
        const float * x0, const float * x1, float * dst0, float * dst1,
        const int ncols, const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const float eps) {
    const int nrows = gridDim.x / 2;
    const int nchannels = gridDim.y;
    const bool second = blockIdx.x >= nrows;
    const int row = second ? blockIdx.x - nrows : blockIdx.x;
    const int channel = blockIdx.y;
    const int sample = blockIdx.z;
    const int tid = threadIdx.x;

    const float * x = (second ? x1 : x0) + sample*stride_sample + channel*stride_channel + row*stride_row;
    float * dst = (second ? dst1 : dst0) + ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float scale = rsqrtf(fmaxf(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * x[col];
    }
}

static void l2_norm_pair_f32_cuda(
        const float * x0, float * dst0, const float * x1, float * dst1,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const float eps, cudaStream_t stream) {
    const dim3 blocks_num(2*nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_pair_f32<WARP_SIZE>, launch_params, x0, x1, dst0, dst1, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_pair_f32<1024>, launch_params, x0, x1, dst0, dst1, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

template <bool has_w, bool has_f>
static void l2_clip_f32_cuda(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias, ggml_cuda_l2_clip_kv{});
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), stream);
        ggml_cuda_kernel_launch(l2_clip_f32<1024, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias, ggml_cuda_l2_clip_kv{});
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float       * d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);

    cudaStream_t stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_cuda<true,  true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_cuda<true,  false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_cuda<false, true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_cuda<false, false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

void ggml_cuda_op_l2_clip_kv(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, ggml_tensor * dst, const ggml_cuda_l2_clip_kv & kv) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst) && x->ne[3] == 1);

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    // the same launch as l2_clip_f32_cuda<false, false>, with the cache rows
    GGML_ASSERT(ne02 <= UINT16_MAX);
    const dim3 blocks_num(ne01, ne02, 1);
    const float * x_d = (const float *) x->data;
    float       * d_d = (float *) dst->data;
    if (ne00 < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, false, false, true>, params, x_d, (const float *) nullptr, (const float *) nullptr, d_d,
                (int) ne00, (int) ne02, 1, (int64_t) (nb01/sizeof(float)), (int64_t) (nb02/sizeof(float)), (int64_t) (nb03/sizeof(float)),
                (int64_t) 0, (int64_t) 0, (int64_t) 0, (int64_t) 0, (int64_t) 0, eps, s, b, kv);
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), ctx.stream());
        ggml_cuda_kernel_launch(l2_clip_f32<1024, false, false, true>, params, x_d, (const float *) nullptr, (const float *) nullptr, d_d,
                (int) ne00, (int) ne02, 1, (int64_t) (nb01/sizeof(float)), (int64_t) (nb02/sizeof(float)), (int64_t) (nb03/sizeof(float)),
                (int64_t) 0, (int64_t) 0, (int64_t) 0, (int64_t) 0, (int64_t) 0, eps, s, b, kv);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) (add ? add : mul ? mul : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (mul) {
        const ggml_tensor * weight   = mul->src[0] == dst ? mul->src[1] : mul->src[0];
        const float *       weight_d = (const float *) weight->data;
        if (add) {
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            norm_f32_cuda<true, true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d,
                                      (const float *) bias->data);
        } else {
            norm_f32_cuda<true, false>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d);
        }
    } else {
        norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    }
}

void ggml_cuda_op_l2_norm_pair(ggml_backend_cuda_context & ctx,
                               const ggml_tensor * src0_0, ggml_tensor * dst0,
                               const ggml_tensor * src0_1, ggml_tensor * dst1,
                               const float eps) {
    GGML_ASSERT(src0_0->type == GGML_TYPE_F32 && src0_1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst0->type == GGML_TYPE_F32 &&  dst1->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(src0_0, src0_1));

    const float * x0_d = (const float *) src0_0->data;
    const float * x1_d = (const float *) src0_1->data;
    float * dst0_d = (float *) dst0->data;
    float * dst1_d = (float *) dst1->data;
    cudaStream_t stream = ctx.stream();

    const int64_t s01 = src0_0->nb[1] / ggml_type_size(src0_0->type);
    const int64_t s02 = src0_0->nb[2] / ggml_type_size(src0_0->type);
    const int64_t s03 = src0_0->nb[3] / ggml_type_size(src0_0->type);

    l2_norm_pair_f32_cuda(x0_d, dst0_d, x1_d, dst1_d,
                          src0_0->ne[0], src0_0->ne[1], src0_0->ne[2], src0_0->ne[3],
                          s01, s02, s03, eps, stream);
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

// rms norm (with optional per-element weight) that also quantizes the output
// row to Q8_1 blocks for the mmvq quantize cache. Warp 0 quantizes the row
// after the norm; the blocks are packed with the padded row pitch
// (ncols_padded / QK8_1).  has_add: x is first computed as xa + xb (the residual ADD in front of
// the norm, one IEEE add as in k_bin_bcast) and written out, then normalized; y may then be null
// (quantize cache already filled).
template <int block_size, bool has_add = false>
static __global__ void rms_norm_q8_1_f32(
        const float * x, float * dst, block_q8_1 * y, const float * mul,
        const int ncols, const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t mul_stride_row, const int ncols_padded, const float eps,
        const float * xa, const float * xb) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;
    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;
    y   += ((sample*nchannels + channel)*nrows + row)*(ncols_padded/QK8_1);
    if (mul != nullptr) {
        mul += row*mul_stride_row;
    }

    float tmp = 0.0f;
    if constexpr (has_add) {
        // contiguous rows: xa, xb and the sum x share the row offset
        const int64_t off = sample*stride_sample + channel*stride_channel + row*stride_row;
        float * xs = (float *) x;
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = xa[off + col] + xb[off + col];
            xs[col] = xi;
            tmp += xi * xi;
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = x[col];
            tmp += xi * xi;
        }
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    // Each thread quantizes exactly the columns it normalizes, so the scaled value is quantized from
    // a register (no dst reload or barrier).  Warp w covers the 32-element block at col = tid +
    // k*block_size, so all warps work in parallel and the warp reductions overlap.  The reduction
    // matches the standalone quantize kernel bit for bit.
    // has_add with y == nullptr: the quantize cache is already filled, only dst is written.
    const bool quantize = !has_add || y != nullptr;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = mul == nullptr ? scale * x[col] : scale * x[col] * mul[col];
        dst[col] = xi;
        if (!quantize) {
            continue;
        }
        const int ib = col / QK8_1;
        const int lane = col % QK8_1;
        float amax = fabsf(xi);
        amax = warp_reduce_max(amax);
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        const int sum = warp_reduce_sum<32, true>((int) q);
        y[ib].qs[lane] = q;
        if (lane == 0) {
            y[ib].ds = make_half2(d, d * sum);
        }
    }
}

// NemoChonk hyper-connection read folded into rms_norm_q8_1_f32 (ggml_cuda_hc_read_norm_q8_1_try_fuse): x is the tiny-K
// read c[n] = sum_k w[k] * s[n*s11 + k] (mul_mat_tiny_k_f32<3> with M = 1: an fmaf chain from +0 over ascending k),
// written out as the read's F32 output, then rms_norm_q8_1_f32<block_size, false> line for line (x read back from c).
// One block per token row; the norm weight is one row.
template <int block_size>
static __global__ void hc_read_rms_norm_q8_1_f32(
        const float * w, const float * s, const int64_t s11, float * c,
        float * dst, block_q8_1 * y, const float * mul,
        const int ncols, const int ncols_padded, const float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const int64_t n0 = (int64_t) row*ncols;
    c   += n0;
    dst += n0;
    y   += (int64_t) row*(ncols_padded/QK8_1);

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const int64_t n = n0 + col;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            acc = fmaf(w[k], s[n*s11 + k], acc);
        }
        c[col] = acc;
        const float xi = acc;
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = scale * c[col] * mul[col];
        dst[col] = xi;
        const int ib = col / QK8_1;
        const int lane = col % QK8_1;
        float amax = fabsf(xi);
        amax = warp_reduce_max(amax);
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        const int sum = warp_reduce_sum<32, true>((int) q);
        y[ib].qs[lane] = q;
        if (lane == 0) {
            y[ib].ds = make_half2(d, d * sum);
        }
    }
}

// The hyper-connection write (hc_write_f32<3>, mm.cu) in front of the read, in the same kernel: per column the new streams
// out[n, m] = B[m] + A[m] (the write's expression and ADD operand order) are written and kept in registers, the read is the
// same fmaf chain over them as above, and the rest is hc_read_rms_norm_q8_1_f32 line for line.  Every input is disjoint from
// every output (checked by the caller), so a column's values never depend on another thread or block.
template <int block_size>
static __global__ void hc_write_read_rms_norm_q8_1_f32(
        const float * __restrict__ ww, const int64_t sw, const float * __restrict__ u, const int64_t su,
        const float * __restrict__ mix, const int64_t smix, const float * __restrict__ so_old, const int64_t ss,
        float * __restrict__ out, const bool b_first,
        const float * __restrict__ w, float * c,
        float * dst, block_q8_1 * y, const float * mul,
        const int ncols, const int ncols_padded, const float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const int64_t n0 = (int64_t) row*ncols;
    c   += n0;
    dst += n0;
    y   += (int64_t) row*(ncols_padded/QK8_1);

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const int64_t n = n0 + col;
        float sk[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            sk[k] = so_old[n*ss + k];
        }
        const float un = u[n*su];
        float o[3];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            const float b = fmaf(ww[m*sw], un, 0.0f);
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                a = fmaf(mix[m*smix + k], sk[k], a);
            }
            o[m] = b_first ? __fadd_rn(b, a) : __fadd_rn(a, b);
            out[n*3 + m] = o[m];
        }
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            acc = fmaf(w[k], o[k], acc);
        }
        c[col] = acc;
        const float xi = acc;
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = scale * c[col] * mul[col];
        dst[col] = xi;
        const int ib = col / QK8_1;
        const int lane = col % QK8_1;
        float amax = fabsf(xi);
        amax = warp_reduce_max(amax);
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        const int sum = warp_reduce_sum<32, true>((int) q);
        y[ib].qs[lane] = q;
        if (lane == 0) {
            y[ib].ds = make_half2(d, d * sum);
        }
    }
}

static void rms_norm_q8_1_cuda(
        const float * x, float * dst, block_q8_1 * y, const float * mul,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t mul_stride_row, const int ncols_padded, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_q8_1_f32<256>, launch_params, x, dst, y, mul, ncols, stride_row, stride_channel, stride_sample, mul_stride_row, ncols_padded, eps, (const float *) nullptr, (const float *) nullptr);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_q8_1_f32<1024>, launch_params, x, dst, y, mul, ncols, stride_row, stride_channel, stride_sample, mul_stride_row, ncols_padded, eps, (const float *) nullptr, (const float *) nullptr);
    }
}

// Verify-band Q8_1 norm fusions: the fused kernel writes an output while reading the ADD operands /
// norm input, so an output range may only be disjoint from, or an exact alias of (same data, shape,
// type and contiguous layout), a source it reads.  A partial overlap races another thread block's
// read: the kernel has no cross-block barrier, and the allocator's last-use rule is computed on the
// UNFUSED graph (the MUL output may reuse a slice of an input the fused kernel still reads).  The
// graph-optimize pass also registers alloc deps for these fusions (the contract); this check is the
// net for a caller that runs the graph without the scheduler.
static bool norm_q8_1_ranges_ok(const ggml_tensor * dst, const ggml_tensor * src) {
    if (dst == nullptr || src == nullptr) {
        return true;
    }
    if (dst->data == nullptr || src->data == nullptr || dst->buffer == nullptr || src->buffer == nullptr) {
        return false;
    }
    const char * d0 = (const char *) dst->data;
    const char * s0 = (const char *) src->data;
    const char * d1 = d0 + ggml_backend_buft_get_alloc_size(dst->buffer->buft, dst);
    const char * s1 = s0 + ggml_backend_buft_get_alloc_size(src->buffer->buft, src);
    if (!(d0 < s1 && s0 < d1)) {
        return true;
    }
    return dst->data == src->data && dst->type == src->type && ggml_are_same_shape(dst, src) &&
           ggml_is_contiguous(dst) && ggml_is_contiguous(src);
}

// Residual ADD + rms_norm + weight mul + Q8_1 quantize (the verify band, where the ADD is not
// folded into the preceding mmvq epilogue as it is for one token).  Writes the ADD output, the MUL
// output and the Q8_1 cache; the values are those of the unfused k_bin_bcast + rms_norm_q8_1 pair.
bool ggml_cuda_op_add_rms_norm_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * add_node, ggml_tensor * norm_node, const ggml_tensor * mul_node) {
    const ggml_tensor * a = add_node->src[0];
    const ggml_tensor * b = add_node->src[1];
    const ggml_tensor * dst = mul_node;
    const ggml_tensor * weight = mul_node->src[1];
    if (norm_node->src[0] != add_node || a == nullptr || b == nullptr ||
            a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || add_node->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(a, add_node) || !ggml_are_same_shape(b, add_node) ||
            !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(add_node) || !ggml_is_contiguous(dst) ||
            add_node->ne[2] != 1 || add_node->ne[3] != 1 || add_node->ne[0] % QK8_1 != 0 || dst->ne[0] != add_node->ne[0] ||
            !(weight->ne[1] == 1 && ggml_nelements(weight) == dst->ne[0])) {
        return false;
    }
    if (!norm_q8_1_ranges_ok(add_node, a) || !norm_q8_1_ranges_ok(add_node, b) ||
            !norm_q8_1_ranges_ok(dst, a) || !norm_q8_1_ranges_ok(dst, b) ||
            !norm_q8_1_ranges_ok(dst, add_node) || !norm_q8_1_ranges_ok(add_node, weight) ||
            !norm_q8_1_ranges_ok(dst, weight)) {
        return false;
    }

    float eps;
    memcpy(&eps, norm_node->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int ncols = dst->ne[0];
    const int64_t s01 = add_node->nb[1] / sizeof(float);
    const int64_t ne10_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const size_t q8_1_size = dst->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    bool found = false;
    void * q8_1 = ctx.q8_1_cache_get(dst, ctx.curr_stream_no, q8_1_size,
                                      ncols, dst->ne[1], dst->ne[2], dst->ne[3],
                                      dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float), dst->nb[3]/sizeof(float), found);
    const dim3 blocks_num(dst->ne[1], 1, 1);
    const auto launch = [&](auto bs_c) {
        constexpr int BS = decltype(bs_c)::value;
        const dim3 block_dims(BS, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, BS > WARP_SIZE ? 32 * sizeof(float) : 0, ctx.stream()};
        ggml_cuda_kernel_launch(rms_norm_q8_1_f32<BS, true>, launch_params, (const float *) add_node->data, (float *) dst->data,
            found ? nullptr : (block_q8_1 *) q8_1, (const float *) weight->data, ncols, s01, (int64_t) 0, (int64_t) 0,
            (int64_t) 0, (int) ne10_padded, eps, (const float *) a->data, (const float *) b->data);
    };
    if (ncols < 1024) {
        launch(std::integral_constant<int, 256>{});
    } else {
        launch(std::integral_constant<int, 1024>{});
    }
    return true;
}

// Fused rms_norm + weight mul + Q8_1 quantize. norm_node is the rms_norm, the
// following MUL node scales it by the norm weight; the fused kernel writes the
// MUL output (F32) and quantizes it into the mmvq cache so the matmuls over it
// skip their own quantize kernel.
void ggml_cuda_op_rms_norm_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * norm_node, const ggml_tensor * mul_node) {
    const ggml_tensor * src0 = norm_node->src[0];
    const ggml_tensor * dst  = mul_node;
    const ggml_tensor * weight = mul_node->src[1];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    const float * mul_d = (const float *) weight->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    float eps;
    memcpy(&eps, norm_node->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int ncols = dst->ne[0];
    GGML_ASSERT(ncols % QK8_1 == 0);
    GGML_ASSERT(src0->ne[0] == ncols);

    const int64_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const int64_t s03 = src0->nb[3] / ggml_type_size(src0->type);
    // The norm weight is one row broadcast over the tokens (the kernel offsets it by row * stride):
    // stride 0 for a single-row weight, so verify batches (rows 1..7) read row 0 like decode does.
    GGML_ASSERT(weight->ne[1] == 1 || weight->ne[1] == dst->ne[1]);
    const int64_t mul_s01 = weight->ne[1] == 1 ? 0 : weight->nb[1] / ggml_type_size(weight->type);

    // Fill the mmvq quantize cache for the norm output so the following
    // matmuls skip their own quantize kernel. The key must match the mmvq
    // launcher's (view root of src1, stream, ne, strides).
    const int64_t ne10_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const size_t q8_1_size = dst->ne[3]*dst->ne[2] * dst->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    bool found = false;
    void * q8_1 = ctx.q8_1_cache_get(dst, ctx.curr_stream_no, q8_1_size,
                                      ncols, dst->ne[1], dst->ne[2], dst->ne[3],
                                      dst->nb[1]/ggml_type_size(dst->type),
                                      dst->nb[2]/ggml_type_size(dst->type),
                                      dst->nb[3]/ggml_type_size(dst->type), found);

    if (found) {
        // another node already quantized this tensor; run the plain norm+mul
        rms_norm_mul_f32_cuda(src0, weight, nullptr, dst_d,
                              ncols, dst->ne[1], dst->ne[2], dst->ne[3],
                              s01, s02, s03,
                              mul_s01, weight->nb[2]/ggml_type_size(weight->type), weight->nb[3]/ggml_type_size(weight->type),
                              weight->ne[0], weight->ne[1], weight->ne[2], weight->ne[3],
                              0, 0, 0, 0, 0, 0, 0, eps, stream);
        return;
    }

    rms_norm_q8_1_cuda(src0_d, dst_d, (block_q8_1 *) q8_1, mul_d,
                       ncols, dst->ne[1], dst->ne[2], dst->ne[3], s01, s02, s03, mul_s01, ne10_padded, eps, stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    });
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(scale_tensor->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));
    float bias;
    memcpy(&bias, (const float *) scale_tensor->op_params + 1, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (src0->type == GGML_TYPE_F32) {
        rms_norm_f32_cuda<true>(src0, (float *) scale_tensor->data, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
        return;
    }
    const nv_bfloat16 * x_d = (const nv_bfloat16 *) src0->data;
    nv_bfloat16 * dst_d = (nv_bfloat16 *) scale_tensor->data;
    const dim3 blocks_num((unsigned) ne01, (unsigned) MIN(ne02, (int64_t) UINT16_MAX), (unsigned) MIN(ne03, (int64_t) UINT16_MAX));
    if (ne00 < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, 32*sizeof(float), stream};
        ggml_cuda_kernel_launch(rms_norm_scale_typed<256, nv_bfloat16>, launch_params,
            x_d, dst_d, ne00, s01, s02, s03, eps, scale, bias);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, 32*sizeof(float), stream};
        ggml_cuda_kernel_launch(rms_norm_scale_typed<1024, nv_bfloat16>, launch_params,
            x_d, dst_d, ne00, s01, s02, s03, eps, scale, bias);
    }
}

void ggml_cuda_op_rms_norm_scale_pair_fused(ggml_backend_cuda_context & ctx, ggml_tensor * norm0, ggml_tensor * scale0,
        ggml_tensor * norm1, ggml_tensor * scale1) {
    const ggml_tensor * x0 = norm0->src[0];
    const ggml_tensor * x1 = norm1->src[0];
    GGML_ASSERT(x0->type == x1->type && (x0->type == GGML_TYPE_F32 || x0->type == GGML_TYPE_BF16));
    GGML_ASSERT(scale0->type == x0->type && scale1->type == x0->type);

    float eps;
    memcpy(&eps, norm0->op_params, sizeof(float));
    float scale;
    memcpy(&scale, (const float *) scale0->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(x0->type);
    GGML_ASSERT(x0->nb[0] == ts0);
    const int64_t s01 = x0->nb[1] / ts0;
    const int64_t s02 = x0->nb[2] / ts0;
    const int64_t s03 = x0->nb[3] / ts0;
    const int ncols = (int) x0->ne[0], nrows = (int) x0->ne[1], nchannels = (int) x0->ne[2], nsamples = (int) x0->ne[3];
    GGML_ASSERT(ncols < 1024);

    dim3 blocks_num(2*nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    const dim3 block_dims(256, 1, 1);
    if (ggml_cuda_grid_stall_pad(blocks_num, block_dims, "rms_norm_scale_pair")) {
        // issue #273: at 8 tokens in the batch this grid is 2*nrows*nchannels = 256 blocks on a 16-layer GDN model,
        // i.e. 65536 work-items, which pays the gfx1201 dispatch stall.  The kernel returns past 2*nrows.
        blocks_num.x++;
    }
    const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, 32 * sizeof(float), ctx.stream()};
    const auto launch = [&](auto * type_tag) {
        using T = std::remove_pointer_t<decltype(type_tag)>;
        ggml_cuda_kernel_launch(rms_norm_scale_pair_typed<256, T>, launch_params,
            (const T *) x0->data, (T *) scale0->data, (const T *) x1->data, (T *) scale1->data,
            ncols, nrows, nchannels, nsamples, s01, s02, s03, eps, scale);
    };
    if (x0->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) nullptr);
    } else {
        launch((float *) nullptr);
    }
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    // HC16: when this norm+mul output is marked as an MMB GEMM activation, also emit the BF16 copy
    // the GEMM will read, so it skips its own mmb_cvt pass.  The BF16 value is RNE-rounded exactly
    // as mmb_cvt_f32_bf16 would, so the GEMM's arithmetic (and the whole output) is bit-identical.
    uint16_t * dst16 = nullptr;
    bool store_f32 = true;
    if (ggml_cuda_mmb_is_bf16_only(mul_tensor)) {
        // every consumer reads the BF16 copy -> the F32 output is dead
        dst16 = ggml_cuda_mmb_reserve_auto(ctx, mul_tensor, (size_t) ggml_nelements(mul_tensor));
        store_f32 = false;
    } else if (ggml_cuda_mmb_wants_bf16_copy(mul_tensor)) {
        dst16 = ggml_cuda_mmb_reserve_auto(ctx, mul_tensor, (size_t) ggml_nelements(mul_tensor));
    }

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    // [TAG_CONVERT_SCRATCH] also write the q8_1 rows for the matmuls linked by graph_optimize
    ggml_tensor * scratch = ggml_cuda_convert_scratch(mul_tensor);
    if (scratch != nullptr && ctx.curr_stream_no == 0) {
        const int64_t nrows = ne01*ne02*ne03;

        rms_norm_convert_dst<block_q8_1> convert;
        convert.data           = (block_q8_1 *) scratch->data;
        convert.stride_row     = GGML_PAD(ne00, MATRIX_ROW_PADDING)/QK8_1;
        convert.stride_channel = convert.stride_row*ne01;
        convert.stride_sample  = convert.stride_channel*ne02;

        if (nrows*convert.stride_row*(int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(scratch) &&
                ggml_is_contiguous(mul_tensor) && ggml_are_same_shape(mul_tensor, rms_norm_src)) {
            bool written = false;
            rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
                written = rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                                      ne00, ne01, ne02, ne03,
                                      /*s00*/ s01, s02, s03,
                                      /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                                      mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                                      /*add_s00*/ 0, 0, 0,
                                      0, 0, 0, 0,
                                      eps, stream, dst16, store_f32, convert);
            });
            if (written) {
                ctx.convert_scratch_set(scratch, nrows, GGML_TYPE_Q8_1);
                return;
            }
        }
    }

    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream, dst16, store_f32);
    });
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_launch_typed(add_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

// Verify band: the residual ADD in front of a narrow-band RMS_NORM whose product feeds an mmvq
// matmul is folded into the norm kernel.  GGML_CUDA_FUSE_ADD_RMS_Q8=0 turns it off.
int ggml_cuda_add_rms_q8_1_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse_add_rms_q8 = [] { const char * e = getenv("GGML_CUDA_FUSE_ADD_RMS_Q8"); return e == nullptr || atoi(e) != 0; }();
    ggml_tensor * node = cgraph->nodes[i];
    if (!fuse_add_rms_q8 || node->op != GGML_OP_ADD || i + 2 >= cgraph->n_nodes ||
            node->ne[1] > MMVQ_MAX_BATCH_SIZE ||
            cgraph->nodes[i + 1]->op != GGML_OP_RMS_NORM || cgraph->nodes[i + 1]->src[0] != node ||
            cgraph->nodes[i + 2]->op != GGML_OP_MUL || cgraph->nodes[i + 2]->src[0] != cgraph->nodes[i + 1]) {
        return 0;
    }
    ggml_tensor * norm = cgraph->nodes[i + 1];
    const ggml_tensor * mul = cgraph->nodes[i + 2];
    const int scan_end = std::min(cgraph->n_nodes, i + 33);
    for (int j = i + 3; j < scan_end; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        const ggml_tensor * n_src1 = n->src[1];
        while (n_src1 != nullptr && n_src1->view_src != nullptr) {
            n_src1 = n_src1->view_src;
        }
        if (!(n->src[0] == mul || n_src1 == mul)) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT && (ggml_cuda_should_fuse_mul_mat_vec_q(n, true) || ggml_cuda_q4k_strips_reads_q8_1(n)) &&
                ggml_cuda_op_add_rms_norm_q8_1(ctx, node, norm, mul)) {
            return 2;
        }
        break;
    }
    return 0;
}

// RMS_NORM at node i is one of the two FFN input norms that graph_optimize moved behind gemma4's router norm
// (ggml-cuda.cu, the norm hub reorder): RMS_NORM(h) SCALE MUL [RMS_NORM(h) MUL] then this one, h = its input.
static bool norm_hub_moved_pair(const ggml_cgraph * cgraph, int i) {
    ggml_tensor * const * n = cgraph->nodes;
    const ggml_tensor * h = n[i]->src[0];
    const auto router_end_at = [&](int k) {   // n[k] is the router MUL
        return k >= 2 && n[k]->op == GGML_OP_MUL && n[k - 1]->op == GGML_OP_SCALE && n[k - 2]->op == GGML_OP_RMS_NORM &&
               n[k - 2]->src[0] == h && n[k - 1]->src[0] == n[k - 2];
    };
    if (!ggml_cuda_norm_hub_on() || h == nullptr || h->op != GGML_OP_ADD) {
        return false;
    }
    return router_end_at(i - 1) ||
           (i >= 2 && n[i - 2]->op == GGML_OP_RMS_NORM && n[i - 2]->src[0] == h && n[i - 1]->op == GGML_OP_MUL &&
            n[i - 1]->src[0] == n[i - 2] && router_end_at(i - 3));
}

// RMS_NORM, MUL at node i with a quantized-GEMV consumer within `window` nodes (the condition of
// ggml_cuda_norm_q8_1_try_fuse; 32, or GGML_CUDA_NORM_HUB_WINDOW for a pair the norm hub reorder moved)
static bool norm_q8_1_match(const ggml_cgraph * cgraph, int i, int window = 32) {
    static const bool disable_norm_q8_1 = [] { const char * e = getenv("GGML_CUDA_DISABLE_NORM_Q8_1"); return e != nullptr && std::atoi(e); }();
    const ggml_tensor * node = cgraph->nodes[i];
    if (disable_norm_q8_1 || node->op != GGML_OP_RMS_NORM || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    // the reorder moved this pair only if all its consumers sat within the 32 nodes behind its old place, so the
    // wider window sees the same consumers (and gives the same answer) as before the move
    if (norm_hub_moved_pair(cgraph, i)) {
        window = GGML_CUDA_NORM_HUB_WINDOW;
    }
    if (node->type != GGML_TYPE_F32) {
        return false;   // the norm -> Q8_1 producer fusion is F32-only (the BF16 norm has its own path)
    }
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    if (mul->op != GGML_OP_MUL || mul->src[0] != node || mul->type != GGML_TYPE_F32) {
        return 0;
    }
    const int scan_end = std::min(cgraph->n_nodes, i + window);
    for (int j = i + 2; j < scan_end; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        const ggml_tensor * n_src1 = n->src[1];
        while (n_src1 != nullptr && n_src1->view_src != nullptr) {
            n_src1 = n_src1->view_src;
        }
        const bool consumes_mul = n->src[0] == mul || n_src1 == mul;
        if (!consumes_mul) {
            continue;
        }
        const bool mmid_single = n->op != GGML_OP_MUL_MAT_ID || n->ne[2] == 1;
        if ((n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) &&
                node->ne[0] % QK8_1 == 0 &&
                (ggml_cuda_should_fuse_mul_mat_vec_q(n, true) || ggml_cuda_q4k_strips_reads_q8_1(n)) &&
                mmid_single) {
            return true;
        }
    }
    return false;
}

// rms_norm + norm-weight MUL whose output feeds an mmvq matmul: fold the Q8_1 quantize into the norm
// kernel and pre-fill the matmul quantize cache.  GGML_CUDA_DISABLE_NORM_Q8_1=1 turns it off.
int ggml_cuda_norm_q8_1_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!norm_q8_1_match(cgraph, i)) {
        return 0;
    }
    ggml_tensor *       norm = cgraph->nodes[i];
    const ggml_tensor * mul  = cgraph->nodes[i + 1];
    if (!norm_q8_1_ranges_ok(mul, norm->src[0]) || !norm_q8_1_ranges_ok(mul, mul->src[1])) {
        return 0;
    }
    ggml_cuda_op_rms_norm_q8_1(ctx, norm, mul);
    return 1;
}

// NemoChonk hyper-connection read -> RMS_NORM -> MUL(norm weight) -> mmvq matmul: node i is the read, a tiny-K
// MUL_MAT (K = 3, M = 1) of the streams, i + 1 its RESHAPE, i + 2 / i + 3 the pair ggml_cuda_norm_q8_1_try_fuse takes
// (norm_q8_1_match and its range checks).  One kernel (hc_read_rms_norm_q8_1_f32) computes the read as the tiny-K
// kernel does, writes it, and runs rms_norm_q8_1_f32's arithmetic on it.  Declines when the Q8_1 entry already exists
// (that arm would then run the plain norm kernel).  GGML_CUDA_HC_READ_NORM=0: off.  Returns the extra nodes consumed.
// With wr (the write at i - 3, matched by ggml_cuda_hc_write_read_norm_try_fuse) the write runs in the same kernel
// (hc_write_read_rms_norm_q8_1_f32); then every output is strictly disjoint from every input and from each other output
// except the pairs the read fold alone allows, and the read's streams are the write's ADD (3 floats per column).  These writes do not go through
// ggml_cuda_hc_write, so its launch counters and exit report count only the writes fused on their own.
int ggml_cuda_hc_read_norm_q8_1_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                         const ggml_cuda_hc_write_args * wr) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_HC_READ_NORM"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * C = cgraph->nodes[i];
    // RDNA3/RDNA4 (exactness measured against the tiny-K chain on RDNA4; RDNA3 port validated in wip/rdna4-to-rdna3)
    const int cc_hn = ggml_cuda_info().devices[ctx.device].cc;
    if (!on || C->op != GGML_OP_MUL_MAT || i + 3 >= cgraph->n_nodes || ggml_cuda_tiny_k_mode() != 1 ||
            !ctx.stream_context().concurrent_events.empty() ||
            !(GGML_CUDA_CC_IS_RDNA3(cc_hn) || GGML_CUDA_CC_IS_RDNA4(cc_hn))) {
        return 0;
    }
    const ggml_tensor * w = C->src[0];
    const ggml_tensor * s = C->src[1];
    if (!ggml_cuda_mul_mat_tiny_k_ok(w, s, C) || w->ne[0] != 3 || w->ne[1] != 1 || !ggml_is_contiguous(w) ||
            !ggml_is_contiguous(C)) {
        return 0;
    }
    const ggml_tensor * r    = cgraph->nodes[i + 1];
    ggml_tensor *       norm = cgraph->nodes[i + 2];
    const ggml_tensor * mul  = cgraph->nodes[i + 3];
    if (r->op != GGML_OP_RESHAPE || r->src[0] != C || norm->op != GGML_OP_RMS_NORM || norm->src[0] != r ||
            !(norm->flags & GGML_TENSOR_FLAG_COMPUTE) || !(mul->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !norm_q8_1_match(cgraph, i + 2)) {
        return 0;
    }
    // norm_q8_1_match: mul is the MUL at i + 3 reading the norm
    const ggml_tensor * weight = mul->src[1];
    const int64_t ncols = r->ne[0];
    const int64_t nrows = r->ne[1];
    if (weight == nullptr || weight->type != GGML_TYPE_F32 || !ggml_is_contiguous(weight) || weight->ne[1] != 1 ||
            ggml_nelements(weight) != ncols || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
            !ggml_are_same_shape(mul, r) || !ggml_is_contiguous(r) || r->ne[2] != 1 || r->ne[3] != 1 ||
            ncols % QK8_1 != 0 || ncols < 1024 || ggml_nelements(C) != ncols*nrows) {
        return 0;
    }
    // today's checks (ggml_cuda_norm_q8_1_try_fuse), then the read's: C and mul against every input
    if (!norm_q8_1_ranges_ok(mul, r) || !norm_q8_1_ranges_ok(mul, weight) ||
            !norm_q8_1_ranges_ok(mul, s) || !norm_q8_1_ranges_ok(mul, w) ||
            !norm_q8_1_ranges_ok(C, s) || !norm_q8_1_ranges_ok(C, w) || !norm_q8_1_ranges_ok(C, weight)) {
        return 0;
    }
    if (wr != nullptr) {
        const ggml_tensor * add = wr->add;
        if (!(C->flags & GGML_TENSOR_FLAG_COMPUTE) || s != add || add->ne[0] != 3 || add->nb[1] != 3*sizeof(float) ||
                !ggml_is_contiguous(add) || add->ne[1] != ncols*nrows || ggml_nelements(add) != 3*ncols*nrows) {
            return 0;
        }
        const auto disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
            if (a->data == nullptr || b->data == nullptr || a->buffer == nullptr || b->buffer == nullptr) {
                return false;
            }
            const char * a0 = (const char *) a->data;
            const char * b0 = (const char *) b->data;
            const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
            const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
            return !(a0 < b1 && b0 < a1);
        };
        const ggml_tensor * ins[]  = { wr->B->src[0], wr->B->src[1], wr->A->src[0], wr->A->src[1], w, weight };
        const ggml_tensor * outs[] = { add, C, mul };
        for (const ggml_tensor * o : outs) {
            for (const ggml_tensor * t : ins) {
                if (!disjoint(o, t)) {
                    return 0;
                }
            }
        }
        if (!disjoint(add, C) || !disjoint(add, mul)) {
            return 0;
        }
    }
    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    // the cache lookup last: a miss creates the entry, which this launch then must fill
    const int64_t ne10_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const size_t q8_1_size = mul->ne[3]*mul->ne[2] * mul->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    bool found = false;
    void * q8_1 = ctx.q8_1_cache_get(mul, ctx.curr_stream_no, q8_1_size,
                                      ncols, mul->ne[1], mul->ne[2], mul->ne[3],
                                      mul->nb[1]/ggml_type_size(mul->type),
                                      mul->nb[2]/ggml_type_size(mul->type),
                                      mul->nb[3]/ggml_type_size(mul->type), found);
    if (found) {
        return 0;
    }
    static std::atomic<long long> n_launch{0};
    static const bool log = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
    if (log && wr == nullptr && n_launch.fetch_add(1) == 0) {
        fprintf(stderr, "hc_read_norm_q8_1: rows %lld x %lld\n", (long long) nrows, (long long) ncols);
    }
    const int64_t s11 = s->nb[1] / sizeof(float);
    const dim3 blocks_num((unsigned) nrows, 1, 1);
    if (wr != nullptr) {
        static std::atomic<long long> n_wlaunch{0};
        if (log && n_wlaunch.fetch_add(1) == 0) {
            fprintf(stderr, "hc_write_read_norm_q8_1: rows %lld x %lld\n", (long long) nrows, (long long) ncols);
        }
        const ggml_tensor * B = wr->B;
        const ggml_tensor * A = wr->A;
        const bool b_first = wr->add->src[0] == B;
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params lp = {blocks_num, block_dims, 32 * sizeof(float), ctx.stream()};
        ggml_cuda_kernel_launch(hc_write_read_rms_norm_q8_1_f32<1024>, lp,
            (const float *) B->src[0]->data, (int64_t) (B->src[0]->nb[1] / sizeof(float)),
            (const float *) B->src[1]->data, (int64_t) (B->src[1]->nb[1] / sizeof(float)),
            (const float *) A->src[0]->data, (int64_t) (A->src[0]->nb[1] / sizeof(float)),
            (const float *) A->src[1]->data, (int64_t) (A->src[1]->nb[1] / sizeof(float)),
            (float *) wr->add->data, b_first,
            (const float *) w->data, (float *) C->data, (float *) mul->data, (block_q8_1 *) q8_1,
            (const float *) weight->data, (int) ncols, (int) ne10_padded, eps);
        return 3;
    }
    const auto launch = [&](auto bs_c) {
        constexpr int BS = decltype(bs_c)::value;
        const dim3 block_dims(BS, 1, 1);
        const ggml_cuda_kernel_launch_params lp = {blocks_num, block_dims, BS > WARP_SIZE ? 32 * sizeof(float) : 0, ctx.stream()};
        ggml_cuda_kernel_launch(hc_read_rms_norm_q8_1_f32<BS>, lp, (const float *) w->data, (const float *) s->data, s11,
            (float *) C->data, (float *) mul->data, (block_q8_1 *) q8_1, (const float *) weight->data, (int) ncols,
            (int) ne10_padded, eps);
    };
    if (ncols < 1024) {
        launch(std::integral_constant<int, 256>{});
    } else {
        launch(std::integral_constant<int, 1024>{});
    }
    return 3;
}
// WIP STEP 6 bit 3 (LLAMA_NEMOCHONK_STEP6 & 8): NemoChonk prefill read (+ optional hyper-connection
// write) + RMS_NORM + MUL as one kernel, writing the norm output F32 and the RNE BF16 copy the
// following cuBLAS/rocBLAS BF16 GEMM reads (bf16_src1_cache), so the intermediate read output is
// never materialised and the F32->BF16 converter kernel is skipped.  Arithmetic is rms_norm_f32's
// scalar path (block 1024, per-thread column loop) plus hc_write_f32's / mul_mat_tiny_k_f32<3>'s
// FMA chains, so the output is bit-identical to the unfused chain.
static bool nmx_step6_prefill_norm_on() {
    return (ggml_cuda_nemochonk_step6_mode() & 8) != 0;
}

static bool nmx_step6_prefill_norm_census_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_STEP6_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    return on;
}

static std::atomic<long long> g_nmx_pf_wr[GGML_CUDA_MAX_DEVICES], g_nmx_pf_rd[GGML_CUDA_MAX_DEVICES], g_nmx_pf_bf[GGML_CUDA_MAX_DEVICES], g_nmx_pf_elide[GGML_CUDA_MAX_DEVICES];

static void nmx_step6_prefill_norm_report() {
    if (!nmx_step6_prefill_norm_census_on()) {
        return;
    }
    for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
        if (g_nmx_pf_wr[d].load() || g_nmx_pf_rd[d].load() || g_nmx_pf_bf[d].load() || g_nmx_pf_elide[d].load()) {
            GGML_LOG_INFO("NEMOCHONK_STEP6_PREFILL_NORM dev=%d write_read_norm=%lld read_norm=%lld bf16_writes=%lld elide_f32=%lld\n",
                d, (long long) g_nmx_pf_wr[d].load(), (long long) g_nmx_pf_rd[d].load(), (long long) g_nmx_pf_bf[d].load(),
                (long long) g_nmx_pf_elide[d].load());
        }
    }
}

static void nmx_step6_prefill_norm_census_init() {
    static const bool armed = [] {
        if (nmx_step6_prefill_norm_census_on()) {
            atexit(nmx_step6_prefill_norm_report);
        }
        return true;
    }();
    (void) armed;
}

static bool nmx_prefill_ranges_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr || a->buffer == nullptr || b->buffer == nullptr) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return !(a0 < b1 && b0 < a1);
}

template <bool WITH_WRITE>
static __global__ void __launch_bounds__(1024, 1) nmx_hc_read_norm_prefill_f32(
        const float * __restrict__ ww, const int64_t sw,
        const float * __restrict__ u, const int64_t su,
        const float * __restrict__ mix, const int64_t smix,
        const float * __restrict__ so_old, const int64_t ss,
        float * __restrict__ out, const int64_t so, const bool b_first,
        const float * __restrict__ w,
        const float * __restrict__ s, const int64_t s11,
        const float * __restrict__ mul,
        float * __restrict__ dst, uint16_t * __restrict__ dst16,
        const int ncols, const float eps, const bool write_dst) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t n0 = (int64_t) row * ncols;
    float * dst_row = dst + n0;
    uint16_t * d16_row = dst16 != nullptr ? dst16 + n0 : nullptr;

    float xi_reg[4];
    float tmp = 0.0f;
    int ci = 0;
    for (int col = tid; col < ncols; col += 1024, ++ci) {
        const int64_t n = n0 + col;
        float acc = 0.0f;
        if constexpr (WITH_WRITE) {
            float sk[3];
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                sk[k] = so_old[n*ss + k];
            }
            const float un = u[n*su];
            float o[3];
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float b = fmaf(ww[m*sw], un, 0.0f);
                float a = 0.0f;
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    a = fmaf(mix[m*smix + k], sk[k], a);
                }
                o[m] = b_first ? __fadd_rn(b, a) : __fadd_rn(a, b);
                out[n*so + m] = o[m];
            }
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                acc = fmaf(w[k], o[k], acc);
            }
        } else {
            const float * sr = s + n * s11;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                acc = fmaf(w[k], sr[k], acc);
            }
        }
        xi_reg[ci] = acc;
        tmp += acc * acc;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    int co = 0;
    for (int col = tid; col < ncols; col += 1024, ++co) {
        const float v = scale * xi_reg[co] * mul[col];
        if (write_dst) {
            dst_row[col] = v;
        }
        if (d16_row != nullptr) {
            d16_row[col] = norm_f2bf(v);
        }
    }
}

int ggml_cuda_hc_read_norm_prefill_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                            const ggml_cuda_hc_write_args * wr) {
    const int cc_hp = ggml_cuda_info().devices[ctx.device].cc;
    if (!nmx_step6_prefill_norm_on() || i + 3 >= cgraph->n_nodes ||
            ggml_cuda_tiny_k_mode() != 1 || !ctx.stream_context().concurrent_events.empty() ||
            !(GGML_CUDA_CC_IS_RDNA3(cc_hp) || GGML_CUDA_CC_IS_RDNA4(cc_hp)) ||
            ggml_cuda_rms_norm_vec()) {
        return 0;
    }
    const ggml_tensor * C = cgraph->nodes[i];
    if (C->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * w = C->src[0];
    const ggml_tensor * s = C->src[1];
    if (!ggml_cuda_mul_mat_tiny_k_ok(w, s, C) || w->ne[0] != 3 || w->ne[1] != 1 || !ggml_is_contiguous(w) ||
            w->type != GGML_TYPE_F32 || !ggml_is_contiguous(C) || C->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * r    = cgraph->nodes[i + 1];
    const ggml_tensor * norm = cgraph->nodes[i + 2];
    const ggml_tensor * mul  = cgraph->nodes[i + 3];
    if (r->op != GGML_OP_RESHAPE || r->src[0] != C || norm->op != GGML_OP_RMS_NORM || norm->src[0] != r ||
            !(norm->flags & GGML_TENSOR_FLAG_COMPUTE) || !(mul->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            mul->op != GGML_OP_MUL) {
        return 0;
    }
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
            ggml_node_get_use_count(cgraph, i + 2) != 1 ||
            (C->flags & GGML_TENSOR_FLAG_OUTPUT) || (r->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (norm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * weight = nullptr;
    if (mul->src[0] == norm) {
        weight = mul->src[1];
    } else if (mul->src[1] == norm) {
        weight = mul->src[0];
    } else {
        return 0;
    }
    const int64_t ncols = r->ne[0];
    const int64_t nrows = r->ne[1];
    if (weight == nullptr || weight->type != GGML_TYPE_F32 || !ggml_is_contiguous(weight) || weight->ne[1] != 1 ||
            weight->ne[2] != 1 || weight->ne[3] != 1 || ggml_nelements(weight) != ncols ||
            mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, r) ||
            r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) || r->ne[2] != 1 || r->ne[3] != 1 ||
            C->ne[0] != 1 || C->ne[1] != ncols*nrows || r->data != C->data ||
            ncols < 1024 || ncols > 4096 || nrows < 64) {
        return 0;
    }
    if (wr == nullptr) {
        if (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || s->ne[0] != 3 || s->ne[1] != ncols*nrows) {
            return 0;
        }
        for (const ggml_tensor * t : { s, w, weight }) {
            if (!nmx_prefill_ranges_disjoint(mul, t)) {
                return 0;
            }
        }
    } else {
        const ggml_tensor * add = wr->add;
        if (s != add || add->ne[0] != 3 || add->nb[1] != 3*sizeof(float) ||
                !ggml_is_contiguous(add) || add->ne[1] != ncols*nrows || ggml_nelements(add) != 3*ncols*nrows) {
            return 0;
        }
        const ggml_tensor * ins[]  = { wr->B->src[0], wr->B->src[1], wr->A->src[0], wr->A->src[1], w, weight };
        const ggml_tensor * outs[] = { add, mul };
        for (const ggml_tensor * o : outs) {
            for (const ggml_tensor * t : ins) {
                if (!nmx_prefill_ranges_disjoint(o, t)) {
                    return 0;
                }
            }
        }
        if (!nmx_prefill_ranges_disjoint(add, mul) || !ggml_is_contiguous(wr->B->src[0]) ||
                !ggml_is_contiguous(wr->B->src[1]) || !ggml_is_contiguous(wr->A->src[0]) ||
                !ggml_is_contiguous(wr->A->src[1])) {
            return 0;
        }
    }
    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    uint16_t * dst16 = nullptr;
    if (ggml_cuda_bf16_producer_mode() != 0 && ggml_cuda_bf16_src1_cache_on() && mul->view_src == nullptr) {
        dst16 = (uint16_t *) ctx.bf16_src1_cache_put(mul, ggml_nelements(mul));
    }
    // WIP W2: when every consumer of `mul` is a BF16 cuBLAS/rocBLAS GEMM served by the BF16 src1 copy
    // just written, the F32 output has no reader: skip its store (the copy is the same RNE rounding of
    // the same v).  Any other reader keeps the F32 store.  GGML_CUDA_HC_NORM_BF16_ELIDE_F32=0: off.
    static const bool elide_f32_on = [] {
        const char * e = getenv("GGML_CUDA_HC_NORM_BF16_ELIDE_F32");
        return e == nullptr || atoi(e) != 0;
    }();
    bool write_dst = true;
    if (elide_f32_on && dst16 != nullptr && (mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        bool any = false;
        bool all = true;
        for (int j = i + 4; j < cgraph->n_nodes && all; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            bool reads_mul = false;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * r = t->src[s];
                if (r == nullptr) {
                    continue;
                }
                while (r->view_src != nullptr) {
                    r = r->view_src;
                }
                if (r == mul) {
                    reads_mul = true;
                    break;
                }
            }
            if (!reads_mul) {
                continue;
            }
            if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
                    all = false;
                }
                continue;
            }
            if (t->op != GGML_OP_MUL_MAT || !ggml_cuda_mul_mat_uses_bf16_src1_cache(ctx, t)) {
                all = false;
                break;
            }
            any = true;
        }
        if (all && any) {
            write_dst = false;
        }
    }
    nmx_step6_prefill_norm_census_init();

    const int64_t s11 = s->nb[1] / sizeof(float);
    const dim3 blocks_num((unsigned) nrows, 1, 1);
    const dim3 block_dims(1024, 1, 1);
    const ggml_cuda_kernel_launch_params lp = { blocks_num, block_dims, 32 * sizeof(float), ctx.stream() };
    if (wr != nullptr) {
        const ggml_tensor * B = wr->B;
        const ggml_tensor * A = wr->A;
        const bool b_first = wr->add->src[0] == B;
        ggml_cuda_kernel_launch(nmx_hc_read_norm_prefill_f32<true>, lp,
            (const float *) B->src[0]->data, (int64_t) (B->src[0]->nb[1] / sizeof(float)),
            (const float *) B->src[1]->data, (int64_t) (B->src[1]->nb[1] / sizeof(float)),
            (const float *) A->src[0]->data, (int64_t) (A->src[0]->nb[1] / sizeof(float)),
            (const float *) A->src[1]->data, (int64_t) (A->src[1]->nb[1] / sizeof(float)),
            (float *) wr->add->data, (int64_t) (wr->add->nb[1] / sizeof(float)), b_first,
            (const float *) w->data,
            (const float *) s->data, s11,
            (const float *) weight->data,
            (float *) mul->data, dst16, (int) ncols, eps, write_dst);
        if (nmx_step6_prefill_norm_census_on() && ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_nmx_pf_wr[ctx.device].fetch_add(1, std::memory_order_relaxed);
            if (dst16 != nullptr) {
                g_nmx_pf_bf[ctx.device].fetch_add(1, std::memory_order_relaxed);
            }
            if (!write_dst) {
                g_nmx_pf_elide[ctx.device].fetch_add(1, std::memory_order_relaxed);
            }
        }
    } else {
        ggml_cuda_kernel_launch(nmx_hc_read_norm_prefill_f32<false>, lp,
            (const float *) nullptr, (int64_t) 0,
            (const float *) nullptr, (int64_t) 0,
            (const float *) nullptr, (int64_t) 0,
            (const float *) nullptr, (int64_t) 0,
            (float *) nullptr, (int64_t) 0, false,
            (const float *) w->data,
            (const float *) s->data, s11,
            (const float *) weight->data,
            (float *) mul->data, dst16, (int) ncols, eps, write_dst);
        if (nmx_step6_prefill_norm_census_on() && ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
            g_nmx_pf_rd[ctx.device].fetch_add(1, std::memory_order_relaxed);
            if (dst16 != nullptr) {
                g_nmx_pf_bf[ctx.device].fetch_add(1, std::memory_order_relaxed);
            }
            if (!write_dst) {
                g_nmx_pf_elide[ctx.device].fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    return 3;
}

// WIP STEP 6 bit 9 (LLAMA_NEMOCHONK_STEP6 & 512): NemoChonk GDN prefill tail.  The unfused chain is
// CONT(last-step GDN view) -> SILU(z) -> MUL -> RESHAPE -> RMS_NORM(v=64 per head) -> RESHAPE -> MUL(norm weight)
// feeding the dense wo GEMM.  One warp per (head, token) row reads the strided GDN view and z directly, computes
// the same silu(z)*o product, the narrow rms_norm<32,4> reduction tree, and writes the norm-weight MUL's F32 output
// plus its RNE BF16 copy into bf16_src1_cache (so the following BF16 wo GEMM skips its F32->BF16 conversion).
// Bit-identical to the unfused chain (same expressions and reduction order).
static bool nmx_step6_tail_prefill_on() {
    return (ggml_cuda_nemochonk_step6_mode() & 512) != 0;
}

static std::atomic<long long> g_nmx_tail_n[GGML_CUDA_MAX_DEVICES], g_nmx_tail_bf[GGML_CUDA_MAX_DEVICES];

static void nmx_step6_tail_prefill_report() {
    if (!nmx_step6_prefill_norm_census_on()) {
        return;
    }
    for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
        if (g_nmx_tail_n[d].load()) {
            GGML_LOG_INFO("NEMOCHONK_STEP6_TAIL_PREFILL dev=%d calls=%lld bf16_writes=%lld\n",
                d, (long long) g_nmx_tail_n[d].load(), (long long) g_nmx_tail_bf[d].load());
        }
    }
}

static void nmx_step6_tail_prefill_census_init() {
    static const bool armed = [] {
        if (nmx_step6_prefill_norm_census_on()) {
            atexit(nmx_step6_tail_prefill_report);
        }
        return true;
    }();
    (void) armed;
}

static __global__ void __launch_bounds__(32, 1) nc_gdn_tail_prefill_kernel(
        const float * __restrict__ o, const int64_t o_s1, const int64_t o_s2,
        const float * __restrict__ z, const float * __restrict__ w,
        const float eps, const int ncols, const int64_t row_len,
        float * __restrict__ dst, uint16_t * __restrict__ dst16, const bool store_f32) {
    const int tid = threadIdx.x;
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int64_t rbase = (int64_t) head * ncols;
    const int64_t zbase = (int64_t) t * row_len + rbase;
    const int64_t obase = (int64_t) t * o_s2 + (int64_t) head * o_s1;

    float xk[4];
    float part[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int col = tid + k * 32;
        xk[k]   = 0.0f;
        part[k] = 0.0f;
        if (col < ncols) {
            const float ov = o[obase + col];
            const float zv = z[zbase + col];
            xk[k]   = ggml_cuda_op_silu_single(zv) * ov;
            part[k] = xk[k] * xk[k];
        }
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        part[k] = warp_reduce_sum(part[k]);
    }
    const float tmp   = (part[0] + part[2]) + (part[1] + part[3]);
    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int col = tid + k * 32;
        if (col < ncols) {
            const float v = (scale * xk[k]) * w[rbase + col];
            if (store_f32) {
                dst[zbase + col] = v;
            }
            if (dst16 != nullptr) {
                dst16[zbase + col] = norm_f2bf(v);
            }
        }
    }
}

int ggml_cuda_nc_gdn_tail_prefill_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const int cc_tp = ggml_cuda_info().devices[ctx.device].cc;
    if (!nmx_step6_tail_prefill_on() || !ctx.stream_context().concurrent_events.empty() ||
            !(GGML_CUDA_CC_IS_RDNA3(cc_tp) || GGML_CUDA_CC_IS_RDNA4(cc_tp)) || ggml_cuda_rms_norm_vec()) {
        return 0;
    }
    const ggml_tensor * c = cgraph->nodes[i];
    if (c->op != GGML_OP_CONT || c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c) ||
            c->ne[2] != 1 || c->ne[3] != 1 || c->ne[1] < 64 || c->ne[1] > 65535 || i + 6 >= cgraph->n_nodes) {
        return 0;
    }
    const int64_t nt = c->ne[1];
    const ggml_tensor * o = c->src[0];
    if (o == nullptr || o->type != GGML_TYPE_F32 || o->nb[0] != sizeof(float) ||
            o->ne[2] != nt || o->ne[3] != 1 || o->ne[0] > 128 || o->ne[1] > 65535 ||
            o->nb[1] % sizeof(float) != 0 || o->nb[2] % sizeof(float) != 0 ||
            ggml_nelements(o) != ggml_nelements(c) || c->ne[0] != o->ne[0] * o->ne[1]) {
        return 0;
    }
    const ggml_op want[6] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL };
    int idx[7] = { i, -1, -1, -1, -1, -1, -1 };
    for (int k = 0; k < 6; ++k) {
        if (cgraph->nodes[i + 1 + k]->op != want[k]) {
            return 0;
        }
        idx[k + 1] = i + 1 + k;
    }
    const ggml_tensor * un  = cgraph->nodes[idx[1]];
    const ggml_tensor * mul = cgraph->nodes[idx[2]];
    const ggml_tensor * r1  = cgraph->nodes[idx[3]];
    const ggml_tensor * rn  = cgraph->nodes[idx[4]];
    const ggml_tensor * r2  = cgraph->nodes[idx[5]];
    ggml_tensor *       m2  = cgraph->nodes[idx[6]];
    const ggml_tensor * z   = un->src[0];
    const ggml_tensor * w   = m2->src[0] == r2 ? m2->src[1] : m2->src[0];
    const int64_t n   = ggml_nelements(c);
    const int64_t row = c->ne[0];
    const auto f32c = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); };
    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU || !f32c(z) || ggml_nelements(z) != n || z == c || z->view_src == c ||
            !((mul->src[0] == c && mul->src[1] == un) || (mul->src[0] == un && mul->src[1] == c)) || !f32c(mul) ||
            r1->src[0] != mul || rn->src[0] != r1 || rn->ne[0] != o->ne[0] || ggml_nelements(rn) != n || !f32c(rn) ||
            rn->ne[1] != o->ne[1] || rn->ne[2] != nt ||
            r2->src[0] != rn || !(m2->src[0] == r2 || m2->src[1] == r2) || !f32c(w) || ggml_nelements(w) != row ||
            w->ne[0] != row || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
            !f32c(m2) || ggml_nelements(m2) != n || m2->ne[0] != row || m2->ne[1] != nt ||
            m2->ne[2] != 1 || m2->ne[3] != 1 || w->buffer == nullptr ||
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return 0;
    }
    const int outs[1] = { idx[6] };
    const ggml_op ops[7] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 7, ops, outs, 1)) {
        return 0;
    }
    // The fused launch reads o, z and w and writes m2 (and the separate bf16 cache block): they must not overlap.
    const auto range = [](const ggml_tensor * t, uintptr_t & a0, uintptr_t & a1) {
        a0 = (uintptr_t) t->data;
        a1 = a0 + (t->ne[0] - 1)*t->nb[0] + (t->ne[1] - 1)*t->nb[1] + (t->ne[2] - 1)*t->nb[2] + (t->ne[3] - 1)*t->nb[3] +
             t->nb[0];
    };
    uintptr_t d0, d1;
    range(m2, d0, d1);
    for (const ggml_tensor * t : { o, z, w }) {
        uintptr_t a0, a1;
        range(t, a0, a1);
        if (a0 < d1 && d0 < a1) {
            return 0;
        }
    }
    float eps;
    memcpy(&eps, rn->op_params, sizeof(float));
    uint16_t * dst16 = nullptr;
    if (ggml_cuda_bf16_producer_mode() != 0 && ggml_cuda_bf16_src1_cache_on() && m2->view_src == nullptr) {
        dst16 = (uint16_t *) ctx.bf16_src1_cache_put(m2, ggml_nelements(m2));
    }
    nmx_step6_tail_prefill_census_init();
    const int ncols  = (int) o->ne[0];
    const int nheads = (int) o->ne[1];
    const dim3 grid((unsigned) nheads, (unsigned) nt, 1);
    const dim3 block(32, 1, 1);
    const ggml_cuda_kernel_launch_params lp = { grid, block, 0, ctx.stream() };
    ggml_cuda_kernel_launch(nc_gdn_tail_prefill_kernel, lp,
        (const float *) o->data, (int64_t) (o->nb[1] / sizeof(float)), (int64_t) (o->nb[2] / sizeof(float)),
        (const float *) z->data, (const float *) w->data, eps, ncols, row,
        (float *) m2->data, dst16, true);
    if (nmx_step6_prefill_norm_census_on() && ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        g_nmx_tail_n[ctx.device].fetch_add(1, std::memory_order_relaxed);
        if (dst16 != nullptr) {
            g_nmx_tail_bf[ctx.device].fetch_add(1, std::memory_order_relaxed);
        }
    }
    return 6;
}

// Pair of L2 norms over two views of the same tensor (the SSM conv output q/k slices).  The view
// source is an external compute tensor, so the subgraph helper cannot express the pattern.
// Returns 2 when fused.  GGML_CUDA_DISABLE_L2_NORM_PAIR=1 turns it off.
int ggml_cuda_l2_norm_pair_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_l2_norm_pair = [] { const char * e = getenv("GGML_CUDA_DISABLE_L2_NORM_PAIR"); return e != nullptr && std::atoi(e); }();
    // The two views can be assigned to different concurrent branch streams (GGML_CUDA_GRAPH_OPT=1): decline.
    if (disable_l2_norm_pair || !ctx.stream_context().concurrent_events.empty() || i + 2 >= cgraph->n_nodes ||
            cgraph->nodes[i]->op != GGML_OP_L2_NORM ||
            cgraph->nodes[i + 1]->op != GGML_OP_VIEW ||
            cgraph->nodes[i + 2]->op != GGML_OP_L2_NORM ||
            cgraph->nodes[i + 2]->src[0] != cgraph->nodes[i + 1] ||
            cgraph->nodes[i + 1]->view_src != cgraph->nodes[i]->src[0]->view_src) {
        return 0;
    }
    ggml_tensor * norm0 = cgraph->nodes[i];
    ggml_tensor * norm1 = cgraph->nodes[i + 2];

    float eps0;
    float eps1;
    memcpy(&eps0, norm0->op_params, sizeof(float));
    memcpy(&eps1, norm1->op_params, sizeof(float));

    const bool ok =
        (norm0->flags & GGML_TENSOR_FLAG_COMPUTE) &&
        (norm1->flags & GGML_TENSOR_FLAG_COMPUTE) &&
        norm0->src[0]->type == GGML_TYPE_F32 && norm1->src[0]->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(norm0->src[0], norm1->src[0]) &&
        ggml_are_same_stride(norm0->src[0], norm1->src[0]) &&
        eps0 == eps1;

    if (ok) {
        ggml_cuda_op_l2_norm_pair(ctx, norm0->src[0], norm0, norm1->src[0], norm1, eps0);
        return 2;
    }
    return 0;
}

// qwen4exp under tensor split (prefill): DSV4_HC_POST (no comb, not gated) -> RMS_NORM -> MUL(gamma) in one kernel.
// One block of `block_size` threads per (hc row, token).  Each thread computes the hc_post sum for col = tid,
// tid + block_size, ... exactly as dsv4_hc_post_f32 does (same two statements, so the same contraction), stores it
// (it is the next layer's residual), and accumulates the square sum in the order of rms_norm_f32's scalar path; the
// reduction, scale and gamma product are rms_norm_f32's, so the output is bit-identical to the three-kernel chain.
template <int block_size>
static __global__ void dsv4_hc_post_rms_f32(
        const float * x, const float * residual, const float * post, const float * gamma,
        float * dst_res, float * dst_xn, uint16_t * dst16, const bool store_f32,
        const int ncols, const int hc, const int n_tokens,
        const int64_t sx0, const int64_t sx1,
        const int64_t sr0, const int64_t sr1, const int64_t sr2,
        const int64_t sp0, const int64_t sp1,
        const int64_t sd0, const int64_t sd1, const int64_t sd2,
        const int64_t sg1, const float eps) {
    ggml_cuda_pdl_lc();
    constexpr int max_per_thread = 4;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        const float p = post[row*sp0 + it*sp1];
        float sv[max_per_thread];
        float tmp = 0.0f;
        int k = 0;
        for (int col = tid; col < ncols; col += block_size, ++k) {
            const float sum = norm_add_rn(norm_mul_rn(x[col*sx0 + it*sx1], p),
                    residual[col*sr0 + row*sr1 + it*sr2]);
            dst_res[col*sd0 + row*sd1 + it*sd2] = sum;
            sv[k] = sum;
            tmp += sum * sum;
        }

        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

        const float mean  = tmp / ncols;
        const float scale = rsqrtf(mean + eps);

        const int64_t   o    = ((int64_t) it*hc + row)*ncols;
        const float   * g    = gamma + row*sg1;
        k = 0;
        for (int col = tid; col < ncols; col += block_size, ++k) {
            const float v = scale * sv[k] * g[col];
            if (store_f32) {
                dst_xn[o + col] = v;
            }
            if (dst16 != nullptr) {
                dst16[o + col] = norm_f2bf(v);
            }
        }
        // s_sum is reused by the next token's block_reduce
        __syncthreads();
    }
}

bool ggml_cuda_op_dsv4_hc_post_rms_fused(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post,
        const ggml_tensor * rms, ggml_tensor * mul) {
    constexpr int block_size = 1024;
    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const ggml_tensor * post     = hc_post->src[2];
    const ggml_tensor * gamma    = mul->src[0] == rms ? mul->src[1] : mul->src[0];

    const int64_t ncols    = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    if (hc_post->src[3] != nullptr || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
        post->type != GGML_TYPE_F32 || gamma == nullptr || gamma->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        ncols < block_size || ncols > 4*block_size || ncols > INT32_MAX || n_tokens > INT32_MAX ||
        gamma->ne[0] != ncols || gamma->ne[1] != hc || gamma->ne[2] != 1 || gamma->ne[3] != 1 || gamma->nb[0] != sizeof(float) ||
        !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, hc_post) || hc_post->ne[3] != 1) {
        return false;
    }
    // GGML_CUDA_RMS_NORM_VEC=1 makes the stock rms_norm sum squares per float4, a different order than this kernel's
    // scalar sum: leave the ops unfused then, so the result stays the one the unfused graph computes.
    if (ggml_cuda_rms_norm_vec()) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));

    uint16_t * dst16 = nullptr;
    bool store_f32 = true;
    if (ggml_cuda_mmb_is_bf16_only(mul)) {
        dst16 = ggml_cuda_mmb_reserve_auto(ctx, mul, (size_t) ggml_nelements(mul));
        store_f32 = false;
    } else if (ggml_cuda_mmb_wants_bf16_copy(mul)) {
        dst16 = ggml_cuda_mmb_reserve_auto(ctx, mul, (size_t) ggml_nelements(mul));
    }
    // no MMB copy: leave xn's BF16 copy for the cuBLAS BF16 hc_down GEMM that follows (same gates as its lookup)
    if (dst16 == nullptr && store_f32 && ggml_cuda_bf16_producer_mode() != 0 && ggml_cuda_bf16_src1_cache_on() &&
            mul->view_src == nullptr && ggml_nrows(mul) / hc >= 64) {
        dst16 = (uint16_t *) ctx.bf16_src1_cache_put(mul, ggml_nelements(mul));
    }

    const dim3 grid_dims((unsigned) hc, (unsigned) std::min<int64_t>(n_tokens, UINT16_MAX), 1);
    const dim3 block_dims(block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 32*sizeof(float), ctx.stream());
    ggml_cuda_kernel_launch(dsv4_hc_post_rms_f32<block_size>, launch_params,
            (const float *) x->data, (const float *) residual->data, (const float *) post->data, (const float *) gamma->data,
            (float *) hc_post->data, (float *) mul->data, dst16, store_f32,
            (int) ncols, (int) hc, (int) n_tokens,
            (int64_t) (x->nb[0]/sizeof(float)), (int64_t) (x->nb[1]/sizeof(float)),
            (int64_t) (residual->nb[0]/sizeof(float)), (int64_t) (residual->nb[1]/sizeof(float)), (int64_t) (residual->nb[2]/sizeof(float)),
            (int64_t) (post->nb[0]/sizeof(float)), (int64_t) (post->nb[1]/sizeof(float)),
            (int64_t) (hc_post->nb[0]/sizeof(float)), (int64_t) (hc_post->nb[1]/sizeof(float)), (int64_t) (hc_post->nb[2]/sizeof(float)),
            (int64_t) (gamma->nb[1]/sizeof(float)), eps);
    return true;
}

// Three chained RMS norms in one launch (gemma4's FFN tail, 1 block per row):
//   y1 = rms(a) * m1;  y2 = rms(b) * m2 + y1;  y3 = rms(y2) * m3 + r;  dst = s ? y3 * s[0] : y3
// i.e. RMS_NORM+MUL, RMS_NORM+MUL+ADD, RMS_NORM+MUL+ADD (+ the scalar MUL) as the per-op fusions launch them: each norm is
// the scalar wide form of rms_norm_f32 (same block size, same per-thread column order, same block_reduce, same expressions),
// and y1 / y2 pass through an empty asm so the compiler cannot contract their products into the next add differently from
// the separate launches, which read them from memory.  Bit-identical to those launches.  ncols <= 4*block_size.
template <int block_size>
static __global__ void rms_norm3_f32(const float * a, const float * b, const float * r,
                                     const float * m1, const float * m2, const float * m3, const float * s, float * dst,
                                     const int ncols, const int64_t sa, const int64_t sb, const int64_t sr,
                                     const float eps1, const float eps2, const float eps3,
                                     const float * w4 = nullptr, float * d4 = nullptr, block_q8_1 * y4 = nullptr,
                                     const float eps4 = 0.0f) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];
    ggml_cuda_pdl_sync();
    a   += row*sa;
    b   += row*sb;
    r   += row*sr;
    dst += (int64_t) row*ncols;

    float t1 = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = a[col];
        t1 += xi * xi;
    }
    t1 = block_reduce<block_reduce_method::SUM, block_size>(t1, s_sum);
    __syncthreads();
    float t2 = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = b[col];
        t2 += xi * xi;
    }
    t2 = block_reduce<block_reduce_method::SUM, block_size>(t2, s_sum);
    __syncthreads();
    const float mean1  = t1 / ncols;
    const float scale1 = rsqrtf(mean1 + eps1);
    const float mean2  = t2 / ncols;
    const float scale2 = rsqrtf(mean2 + eps2);

    float y[4];
    float t3 = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            const float xa = a[col];
            float y1 = scale1 * xa * m1[col];
            asm volatile("" : "+v"(y1));
            const float xb = b[col];
            float y2 = scale2 * xb * m2[col] + y1;
            asm volatile("" : "+v"(y2));
            y[k] = y2;
            t3 += y2 * y2;
        }
    }
    t3 = block_reduce<block_reduce_method::SUM, block_size>(t3, s_sum);
    __syncthreads();
    const float mean3  = t3 / ncols;
    const float scale3 = rsqrtf(mean3 + eps3);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            float v = scale3 * y[k] * m3[col] + r[col];
            if (s != nullptr) {
                asm volatile("" : "+v"(v));
                v = v * s[0];
            }
            asm volatile("" : "+v"(v));
            dst[col] = v;
            y[k] = v;
        }
    }
    if (w4 == nullptr) {
        return;
    }
    // The next layer's input norm on this output (one row, ggml_cuda_rms_norm3_try_fuse): rms_norm_q8_1_f32<1024>'s code
    // (the same square sum over the same values in the same order, then its per-column quantize: warp w owns the
    // 32-element block at tid + k*block_size), so its output and Q8_1 rows are those of its own launch.
    float t4 = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            t4 += y[k] * y[k];
        }
    }
    t4 = block_reduce<block_reduce_method::SUM, block_size>(t4, s_sum);
    __syncthreads();
    const float mean4  = t4 / ncols;
    const float scale4 = rsqrtf(mean4 + eps4);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            const float xi = scale4 * y[k] * w4[col];
            d4[col] = xi;
            if (y4 == nullptr) {
                continue;
            }
            const int ib   = col / QK8_1;
            const int lane = col % QK8_1;
            float amax = fabsf(xi);
            amax = warp_reduce_max(amax);
            const float dq = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(xi / dq);
            const int sum = warp_reduce_sum<32, true>((int) q);
            y4[ib].qs[lane] = q;
            if (lane == 0) {
                y4[ib].ds = make_half2(dq, dq * sum);
            }
        }
    }
}

// Muse Glimmer's sandwich norms, one launch for two (ggml_cuda_rms_norm_post_pre_try_fuse):
//   out = rms(x) * w1 + r                   (RMS_NORM MUL ADD: the post-attention / post-FFN norm and the residual)
//   d2  = rms(out) * w2  (+ its Q8_1 rows)  (RMS_NORM MUL: the next input norm, feeding a quantized GEMV)
// Each half is the code of the launch it replaces: the scalar wide form of rms_norm_f32<float, 1024, 1, false, true, true>
// (per-thread column order tid + k*block_size, block_reduce, `scale * xi * w + r`) for out, and rms_norm_q8_1_f32<1024>
// (the same square sum over out's values in the same order, `scale * x * w`, then its per-column quantize: warp w owns
// the 32-element block at tid + k*block_size) for d2 and y.  out passes through an empty asm so the compiler cannot
// contract it into the second half differently from the separate launch, which reads it from memory.
// Bit-identical to those launches.  One row per block; 1024 <= ncols <= vpt*block_size, ncols % QK8_1 == 0.
template <int block_size, int vpt>
static __global__ void rms_norm_post_pre_f32(const float * x, const float * r, const float * w1, const float * w2,
                                             float * out, float * d2, block_q8_1 * y,
                                             const int ncols, const int ncols_padded, const int64_t sx, const int64_t sr,
                                             const float eps1, const float eps2) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];
    ggml_cuda_pdl_sync();
    x   += row*sx;
    r   += row*sr;
    out += (int64_t) row*ncols;
    d2  += (int64_t) row*ncols;

    float t1 = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        t1 += xi * xi;
    }
    t1 = block_reduce<block_reduce_method::SUM, block_size>(t1, s_sum);
    __syncthreads();
    const float mean1  = t1 / ncols;
    const float scale1 = rsqrtf(mean1 + eps1);

    float v[vpt];
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            const float xi = x[col];
            float vk = scale1 * xi * w1[col] + r[col];
            asm volatile("" : "+v"(vk));
            out[col] = vk;
            v[k] = vk;
        }
    }

    float t2 = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            t2 += v[k] * v[k];
        }
    }
    t2 = block_reduce<block_reduce_method::SUM, block_size>(t2, s_sum);
    __syncthreads();
    const float mean2  = t2 / ncols;
    const float scale2 = rsqrtf(mean2 + eps2);

#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            const float xi = scale2 * v[k] * w2[col];
            d2[col] = xi;
            if (y == nullptr) {
                continue;
            }
            block_q8_1 * yr = y + (int64_t) row*(ncols_padded/QK8_1);
            const int ib   = col / QK8_1;
            const int lane = col % QK8_1;
            float amax = fabsf(xi);
            amax = warp_reduce_max(amax);
            const float dq = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(xi / dq);
            const int sum = warp_reduce_sum<32, true>((int) q);
            yr[ib].qs[lane] = q;
            if (lane == 0) {
                yr[ib].ds = make_half2(dq, dq * sum);
            }
        }
    }
}

// RMS_NORM(x) MUL(w1) ADD(r) RMS_NORM MUL(w2) at node i, the last MUL feeding a quantized GEMV (Muse Glimmer's
// post-attention / post-FFN norm, residual and the next input norm): one rms_norm_post_pre_f32 launch for the
// RMS_NORM MUL ADD launch and the rms_norm_q8_1 launch.  The caller has checked ggml_cuda_can_fuse(i, RMS_NORM MUL ADD).
// Returns 4 (nodes to skip beyond i) or 0.  GGML_CUDA_FUSE_NORM_PP: unset = RDNA3_0 and RDNA4 (bit-compared there),
// 1 = every arch, 0 = off.  GGML_CUDA_FUSE_NORM_PP_CENSUS=1: one INFO line per fused output name (and per refusal reason).
static constexpr int NORM_PP_BLOCK = 1024;   // the block both replaced launches take for ncols >= 1024
static constexpr int NORM_PP_VPT   = 8;      // columns per thread: ncols <= NORM_PP_VPT*NORM_PP_BLOCK

int ggml_cuda_rms_norm_post_pre_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int mode = [] { const char * e = getenv("GGML_CUDA_FUSE_NORM_PP"); return e == nullptr ? -1 : atoi(e); }();
    static const bool census = [] { const char * e = getenv("GGML_CUDA_FUSE_NORM_PP_CENSUS"); return e != nullptr && atoi(e) != 0; }();
    const int  cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool on = mode >= 0 ? mode != 0 : (GGML_CUDA_CC_IS_RDNA3_0(cc) || GGML_CUDA_CC_IS_RDNA4(cc));
    // the launches it replaces take the scalar wide form only while the float4 grouping is off
    if (!on || i + 5 > cgraph->n_nodes || ggml_cuda_rms_norm_vec()) {
        return 0;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    const ggml_tensor * norm1 = n[0];
    const ggml_tensor * mul1  = n[1];
    const ggml_tensor * add   = n[2];
    const ggml_tensor * norm2 = n[3];
    const ggml_tensor * mul2  = n[4];
    const auto refuse = [&](const char * why) {
        if (census) {
            static std::set<std::string> seen;
            const std::string key = std::string(add->name) + ":" + why;
            if (seen.emplace(key).second) {
                GGML_LOG_INFO("NORM_PP REFUSE %s %s rows=%d\n", add->name, why, (int) add->ne[1]);
            }
        }
        return 0;
    };
    if (norm2->op != GGML_OP_RMS_NORM || norm2->src[0] != add || mul2->op != GGML_OP_MUL || mul2->src[0] != norm2 ||
            mul1->src[0] != norm1) {
        return 0;
    }
    const ggml_tensor * x  = norm1->src[0];
    const ggml_tensor * w1 = mul1->src[1];
    const ggml_tensor * r  = add->src[0] == mul1 ? add->src[1] : add->src[0];
    const ggml_tensor * w2 = mul2->src[1];
    const int64_t ncols = add->ne[0];
    const int64_t nrows = add->ne[1];
    const ggml_tensor * f32s[] = { x, w1, r, w2, norm1, mul1, add, norm2, mul2 };
    for (const ggml_tensor * t : f32s) {
        if (t == nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return refuse("type");
        }
    }
    if (add->ne[2] != 1 || add->ne[3] != 1 || nrows < 1 || nrows > 8 || ncols % QK8_1 != 0 ||
            ncols < NORM_PP_BLOCK || ncols > NORM_PP_VPT*NORM_PP_BLOCK ||
            !ggml_are_same_shape(x, add) || !ggml_are_same_shape(r, add) || !ggml_are_same_shape(mul2, add) ||
            ggml_nelements(w1) != ncols || w1->ne[0] != ncols || ggml_nelements(w2) != ncols || w2->ne[0] != ncols) {
        return refuse("shape");
    }
    float eps1, eps2;
    memcpy(&eps1, norm1->op_params, sizeof(float));
    memcpy(&eps2, norm2->op_params, sizeof(float));
    if (eps1 < 0.0f || eps2 < 0.0f) {
        return refuse("eps");
    }
    const ggml_op ops[5] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int outs[2] = { i + 2, i + 4 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 5, ops, outs, 2)) {
        return refuse("subgraph");
    }
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    const auto same = [](const ggml_tensor * a, const ggml_tensor * b) { return a->data == b->data && ggml_are_same_stride(a, b); };
    // out (the ADD) is written per column by the thread that just read x and r at that column, after the block's
    // first reduction: it may be x or r exactly, never a partial overlap, never a weight.  d2 is written after the
    // second reduction, when every read of this row's x and r is done: with one row it may overlap them freely, with
    // several only exactly (each block then writes its own row); never out (read in registers, but other consumers
    // read it from memory) or a weight.
    if ((overlap(add, x) && !same(add, x)) || (overlap(add, r) && !same(add, r)) || overlap(add, w1) || overlap(add, w2)) {
        return refuse("alias-out");
    }
    if (overlap(mul2, add) || overlap(mul2, w1) || overlap(mul2, w2) ||
            (nrows > 1 && ((overlap(mul2, x) && !same(mul2, x)) || (overlap(mul2, r) && !same(mul2, r))))) {
        return refuse("alias-d2");
    }
    // The unfused path runs ggml_cuda_norm_q8_1_try_fuse at i + 3 only if no try-fuse arm ahead of it (try-fuse.cu, the
    // norm_q8_1 call) takes that node: checked for norm_rows (ncols <= 256), depth_mix (needs a CONCAT), gdn_norm_gate_skip
    // (needs a gate MUL reader), gdn_prologue (needs a SCALE), the norm hub and norm3 (need the MUL without a matmul
    // consumer).  Re-check when an arm is added ahead of norm_q8_1.
    // the rms_norm_q8_1 launch it replaces runs only with a quantized-GEMV consumer; without one the MUL output may
    // feed an ADD that a RMS_NORM MUL ADD launch would contract differently.  A repacked Q4KW matmul reads the F32
    // output directly (no Q8_1 consumer), so the norm pair may still fuse with y == nullptr.
    bool q8_1_consumer = norm_q8_1_match(cgraph, i + 3);
    if (!q8_1_consumer) {
        const int scan_end = std::min(cgraph->n_nodes, i + 5 + 32);
        for (int j = i + 5; j < scan_end && !q8_1_consumer; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t->op != GGML_OP_MUL_MAT || !t->src[0] || !t->src[1] ||
                    !ggml_cuda_q4kw_should_use(t->src[0], t->src[1], t, cc)) {
                continue;
            }
            const ggml_tensor * s1 = t->src[1];
            while (s1 != nullptr && s1->view_src != nullptr) {
                s1 = s1->view_src;
            }
            if (s1 == mul2) {
                q8_1_consumer = true;
            }
        }
        if (!q8_1_consumer) {
            return refuse("no-q8_1-consumer");
        }
        // Q4KW consumer: no Q8_1 output is needed
        q8_1_consumer = false;
    }
    // last: the cache entry, with ggml_cuda_op_rms_norm_q8_1's key (a miss allocates it, so nothing may refuse after)
    const int64_t ne10_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const size_t  q8_1_size   = mul2->ne[3]*mul2->ne[2] * mul2->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    bool found = false;
    void * q8_1 = nullptr;
    if (q8_1_consumer) {
        q8_1 = ctx.q8_1_cache_get(mul2, ctx.curr_stream_no, q8_1_size,
                                      ncols, mul2->ne[1], mul2->ne[2], mul2->ne[3],
                                      mul2->nb[1]/sizeof(float), mul2->nb[2]/sizeof(float), mul2->nb[3]/sizeof(float), found);
    }
    if (census) {
        static std::set<std::string> seen;
        const std::string key = std::string(mul2->name) + (nrows > 1 ? "/multi" : "/single");
        if (seen.emplace(key).second) {
            GGML_LOG_INFO("NORM_PP FUSE %s + %s ncols=%d rows=%d q8_1=%d\n", add->name, mul2->name, (int) ncols, (int) nrows,
                    (int) (q8_1_consumer && !found));
        }
    }
    const ggml_cuda_kernel_launch_params lp{ dim3((unsigned) nrows, 1, 1), dim3(NORM_PP_BLOCK, 1, 1), 32 * sizeof(float), ctx.stream() };
    ggml_cuda_kernel_launch(rms_norm_post_pre_f32<NORM_PP_BLOCK, NORM_PP_VPT>, lp,
        (const float *) x->data, (const float *) r->data, (const float *) w1->data, (const float *) w2->data,
        (float *) add->data, (float *) mul2->data, (q8_1_consumer && !found) ? (block_q8_1 *) q8_1 : nullptr,
        (int) ncols, (int) ne10_padded, (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (r->nb[1]/sizeof(float)), eps1, eps2);
    return 4;
}

// The FFN tail of gemma4 (see rms_norm3_f32) at node i: RMS_NORM(a) MUL(m1) RMS_NORM(b) MUL(m2) ADD RMS_NORM MUL(m3) ADD(r)
// [MUL(s, 1 element)].  Returns the number of nodes to skip, 0 when it does not match.  GGML_CUDA_FUSE_NORM3=0: off.
int ggml_cuda_rms_norm3_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_NORM3"); return e == nullptr || atoi(e) != 0; }();
    // the separate launches it replaces take the scalar wide form only while the float4 grouping is off
    if (!on || i + 8 > cgraph->n_nodes || ggml_cuda_rms_norm_vec()) {
        return 0;
    }
    ggml_tensor ** n = cgraph->nodes + i;
    const ggml_op ops8[8] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD,
                              GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
    for (int k = 0; k < 8; ++k) {
        if (n[k]->op != ops8[k] || n[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    const auto other = [](const ggml_tensor * op, const ggml_tensor * t) -> const ggml_tensor * {
        return op->src[0] == t ? op->src[1] : (op->src[1] == t ? op->src[0] : nullptr);
    };
    const ggml_tensor * a  = n[0]->src[0];
    const ggml_tensor * m1 = other(n[1], n[0]);
    const ggml_tensor * b  = n[2]->src[0];
    const ggml_tensor * m2 = other(n[3], n[2]);
    const ggml_tensor * y1 = other(n[4], n[3]);
    const ggml_tensor * m3 = other(n[6], n[5]);
    const ggml_tensor * rr = other(n[7], n[6]);
    if (m1 == nullptr || m2 == nullptr || y1 != n[1] || n[5]->src[0] != n[4] || m3 == nullptr || rr == nullptr) {
        return 0;
    }
    const int64_t ncols = a->ne[0];
    const int64_t nrows = ggml_nrows(a);
    const auto row_ok = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == ncols && ggml_nrows(t) == nrows && t->nb[0] == sizeof(float) &&
               (nrows == 1 || (t->ne[2] == 1 && t->ne[3] == 1));
    };
    const auto w_ok = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == ncols && ggml_nrows(t) == 1 && ggml_is_contiguous(t);
    };
    if (ncols < 1024 || ncols > 4*1024 || !row_ok(a) || !row_ok(b) || !row_ok(rr) || !w_ok(m1) || !w_ok(m2) || !w_ok(m3)) {
        return 0;
    }
    for (int k = 0; k < 8; ++k) {
        if (!ggml_is_contiguous(n[k]) || !ggml_are_same_shape(n[k], a)) {
            return 0;
        }
    }
    int count = 8;
    const float * s = nullptr;
    if (i + 8 < cgraph->n_nodes && n[8]->op == GGML_OP_MUL && n[8]->type == GGML_TYPE_F32 && ggml_is_contiguous(n[8]) &&
            ggml_are_same_shape(n[8], a)) {
        const ggml_tensor * st = other(n[8], n[7]);
        if (st != nullptr && st->type == GGML_TYPE_F32 && ggml_nelements(st) == 1) {
            s = (const float *) st->data;
            count = 9;
        }
    }
    // no operand may be one of the fused nodes (they are never written)
    for (const ggml_tensor * t : { b, m1, m2, m3, rr, count == 9 ? other(n[8], n[7]) : nullptr }) {
        for (int k = 0; t != nullptr && k < count; ++k) {
            if (t == n[k]) {
                return 0;
            }
        }
    }
    // the RMS_NORM+MUL+ADD launch leaves a non-contiguous first ADD operand to a plain ADD (no fma): keep to its gate
    if (n[7]->src[0] == rr && !ggml_is_contiguous(rr)) {
        return 0;
    }
    ggml_op ops[9];
    for (int k = 0; k < count; ++k) {
        ops[k] = n[k]->op;
    }
    const int out_idx = i + count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, count, ops, &out_idx, 1)) {
        return 0;
    }
    // Own aliasing rule instead of ggml_cuda_check_fusion_memory_ranges (which refuses any overlap): the output is written
    // only after the last block_reduce, when every read of this row's a and b is done, so it may reuse their memory; r is read by the
    // thread that then writes the same column, so dst may be r exactly but must not overlap it otherwise; the weights and
    // the scale must not overlap it at all.
    const ggml_tensor * out = n[count - 1];
    const auto overlap = [out](const ggml_tensor * t) {
        const char * o0 = (const char *) out->data;
        const char * t0 = (const char *) t->data;
        return o0 < t0 + ggml_nbytes(t) && t0 < o0 + ggml_nbytes(out);
    };
    // across rows another block may still read its own a / b row while this one writes: with several rows a / b may only
    // be dst exactly (each block then reads and writes its own row)
    const auto same = [out](const ggml_tensor * t) { return t->data == out->data && ggml_are_same_stride(t, out); };
    if ((overlap(rr) && !same(rr)) || (nrows > 1 && ((overlap(a) && !same(a)) || (overlap(b) && !same(b)))) ||
            overlap(m1) || overlap(m2) || overlap(m3) ||
            (count == 9 && overlap(other(n[8], n[7])))) {
        return 0;
    }
    // GGML_CUDA_FUSE_NORM3_CENSUS=1: one line per process per (output node, rows class) this chain fuses (INFO, so
    // `-lv 4`).  A fusion that silently stops matching reads the same text as one that runs, so this is the arm's
    // non-vacuity proof; a GGML_CUDA_FUSE_NORM3=0 arm must print NOTHING.
    static const bool census = [] { const char * e = getenv("GGML_CUDA_FUSE_NORM3_CENSUS"); return e != nullptr && atoi(e) != 0; }();
    if (census) {
        static std::set<std::string> seen;
        const ggml_tensor * census_out = n[count - 1];
        const std::string key = std::string(census_out->name) + (nrows > 1 ? "/multi" : "/single");
        if (seen.emplace(key).second) {
            GGML_LOG_INFO("NORM3 FUSE %s nodes=%d rows=%d ncols=%d graph=%s\n",
                    census_out->name, count, (int) nrows, (int) ncols, nrows > 1 ? "multi" : "single");
        }
    }
    float eps1, eps2, eps3;
    memcpy(&eps1, n[0]->op_params, sizeof(float));
    memcpy(&eps2, n[2]->op_params, sizeof(float));
    memcpy(&eps3, n[5]->op_params, sizeof(float));
    const auto row_stride = [](const ggml_tensor * t) { return (int64_t) (t->nb[1] / sizeof(float)); };
    // The next layer's input norm RMS_NORM(out) MUL(w4) right behind, one row (norm4): computed in the same launch after
    // a last reduction, with the Q8_1 rows its matmul would read when ggml_cuda_norm_q8_1_try_fuse would write them.
    // d4 is written after every read of a, b and r, so only out, the weights and the scale are off limits to it.
    // GGML_CUDA_FUSE_NORM4: unset = RDNA3_0, RDNA3_5 and RDNA4 (bit-compared there), 1 = every arch, 0 = off.
    static const int norm4_mode = [] { const char * e = getenv("GGML_CUDA_FUSE_NORM4"); return e == nullptr ? -1 : atoi(e); }();
    const int  cc4 = ggml_cuda_info().devices[ctx.device].cc;
    const bool norm4_on = norm4_mode >= 0 ? norm4_mode != 0 : GGML_CUDA_CC_IS_RDNA3_0(cc4) || GGML_CUDA_CC_IS_RDNA3_5(cc4) || GGML_CUDA_CC_IS_RDNA4(cc4);
    const ggml_tensor * w4 = nullptr;
    const ggml_tensor * d4 = nullptr;
    block_q8_1 * y4 = nullptr;
    float eps4 = 0.0f;
    const int i4 = i + count;
    if (norm4_on && nrows == 1 && ncols % QK8_1 == 0 && i4 + 2 <= cgraph->n_nodes &&
            cgraph->nodes[i4]->op == GGML_OP_RMS_NORM && cgraph->nodes[i4]->src[0] == out &&
            cgraph->nodes[i4 + 1]->op == GGML_OP_MUL && cgraph->nodes[i4 + 1]->src[0] == cgraph->nodes[i4] &&
            cgraph->nodes[i4]->type == GGML_TYPE_F32 && cgraph->nodes[i4 + 1]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(cgraph->nodes[i4 + 1]) && ggml_are_same_shape(cgraph->nodes[i4 + 1], a) &&
            w_ok(cgraph->nodes[i4 + 1]->src[1]) &&
            // an ADD on the norm right behind it would lose its RMS_NORM MUL ADD launch (and that launch's fma)
            !(i4 + 2 < cgraph->n_nodes && cgraph->nodes[i4 + 2]->op == GGML_OP_ADD &&
              (cgraph->nodes[i4 + 2]->src[0] == cgraph->nodes[i4 + 1] || cgraph->nodes[i4 + 2]->src[1] == cgraph->nodes[i4 + 1]))) {
        const auto overlap2 = [](const ggml_tensor * x, const ggml_tensor * t) {
            const char * x0 = (const char *) x->data;
            const char * t0 = (const char *) t->data;
            return x0 < t0 + ggml_nbytes(t) && t0 < x0 + ggml_nbytes(x);
        };
        const ggml_op ops4[2] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int out4 = i4 + 1;
        const ggml_tensor * d4c = cgraph->nodes[i4 + 1];
        const ggml_tensor * w4c = d4c->src[1];
        float e4;
        memcpy(&e4, cgraph->nodes[i4]->op_params, sizeof(float));
        if (ggml_can_fuse_subgraph(cgraph, i4, 2, ops4, &out4, 1) && e4 >= 0.0f &&
                !overlap(d4c) && !overlap(w4c) && !overlap2(d4c, m1) && !overlap2(d4c, m2) && !overlap2(d4c, m3) && !overlap2(d4c, w4c) &&
                (count != 9 || !overlap2(d4c, other(n[8], n[7])))) {
            w4 = w4c;
            d4 = d4c;
            eps4 = e4;
            if (norm_q8_1_match(cgraph, i4)) {
                const int64_t ne10_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
                const size_t  q8_1_size   = ne10_padded * sizeof(block_q8_1)/QK8_1;
                bool existed = true;
                ctx.q8_1_cache_get(d4, ctx.curr_stream_no, q8_1_size, ncols, 1, 1, 1, ncols, ncols, ncols, existed);
                if (!existed) {
                    bool found = false;
                    y4 = (block_q8_1 *) ctx.q8_1_cache_get(d4, ctx.curr_stream_no, q8_1_size, ncols, 1, 1, 1, ncols, ncols, ncols, found);
                    GGML_ASSERT(found);
                }
            }
        }
    }
    // GGML_CUDA_FUSE_NORM4_CENSUS=1: one line per process per next-layer input norm the norm3 launch takes (INFO, so
    // `-lv 4`).  A bit-identical fold reads the same text where it never fires, so this is its non-vacuity proof.
    static const bool census_n4 = [] { const char * e = getenv("GGML_CUDA_FUSE_NORM4_CENSUS"); return e != nullptr && atoi(e) != 0; }();
    if (census_n4 && w4 != nullptr) {
        static std::set<std::string> seen;
        const std::string key = std::string(d4->name) + (nrows > 1 ? "/multi" : "/single");
        if (seen.emplace(key).second) {
            GGML_LOG_INFO("NORM4 FUSE %s ncols=%d rows=%d q8_1=%d graph=%s\n", d4->name, (int) ncols, (int) nrows,
                    (int) (y4 != nullptr), nrows > 1 ? "multi" : "single");
        }
    }
    const dim3 blocks_num((unsigned) nrows, 1, 1);
    const ggml_cuda_kernel_launch_params lp{ blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), ctx.stream() };
    ggml_cuda_kernel_launch(rms_norm3_f32<1024>, lp,
        (const float *) a->data, (const float *) b->data, (const float *) rr->data,
        (const float *) m1->data, (const float *) m2->data, (const float *) m3->data, s, (float *) n[count - 1]->data,
        (int) ncols, row_stride(a), row_stride(b), row_stride(rr), eps1, eps2, eps3,
        w4 != nullptr ? (const float *) w4->data : nullptr, d4 != nullptr ? (float *) d4->data : nullptr, y4, eps4);
    return w4 != nullptr ? count + 1 : count - 1;
}

// gemma4's attention tail, 1 token (one block): the post-attention norm and residual add, then the three norms that read
// its output h (the router input and the two FFN input norms), in one launch:
//   h  = rms(a) * w0 + r
//   d0 = (rms(h) * scale_r) * s                        (RMS_NORM, SCALE, MUL: the router input)
//   d1 = rms(h) * w1,  d2 = rms(h) * w2               (+ their Q8_1 rows for the expert / shared matmuls, as rms_norm_q8_1)
// Each piece is the code of the launch it replaces: the scalar wide form of rms_norm_f32 (block 1024, per-thread column
// order, block_reduce, expressions) for h and for rms(h) * scale_r, k_bin_bcast's product for d0, and rms_norm_q8_1_f32's
// per-column quantize (warp w owns the 32-element block at tid + k*1024) for d1 / d2.  The three norms of h share one
// square sum: their reductions are the same code over the same values.  h and the router value pass through an empty asm
// so the compiler cannot contract them differently from the separate launches, which read them from memory.
// Bit-identical to those launches.  ncols <= 4*block_size, ncols % QK8_1 == 0.
template <int block_size>
static __global__ void rms_norm_hub_f32(const float * a, const float * r, const float * w0, const float * s,
                                        const float * w1, const float * w2, float * h, float * d0, float * d1, float * d2,
                                        block_q8_1 * y1, block_q8_1 * y2, const int ncols,
                                        const float eps0, const float epsr, const float scale_r, const float eps1, const float eps2) {
    ggml_cuda_pdl_lc();
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];
    ggml_cuda_pdl_sync();

    float t0 = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = a[col];
        t0 += xi * xi;
    }
    t0 = block_reduce<block_reduce_method::SUM, block_size>(t0, s_sum);
    __syncthreads();
    const float mean0  = t0 / ncols;
    const float scale0 = rsqrtf(mean0 + eps0);

    float y[4];
    float t1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            float v = scale0 * a[col] * w0[col] + r[col];
            asm volatile("" : "+v"(v));
            h[col] = v;
            y[k]   = v;
            t1 += v * v;
        }
    }
    t1 = block_reduce<block_reduce_method::SUM, block_size>(t1, s_sum);
    __syncthreads();
    const float mean1 = t1 / ncols;
    const float sr    = rsqrtf(mean1 + epsr);
    const float s1    = rsqrtf(mean1 + eps1);
    const float s2    = rsqrtf(mean1 + eps2);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            float v = scale_r * (sr * y[k]);
            asm volatile("" : "+v"(v));
            d0[col] = v * s[col];
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float * w  = j == 0 ? w1 : w2;
        float       * d  = j == 0 ? d1 : d2;
        block_q8_1  * yq = j == 0 ? y1 : y2;
        const float   sc = j == 0 ? s1 : s2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = tid + k*block_size;
            if (col < ncols) {
                const float xi = sc * y[k] * w[col];
                d[col] = xi;
                if (yq == nullptr) {
                    continue;
                }
                const int ib   = col / QK8_1;
                const int lane = col % QK8_1;
                float amax = fabsf(xi);
                amax = warp_reduce_max(amax);
                const float dq = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : roundf(xi / dq);
                const int sum = warp_reduce_sum<32, true>((int) q);
                yq[ib].qs[lane] = q;
                if (lane == 0) {
                    yq[ib].ds = make_half2(dq, dq * sum);
                }
            }
        }
    }
}

// Unset: RDNA3_0, RDNA3_5 and RDNA4, the archs whose hub outputs were compared bit for bit against the separate launches (whether
// the compiler contracts a square into the accumulation or the first shuffle add is decided per kernel and per device
// pass, so another arch needs its own compare); 1: every arch; 0: off.  Asks the current device (the graph_optimize pass
// sets it).
bool ggml_cuda_norm_hub_on() {
    static const int mode = [] { const char * e = getenv("GGML_CUDA_FUSE_NORM_HUB"); return e == nullptr ? -1 : atoi(e); }();
    if (mode >= 0) {
        return mode != 0;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return GGML_CUDA_CC_IS_RDNA3_0(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

// The attention tail of gemma4 (see rms_norm_hub_f32) at node i, as graph_optimize orders it (ggml_cuda_norm_hub_order):
// RMS_NORM(a) MUL(w0) ADD(r) -> h, RMS_NORM(h) SCALE MUL(s), RMS_NORM(h) MUL(w1), RMS_NORM(h) MUL(w2), one token.
// Returns the number of nodes to skip, 0 when it does not match.  GGML_CUDA_FUSE_NORM_HUB: see ggml_cuda_norm_hub_on.
int ggml_cuda_rms_norm_hub_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_norm_hub_on() || i + 10 > cgraph->n_nodes || ggml_cuda_rms_norm_vec()) {
        return 0;
    }
    ggml_tensor ** n = cgraph->nodes + i;
    const ggml_op ops[10] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_MUL,
                              GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL };
    for (int k = 0; k < 10; ++k) {
        if (n[k]->op != ops[k] || n[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    const auto other = [](const ggml_tensor * op, const ggml_tensor * t) -> const ggml_tensor * {
        return op->src[0] == t ? op->src[1] : (op->src[1] == t ? op->src[0] : nullptr);
    };
    const ggml_tensor * a  = n[0]->src[0];
    const ggml_tensor * w0 = other(n[1], n[0]);
    const ggml_tensor * rr = other(n[2], n[1]);
    const ggml_tensor * hh = n[2];
    const ggml_tensor * st = other(n[5], n[4]);
    // the two FFN norms as rms_norm_q8_1 takes them: the weight is the MUL's src[1]
    if (w0 == nullptr || rr == nullptr || st == nullptr || n[3]->src[0] != hh || n[4]->src[0] != n[3] ||
            n[6]->src[0] != hh || n[7]->src[0] != n[6] || n[8]->src[0] != hh || n[9]->src[0] != n[8]) {
        return 0;
    }
    const ggml_tensor * w1 = n[7]->src[1];
    const ggml_tensor * w2 = n[9]->src[1];
    const int64_t ncols = a->ne[0];
    const auto vec_ok = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == ncols && ggml_nrows(t) == 1 && ggml_is_contiguous(t);
    };
    if (ncols < 1024 || ncols > 4*1024 || ncols % QK8_1 != 0 || !vec_ok(a) || !vec_ok(rr) ||
            !vec_ok(w0) || !vec_ok(st) || !vec_ok(w1) || !vec_ok(w2)) {
        return 0;
    }
    for (int k = 0; k < 10; ++k) {
        if (!vec_ok(n[k])) {
            return 0;
        }
    }
    float scale_r, bias_r;
    memcpy(&scale_r, (const float *) n[4]->op_params + 0, sizeof(float));
    memcpy(&bias_r,  (const float *) n[4]->op_params + 1, sizeof(float));
    if (bias_r != 0.0f) {
        return 0;
    }
    // no operand may be one of the fused nodes
    for (const ggml_tensor * t : { a, w0, rr, st, w1, w2 }) {
        for (int k = 0; k < 10; ++k) {
            if (t == n[k]) {
                return 0;
            }
        }
    }
    const int outs[4] = { i + 2, i + 5, i + 7, i + 9 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 10, ops, outs, 4)) {
        return 0;
    }
    // Aliasing: a and r are read in full before the second block_reduce, and h[col] is written by the thread that read
    // a[col] and r[col], so h may be a or r exactly but must not overlap them otherwise; d0..d2 are written after that
    // reduction (from registers and the weights), so only the weights and the other outputs are off limits to them.
    const auto overlap = [](const ggml_tensor * x, const ggml_tensor * t) {
        const char * x0 = (const char *) x->data;
        const char * t0 = (const char *) t->data;
        return x0 < t0 + ggml_nbytes(t) && t0 < x0 + ggml_nbytes(x);
    };
    const ggml_tensor * d0 = n[5];
    const ggml_tensor * d1 = n[7];
    const ggml_tensor * d2 = n[9];
    if ((overlap(hh, a) && hh->data != a->data) || (overlap(hh, rr) && hh->data != rr->data)) {
        return 0;
    }
    for (const ggml_tensor * x : { hh, d0, d1, d2 }) {
        for (const ggml_tensor * w : { w0, st, w1, w2 }) {
            if (overlap(x, w)) {
                return 0;
            }
        }
    }
    if (overlap(hh, d0) || overlap(hh, d1) || overlap(hh, d2) || overlap(d0, d1) || overlap(d0, d2) || overlap(d1, d2)) {
        return 0;
    }
    // the Q8_1 rows, where rms_norm_q8_1 would write them: only for a norm whose matmul consumer would take them, and
    // only when nobody quantized that tensor yet (the single path then runs the plain norm, so do we)
    const int64_t ne10_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const size_t  q8_1_size   = ne10_padded * sizeof(block_q8_1)/QK8_1;
    const bool want[2] = { norm_q8_1_match(cgraph, i + 6), norm_q8_1_match(cgraph, i + 8) };
    const ggml_tensor * dq[2] = { d1, d2 };
    bool existed[2] = { true, true };
    for (int j = 0; j < 2; ++j) {
        if (want[j]) {
            ctx.q8_1_cache_get(dq[j], ctx.curr_stream_no, q8_1_size, ncols, 1, 1, 1, ncols, ncols, ncols, existed[j]);
        }
    }
    block_q8_1 * yq[2] = { nullptr, nullptr };
    for (int j = 0; j < 2; ++j) {
        if (!existed[j]) {
            bool found = false;
            yq[j] = (block_q8_1 *) ctx.q8_1_cache_get(dq[j], ctx.curr_stream_no, q8_1_size, ncols, 1, 1, 1,
                                                      ncols, ncols, ncols, found);
            GGML_ASSERT(found);
        }
    }
    float eps0, epsr, eps1, eps2;
    memcpy(&eps0, n[0]->op_params, sizeof(float));
    memcpy(&epsr, n[3]->op_params, sizeof(float));
    memcpy(&eps1, n[6]->op_params, sizeof(float));
    memcpy(&eps2, n[8]->op_params, sizeof(float));
    // GGML_CUDA_FUSE_NORM_HUB_CENSUS=1: one line per process per attention tail the hub takes (INFO, so `-lv 4`), the
    // non-vacuity proof a bit-identical fusion needs.  The reorder that makes it match prints `NORM_HUB ORDER`.
    static const bool census_hub = [] { const char * e = getenv("GGML_CUDA_FUSE_NORM_HUB_CENSUS"); return e != nullptr && atoi(e) != 0; }();
    if (census_hub) {
        static std::set<std::string> seen;
        if (seen.emplace(hh->name).second) {
            GGML_LOG_INFO("NORM_HUB FUSE %s ncols=%d q8_1=%d%d\n", hh->name, (int) ncols,
                    (int) (yq[0] != nullptr), (int) (yq[1] != nullptr));
        }
    }
    const ggml_cuda_kernel_launch_params lp{ dim3(1, 1, 1), dim3(1024, 1, 1), 32 * sizeof(float), ctx.stream() };
    ggml_cuda_kernel_launch(rms_norm_hub_f32<1024>, lp,
        (const float *) a->data, (const float *) rr->data, (const float *) w0->data, (const float *) st->data,
        (const float *) w1->data, (const float *) w2->data,
        (float *) hh->data, (float *) d0->data, (float *) d1->data, (float *) d2->data, yq[0], yq[1],
        (int) ncols, eps0, epsr, scale_r, eps1, eps2);
    return 9;
}

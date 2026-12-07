#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
// Fused hyper-connection mixer tail for qwen4exp (decode/verify band).
//
// Replaces the unfused decode chain (SCALE, SILU, MUL_MAT up, SIGMOID, MUL,
// collapse ADD/SCALE) with one op dispatch. The numerics replicate the unfused
// chain bit for bit:
//   lo_raw = w_down^T xn                       (mmvq Q8_0 dot, M = 1)
//   v      = silu(lo_raw / hc)                 (SCALE then SILU)
//   gate   = sigmoid(w_up^T v)                 (mmvq Q8_0 dot, M = 1)
//   mixed  = (1/hc) * sum_c xn * gate          (collapse of the hc streams)
// The xn -> Q8_1 quantization mirrors quantize_row_q8_1_cuda, and the per-row
// dots replicate mul_mat_vec_q<Q8_0, 1> (block (32, 8), rpb = 1) so the sums
// are bit-identical to the unfused mmvq path.
//
// Token dimension: the ops serve the whole decode/verify band, nt <=
// HC_FUSED_MAX_TOKENS, by mapping the token index onto blockIdx.y (the graph
// gates in src/models/qwen4exp.cpp use the same bound). Every token therefore
// runs exactly the per-token kernel sequence a single-token decode runs, which
// is what makes the band width-invariant; nt == 1 selects t == 0 only and its
// arithmetic is unchanged.

#include "hc-mix.cuh"
#include "mmvf.cuh"
#include "mmb.cuh"

#include "convert.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "common-rdna-host.cuh"

// Upper bound of the decode/verify band these fused ops serve (see the header
// comment).  The graphs in src/models/qwen4exp.cpp gate the fused path on the
// same bound; a verify batch is --spec-draft-n-max + 1 tokens and the
// greedy-purity guarantee is defined over that band (GREEDY-PURITY.md).
static constexpr int64_t HC_FUSED_MAX_TOKENS = 8;
// The BF16 variant (Flash-Next GSQ-RCO) and the combine serve a wider band: several concurrent speculative streams
// verify 9-16 tokens per step, where the unfused chain is the generic mmvf (~1.5x the fused time per layer).  The
// BF16 mixer runs such a batch as chunks of HC_FUSED_MAX_TOKENS tokens; every token is computed independently with
// the K-only block sizes of the unfused chain, so the band stays width-invariant (src/models/qwen4exp.cpp gates on
// the same bound).
static constexpr int64_t HC_BF16_MAX_TOKENS = 16;

// BF16-stream helpers: the unfused chain stores every BF16 op boundary as BF16, so a
// fused kernel replaying that chain must round exactly where the chain's cast does
// (ggml_cuda_cast<nv_bfloat16>, the same rounding every chain kernel uses).  The
// internal scratch buffers stay F32 arrays holding the BF16-rounded values, so the
// kernels' float arithmetic (and every existing F32-path expression) is unchanged.
static __device__ __forceinline__ float hc_bf16_round(const float v) {
    return ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(v));
}

template <typename T>
static __device__ __forceinline__ float hc_stream_load(const T * p) {
    return ggml_cuda_cast<float>(*p);
}


// Grouped RMSNorm over the hc streams plus the gamma scale (w_norm). One
// block of 1024 threads per stream row; the reduction mirrors rms_norm_f32
// (blockDim 1024, warp shuffles then one final warp pass over the 32 warp
// sums) and the gamma multiply keeps the rms output's separate rounding, so
// xn is bit-identical to the unfused RMS + MUL chain.
// grouped RMSNorm + gamma (the xn stream) with the Q8_1 quantize of xn merged
// in: one block per stream computes xn then quantizes its own q8_1 groups (the
// quantize pattern mirrors quantize_q8_1: one warp per 32-value group, amax
// reduction, d = amax/127, roundf(x/d), sum), so the op runs one fewer kernel.
// n_embd must be divisible by 32.
// Token dimension: `t` (blockIdx.y) selects the token; every per-token pointer is offset by
// that token's row in the packed scratch buffers (strides from the launcher).  At nt == 1 only
// t == 0 exists, so the arithmetic is unchanged.
template <typename T>
static __global__ void hc_mix_rms_gamma_quant(
        const T * x, const float * w_norm, float * xn, block_q8_1 * y,
        const int n_embd, const float eps,
        const int64_t x_stride_t, const int64_t xn_stride_t, const int64_t y_stride_t) {
    constexpr bool bf16 = std::is_same_v<T, nv_bfloat16>;
    const int c   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const T * xs = x + (int64_t) t*x_stride_t + (int64_t) c*n_embd;

    // thread tid owns columns tid + k*blockDim.x in all three passes (group g = tid/32 + k*blockDim.x/32 covers
    // exactly those columns), so x and xn stay in registers instead of being re-read from global memory
    constexpr int max_k = 8;
    const bool in_regs = n_embd <= max_k*(int) blockDim.x;
    float xr[max_k];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < max_k; ++k) {
        const int col = tid + k*blockDim.x;
        if (in_regs && col < n_embd) {
            xr[k] = hc_stream_load(&xs[col]);
            tmp += xr[k]*xr[k];
        }
    }
    if (!in_regs) {
        for (int col = tid; col < n_embd; col += blockDim.x) {
            const float xi = hc_stream_load(&xs[col]);
            tmp += xi*xi;
        }
    }
    __shared__ float s_sum[32];
    tmp = block_reduce<block_reduce_method::SUM>(tmp, s_sum);

    const float scale = rsqrtf(tmp / (float) n_embd + eps);
    float * xo = xn + (int64_t) t*xn_stride_t + (int64_t) c*n_embd;
#pragma unroll
    for (int k = 0; k < max_k; ++k) {
        const int col = tid + k*blockDim.x;
        if (in_regs && col < n_embd) {
            const float r = scale * xr[k];
            float v = r * w_norm[(int64_t) c*n_embd + col];
            if constexpr (bf16) v = hc_bf16_round(v);
            xr[k] = v;
            xo[col] = xr[k];
        }
    }
    if (!in_regs) {
        for (int col = tid; col < n_embd; col += blockDim.x) {
            const float r = scale * hc_stream_load(&xs[col]);
            float v = r * w_norm[(int64_t) c*n_embd + col];
            if constexpr (bf16) v = hc_bf16_round(v);
            xo[col] = v;
        }
        __syncthreads();
    }

    // the BF16 variant (y == nullptr) only needs xn
    if (y == nullptr) {
        return;
    }

    // quantize this stream's q8_1 groups (n_embd/32 groups, one warp each)
    const int n_groups = n_embd / 32;
    const auto quant_group = [&](const int g, const float xv) {
        float amax = fabsf(xv);
        amax = warp_reduce_max<32>(amax);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xv / d);
        const int isum = warp_reduce_sum<32, true>((int) q);
        y[(int64_t) t*y_stride_t + (int64_t) c*n_groups + g].qs[lane] = q;
        if (lane == 0) {
            y[(int64_t) t*y_stride_t + (int64_t) c*n_groups + g].ds = make_half2(d, d * isum);
        }
    };
    if (in_regs) {
#pragma unroll
        for (int k = 0; k < max_k; ++k) {
            const int g = tid/32 + k*(blockDim.x/32);
            if (g < n_groups) {
                quant_group(g, xr[k]);
            }
        }
    } else {
        for (int g = tid / 32; g < n_groups; g += blockDim.x / 32) {
            quant_group(g, xo[g*32 + lane]);
        }
    }
}

// The shared-expert gate of qwen4exp (MUL_MAT(w [K, 1], y) -> SIGMOID -> MUL(x, .) -> ADD(r, .) = block_out) computed in
// the combine that reads block_out (ggml_cuda_hc_shexp_fold_try_fuse) instead of by its own mul_mat_vec_f launch: the
// block's first 256 threads are that launch's block (block_size 256, the size its picker takes for K = 2048 on wave32)
// for this block's token -- the same float2 mad loop over the one weight row, the warp butterfly, one slot per warp and
// warp 0's butterfly over the 8 sums and 24 zeros (the single-column and the batched reduction are this same arithmetic,
// each with its own butterfly instantiation) -- then mmvf_op_sigmoid's expression.  The caller forms r + x*sig with the
// contraction off, as the sig_mul_add epilogue does.  Bit-identical to the launch it replaces.
template <typename T_y>
static __device__ __forceinline__ float hc_shg_sig(const hc_shg_args & a, const int t, float * s_part, float * s_sig) {
    const int tid = threadIdx.x;
    if (tid < 256) {
        const float2 * x2 = (const float2 *) a.w;
        float sumf = 0.0f;
#pragma unroll 4
        for (int col2 = tid; col2 < a.ncols2; col2 += 256) {
            const float2 tmpx = x2[col2];
            float2 tmpy;
            if constexpr (std::is_same_v<T_y, nv_bfloat16>) {
                tmpy = ggml_cuda_cast<float2>(((const nv_bfloat162 *) a.y)[(int64_t) t*a.y_stride2 + col2]);
            } else {
                tmpy = ((const float2 *) a.y)[(int64_t) t*a.y_stride2 + col2];
            }
            ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
        }
        sumf = warp_reduce_sum<32, true>(sumf);
        if (tid % 32 == 0) {
            s_part[tid/32] = sumf;
        }
    }
    __syncthreads();
    if (tid < 32) {
        float v = tid < 8 ? s_part[tid] : 0.0f;
        v = a.one_col ? warp_reduce_sum<32, true>(v) : warp_reduce_sum<32>(v);
        if (tid == 0) {
            *s_sig = 1.0f / (1.0f + expf(-v));
        }
    }
    __syncthreads();
    return *s_sig;
}

// hc_combine (the residual-stream combine of the previous block) fused into the BF16 hc_mix norm that reads it: block
// (c, t) computes stream c of token t of the combine exactly as hc_combine_kernel does (w = 2*sigmoid(inject[c]),
// res + bo*w), writes it (the combine result is still the next combine's residual), and keeps the values in registers
// for the grouped RMSNorm + gamma, whose per-thread columns and block reduction are hc_mix_rms_gamma_quant's.  Same
// values, same order: bit-identical to the two kernels.  Only the in-register shape (n_embd <= 8*blockDim.x).
template <bool SHG, typename T = float>   // SHG: block_out is the shared-expert gate chain's ADD, computed here (hc_shg_sig)
static __global__ void hc_mix_combine_rms_gamma(
        const T * residual, const T * block_out, const T * inject, T * comb,
        const float * w_norm, float * xn, const int n_embd, const int hc, const float eps,
        const int64_t res_stride_t, const int64_t bo_stride_t, const int64_t inject_stride_t,
        const int64_t comb_stride_t, const int64_t xn_stride_t, const hc_shg_args shg) {
    constexpr bool bf16 = std::is_same_v<T, nv_bfloat16>;
    const int c   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    // `inject` carries the 1/hc-scaled scatter logit (build_hc_mix applies the scale, exactly as the
    // unfused chain's SCALE node does), so only the 2*sigmoid is left here -- see hc_combine_kernel.
    const float s = hc_stream_load(&inject[(int64_t) t*inject_stride_t + c]);
    float sig = 1.0f / (1.0f + expf(-s));
    if constexpr (bf16) sig = hc_bf16_round(sig);
    float w = sig * 2.0f;
    if constexpr (bf16) w = hc_bf16_round(w);

    const T * res = residual  + (int64_t) t*res_stride_t + (int64_t) c*n_embd;
    const T * bo  = block_out + (int64_t) t*bo_stride_t;
    T       * dt  = comb      + (int64_t) t*comb_stride_t + (int64_t) c*n_embd;
    float shg_sig = 0.0f;
    if constexpr (SHG) {
        __shared__ float s_shg_part[8];
        __shared__ float s_shg_sig;
        shg_sig = shg.bf16_y ? hc_shg_sig<nv_bfloat16>(shg, t, s_shg_part, &s_shg_sig)
                             : hc_shg_sig<float>(shg, t, s_shg_part, &s_shg_sig);
    }

    constexpr int max_k = 8;
    float xr[max_k];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < max_k; ++k) {
        const int col = tid + k*blockDim.x;
        if (col < n_embd) {
            // hc_combine_kernel's product is not contracted into the add (its separate pp loop): keep it out of
            // an fma here too
            {
#pragma clang fp contract(off)
                float v;
                if constexpr (SHG) {
                    const float sx = hc_stream_load((const T *) shg.x + (int64_t) t*shg.x_stride + col);
                    const float sr = hc_stream_load((const T *) shg.r + (int64_t) t*shg.r_stride + col);
                    if constexpr (bf16) {
                        const float prod = hc_bf16_round(sx * shg_sig);
                        const float bv   = hc_bf16_round(sr + prod);
                        const float cp   = hc_bf16_round(bv * w);
                        v = hc_bf16_round(hc_stream_load(&res[col]) + cp);
                    } else {
                        const float bv = sr + sx * shg_sig;
                        v = hc_stream_load(&res[col]) + bv * w;
                    }
                } else {
                    float prod = hc_stream_load(&bo[col]) * w;
                    if constexpr (bf16) prod = hc_bf16_round(prod);
                    v = hc_stream_load(&res[col]) + prod;
                    if constexpr (bf16) v = hc_bf16_round(v);
                }
                xr[k] = v;
            }
            dt[col] = ggml_cuda_cast<T>(xr[k]);
            tmp += xr[k]*xr[k];
        }
    }
    __shared__ float s_sum[32];
    tmp = block_reduce<block_reduce_method::SUM>(tmp, s_sum);

    const float scale = rsqrtf(tmp / (float) n_embd + eps);
    float * xo = xn + (int64_t) t*xn_stride_t + (int64_t) c*n_embd;
#pragma unroll
    for (int k = 0; k < max_k; ++k) {
        const int col = tid + k*blockDim.x;
        if (col < n_embd) {
            const float r = scale * xr[k];
            float v = r * w_norm[(int64_t) c*n_embd + col];
            if constexpr (bf16) v = hc_bf16_round(v);
            xo[col] = v;
        }
    }
}

// The Q8_0 mixer's counterpart (a separate kernel, so the BF16 one above stays untouched): the combine and the
// grouped RMSNorm + gamma exactly as hc_mix_combine_rms_gamma, then the Q8_1 quantize of xn for the down dots exactly
// as hc_mix_rms_gamma_quant's in-register branch (same thread -> column -> group mapping), i.e. bit-identical to
// hc_combine_kernel + hc_mix_rms_gamma_quant.  Needs blockDim 1024, n_embd % 32 == 0 and n_embd <= 8*1024.
// KN > 0 (RDNA3_0/RDNA4, n_embd == KN*1024): every input load (inject, res, bo or the SHG r/x, w_norm) is issued at
// kernel entry, before the SHG gate dot, the comb stores and the block reduction, instead of behind them (comb may
// alias residual for the compiler).  Each thread reads only the columns it writes itself, so the values and the
// arithmetic are the KN == 0 kernel's exactly.
// L2 prefetch of the NEXT launch's weights by extra blocks of a launch whose DRAM is otherwise idle (RDNA3_0/RDNA4, Qwen4-35B-A3B
// hc sites): the combine launch fetches w_down for the down launch, the down launch (its w_down then warm) fetches w_up
// for the up launch.  Wide loads, all in flight, the values unused: nothing any launch computes changes.  Block pb of
// NTH threads reads int4 words [pb*NTH*HC_PF_K, (pb+1)*NTH*HC_PF_K) of the pf_n words.  HC_PF_K 8 keeps every block of
// both launches resident in one dispatch round (4: the extra blocks spill into a second round; 16: more VGPRs).
#define HC_PF_K 8
template <int NTH = 256>
static __device__ __forceinline__ void hc_prefetch_l2(const int4 * pf, const int pf_n, const int tid, const int pb = (int) blockIdx.x) {
    const int base = pb*NTH*HC_PF_K + tid;
    int4 v[HC_PF_K];
#pragma unroll
    for (int i = 0; i < HC_PF_K; ++i) {
        const int idx = base + NTH*i;
        v[i] = idx < pf_n ? pf[idx] : make_int4(0, 0, 0, 0);
    }
    int acc = 0;
#pragma unroll
    for (int i = 0; i < HC_PF_K; ++i) {
        acc ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
    }
#if defined(__HIP_PLATFORM_AMD__)
    asm volatile("" : : "v"(acc));   // the loads must stay: their values are only used here
#else
    (void) acc;                       // never launched off AMD (the host gate is RDNA3_0/RDNA4)
#endif
}

template <bool SHG, int KN = 0, typename T = float>   // SHG: as hc_mix_combine_rms_gamma's
static __global__ void hc_mix_combine_rms_gamma_q8(
        const T * residual, const T * block_out, const T * inject, T * comb,
        const float * w_norm, float * xn, block_q8_1 * y, const int n_embd, const int hc, const float eps,
        const int64_t res_stride_t, const int64_t bo_stride_t, const int64_t inject_stride_t,
        const int64_t comb_stride_t, const int64_t xn_stride_t, const int64_t y_stride_t, const hc_shg_args shg,
        const int4 * pf = nullptr, const int pf_n = 0) {
    constexpr bool bf16 = std::is_same_v<T, nv_bfloat16>;
    const int c    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;

    if constexpr (KN > 0) {
        if (c >= hc) {
            // the blocks past hc: L2 prefetch of the down launch's weights (see hc_prefetch_l2)
            hc_prefetch_l2<1024>(pf, pf_n, tid, (c - hc) + ((int) gridDim.x - hc)*t);
            return;
        }
        const float s = hc_stream_load(&inject[(int64_t) t*inject_stride_t + c]);
        const T * res = residual  + (int64_t) t*res_stride_t + (int64_t) c*n_embd;
        const T * bo  = block_out + (int64_t) t*bo_stride_t;
        T       * dt  = comb      + (int64_t) t*comb_stride_t + (int64_t) c*n_embd;
        float rv[KN], bv0[KN], bv1[KN], wn[KN];
#pragma unroll
        for (int k = 0; k < KN; ++k) {
            const int col = tid + k*1024;
            rv[k] = hc_stream_load(&res[col]);
            if constexpr (SHG) {
                bv0[k] = hc_stream_load((const T *) shg.r + (int64_t) t*shg.r_stride + col);
                bv1[k] = hc_stream_load((const T *) shg.x + (int64_t) t*shg.x_stride + col);
            } else {
                bv0[k] = hc_stream_load(&bo[col]);
                bv1[k] = 0.0f;
            }
            wn[k] = w_norm[(int64_t) c*n_embd + col];
        }
        float sig = 1.0f / (1.0f + expf(-s));
        if constexpr (bf16) sig = hc_bf16_round(sig);
        float w = sig * 2.0f;
        if constexpr (bf16) w = hc_bf16_round(w);
        float shg_sig = 0.0f;
        if constexpr (SHG) {
            __shared__ float s_shg_part[8];
            __shared__ float s_shg_sig;
            shg_sig = shg.bf16_y ? hc_shg_sig<nv_bfloat16>(shg, t, s_shg_part, &s_shg_sig)
                                 : hc_shg_sig<float>(shg, t, s_shg_part, &s_shg_sig);
        }
        float xr[KN];
        float tmp = 0.0f;
#pragma unroll
        for (int k = 0; k < KN; ++k) {
            {
#pragma clang fp contract(off)
                if constexpr (SHG) {
                    if constexpr (bf16) {
                        const float prod = hc_bf16_round(bv1[k] * shg_sig);
                        const float bv   = hc_bf16_round(bv0[k] + prod);
                        const float cp   = hc_bf16_round(bv * w);
                        xr[k] = hc_bf16_round(rv[k] + cp);
                    } else {
                        const float bv = bv0[k] + bv1[k] * shg_sig;
                        xr[k] = rv[k] + bv * w;
                    }
                } else {
                    float prod = bv0[k] * w;
                    if constexpr (bf16) prod = hc_bf16_round(prod);
                    xr[k] = rv[k] + prod;
                    if constexpr (bf16) xr[k] = hc_bf16_round(xr[k]);
                }
            }
        }
        // the KN == 0 kernel's sum of squares, spelled out: 0 + x0*x0 is x0*x0, then fma(xk, xk, tmp) in k order (in
        // one basic block the compiler may otherwise fuse the other product of x0*x0 + x1*x1)
        {
#pragma clang fp contract(off)
            tmp = xr[0]*xr[0];
        }
#pragma unroll
        for (int k = 1; k < KN; ++k) {
            tmp = fmaf(xr[k], xr[k], tmp);
        }
#pragma unroll
        for (int k = 0; k < KN; ++k) {
            dt[tid + k*1024] = ggml_cuda_cast<T>(xr[k]);
        }
        __shared__ float s_sum_k[32];
        tmp = block_reduce<block_reduce_method::SUM>(tmp, s_sum_k);

        const float scale = rsqrtf(tmp / (float) n_embd + eps);
        float * xo = xn + (int64_t) t*xn_stride_t + (int64_t) c*n_embd;
#pragma unroll
        for (int k = 0; k < KN; ++k) {
            // in one basic block with the quantize's warp sum the product would be contracted into its first add
            // (an fma the KN == 0 kernel, whose loops are separate conditional blocks, never forms)
#pragma clang fp contract(off)
            const float r = scale * xr[k];
            float v = r * wn[k];
            if constexpr (bf16) v = hc_bf16_round(v);
            xr[k] = v;
        }
        const int n_groups = KN*32;
#pragma unroll
        for (int k = 0; k < KN; ++k) {
            const int g = tid/32 + k*32;
            const float xv = xr[k];
            float amax = fabsf(xv);
            amax = warp_reduce_max<32>(amax);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xv / d);
            const int isum = warp_reduce_sum<32, true>((int) q);
            xo[tid + k*1024] = xv;
            y[(int64_t) t*y_stride_t + (int64_t) c*n_groups + g].qs[lane] = q;
            if (lane == 0) {
                y[(int64_t) t*y_stride_t + (int64_t) c*n_groups + g].ds = make_half2(d, d * isum);
            }
        }
        return;
    }

    const float s = hc_stream_load(&inject[(int64_t) t*inject_stride_t + c]);
    float sig = 1.0f / (1.0f + expf(-s));
    if constexpr (bf16) sig = hc_bf16_round(sig);
    float w = sig * 2.0f;
    if constexpr (bf16) w = hc_bf16_round(w);

    const T * res = residual  + (int64_t) t*res_stride_t + (int64_t) c*n_embd;
    const T * bo  = block_out + (int64_t) t*bo_stride_t;
    T       * dt  = comb      + (int64_t) t*comb_stride_t + (int64_t) c*n_embd;
    float shg_sig = 0.0f;
    if constexpr (SHG) {
        __shared__ float s_shg_part[8];
        __shared__ float s_shg_sig;
        shg_sig = shg.bf16_y ? hc_shg_sig<nv_bfloat16>(shg, t, s_shg_part, &s_shg_sig)
                             : hc_shg_sig<float>(shg, t, s_shg_part, &s_shg_sig);
    }

    constexpr int max_k = 8;
    float xr[max_k];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < max_k; ++k) {
        const int col = tid + k*blockDim.x;
        if (col < n_embd) {
            {
#pragma clang fp contract(off)
                if constexpr (SHG) {
                    const float sx = hc_stream_load((const T *) shg.x + (int64_t) t*shg.x_stride + col);
                    const float sr = hc_stream_load((const T *) shg.r + (int64_t) t*shg.r_stride + col);
                    if constexpr (bf16) {
                        const float prod = hc_bf16_round(sx * shg_sig);
                        const float bv   = hc_bf16_round(sr + prod);
                        const float cp   = hc_bf16_round(bv * w);
                        xr[k] = hc_bf16_round(hc_stream_load(&res[col]) + cp);
                    } else {
                        const float bv = sr + sx * shg_sig;
                        xr[k] = hc_stream_load(&res[col]) + bv * w;
                    }
                } else {
                    float prod = hc_stream_load(&bo[col]) * w;
                    if constexpr (bf16) prod = hc_bf16_round(prod);
                    xr[k] = hc_stream_load(&res[col]) + prod;
                    if constexpr (bf16) xr[k] = hc_bf16_round(xr[k]);
                }
            }
            dt[col] = ggml_cuda_cast<T>(xr[k]);
            tmp += xr[k]*xr[k];
        }
    }
    __shared__ float s_sum[32];
    tmp = block_reduce<block_reduce_method::SUM>(tmp, s_sum);

    const float scale = rsqrtf(tmp / (float) n_embd + eps);
    float * xo = xn + (int64_t) t*xn_stride_t + (int64_t) c*n_embd;
#pragma unroll
    for (int k = 0; k < max_k; ++k) {
        const int col = tid + k*blockDim.x;
        if (col < n_embd) {
            const float r = scale * xr[k];
            float v = r * w_norm[(int64_t) c*n_embd + col];
            if constexpr (bf16) v = hc_bf16_round(v);
            xr[k] = v;
            xo[col] = xr[k];
        }
    }

    const int n_groups = n_embd / 32;
#pragma unroll
    for (int k = 0; k < max_k; ++k) {
        const int g = tid/32 + k*(blockDim.x/32);
        if (g < n_groups) {
            const float xv = xr[k];
            float amax = fabsf(xv);
            amax = warp_reduce_max<32>(amax);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xv / d);
            const int isum = warp_reduce_sum<32, true>((int) q);
            y[(int64_t) t*y_stride_t + (int64_t) c*n_groups + g].qs[lane] = q;
            if (lane == 0) {
                y[(int64_t) t*y_stride_t + (int64_t) c*n_groups + g].ds = make_half2(d, d * isum);
            }
        }
    }
}

// One Q8_0 matrix-vector product against the pre-quantized Q8_1 input, rpb =
// 1 (one row per block, K fills the thread groups). The grid covers the lo
// rows (w_down, K = hc_dim) and then the inject rows (w_inject, K = hc_dim);
// the accumulation is the mul_mat_vec_q rpb=1 clone, bit-identical to the
// unfused mmvq path.  `t` (blockIdx.y) is the token; the weights are shared, the
// per-token q8_1 input and the output rows are offset by that token's scratch rows
// (`lo` is packed at hc_lr, `inject` lives in the dst tail so it carries the dst row
// stride).
static __global__ void hc_mix_down_dots(
        const block_q8_0 * w_down, float * lo, const int nrows_down,
        const block_q8_0 * w_inject, float * inject, const int nrows_inject,
        const block_q8_1 * y, const int blocks_per_row,
        const int64_t y_stride_t, const int64_t lo_stride_t, const int64_t inject_stride_t,
        block_q8_1 * y_v, const int blocks_up, const float inv_hc, unsigned int * done,
        const float * xn, const float * w_inject_f32, const int nrows_inject_f32, const int ncols2, const int64_t xn_stride_t) {
    // the F32 inject rows are the FIRST nrows_inject_f32 blocks: each reads a whole hc_dim row, ~10x a down row, so
    // at the end of the grid they ran last and stretched its tail
    const int row = (int) blockIdx.x - nrows_inject_f32;
    const int t   = blockIdx.y;
    if (row < 0) {
        // F32 inject rows (GGML_CUDA_HC_INJECT_DOWN, with the fused up+collapse): hc_mix_collapse_inject's inject
        // block verbatim (256 threads, tid = 32*y + x is its threadIdx.x), the 1/hc-scaled logit into the inject tail
        const int r   = (int) blockIdx.x;
        const int tid = 32*threadIdx.y + threadIdx.x;
        const float2 * x2 = (const float2 *) (xn + (int64_t) t*xn_stride_t);
        const float2 * w2 = (const float2 *) (w_inject_f32 + (int64_t) r*2*ncols2);
        float sumf = 0.0f;
        for (int col2 = tid; col2 < ncols2; col2 += 256) {
            const float2 tmpx = x2[col2];
            const float2 tmpw = w2[col2];
            sumf += tmpx.x*tmpw.x;
            sumf += tmpx.y*tmpw.y;
        }
        sumf = warp_reduce_sum<32>(sumf);
        __shared__ float buf[32];
        if (tid < 32) {
            buf[tid] = 0.0f;
        }
        __syncthreads();
        buf[tid/32] = sumf;
        __syncthreads();
        if (tid < 32) {
            sumf = buf[tid];
            sumf = warp_reduce_sum<32>(sumf);
            if (tid == 0) {
                inject[(int64_t) t*inject_stride_t + r] = sumf * inv_hc;
            }
        }
        return;
    }
    const bool is_inject = row >= nrows_down;
    const int r = is_inject ? row - nrows_down : row;
    const block_q8_0 * w = is_inject ? w_inject : w_down;
    float * dst = is_inject ? inject + (int64_t) t*inject_stride_t : lo + (int64_t) t*lo_stride_t;
    const block_q8_1 * y_t = y + (int64_t) t*y_stride_t;

    constexpr int qi  = QI8_0;             // 8
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    const int tid      = 32*threadIdx.y + threadIdx.x;
    const int n_groups = 8*32 / (qi/vdr);
    const int n_items  = blocks_per_row;

    float acc = 0.0f;
    const int kqs = vdr * (tid % (qi/vdr));
    for (int it = tid / (qi/vdr); it < n_items; it += n_groups) {
        acc += vec_dot_q8_0_q8_1(w + (int64_t) r*blocks_per_row, &y_t[it], it, kqs);
    }

    acc = warp_reduce_sum<32>(acc);
    __shared__ float tmp_shared[7];
    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y-1] = acc;
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int l = 0; l < 7; ++l) {
        acc += tmp_shared[l];
    }
    if (threadIdx.x == 0) {
        // the inject rows publish the 1/hc-scaled logit its combine consumes (the unfused chain's
        // SCALE before the sigmoid); the lo rows stay raw, their 1/hc belongs to silu
        dst[r] = is_inject ? acc * inv_hc : acc;
    }
    if (y_v == nullptr || is_inject) {
        return;
    }
    // v = silu(lo/hc) quantized once here instead of in every up-dot block: the block that
    // completes the 32 lo rows of a q8_1 group (per-token counter) quantizes that group with
    // warp 0. Same arithmetic as the up-dot prologue, so y_v is bit-identical to it.
    const int kb = r / 32;
    unsigned int prev = 0;
    if (threadIdx.x == 0) {
        __threadfence();
        prev = atomicAdd(&done[t*blocks_up + kb], 1u);
    }
    prev = ggml_cuda_shfl(prev, 0, 32);
    if (prev != 31) {
        return;
    }
    __threadfence();
    const int lane = threadIdx.x;
    const float x = ggml_cuda_op_silu_single(GGML_CUDA_NT_LOAD(&lo[(int64_t) t*lo_stride_t + kb*32 + lane]) * inv_hc);
    float amax = fabsf(x);
    amax = warp_reduce_max<32>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(x / d);
    const int isum = warp_reduce_sum<32, true>((int) q);
    y_v[t*blocks_up + kb].qs[lane] = q;
    if (lane == 0) {
        y_v[t*blocks_up + kb].ds = make_half2(d, d * isum);
        // this block made the group's 32nd and last increment: reset the counter for the next launch, so a
        // persistent (zero-once) counter buffer needs no memset per call
        done[t*blocks_up + kb] = 0;
    }
}

// hc_mix_down_dots with every token of the band in one block: grid (rows, 1) instead of
// (rows, NT), so each weight row is read once per call instead of once per token.  Per token the thread item
// order, the dp4a dot (vec_dot_q8_0_q8_1's v/u loads and impl), the warp butterfly and the fixed-order sum of
// the 8 warp partials are the per-token kernel's, so lo / inject / y_v are bit-identical to it.  The done
// counters stay per (token, q8 group); this block increments the counter of every token and finishes the
// groups it completes.  GGML_CUDA_HC_DOWN_MT=0: the per-token grid.
// BPR > 0 (RDNA3_0/RDNA4, blocks_per_row == BPR): the K loop has a compile-time trip count, so it unrolls and every
// thread's weight / q8_1 loads are in flight together; the finisher loads lo for all tokens before its first y_v
// store.  Same items in the same order per thread, same sums: bit-identical to BPR == 0.
template <int NT, int BPR = 0>
static __global__ void hc_mix_down_dots_mt(
        const block_q8_0 * w_down, float * lo, const int nrows_down,
        const block_q8_0 * w_inject, float * inject, const int nrows_inject,
        const block_q8_1 * y, const int blocks_per_row_rt,
        const int64_t y_stride_t, const int64_t lo_stride_t, const int64_t inject_stride_t,
        block_q8_1 * y_v, const int blocks_up, const float inv_hc, unsigned int * done,
        const float * xn, const float * w_inject_f32, const int nrows_inject_f32, const int ncols2, const int64_t xn_stride_t,
        const int4 * pf = nullptr, const int pf_n = 0, const int pf_blocks = 0) {
    // the F32 inject rows keep one block per (row, token): each reads a whole hc_dim row (~10x a down row), so a
    // token loop there would set the grid's tail; they are the first nrows_inject_f32*NT blocks
    const int blocks_per_row = BPR > 0 ? BPR : blocks_per_row_rt;
    const int tid = 32*threadIdx.y + threadIdx.x;
    if constexpr (BPR > 0) {
        if ((int) blockIdx.x < pf_blocks) {
            hc_prefetch_l2(pf, pf_n, tid);
            return;
        }
    }
    const int bid = (int) blockIdx.x - (BPR > 0 ? pf_blocks : 0);
    const int row = bid - nrows_inject_f32*NT;
    if (row < 0) {
        // the per-token kernel's F32 inject block verbatim
        const int r = bid / NT;
        const int t = bid % NT;
        const float2 * x2 = (const float2 *) (xn + (int64_t) t*xn_stride_t);
        const float2 * w2 = (const float2 *) (w_inject_f32 + (int64_t) r*2*ncols2);
        float sumf = 0.0f;
        for (int col2 = tid; col2 < ncols2; col2 += 256) {
            const float2 tmpx = x2[col2];
            const float2 tmpw = w2[col2];
            sumf += tmpx.x*tmpw.x;
            sumf += tmpx.y*tmpw.y;
        }
        sumf = warp_reduce_sum<32>(sumf);
        __shared__ float buf[32];
        if (tid < 32) {
            buf[tid] = 0.0f;
        }
        __syncthreads();
        buf[tid/32] = sumf;
        __syncthreads();
        if (tid < 32) {
            sumf = buf[tid];
            sumf = warp_reduce_sum<32>(sumf);
            if (tid == 0) {
                inject[(int64_t) t*inject_stride_t + r] = sumf * inv_hc;
            }
        }
        return;
    }
    const bool is_inject = row >= nrows_down;
    const int r = is_inject ? row - nrows_down : row;
    const block_q8_0 * w = (is_inject ? w_inject : w_down) + (int64_t) r*blocks_per_row;

    constexpr int qi  = QI8_0;             // 8
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    const int n_groups = 8*32 / (qi/vdr);
    const int kqs = vdr * (tid % (qi/vdr));

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
    }
    for (int it = tid / (qi/vdr); it < blocks_per_row; it += n_groups) {
        const block_q8_0 * bq8_0 = w + it;
        int v[vdr];
#pragma unroll
        for (int i = 0; i < vdr; ++i) {
            v[i] = get_int_b2(bq8_0->qs, kqs + i);
        }
        const float d0 = bq8_0->d;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const block_q8_1 * bq8_1 = y + (int64_t) t*y_stride_t + it;
            int u[vdr];
#pragma unroll
            for (int i = 0; i < vdr; ++i) {
                u[i] = get_int_b4(bq8_1->qs, kqs + i);
            }
            acc[t] += vec_dot_q8_0_q8_1_impl<float, vdr>(v, u, d0, __low2half(bq8_1->ds));
        }
    }

    __shared__ float tmp_shared[7][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_reduce_sum<32>(acc[t]);
        if (threadIdx.y > 0 && threadIdx.x == 0) {
            tmp_shared[threadIdx.y-1][t] = acc[t];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int l = 0; l < 7; ++l) {
            acc[t] += tmp_shared[l][t];
        }
        if (threadIdx.x == 0) {
            float * dst = is_inject ? inject + (int64_t) t*inject_stride_t : lo + (int64_t) t*lo_stride_t;
            dst[r] = is_inject ? acc[t] * inv_hc : acc[t];
        }
    }
    if (y_v == nullptr || is_inject) {
        return;
    }
    // one counter per q8_1 group (done[kb]), not per (token, group): this block wrote lo[t][r] for every token
    // above, so the group's 32nd increment means all NT groups are complete; y_v depends on lo only (bit-identical)
    const int kb   = r / 32;
    const int lane = threadIdx.x;
    unsigned int prev = 0;
    if (lane == 0) {
        __threadfence();
        prev = atomicAdd(&done[kb], 1u);
    }
    prev = ggml_cuda_shfl(prev, 0, 32);
    if (prev != 31) {
        return;
    }
    __threadfence();
    float lov[NT];
    if constexpr (BPR > 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            lov[t] = GGML_CUDA_NT_LOAD(&lo[(int64_t) t*lo_stride_t + kb*32 + lane]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float x = ggml_cuda_op_silu_single((BPR > 0 ? lov[t] : GGML_CUDA_NT_LOAD(&lo[(int64_t) t*lo_stride_t + kb*32 + lane])) * inv_hc);
        float amax = fabsf(x);
        amax = warp_reduce_max<32>(amax);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(x / d);
        const int isum = warp_reduce_sum<32, true>((int) q);
        y_v[t*blocks_up + kb].qs[lane] = q;
        if (lane == 0) {
            y_v[t*blocks_up + kb].ds = make_half2(d, d * isum);
        }
    }
    if (lane == 0) {
        done[kb] = 0;   // reset for the next launch (zero-once persistent counters)
    }
}

// Exact Q8_0 down dots for the Q8_0-up and Q6_K-up classes: replay the unfused chain's mul_mat_vec_q_ksplit row
// arithmetic (same item mapping, same per-lane accumulation, same cross-warp reduction order)
// with the chain's per-arch nwarps (1 RDNA4, 2 RDNA3_5, 8 RDNA3_0).  A block holds one weight row
// and computes all NT tokens; every token keeps its own sequential K order, so the result is
// bit-identical to the unfused chain at every width of the decode/verify band.
// When y_v != nullptr the lo rows also produce the Q8_1 of v = silu(lo/hc) once per 32-row group (the
// down_mt finisher's counter protocol, same arithmetic as hc_mix_quant_v_exact -- one launch fewer).
template <int NT, int NW, int BPR = 0, typename T = float>
static __global__ void __launch_bounds__(32*NW, 1) hc_mix_down_dots_exact(
        const block_q8_0 * w_down, float * lo, const int nrows_down,
        const block_q8_0 * w_inject, T * inject, const int nrows_inject,
        const block_q8_1 * y, const int blocks_per_row,
        const int64_t y_stride_t, const int64_t lo_stride_t, const int64_t inject_stride_t,
        const float inv_hc,
        const int4 * pf = nullptr, const int pf_n = 0, const int pf_blocks = 0,
        block_q8_1 * y_v = nullptr, const int blocks_up = 0, unsigned int * done = nullptr) {
    constexpr bool bf16 = std::is_same_v<T, nv_bfloat16>;
    constexpr int qi  = QI8_0;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    const int tid      = 32*threadIdx.y + threadIdx.x;
    if constexpr (BPR > 0) {
        if (pf != nullptr && (int) blockIdx.x < pf_blocks) {
            hc_prefetch_l2<32*NW>(pf, pf_n, tid);
            return;
        }
    }
    const int row = (int) blockIdx.x - (BPR > 0 ? pf_blocks : 0);
    const bool is_inject = row >= nrows_down;
    const int r = is_inject ? row - nrows_down : row;
    const block_q8_0 * w = (is_inject ? w_inject : w_down) + (int64_t) r*blocks_per_row;
    const int n_groups = vdr * NW * 32 / qi;
    const int kqs      = vdr * (tid % (qi/vdr));
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
    }
    const auto dot_k = [&](const int kbx) {
        const block_q8_0 * bq8_0 = w + kbx;
        int v[vdr];
#pragma unroll
        for (int i = 0; i < vdr; ++i) {
            v[i] = get_int_b2(bq8_0->qs, kqs + i);
        }
        const float d0 = bq8_0->d;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const block_q8_1 * bq8_1 = y + (int64_t) t*y_stride_t + kbx;
            int u[vdr];
#pragma unroll
            for (int i = 0; i < vdr; ++i) {
                u[i] = get_int_b4(bq8_1->qs, kqs + i);
            }
            acc[t] += vec_dot_q8_0_q8_1_impl<float, vdr>(v, u, d0, __low2half(bq8_1->ds));
        }
    };
    if constexpr (BPR > 0) {
        static_assert(BPR % n_groups == 0, "exact down BPR must be a multiple of n_groups");
        const int start = tid / (qi/vdr);
#pragma unroll
        for (int k = 0; k < BPR / n_groups; ++k) {
            dot_k(start + k*n_groups);
        }
    } else {
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row; kbx += n_groups) {
            dot_k(kbx);
        }
    }
    if constexpr (NW > 1) {
        __shared__ float tmp_shared[NW-1][NT][32];
        if (threadIdx.y > 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                tmp_shared[threadIdx.y-1][t][threadIdx.x] = acc[t];
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int l = 0; l < NW-1; ++l) {
                acc[t] += tmp_shared[l][t][threadIdx.x];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_reduce_sum<32>(acc[t]);
    }
    if (threadIdx.x == 0 && threadIdx.y == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[t];
            if constexpr (bf16) v = hc_bf16_round(v);   // the chain matmul stores BF16
            if (is_inject) {
                if constexpr (bf16) v = hc_bf16_round(v * inv_hc);  // the chain SCALE stores BF16
                else v *= inv_hc;
                inject[(int64_t) t*inject_stride_t + r] = ggml_cuda_cast<T>(v);
            } else {
                lo[(int64_t) t*lo_stride_t + r] = v;
            }
        }
    }
    if (y_v == nullptr || is_inject) {
        return;
    }
    // one warp (threadIdx.y == 0) finished this row: signal its 32-row q8_1 group; the block that completes
    // the group quantizes v for every token, exactly hc_mix_quant_v_exact's per-lane arithmetic.
    const int kb   = r / 32;
    const int lane = threadIdx.x;
    unsigned int prev = 0;
    if (lane == 0) {
        __threadfence();
        prev = atomicAdd(&done[kb], 1u);
    }
    prev = ggml_cuda_shfl(prev, 0, 32);
    if (prev != 31) {
        return;
    }
    __threadfence();
    float lov[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        lov[t] = GGML_CUDA_NT_LOAD(&lo[(int64_t) t*lo_stride_t + kb*32 + lane]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float r = lov[t] * inv_hc;
        if constexpr (bf16) r = hc_bf16_round(r);
        float x = ggml_cuda_op_silu_single(r);
        if constexpr (bf16) x = hc_bf16_round(x);
        float amax = fabsf(x);
        amax = warp_reduce_max<32>(amax);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(x / d);
        const int isum = warp_reduce_sum<32, true>((int) q);
        block_q8_1 * b = y_v + (int64_t) t*blocks_up + kb;
        b->qs[lane] = q;
        if (lane == 0) {
            b->ds = make_half2(d, d * isum);
        }
    }
    if (lane == 0) {
        done[kb] = 0;
    }
}

// v = silu(lo/hc) quantized to Q8_1, for the exact Q6_K-up path when QV is off (one warp per
// (token, 32-value group), the same arithmetic as quantize_q8_1 after scale+silu).
template <bool BF16 = false>
static __global__ void hc_mix_quant_v_exact(
        const float * lo, block_q8_1 * y_v, const int blocks_up,
        const int64_t lo_stride_t, const int64_t y_stride_t, const float inv_hc) {
    const int kb   = (int) blockIdx.x;
    const int t    = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    float r = lo[(int64_t) t*lo_stride_t + kb*32 + lane] * inv_hc;
    if constexpr (BF16) r = hc_bf16_round(r);
    float x = ggml_cuda_op_silu_single(r);
    if constexpr (BF16) x = hc_bf16_round(x);
    float amax = fabsf(x);
    amax = warp_reduce_max<32>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(x / d);
    const int isum = warp_reduce_sum<32, true>((int) q);
    block_q8_1 * b = y_v + (int64_t) t*y_stride_t + kb;
    b->qs[lane] = q;
    if (lane == 0) {
        b->ds = make_half2(d, d * isum);
    }
}

// silu(lo/hc) and Q8_1 quantize of the low-rank vector, then the Q8_0 matrix-
// vector product w^T v (the "up" dot). The quantize kernel is merged into the
// dot kernel: every block quantizes all of v in its prologue (the writes are
// identical across blocks, so the global y buffer stays valid) and then dots,
// so the op runs one fewer kernel. The per-kblock reduction mirrors
// quantize_q8_1 (one warp over 32 consecutive values) and silu mirrors the
// standalone op, so the values are bit-identical to the unfused chain.
// `t` (blockIdx.y) is the token: the weights are shared, `lo`/`y`/`dst` are the
// packed per-token scratch rows.
template <int nwarps, int RPB, bool PRE = false>
static __global__ void hc_mix_up_silu_dot(
        const float * lo, const block_q8_0 * w, block_q8_1 * y,
        float * dst, const int nrows, const int blocks_per_row,
        const float inv_hc,
        const int64_t lo_stride_t, const int64_t y_stride_t, const int64_t dst_stride_t) {
    const int lane = threadIdx.x;
    const int t    = blockIdx.y;
    const float * lo_t = lo + (int64_t) t*lo_stride_t;
    block_q8_1 * y_t = y + (int64_t) t*y_stride_t;
    float * dst_t = dst + (int64_t) t*dst_stride_t;
    // prologue: v = silu(lo/hc) quantized to Q8_1, warps split the kblocks (PRE: done by down_dots)
    for (int kb = threadIdx.y; !PRE && kb < blocks_per_row; kb += nwarps) {
        const int col = kb*32 + lane;
        const float x = ggml_cuda_op_silu_single(lo_t[col] * inv_hc);
        float amax = fabsf(x);
        amax = warp_reduce_max<32>(amax);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(x / d);
        const int isum = warp_reduce_sum<32, true>((int) q);
        y_t[kb].qs[lane] = q;
        if (lane == 0) {
            y_t[kb].ds = make_half2(d, d * isum);
        }
    }
    if (!PRE) {
        __syncthreads();
    }

    // the dot body below is hc_mix_row_dot<8, RPB> unchanged
    const int row0 = RPB*blockIdx.x;
    constexpr int qi  = QI8_0;             // 8
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    const int tid      = 32*threadIdx.y + threadIdx.x;
    const int n_groups = nwarps*32 / (qi/vdr);
    const int n_items  = RPB * blocks_per_row;

    float tmp[RPB] = {0.0f};
    const int kqs = vdr * (tid % (qi/vdr));
    for (int it = tid / (qi/vdr); it < n_items; it += n_groups) {
        const int i   = it / blocks_per_row;
        const int kbx = it % blocks_per_row;
        if (row0 + i < nrows) {
            tmp[i] += vec_dot_q8_0_q8_1(w + (int64_t) (row0 + i) * blocks_per_row, &y_t[kbx], kbx, kqs);
        }
    }

    // rows touched by this warp (bit i); a warp with no item in row i holds +0.0f in every lane
    // for it, so skipping its butterfly leaves the +0.0f unchanged (bit-identical)
    uint32_t warp_rows = 0;
    for (int a = (32/(qi/vdr))*threadIdx.y; a < n_items; a += n_groups) {
        const int b = min(a + 32/(qi/vdr) - 1, n_items - 1);
        for (int i = a/blocks_per_row; i <= b/blocks_per_row; ++i) {
            warp_rows |= 1u << i;
        }
    }
    __shared__ float tmp_shared[nwarps > 1 ? nwarps-1 : 1][RPB];
    for (int i = 0; i < RPB; ++i) {
        if (warp_rows >> i & 1u) {
            tmp[i] = warp_reduce_sum<32>(tmp[i]);
        }
        if (threadIdx.y > 0) {
            tmp_shared[threadIdx.y-1][i] = tmp[i];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
    for (int i = 0; i < RPB; ++i) {
#pragma unroll
        for (int l = 0; l < nwarps-1; ++l) {
            tmp[i] += tmp_shared[l][i];
        }
        if (threadIdx.x == 0 && row0 + i < nrows) {
            dst_t[row0 + i] = tmp[i];
        }
    }
}

// Band variant of hc_mix_up_silu_dot: one block per RPB rows serves every token of the band
// (grid hc_dim/RPB instead of (hc_dim/RPB) x nt). v = silu(lo/hc) is quantized once per token
// into shared memory, each thread loads its weight blocks once and dots them against all NT
// token vectors, and the reductions run for all (token, row) pairs together. Per (token, row)
// the item -> thread mapping, the per-thread accumulation order (items ascending, from 0.0f),
// the warp butterfly and the warp-0 + warps 1..7 sum order are exactly those of
// hc_mix_up_silu_dot<8, RPB>, so every output is bit-identical to it at any nt.
// MAXI bounds the items per thread (ceil(RPB*blocks_per_row / n_groups)).
// PL (GGML_CUDA_HC_UP_PRELOAD, default on): each thread loads its weight ints and scales before the prologue barrier
// and the item math uses the compile-time BPR; the dot is the same vec_dot_q8_0_q8_1_impl on the same values, so the
// outputs are bit-identical to PL = false.
template <int nwarps, int RPB, int NT, int MAXI, int BPR, bool PRE, bool PL = false>
static __global__ void hc_mix_up_silu_dot_band(
        const float * lo, const block_q8_1 * y_pre, const block_q8_0 * w,
        float * dst, const int nrows, const int blocks_per_row,
        const float inv_hc,
        const int64_t lo_stride_t, const int64_t dst_stride_t) {
    extern __shared__ block_q8_1 y_s[]; // [NT][blocks_per_row]
    const int lane = threadIdx.x;
    __shared__ float tmp_shared[nwarps > 1 ? nwarps-1 : 1][NT][RPB];
    __shared__ float tmp_w0[NT][RPB];
    // rows a warp has no item in contribute exactly +0.0 (see below): pre-zero every partial so the reduction
    // only visits the warp's own rows; made visible by the prologue barrier
    for (int k0 = 32*threadIdx.y + lane; k0 < (nwarps > 1 ? nwarps-1 : 1)*NT*RPB; k0 += 32*nwarps) {
        (&tmp_shared[0][0][0])[k0] = 0.0f;
    }
    for (int k0 = 32*threadIdx.y + lane; k0 < NT*RPB; k0 += 32*nwarps) {
        (&tmp_w0[0][0])[k0] = 0.0f;
    }
    const int row0 = RPB*blockIdx.x;
    constexpr int qi  = QI8_0;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    const int tid      = 32*threadIdx.y + threadIdx.x;
    const int n_groups = nwarps*32 / (qi/vdr);
    const int bpr      = PL ? BPR : blocks_per_row;
    const int n_items  = RPB * bpr;
    const int kqs = vdr * (tid % (qi/vdr));
    const int it0 = tid / (qi/vdr);
    int  wq[PL ? MAXI : 1][vdr];
    half wdq[PL ? MAXI : 1];
    if (PL) {
#pragma unroll
        for (int k = 0; k < MAXI; ++k) {
            const int it = it0 + k*n_groups;
            if (it < n_items && row0 + it / BPR < nrows) {
                const block_q8_0 * b = w + (int64_t) (row0 + it / BPR) * BPR + it % BPR;
#pragma unroll
                for (int j = 0; j < vdr; ++j) {
                    wq[PL ? k : 0][j] = get_int_b2(b->qs, kqs + j);
                }
                wdq[PL ? k : 0] = b->d;
            }
        }
    }
    // BPR == blocks_per_row. All lo loads of this warp are issued before any is used (one
    // memory latency instead of one per task); the per-task arithmetic is unchanged.
    if (PRE) {
        // y_pre holds v already quantized (down_dots tail): copy it to shared as 32-bit words
        const int * src = (const int *) y_pre;
        int * dstw = (int *) y_s;
        constexpr int nw = NT*BPR*sizeof(block_q8_1)/sizeof(int);
        for (int k = 32*threadIdx.y + lane; k < nw; k += 32*nwarps) {
            dstw[k] = src[k];
        }
        __syncthreads();
    }
    constexpr int NTK = PRE ? 1 : (NT*BPR + nwarps - 1) / nwarps;
    float xl[NTK];
#pragma unroll
    for (int j = 0; j < NTK; ++j) {
        const int tk = threadIdx.y + j*nwarps;
        xl[j] = PRE ? 0.0f : tk < NT*BPR ? lo[(int64_t) (tk / BPR)*lo_stride_t + (tk % BPR)*32 + lane] : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < NTK; ++j) {
        const int tk = threadIdx.y + j*nwarps;
        if (PRE || tk >= NT*BPR) {
            break;
        }
        const float x = ggml_cuda_op_silu_single(xl[j] * inv_hc);
        float amax = fabsf(x);
        amax = warp_reduce_max<32>(amax);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(x / d);
        const int isum = warp_reduce_sum<32, true>((int) q);
        y_s[tk].qs[lane] = q;
        if (lane == 0) {
            y_s[tk].ds = make_half2(d, d * isum);
        }
    }
    __syncthreads();

    // this thread's items (it0, it0 + n_groups, ...): the dot of each against every token
    float val[MAXI][NT];
    int   row_of[MAXI];
#pragma unroll
    for (int k = 0; k < MAXI; ++k) {
        const int it = it0 + k*n_groups;
        row_of[k] = -1;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            val[k][t] = 0.0f;
        }
        if (it < n_items) {
            const int i   = it / bpr;
            const int kbx = it % bpr;
            if (row0 + i < nrows) {
                row_of[k] = i;
                const block_q8_0 * wr = w + (int64_t) (row0 + i) * bpr;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (PL) {
                        const block_q8_1 * yb = &y_s[t*BPR + kbx];
                        int u[vdr];
#pragma unroll
                        for (int j = 0; j < vdr; ++j) {
                            u[j] = get_int_b4(yb->qs, kqs + j);
                        }
                        val[k][t] = vec_dot_q8_0_q8_1_impl<float, vdr>(wq[PL ? k : 0], u, wdq[PL ? k : 0], __low2half(yb->ds));
                    } else {
                        val[k][t] = vec_dot_q8_0_q8_1(wr, &y_s[t*blocks_per_row + kbx], kbx, kqs);
                    }
                }
            }
        }
    }

    // rows touched by this warp: its items are it = 8*warp + [0, 8) + k*n_groups
    const int wit0 = (qi/vdr) == 4 ? 8*threadIdx.y : (32/(qi/vdr))*threadIdx.y;
    uint32_t warp_rows = 0; // bit i: some item of this warp is in row i
#pragma unroll
    for (int k = 0; k < MAXI; ++k) {
        const int a = wit0 + k*n_groups;
        const int b = min(a + 32/(qi/vdr) - 1, n_items - 1);
        if (a < n_items) {
            for (int i = a/blocks_per_row; i <= b/blocks_per_row; ++i) {
                warp_rows |= 1u << i;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        // a warp none of whose items fall in row i would reduce +0.0 values to +0.0 (no lane holds -0.0: tmp
        // starts at +0.0f), which is what the pre-zeroed partial already holds, so only the warp's own rows
        // (warp-uniform mask) are visited
        for (uint32_t m = warp_rows; m != 0; m &= m - 1) {
            const int i = __builtin_ctz(m);
            // tmp[i] of the reference: this thread's items of row i, ascending, from 0.0f
            float tmp = 0.0f;
#pragma unroll
            for (int k = 0; k < MAXI; ++k) {
                if (row_of[k] == i) {
                    tmp += val[k][t];
                }
            }
            tmp = warp_reduce_sum<32>(tmp);
            if (threadIdx.y > 0) {
                tmp_shared[threadIdx.y-1][t][i] = tmp;
            } else if (threadIdx.x == 0) {
                tmp_w0[t][i] = tmp;
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
    for (int ti = lane; ti < NT*RPB; ti += 32) {
        const int t = ti / RPB;
        const int i = ti % RPB;
        float acc = tmp_w0[t][i];
#pragma unroll
        for (int l = 0; l < nwarps-1; ++l) {
            acc += tmp_shared[l][t][i];
        }
        if (row0 + i < nrows) {
            dst[(int64_t) t*dst_stride_t + row0 + i] = acc;
        }
    }
}

// Collapse the gated streams to their mean: mixed[j] = (1/hc) * sum_c xn*c*gate.
// gate holds the raw up projection; sigmoid is applied inline (same formula as
// the standalone op). The products are stored to an array before summing so the
// compiler cannot contract them into FMAs: the reference rounds each xn*gate
// product (a separate MUL op) and then adds the rounded values. One thread per
// output element in (256)-thread blocks so the stream reads coalesce; the adds
// follow the graph order (left-to-right ADD chain), then SCALE.
// collapse + F32 inject merged into one dispatch: grid = collapse blocks
// (n_embd/256) + hc inject blocks. Each path is unchanged from its separate
// kernel (the collapse products are stored before summing - no FMA - and the
// inject replicates the mmvf float2 accumulation), so the op runs one fewer
// kernel per call.  `t` (blockIdx.y) is the token: `xn`/`gate_raw`/`dst` and the dst
// inject tail are the packed per-token rows, while w_inject is shared.
// `inject_stride_t` is the inject tail's per-token stride (dst_stride_t for the packed layout, hc for the planar one).
// q8 != nullptr: also write the Q8_1 of the mixed row for its mmvq consumers (the quantize cache entry), replacing
// their quantize_q8_1 launch.  A 256-thread block covers 256 consecutive columns, so each warp holds one whole Q8_1
// group (32 consecutive columns; n_embd % 32 == 0) and quantizes it from registers exactly as quantize_q8_1 does.
static __global__ void hc_mix_collapse_inject(
        const float * xn, const float * gate_raw, float * dst,
        const int n_embd, const int hc, const float inv_hc,
        const float * w_inject, float * inject, const int ncols2,
        const int n_collapse_blocks,
        const int64_t xn_stride_t, const int64_t gate_stride_t, const int64_t dst_stride_t,
        const int64_t inject_stride_t, block_q8_1 * q8, const int64_t q8_stride_t) {
    const int t = blockIdx.y;
    const float * xn_t = xn + (int64_t) t*xn_stride_t;
    const float * gate_t = gate_raw + (int64_t) t*gate_stride_t;
    float * dst_t = dst + (int64_t) t*dst_stride_t;
    float * inject_t = inject + (int64_t) t*inject_stride_t;
    if (blockIdx.x >= n_collapse_blocks) {
        // inject rows: one 256-thread block per inject row (mmvf numerics)
        const int r   = blockIdx.x - n_collapse_blocks;
        const int tid = threadIdx.x;
        const float2 * x2 = (const float2 *) xn_t;
        const float2 * w2 = (const float2 *) (w_inject + (int64_t) r*2*ncols2);
        float sumf = 0.0f;
        for (int col2 = tid; col2 < ncols2; col2 += blockDim.x) {
            const float2 tmpx = x2[col2];
            const float2 tmpw = w2[col2];
            sumf += tmpx.x*tmpw.x;
            sumf += tmpx.y*tmpw.y;
        }
        sumf = warp_reduce_sum<32>(sumf);
        __shared__ float buf[32];
        if (tid < 32) {
            buf[tid] = 0.0f;
        }
        __syncthreads();
        buf[tid/32] = sumf;
        __syncthreads();
        if (tid < 32) {
            sumf = buf[tid];
            sumf = warp_reduce_sum<32>(sumf);
            if (tid == 0) {
                // same 1/hc the unfused chain's SCALE puts in front of the sigmoid: the inject tail is the
                // scatter logit the combine consumes, not the raw dot product
                inject_t[r] = sumf * inv_hc;
            }
        }
        return;
    }
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= n_embd) {
        return;
    }
    float xi;
    {
#pragma clang fp contract(off)
        float pp[8];
        for (int c = 0; c < hc; ++c) {
            const float g = 1.0f / (1.0f + expf(-gate_t[c*n_embd + j]));
            pp[c] = xn_t[c*n_embd + j] * g;
        }
        float sum = pp[0];
        for (int c = 1; c < hc; ++c) {
            sum = sum + pp[c];
        }
        xi = sum * inv_hc;
    }
    dst_t[j] = xi;
    if (q8 == nullptr) {
        return;
    }
    // warp-uniform: the j >= n_embd return above takes whole warps (n_embd % 32 == 0).  Exactly quantize_q8_1's
    // arithmetic, including its correction term d * (integer sum of the quants) (upstream #31247)
    const int lane = threadIdx.x % QK8_1;
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const int  isum = warp_reduce_sum<QK8_1>((int) q);
    block_q8_1 * y = q8 + (int64_t) t*q8_stride_t + j/QK8_1;
    y->qs[lane] = q;
    if (lane == 0) {
        y->ds = make_half2(d, d * isum);
    }
}

// hc_mix_up_silu_dot_band<8, 16, NT, 3, 10, true, true> (the up rows of 8 reference blocks) and the collapse of
// their columns in one launch (GGML_CUDA_HC_UP_FUSE 1/2/3 = S 4/2/1 sub-blocks of 256 threads, I = 8/S slots each;
// 0 = the two launches).  A fused block owns 32 consecutive columns j (2 units of 16) of all hc = 4 streams, i.e. the
// reference blocks b = c*(n_embd/16) + u, c = 0..3, u = 2*blockIdx.x + {0, 1}: slot k = it*S + s runs reference
// block (c = k/2, u = 2*blockIdx.x + k%2) with sub-block s, every thread with the reference block's thread index
// (tid = 32*warp + lane within the sub-block) and the reference block's item math, so each warp's butterfly result
// for row i is the reference's.  The per-warp results go to tmp[k][warp][t][i] (pre-zeroed like the reference's
// partials) and the gate of row i is summed in the reference's order (warp 0, then warps 1..7); the gate never
// leaves the block.  The collapse and its Q8_1 epilogue are hc_mix_collapse_inject's (warp t = token t, lane =
// column), so the mixed row and its Q8_1 are bit-identical; the F32 inject rows run on the down-dots grid.
// BPR / MAXI: the up rows' Q8 blocks and the items per thread; 10 / 3 is Flash-Next (low-rank 320),
// 8 / 2 is Qwen4-35B-A3B (low-rank 256).  The reference-block emulation below is the same at either width: per
// (token, row) the item -> thread mapping, the leaves 0.0f + dot, the warp butterfly and the warp-0 + 1..7 order.
template <int NT, int S, int BPR = 10, int MAXI = 3>
static __global__ void __launch_bounds__(S*256, 1) hc_mix_up_collapse_q8(
        const block_q8_1 * y_pre, const block_q8_0 * w, const float * xn, float * dst,
        const int n_embd, const int nrows, const int hc, const float inv_hc,
        const int64_t xn_stride_t, const int64_t dst_stride_t, block_q8_1 * q8, const int64_t q8_stride_t) {
    constexpr int nwarps = 8;
    constexpr int RPB    = 16;
    constexpr int HC     = 4;
    constexpr int C      = 2;            // 16-column units per fused block (32 columns: one whole Q8_1 group)
    constexpr int K      = HC*C;         // reference blocks per fused block
    constexpr int I      = K / S;        // slots per sub-block
    static_assert(K % S == 0, "S must divide 8");
    extern __shared__ block_q8_1 y_s[]; // [NT][BPR]
    __shared__ float tmp[K][nwarps][NT][RPB];
    const int lane = threadIdx.x;
    const int s    = threadIdx.y / nwarps;
    const int wy   = threadIdx.y % nwarps;   // the reference block's threadIdx.y
    for (int k0 = 32*threadIdx.y + lane; k0 < K*nwarps*NT*RPB; k0 += 32*nwarps*S) {
        (&tmp[0][0][0][0])[k0] = 0.0f;
    }
    constexpr int qi       = QI8_0;
    constexpr int vdr      = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int n_groups = nwarps*32 / (qi/vdr);
    constexpr int n_items  = RPB * BPR;
    static_assert(n_items <= MAXI * n_groups, "MAXI too small for RPB * BPR items");
    const int tid     = 32*wy + lane;
    const int kqs     = vdr * (tid % (qi/vdr));
    const int it0     = tid / (qi/vdr);
    const int n_units = n_embd / RPB;
    int  row0[I];
    int  wq[I][MAXI][vdr];
    half wdq[I][MAXI];
#pragma unroll
    for (int ii = 0; ii < I; ++ii) {
        const int k = ii*S + s;
        row0[ii] = RPB*((k / C)*n_units + C*blockIdx.x + k % C);
#pragma unroll
        for (int m = 0; m < MAXI; ++m) {
            const int it = it0 + m*n_groups;
            if (it < n_items && row0[ii] + it / BPR < nrows) {
                const block_q8_0 * b = w + (int64_t) (row0[ii] + it / BPR) * BPR + it % BPR;
#pragma unroll
                for (int j = 0; j < vdr; ++j) {
                    wq[ii][m][j] = get_int_b2(b->qs, kqs + j);
                }
                wdq[ii][m] = b->d;
            }
        }
    }
    {
        const int * src = (const int *) y_pre;
        int * dstw = (int *) y_s;
        constexpr int nw = NT*BPR*sizeof(block_q8_1)/sizeof(int);
        for (int k = 32*threadIdx.y + lane; k < nw; k += 32*nwarps*S) {
            dstw[k] = src[k];
        }
    }
    __syncthreads();

    // rows touched by this warp (the same for every slot): its items are it = 8*warp + [0, 8) + m*n_groups
    const int wit0 = (qi/vdr) == 4 ? 8*wy : (32/(qi/vdr))*wy;
    uint32_t warp_rows = 0;
#pragma unroll
    for (int m = 0; m < MAXI; ++m) {
        const int a = wit0 + m*n_groups;
        const int b = min(a + 32/(qi/vdr) - 1, n_items - 1);
        if (a < n_items) {
            for (int i = a/BPR; i <= b/BPR; ++i) {
                warp_rows |= 1u << i;
            }
        }
    }
#pragma unroll
    for (int ii = 0; ii < I; ++ii) {
        const int k = ii*S + s;
        float val[MAXI][NT];
        int   row_of[MAXI];
#pragma unroll
        for (int m = 0; m < MAXI; ++m) {
            const int it = it0 + m*n_groups;
            row_of[m] = -1;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                val[m][t] = 0.0f;
            }
            if (it < n_items) {
                const int i   = it / BPR;
                const int kbx = it % BPR;
                if (row0[ii] + i < nrows) {
                    row_of[m] = i;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const block_q8_1 * yb = &y_s[t*BPR + kbx];
                        int u[vdr];
#pragma unroll
                        for (int j = 0; j < vdr; ++j) {
                            u[j] = get_int_b4(yb->qs, kqs + j);
                        }
                        val[m][t] = vec_dot_q8_0_q8_1_impl<float, vdr>(wq[ii][m], u, wdq[ii][m], __low2half(yb->ds));
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            for (uint32_t mk = warp_rows; mk != 0; mk &= mk - 1) {
                const int i = __builtin_ctz(mk);
                float acc = 0.0f;
#pragma unroll
                for (int m = 0; m < MAXI; ++m) {
                    if (row_of[m] == i) {
                        acc += val[m][t];
                    }
                }
                acc = warp_reduce_sum<32>(acc);
                if (lane == 0) {
                    tmp[k][wy][t][i] = acc;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y >= NT) {
        return;
    }
    const int t  = threadIdx.y;
    const int j  = 32*blockIdx.x + lane;
    const int kk = lane / RPB;
    const int i  = lane % RPB;
    const float * xn_t = xn + (int64_t) t*xn_stride_t;
    float * dst_t = dst + (int64_t) t*dst_stride_t;
    float gate[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int k = c*C + kk;
        float acc = tmp[k][0][t][i];
#pragma unroll
        for (int l = 1; l < nwarps; ++l) {
            acc += tmp[k][l][t][i];
        }
        gate[c] = acc;
    }
    // hc_mix_collapse_inject's collapse (the reference's separate MUL and ADD roundings; contraction off here only,
    // the dots above keep the band kernel's flags)
    float xi;
    {
#pragma clang fp contract(off)
        float pp[8];
        for (int c = 0; c < hc; ++c) {
            const float g = 1.0f / (1.0f + expf(-gate[c]));
            pp[c] = xn_t[c*n_embd + j] * g;
        }
        float sum = pp[0];
        for (int c = 1; c < hc; ++c) {
            sum = sum + pp[c];
        }
        xi = sum * inv_hc;
    }
    dst_t[j] = xi;
    if (q8 == nullptr) {
        return;
    }
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const int  isum = warp_reduce_sum<QK8_1>((int) q);
    block_q8_1 * y = q8 + (int64_t) t*q8_stride_t + j/QK8_1;
    y->qs[lane] = q;
    if (lane == 0) {
        y->ds = make_half2(d, d * isum);
    }
}

// hc_mix_up_collapse_q8 without the reference-block emulation.  In the reference (the mmvq rpb=16
// band kernel, vdr 2, 8 warps, items it = 8*warp + g + 64*m, lane = 4*g + p) the 10 items of row i (it = 10*i + k)
// fall in exactly two 8-item chunks, each one warp's partial: chunk a = (10*i)/8 holds k < 8-o at g = o+k, chunk
// a+1 holds the rest at g = k-(8-o), with o = (10*i)%8.  Every other lane contributes the +0.0 its acc starts from,
// so a chunk's warp sum is the butterfly (xor 16, 8, 4 over g, then 2, 1 over p) with zero leaves, and the gate is
// the sum of the two chunk partials (the other warps add +0.0; IEEE addition is commutative, so the warp order of the
// two does not matter).  Here one thread holds one (row, phase p): its 10 weight items preloaded, 10 dots per token
// as leaves 0.0f + dot, the g-levels of the butterfly in registers and the p-levels by two lane xors among the 4
// lanes of the row.  Grid n_embd/32 x 512 threads: warp = (stream c, column octet), lane = 4*column + p.  The
// collapse and its Q8_1 epilogue are hc_mix_up_collapse_q8's.  GGML_CUDA_HC_UP_ROWS=0: hc_mix_up_collapse_q8.
template <int O>
static __device__ __forceinline__ void hc_rows_chunks(const float (&d)[10], float & wa, float & wb) {
    // chunk a: g = O..7 <- k = g-O; chunk b: g = 0..O+1 <- k = g+8-O; absent leaves are +0.0
    float la[8], lb[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        la[g] = g >= O ? d[g - O] : 0.0f;
        lb[g] = g + 8 - O < 10 ? d[g + 8 - O] : 0.0f;
    }
    wa = ((la[0] + la[4]) + (la[2] + la[6])) + ((la[1] + la[5]) + (la[3] + la[7]));
    wb = ((lb[0] + lb[4]) + (lb[2] + lb[6])) + ((lb[1] + lb[5]) + (lb[3] + lb[7]));
}

template <int NT>
static __global__ void __launch_bounds__(512, 1) hc_mix_up_collapse_q8_rows(
        const block_q8_1 * y_pre, const block_q8_0 * w, const float * xn, float * dst,
        const int n_embd, const int hc, const float inv_hc,
        const int64_t xn_stride_t, const int64_t dst_stride_t, block_q8_1 * q8, const int64_t q8_stride_t) {
    constexpr int BPR = 10;
    constexpr int HC  = 4;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    static_assert(vdr == 2 && QI8_0/vdr == 4, "the chunk geometry assumes 4 lanes per item (vdr 2)");
    extern __shared__ block_q8_1 y_s[];   // [NT][BPR]
    __shared__ float gate_s[NT][HC][32];
    const int lane = threadIdx.x;
    const int c    = threadIdx.y / 4;
    const int col  = 8*(threadIdx.y % 4) + lane/4;
    const int p    = lane % 4;
    const int kqs  = vdr*p;
    const int row  = c*n_embd + 32*blockIdx.x + col;

    int   wq[BPR][vdr];
    float wd[BPR];
    const block_q8_0 * wr = w + (int64_t) row*BPR;
#pragma unroll
    for (int k = 0; k < BPR; ++k) {
#pragma unroll
        for (int j = 0; j < vdr; ++j) {
            wq[k][j] = get_int_b2(wr[k].qs, kqs + j);
        }
        wd[k] = wr[k].d;
    }
    {
        const int * src = (const int *) y_pre;
        int * dstw = (int *) y_s;
        constexpr int nw = NT*BPR*sizeof(block_q8_1)/sizeof(int);
        for (int k = 32*threadIdx.y + lane; k < nw; k += 32*16) {
            dstw[k] = src[k];
        }
    }
    __syncthreads();

    const int o = (10*(row % 16)) % 8;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float d[BPR];
#pragma unroll
        for (int k = 0; k < BPR; ++k) {
            const block_q8_1 * yb = &y_s[t*BPR + k];
            int u[vdr];
#pragma unroll
            for (int j = 0; j < vdr; ++j) {
                u[j] = get_int_b4(yb->qs, kqs + j);
            }
            float acc = 0.0f;
            acc += vec_dot_q8_0_q8_1_impl<float, vdr>(wq[k], u, wd[k], __low2half(yb->ds));
            d[k] = acc;
        }
        float wa, wb;
        switch (o) {
            case 0:  hc_rows_chunks<0>(d, wa, wb); break;
            case 2:  hc_rows_chunks<2>(d, wa, wb); break;
            case 4:  hc_rows_chunks<4>(d, wa, wb); break;
            default: hc_rows_chunks<6>(d, wa, wb); break;
        }
        wa += ggml_cuda_shfl_xor(wa, 2, 32);
        wb += ggml_cuda_shfl_xor(wb, 2, 32);
        wa += ggml_cuda_shfl_xor(wa, 1, 32);
        wb += ggml_cuda_shfl_xor(wb, 1, 32);
        if (p == 0) {
            gate_s[t][c][col] = wa + wb;
        }
    }
    __syncthreads();
    if (threadIdx.y >= NT) {
        return;
    }
    const int t = threadIdx.y;
    const int j = 32*blockIdx.x + lane;
    const float * xn_t = xn + (int64_t) t*xn_stride_t;
    float * dst_t = dst + (int64_t) t*dst_stride_t;
    float gate[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        gate[cc] = gate_s[t][cc][lane];
    }
    // hc_mix_up_collapse_q8's collapse and Q8_1 epilogue verbatim
    float xi;
    {
#pragma clang fp contract(off)
        float pp[8];
        for (int cc = 0; cc < hc; ++cc) {
            const float g = 1.0f / (1.0f + expf(-gate[cc]));
            pp[cc] = xn_t[cc*n_embd + j] * g;
        }
        float sum = pp[0];
        for (int cc = 1; cc < hc; ++cc) {
            sum = sum + pp[cc];
        }
        xi = sum * inv_hc;
    }
    dst_t[j] = xi;
    if (q8 == nullptr) {
        return;
    }
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float  dd = amax / 127.0f;
    const int8_t q  = amax == 0.0f ? 0 : roundf(xi / dd);
    const int  isum = warp_reduce_sum<QK8_1>((int) q);
    block_q8_1 * y = q8 + (int64_t) t*q8_stride_t + j/QK8_1;
    y->qs[lane] = q;
    if (lane == 0) {
        y->ds = make_half2(dd, dd * isum);
    }
}

// Exact rows kernel for the Q8_0-up and Q6_K-up fused hc mixer (decode/verify band), BPR Q8 blocks per up row
// (8 = Qwen4-35B-A3B low rank 256, 10 = Flash-Next low rank 320) and one thread per (row, column, phase p).
//
// Q8_0 (correctness audit A2, exact default-on): replays the unfused chain's dense Q8_0 MUL_MAT (mul_mat_vec_q_ksplit)
// row arithmetic.  That kernel takes nwarps = calc_nwarps_weight(Q8_0, ncols <= 8, ...) (RDNA4 1 except the short-K
// 8-warp override, RDNA3_5 2, RDNA3_0 8 unless the row-scoped small_m) and maps the blocks of a row to
// tid = 4*block + p across the active warps:
//   BPR = 8 : blocks 0..7 in warp 0 lanes 0..31, every other warp adds +0.0 -> per-lane leaves d[0..7] reduced by the
//             warp butterfly (xor 16, 8, 4 over the 3 block bits, then 2, 1 over p).
//   BPR = 10: warp 0 holds blocks 0..7, warp 1 lanes 0..7 hold blocks 8..9; the ksplit body adds the warps' per-lane
//             partials before the butterfly, so lane 4*a+p carries x[a] = d[a] + (a < 2 ? d[8+a] : 0) before the same
//             (xor 16, 8, 4) + (2, 1) butterfly.
// Both therefore reduce in registers as ((x0+x4)+(x2+x6)) + ((x1+x5)+(x3+x7)) then two lane xors (the RDNA DPP arm
// and the plain __shfl_xor fallback apply 16,8,4,2,1; -DGGML_HIP_WARP_REDUCE_UPSTREAM selects the old emulation).
// The final + 0.0f stands for the inactive warps' zero partials (it maps -0.0 to +0.0 exactly as the reference's sum
// does).  For BPR == 8 this is the pre-A2 rows8 expression unchanged arithmetic; for BPR == 10 it replaces the
// reference-block chunk reduction (hc_mix_up_collapse_q8_rows), which did not match the chain's ksplit two-warp map.
//
// Q6K: Q6_K up rows (Unsloth Qwen4-35B-A3B UD-IQ4_XS stores hc_*_up as Q6_K, 256 x hc_dim: one super-block per
// row).  The thread's (row, p) items are it = 4*g + p, g = 0..3, of the mmvq Q6_K vdr-2 dot (16 items per super-block,
// iqs = 2*it), each leaf 0.0f + dot, reduced (d0 + d2) + (d1 + d3) then over p by the two lane xors -- the 1-warp
// mmvq row's butterfly (xor 16 adds +0.0; xor 8, 4 over g; 2, 1 over p).  BPR is 8 for the Q6_K shape.
// Everything else (QV prologue, collapse, Q8_1 epilogue) is the Q8_0 kernel's.  For a Q6_K up weight the fused mixer
// replays the unfused chain bit for bit (exact down dots, the same up butterfly, and the same non-contracted collapse
// as DSV4_HC_PRE / its chain); LLAMA_HC_MIX_Q6K=0 keeps the chain.
//
// Grid n_embd/32 x 512 threads: warp = (stream c, column octet), lane = 4*column + p.  The collapse and its Q8_1
// epilogue are hc_mix_up_collapse_q8's.  GGML_CUDA_HC_UP_ROWS=0: hc_mix_up_collapse_q8<NT, S, BPR, 2>.
// QV (RDNA3_0/RDNA4): v = silu(lo/hc) and its Q8_1 are computed here from the raw lo rows (lo, packed at BPR*32 per
// token) instead of by the finisher blocks of the down launch -- the finisher's arithmetic verbatim, one warp per
// q8_1 group -- so the down launch ends without its counter / reload tail and the lo loads overlap the weight fetch.
template <int NT, bool QV = false, bool Q6K = false, int BPR = 8, typename T = float>
static __global__ void __launch_bounds__(512, 1) hc_mix_up_collapse_q8_exact(
        const block_q8_1 * y_pre, const void * wv, const float * xn, T * dst,
        const int n_embd, const int hc, const float inv_hc,
        const int64_t xn_stride_t, const int64_t dst_stride_t, block_q8_1 * q8, const int64_t q8_stride_t,
        const float * lo = nullptr) {
    constexpr bool bf16 = std::is_same_v<T, nv_bfloat16>;
    static_assert(BPR == 8 || BPR == 10, "the exact rows kernel supports low rank 256 (8 blocks) and 320 (10 blocks)");
    static_assert(!Q6K || BPR == 8, "the Q6_K up shape is low rank 256 (8 blocks)");
    constexpr int HC  = 4;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    static_assert(vdr == 2 && QI8_0/vdr == 4, "the row geometry assumes 4 lanes per item (vdr 2)");
    extern __shared__ block_q8_1 y_s[];   // [NT][BPR]
    __shared__ float gate_s[NT][HC][32];
    const int lane = threadIdx.x;
    const int c    = threadIdx.y / 4;
    const int col  = 8*(threadIdx.y % 4) + lane/4;
    const int p    = lane % 4;
    const int kqs  = vdr*p;
    const int row  = c*n_embd + 32*blockIdx.x + col;

    // QV: the raw lo values of this warp's q8_1 groups (gi = warp + 16*m: token gi/8, group gi%8), loaded first
    constexpr int NQ = (NT*BPR + 15)/16;
    float lov[NQ];
    if constexpr (QV) {
#pragma unroll
        for (int m = 0; m < NQ; ++m) {
            const int gi = threadIdx.y + 16*m;
            lov[m] = gi < NT*BPR ? lo[gi*32 + lane] : 0.0f;
        }
    }

    // the collapse's xn values (final since the combine launch), loaded before the weights instead of after the
    // dots (the k1 gate guarantees hc == HC); the warps past NT load token NT-1's (unused) so that the load is
    // unconditional and the waits below need no path merge
    float xv[HC];
    if constexpr (QV) {
        const float * xn_t = xn + (int64_t) min((int) threadIdx.y, NT - 1)*xn_stride_t;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            xv[cc] = xn_t[cc*n_embd + 32*blockIdx.x + lane];
        }
    }

    [[maybe_unused]] int   wq[BPR][vdr];
    [[maybe_unused]] float wd[BPR];
    if constexpr (!Q6K) {
        const block_q8_0 * wr = (const block_q8_0 *) wv + (int64_t) row*BPR;
#pragma unroll
        for (int k = 0; k < BPR; ++k) {
#pragma unroll
            for (int j = 0; j < vdr; ++j) {
                wq[k][j] = get_int_b2(wr[k].qs, kqs + j);
            }
            wd[k] = wr[k].d;
        }
    }
    if constexpr (QV) {
        // hc_mix_down_dots_mt's finisher verbatim, into the block's copy of y_v
#pragma unroll
        for (int m = 0; m < NQ; ++m) {
            const int gi = threadIdx.y + 16*m;
            if (gi < NT*BPR) {
                float r = lov[m] * inv_hc;
                if constexpr (bf16) r = hc_bf16_round(r);
                float x = ggml_cuda_op_silu_single(r);
                if constexpr (bf16) x = hc_bf16_round(x);
                float amax = fabsf(x);
                amax = warp_reduce_max<32>(amax);
                const float  d = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(x / d);
                const int isum = warp_reduce_sum<32, true>((int) q);
                y_s[gi].qs[lane] = q;
                if (lane == 0) {
                    y_s[gi].ds = make_half2(d, d * isum);
                }
            }
        }
    } else {
        const int * src = (const int *) y_pre;
        int * dstw = (int *) y_s;
        constexpr int nw = NT*BPR*sizeof(block_q8_1)/sizeof(int);
        for (int k = 32*threadIdx.y + lane; k < nw; k += 32*16) {
            dstw[k] = src[k];
        }
    }
    __syncthreads();

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float wa;
        if constexpr (Q6K) {
            static_assert(QI6_K == 32, "16 vdr-2 items per Q6_K super-block");
            float d[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float acc = 0.0f;
                // Same Q6_K dot entry point the chain's mmvq dispatch selects on this arch/build:
                // the HIP VDR2 fast unpack on RDNA3_0/RDNA4, the generic VDR2 form everywhere else
                // (including RDNA3_5) and under -DGGML_HIP_Q6K_DENSE_VDR1.
#if defined(GGML_HIP_Q6K_DENSE_VDR1) || !(defined(RDNA4) || defined(RDNA3_0))
                acc += vec_dot_q6_K_q8_1(wv, &y_s[t*BPR], row, 2*(4*g + p));
#else
                acc += vec_dot_q6_K_q8_1_vdr2(wv, &y_s[t*BPR], row, 2*(4*g + p));
#endif
                d[g] = acc;
            }
            wa = (d[0] + d[2]) + (d[1] + d[3]);
        } else {
            float d[BPR];
#pragma unroll
            for (int k = 0; k < BPR; ++k) {
                const block_q8_1 * yb = &y_s[t*BPR + k];
                int u[vdr];
#pragma unroll
                for (int j = 0; j < vdr; ++j) {
                    u[j] = get_int_b4(yb->qs, kqs + j);
                }
                float acc = 0.0f;
                acc += vec_dot_q8_0_q8_1_impl<float, vdr>(wq[k], u, wd[k], __low2half(yb->ds));
                d[k] = acc;
            }
            // x[a] is the chain's per-lane value for block slot a = lane/4 before the warp butterfly (see the header
            // comment): warp 1's blocks 8..9 are added onto lanes a = 0..1 at the same phase p.
            float x[8];
#pragma unroll
            for (int a = 0; a < 8; ++a) {
                if constexpr (BPR == 8) {
                    x[a] = d[a];
                } else {
                    x[a] = d[a];
                    if (a < 2) {
                        x[a] = x[a] + d[8 + a];
                    }
                }
            }
            wa = ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7]));
        }
        wa += ggml_cuda_shfl_xor(wa, 2, 32);
        wa += ggml_cuda_shfl_xor(wa, 1, 32);
        if (p == 0) {
            gate_s[t][c][col] = bf16 ? hc_bf16_round(wa + 0.0f) : (wa + 0.0f);
        }
    }
    __syncthreads();
    if (threadIdx.y >= NT) {
        return;
    }
    const int t = threadIdx.y;
    const int j = 32*blockIdx.x + lane;
    T * dst_t = dst + (int64_t) t*dst_stride_t;
    float gate[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        gate[cc] = gate_s[t][cc][lane];
    }
    // hc_mix_up_collapse_q8's collapse and Q8_1 epilogue verbatim (QV: hc == HC, xn loaded up front).
    // The chain stores every sigmoid product (MUL) and every stream ADD separately, and r566 makes the
    // DSV4_HC_PRE op reproduce that same order/rounding, so contraction stays off here.
    float xi;
    if constexpr (QV) {
#pragma clang fp contract(off)
        float pp[HC];
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const float g = 1.0f / (1.0f + expf(-gate[cc]));
            pp[cc] = xv[cc] * g;
        }
        float sum = pp[0];
#pragma unroll
        for (int cc = 1; cc < HC; ++cc) {
            sum = sum + pp[cc];
        }
        xi = sum * inv_hc;
    } else {
#pragma clang fp contract(off)
        const float * xn_t = xn + (int64_t) t*xn_stride_t;
        float pp[8];
        for (int cc = 0; cc < hc; ++cc) {
            const float g = 1.0f / (1.0f + expf(-gate[cc]));
            pp[cc] = xn_t[cc*n_embd + j] * g;
        }
        float sum = pp[0];
        for (int cc = 1; cc < hc; ++cc) {
            sum = sum + pp[cc];
        }
        xi = sum * inv_hc;
    }
    if constexpr (bf16) xi = hc_bf16_round(xi);   // the chain's DSV4_HC_PRE stores BF16
    dst_t[j] = ggml_cuda_cast<T>(xi);
    if (q8 == nullptr) {
        return;
    }
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float  dd = amax / 127.0f;
    const int8_t q  = amax == 0.0f ? 0 : roundf(xi / dd);
    const int  isum = warp_reduce_sum<QK8_1>((int) q);
    block_q8_1 * y = q8 + (int64_t) t*q8_stride_t + j/QK8_1;
    y->qs[lane] = q;
    if (lane == 0) {
        y->ds = make_half2(dd, dd * isum);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// BF16 hc weights (Flash-Next GSQ-RCO). The unfused decode chain for BF16 weights is
//   rms_norm*gamma -> mul_mat_vec_f<bf16, 256> (down, K = hc_dim) -> scale+silu -> mul_mat_vec_f_vb<bf16, vblock, 4>
//   (up, K = hc_lr) -> dsv4_hc_pre (sigmoid gate, collapse) -> mul_mat_vec_f<bf16, 256> (inject, K = hc_dim),
// six dispatches. This replays it in three, bit for bit:
//   1. hc_mix_rms_gamma_quant without the quantize (xn, as for Q8_0),
//   2. the down rows and the inject rows in one grid, each row the mul_mat_vec_f<bf16, float, nt, 256> block
//      (same per-thread K order, same warp butterfly, same butterfly over the per-warp sums),
//   3. the up rows of the hc streams of one column in one block (one warp per stream, the mul_mat_vec_f_vb
//      emulation of the 160-thread block), reading v = silu(lo/hc) as the scale+silu kernel computes it, and the
//      gated collapse of that column as dsv4_hc_pre_f32 computes it.
// The block sizes are what the mmvf launcher picks for these K (it depends on K only), so every nt in the band
// replays the unfused arithmetic.  The up block is the smallest 32-multiple with one K iteration per thread:
// vblock 160 for hc_lr 320 (Flash-Next), 128 for hc_lr 256 (Qwen4-35B-A3B); the kernels take it as a template value.

template <int nt, typename T = float>
static __global__ void __launch_bounds__(256, 1) hc_mix_bf16_down_inject(
        const nv_bfloat16 * w_down, const nv_bfloat16 * w_inject, const float * xn, float * lo, T * inject,
        const int ncols2, const int nrows_down, const int64_t xn_stride_t, const int64_t lo_stride_t,
        const int64_t inject_stride_t, const float inv_hc) {
    constexpr bool bf16 = std::is_same_v<T, nv_bfloat16>;
    constexpr int block_size = 256;
    constexpr int warp_size  = 32;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const bool is_inject = row >= nrows_down;
    const int * x2 = (const int *) (is_inject ? w_inject + (int64_t) (row - nrows_down)*(2*ncols2)
                                              : w_down   + (int64_t) row*(2*ncols2));
    const float2 * y2 = (const float2 *) xn;
    const int stride_col_y2 = (int) (xn_stride_t/2);

    __shared__ float buf_iw[warp_size];
    if (tid < warp_size) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();

    float sumf[nt] = {0.0f};
#pragma unroll 4
    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        const int tmpx = x2[col2];
#pragma unroll
        for (int j = 0; j < nt; ++j) {
            const float2 tmpy = y2[j*stride_col_y2 + col2];
            const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
            const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
            ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
            ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);
        }
    }

    if constexpr (nt > 1) {
        __shared__ float buf_cols[nt][warp_size];
#pragma unroll
        for (int j = 0; j < nt; ++j) {
            sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
            buf_cols[j][tid/warp_size] = sumf[j];
        }
        __syncthreads();
        if (tid < warp_size) {
#pragma unroll
            for (int j = 0; j < nt; ++j) {
                sumf[j] = warp_reduce_sum<warp_size>(tid < block_size/warp_size ? buf_cols[j][tid] : 0.0f);
            }
        }
    } else {
        sumf[0] = warp_reduce_sum<warp_size>(sumf[0]);
        buf_iw[tid/warp_size] = sumf[0];
        __syncthreads();
        if (tid < warp_size) {
            sumf[0] = buf_iw[tid];
            sumf[0] = warp_reduce_sum<warp_size>(sumf[0]);
        }
    }

    if (tid >= nt) {
        return;
    }
    float value = sumf[tid];
    if constexpr (bf16) value = hc_bf16_round(value);   // the chain matmul stores BF16
    if (is_inject) {
        // the 1/hc the unfused chain's inject SCALE applies, folded into the store (see hc_combine_kernel)
        float v = value * inv_hc;
        if constexpr (bf16) v = hc_bf16_round(v);        // the chain SCALE stores BF16
        inject[tid*inject_stride_t + (row - nrows_down)] = ggml_cuda_cast<T>(v);
    } else {
        lo[tid*lo_stride_t + row] = value;
    }
}

template <int nt, int vblock, typename T = float>
static __global__ void __launch_bounds__(4*32, 1) hc_mix_bf16_up_collapse(
        const nv_bfloat16 * w_up, const float * lo, const float * xn, T * dst,
        const int n_embd, const float inv_hc,
        const int64_t lo_stride_t, const int64_t xn_stride_t, const int64_t dst_stride_t) {
    constexpr bool bf16 = std::is_same_v<T, nv_bfloat16>;
    constexpr int warp_size = 32;
    constexpr int hc        = 4;      // one warp per stream
    // vblock: the mmvf block for K = hc_lr (160 for 320, 128 for 256)
    constexpr int nv        = vblock / warp_size;
    constexpr int ncols2    = vblock; // K/2: exactly one K iteration per virtual thread
    const int lane = threadIdx.x % warp_size;
    const int c    = threadIdx.x / warp_size;

    __shared__ float s_gate[hc][nt];
    __shared__ float2 s_v[nt][ncols2];

    // v = silu(lo/hc) once per block, as scale_unary_kernel<op_silu> computes it (scale*x + bias, bias 0)
    for (int i = threadIdx.x; i < nt*ncols2; i += blockDim.x) {
        const int j = i / ncols2;
        const int col2 = i % ncols2;
        float lo0 = lo[j*lo_stride_t + 2*col2 + 0];
        float lo1 = lo[j*lo_stride_t + 2*col2 + 1];
        if constexpr (bf16) { lo0 = hc_bf16_round(lo0); lo1 = hc_bf16_round(lo1); }
        const float bias = 0.0f;
        float s0 = inv_hc * lo0 + bias;
        float s1 = inv_hc * lo1 + bias;
        if constexpr (bf16) { s0 = hc_bf16_round(s0); s1 = hc_bf16_round(s1); }
        float2 v;
        v.x = ggml_cuda_op_silu_single(s0);
        v.y = ggml_cuda_op_silu_single(s1);
        if constexpr (bf16) { v.x = hc_bf16_round(v.x); v.y = hc_bf16_round(v.y); }
        s_v[j][col2] = v;
    }
    __syncthreads();

    for (int r = blockIdx.x; r < n_embd; r += gridDim.x) {
        const int row = c*n_embd + r;   // the up row of stream c, column r
        const int * x2 = (const int *) (w_up + (int64_t) row*(2*ncols2));

        float sumf[nv][nt];
#pragma unroll
        for (int v = 0; v < nv; ++v) {
#pragma unroll
            for (int j = 0; j < nt; ++j) {
                sumf[v][j] = 0.0f;
            }
        }
#pragma unroll
        for (int v = 0; v < nv; ++v) {
            const int col2 = v*warp_size + lane;
            const int tmpx = x2[col2];
#pragma unroll
            for (int j = 0; j < nt; ++j) {
                const float2 tmpy = s_v[j][col2];
                const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                ggml_cuda_mad(sumf[v][j], tmpx0, tmpy.x);
                ggml_cuda_mad(sumf[v][j], tmpx1, tmpy.y);
            }
        }
#pragma unroll
        for (int j = 0; j < nt; ++j) {
            float total = 0.0f;
#pragma unroll
            for (int v = 0; v < nv; ++v) {
                const float wsum = warp_reduce_sum<warp_size>(sumf[v][j]);
                total = lane == v ? wsum : total;
            }
            total = warp_reduce_sum<warp_size>(total);
            if (lane == j) {
                s_gate[c][j] = bf16 ? hc_bf16_round(total) : total;
            }
        }
        __syncthreads();

        // gated collapse of column r, as dsv4_hc_pre_f32<gated> computes it (separate MUL/ADD roundings)
        if (threadIdx.x < nt) {
            const int t = threadIdx.x;
            float xi;
            {
#pragma clang fp contract(off)
                float pp[hc];
                for (int ih = 0; ih < hc; ++ih) {
                    const float xv = xn[t*xn_stride_t + ih*n_embd + r];
                    const float wr = s_gate[ih][t];
                    const float wv = 1.0f / (1.0f + expf(-wr));
                    pp[ih] = xv * wv;
                }
                float sum = pp[0];
                for (int ih = 1; ih < hc; ++ih) {
                    sum = sum + pp[ih];
                }
                xi = inv_hc * sum;
            }
            dst[t*dst_stride_t + r] = ggml_cuda_cast<T>(xi);
        }
        __syncthreads();
    }
}

// The same rows and the same arithmetic as hc_mix_bf16_up_collapse, scheduled for latency: each warp computes the
// gates of all of its block's rows back to back (the next row's weights are loaded before the current row's
// butterflies, and there is no block barrier between rows), then one barrier, then the collapses of all the
// block's (row, token) pairs in parallel instead of nt threads per row.  Bit-identical to the original.
#define HC_UP2_MAXR 32
template <int nt, int vblock, typename T = float>
static __global__ void __launch_bounds__(4*32, 1) hc_mix_bf16_up_collapse2(
        const nv_bfloat16 * w_up, const float * lo, const float * xn, T * dst,
        const int n_embd, const float inv_hc,
        const int64_t lo_stride_t, const int64_t xn_stride_t, const int64_t dst_stride_t,
        block_q8_1 * q8, int * q8_cnt, const int64_t q8_stride_t) {
    constexpr bool bf16 = std::is_same_v<T, nv_bfloat16>;
    constexpr int warp_size = 32;
    constexpr int hc        = 4;      // one warp per stream
    // vblock: the mmvf block for K = hc_lr (160 for 320, 128 for 256)
    constexpr int nv        = vblock / warp_size;
    constexpr int ncols2    = vblock; // K/2: exactly one K iteration per virtual thread
    const int lane = threadIdx.x % warp_size;
    const int c    = threadIdx.x / warp_size;

    __shared__ float s_gate[HC_UP2_MAXR][hc][nt];
    __shared__ float2 s_v[nt][ncols2];

    // v = silu(lo/hc) once per block, as scale_unary_kernel<op_silu> computes it (scale*x + bias, bias 0)
    for (int i = threadIdx.x; i < nt*ncols2; i += blockDim.x) {
        const int j = i / ncols2;
        const int col2 = i % ncols2;
        float lo0 = lo[j*lo_stride_t + 2*col2 + 0];
        float lo1 = lo[j*lo_stride_t + 2*col2 + 1];
        if constexpr (bf16) { lo0 = hc_bf16_round(lo0); lo1 = hc_bf16_round(lo1); }
        const float bias = 0.0f;
        float s0 = inv_hc * lo0 + bias;
        float s1 = inv_hc * lo1 + bias;
        if constexpr (bf16) { s0 = hc_bf16_round(s0); s1 = hc_bf16_round(s1); }
        float2 v;
        v.x = ggml_cuda_op_silu_single(s0);
        v.y = ggml_cuda_op_silu_single(s1);
        if constexpr (bf16) { v.x = hc_bf16_round(v.x); v.y = hc_bf16_round(v.y); }
        s_v[j][col2] = v;
    }

    // rows of this block: interleaved (row blockIdx.x + i*gridDim.x), or with the Q8_1 epilogue a contiguous run
    // (row r0 + i) so a Q8_1 group spans few blocks.  Every row is computed the same way either way.
    const bool contig = q8 != nullptr;
    const int  rpb    = (n_embd + (int) gridDim.x - 1) / (int) gridDim.x;
    const int  r0     = contig ? (int) blockIdx.x*rpb : (int) blockIdx.x;
    const int  rstep  = contig ? 1 : (int) gridDim.x;
    const int nr = contig ? max(0, min(rpb, n_embd - r0))
                          : (n_embd - (int) blockIdx.x + (int) gridDim.x - 1) / (int) gridDim.x;

    int wnext[nv];
    if (nr > 0) {
        const int * x2 = (const int *) (w_up + (int64_t) (c*n_embd + r0)*(2*ncols2));
#pragma unroll
        for (int v = 0; v < nv; ++v) {
            wnext[v] = x2[v*warp_size + lane];
        }
    }
    __syncthreads();

    for (int i = 0; i < nr; ++i) {
        int wcur[nv];
#pragma unroll
        for (int v = 0; v < nv; ++v) {
            wcur[v] = wnext[v];
        }
        if (i + 1 < nr) {
            const int * x2 = (const int *) (w_up + (int64_t) (c*n_embd + r0 + (i + 1)*rstep)*(2*ncols2));
#pragma unroll
            for (int v = 0; v < nv; ++v) {
                wnext[v] = x2[v*warp_size + lane];
            }
        }

        float sumf[nv][nt];
#pragma unroll
        for (int v = 0; v < nv; ++v) {
#pragma unroll
            for (int j = 0; j < nt; ++j) {
                sumf[v][j] = 0.0f;
            }
        }
#pragma unroll
        for (int v = 0; v < nv; ++v) {
            const int col2 = v*warp_size + lane;
            const int tmpx = wcur[v];
#pragma unroll
            for (int j = 0; j < nt; ++j) {
                const float2 tmpy = s_v[j][col2];
                const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                ggml_cuda_mad(sumf[v][j], tmpx0, tmpy.x);
                ggml_cuda_mad(sumf[v][j], tmpx1, tmpy.y);
            }
        }
        // The second butterfly of the original sums lane v = the warp sum of virtual warp v (v < nv) and zeros
        // elsewhere: its xor tree (16, 8, 4, 2, 1) reduces to ((w0 + w4) + w2) + (w1 + w3) for nv = 5 and to
        // (w0 + w2) + (w1 + w3) for nv = 4, and every lane holds the same warp sums, so each lane computes that
        // directly (x + 0 == x; only the sign of a zero total could differ, and sigmoid(+-0) is the same gate).
        static_assert(nv == 4 || nv == 5, "the closed-form second butterfly covers 4 and 5 virtual warps");
#pragma unroll
        for (int j = 0; j < nt; ++j) {
            float w[nv];
#pragma unroll
            for (int v = 0; v < nv; ++v) {
                w[v] = warp_reduce_sum<warp_size>(sumf[v][j]);
            }
            float total;
            if constexpr (nv == 5) {
                total = ((w[0] + w[4]) + w[2]) + (w[1] + w[3]);
            } else {
                total = (w[0] + w[2]) + (w[1] + w[3]);
            }
            if (lane == j) {
                s_gate[i][c][j] = bf16 ? hc_bf16_round(total) : total;
            }
        }
    }
    __syncthreads();

    // gated collapse of every (row, token) of the block, as dsv4_hc_pre_f32<gated> computes it
    for (int idx = threadIdx.x; idx < nr*nt; idx += blockDim.x) {
        const int i = idx / nt;
        const int t = idx % nt;
        const int r = r0 + i*rstep;
        float xi;
        {
#pragma clang fp contract(off)
            float pp[hc];
            for (int ih = 0; ih < hc; ++ih) {
                const float xv = xn[t*xn_stride_t + ih*n_embd + r];
                const float wr = s_gate[i][ih][t];
                const float wv = 1.0f / (1.0f + expf(-wr));
                pp[ih] = xv * wv;
            }
            float sum = pp[0];
            for (int ih = 1; ih < hc; ++ih) {
                sum = sum + pp[ih];
            }
            xi = inv_hc * sum;
        }
        dst[t*dst_stride_t + r] = ggml_cuda_cast<T>(xi);
    }

    // Q8_1 of the mixed rows for the mmvq consumers (q8 != nullptr), replacing their quantize_q8_1 launch.  The rows
    // of one Q8_1 block (32 consecutive rows) are spread over several blocks, so each block counts the rows it finished
    // per group and the block that completes a group quantizes it, one warp per group, exactly as quantize_q8_1 does
    // (same 32-lane reductions, same rounding).  The finisher resets the counter for the next launch.
    if (q8 != nullptr) {
        __shared__ int s_fin[HC_UP2_MAXR];
        __threadfence();
        __syncthreads();
        // one atomic per group this block touches (thread i = the block's i-th group), adding its row count
        if (nr > 0 && (int) threadIdx.x <= (r0 + nr - 1)/QK8_1 - r0/QK8_1) {
            const int g  = r0/QK8_1 + (int) threadIdx.x;
            const int lo = max(r0, g*QK8_1);
            const int hi = min(r0 + nr, (g + 1)*QK8_1);
            s_fin[threadIdx.x] = atomicAdd(&q8_cnt[g], hi - lo) + (hi - lo) == QK8_1 ? g : -1;
        } else if ((int) threadIdx.x < HC_UP2_MAXR) {
            s_fin[threadIdx.x] = -1;
        }
        __syncthreads();
        __threadfence();
        for (int i = c; i < HC_UP2_MAXR; i += hc) {
            const int g = s_fin[i];
            if (g < 0) {
                continue;
            }
            for (int t = 0; t < nt; ++t) {
                const float xi = ggml_cuda_cast<float>(dst[t*dst_stride_t + g*QK8_1 + lane]);
                float amax = fabsf(xi);
                amax = warp_reduce_max<QK8_1>(amax);
                const float  d = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                const int isum = warp_reduce_sum<QK8_1, true>((int) q);
                block_q8_1 * y = q8 + t*q8_stride_t + g;
                y->qs[lane] = q;
                if (lane == 0) {
                    y->ds = make_half2(d, d * isum);
                }
            }
            if (lane == 0) {
                q8_cnt[g] = 0;
            }
        }
    }
}

template <typename T>
static void ggml_cuda_op_hc_mix_bf16_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * comb = nullptr,
        const hc_shg_args * shg = nullptr) {
    constexpr bool bf16 = std::is_same_v<T, nv_bfloat16>;
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * w_norm   = dst->src[1];
    const ggml_tensor * w_down   = dst->src[2];
    const ggml_tensor * w_up     = dst->src[3];
    const ggml_tensor * w_inject = dst->src[4];

    const int   hc  = ggml_get_op_params_i32(dst, 0);
    const float eps = ggml_get_op_params_f32(dst, 1);
    GGML_ASSERT(hc == 4);
    GGML_ASSERT(x->type == dst->type && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16) &&
                w_norm->type == GGML_TYPE_F32);
    GGML_ASSERT(w_down->type == GGML_TYPE_BF16 && w_up->type == GGML_TYPE_BF16);
    GGML_ASSERT(w_inject == nullptr || w_inject->type == GGML_TYPE_BF16);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc_dim   = n_embd * hc;
    const int64_t n_tokens = x->ne[2];
    const int64_t hc_lr    = w_down->ne[1];
    const int64_t out_n    = n_embd + (w_inject ? hc : 0);

    GGML_ASSERT(n_tokens >= 1 && n_tokens <= HC_BF16_MAX_TOKENS);
    // the up kernel replays the mmvf block for K = hc_lr: 160 threads for 320, 128 for 256 (the HC_MIX check in supports_op)
    GGML_ASSERT(hc_lr == 320 || hc_lr == 256);
    // the rms block (1024) and the down block (256) are the chain's only while n_embd >= 1024 and hc_dim % 512 == 0
    GGML_ASSERT(n_embd >= 1024 && hc_dim % 512 == 0);
    GGML_ASSERT(hc_dim % 2 == 0 && n_embd % 32 == 0);
    GGML_ASSERT(x->ne[1] == hc && x->nb[2] == hc_dim*sizeof(T));
    GGML_ASSERT(ggml_is_contiguous(w_down) && ggml_is_contiguous(w_up) && (w_inject == nullptr || ggml_is_contiguous(w_inject)));
    GGML_ASSERT(w_up->ne[0] == hc_lr && w_up->ne[1] == hc_dim);
    GGML_ASSERT(dst->ne[0] == out_n && dst->ne[1] == n_tokens && dst->nb[1] == out_n*sizeof(T));

    // GGML_CUDA_HC_UP_CENSUS=1: one INFO line per n_tokens for THIS arm too.  The fused BF16 mixer replays the
    // unfused chain's arithmetic, so no text arm can see which one ran and a bench delta is not reproducible
    // enough to be the oracle (the Q8_0 arm's line in ggml_cuda_op_hc_mix_q8 has the same reasoning).  Its
    // stand-down is the model-level LLAMA_HC_MIX_BF16=0: the chain is built instead and no line appears.
    static const bool up_census = [] { const char * e = getenv("GGML_CUDA_HC_UP_CENSUS"); return e && std::atoi(e); }();
    if (up_census && n_tokens >= 1 && n_tokens <= 8) {
        static unsigned char seen[9] = {};
        if (!seen[n_tokens - 1]) {
            seen[n_tokens - 1] = 1;
            GGML_LOG_INFO("hc up: up=%s nt=%d n_embd=%d hc_lr=%d\n",
                          hc_lr == 320 ? "bf16-band320" : "bf16-lowrank256",
                          (int) n_tokens, (int) n_embd, (int) hc_lr);
        }
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float> xn_alloc(pool, hc_dim*n_tokens);
    ggml_cuda_pool_alloc<float> lo_alloc(pool, hc_lr*n_tokens);
    float * xn    = xn_alloc.get();
    float * lo    = lo_alloc.get();
    T * dst_d = (T *) dst->data;
    // planar (ggml_hc_mix_set_planar): mixed rows [n_embd, T], then inject rows [hc, T]
    const bool    planar          = ggml_get_op_params_i32(dst, 2) != 0;
    T *           inject_d        = w_inject ? (planar ? dst_d + n_embd*n_tokens : dst_d + n_embd) : nullptr;
    const int64_t inject_stride_t = planar ? hc     : out_n;
    const int64_t mixed_stride_t  = planar ? n_embd : out_n;

    if (comb != nullptr) {
        // x == comb (see ggml_cuda_hc_combine_mix_fusable): the combine writes x and feeds the norm
        const ggml_tensor * residual  = comb->src[0];
        const ggml_tensor * block_out = comb->src[1];
        const ggml_tensor * inject    = comb->src[2];
        const ggml_cuda_kernel_launch_params launch_params = {dim3(hc, n_tokens), dim3(1024), 0, stream};
        ggml_cuda_kernel_launch(shg ? (hc_mix_combine_rms_gamma<true, T>) : (hc_mix_combine_rms_gamma<false, T>), launch_params,
                (const T *) residual->data, (const T *) block_out->data, (const T *) inject->data,
                (T *) comb->data, (const float *) w_norm->data, xn, (int) n_embd, hc, eps,
                (int64_t) (residual->nb[2] / sizeof(T)),
                block_out->ne[1] == 1 ? (int64_t) 0 : (int64_t) (block_out->nb[1] / sizeof(T)),
                inject->ne[1]    == 1 ? (int64_t) 0 : (int64_t) (inject->nb[1]    / sizeof(T)),
                (int64_t) (comb->nb[2] / sizeof(T)), hc_dim, shg ? *shg : hc_shg_args{});
    } else {
        GGML_ASSERT(shg == nullptr);
        const ggml_cuda_kernel_launch_params launch_params = {dim3(hc, n_tokens), dim3(1024), 0, stream};
        ggml_cuda_kernel_launch((hc_mix_rms_gamma_quant<T>), launch_params,
                (const T *) x->data, (const float *) w_norm->data, xn, (block_q8_1 *) nullptr, (int) n_embd, eps,
                hc_dim, hc_dim, (int64_t) 0);
    }
    // Q8_1 of the mixed output straight into the quantize cache, for the mmvq matmuls over it (see the up kernel).
    // GGML_HC_MIX_Q8=0 leaves it to their quantize_q8_1 (A/B).
    static const bool up_q8 = [] { const char * e = getenv("GGML_HC_MIX_Q8"); return !e || atoi(e) != 0; }();
    block_q8_1 * q8 = nullptr;
    int * q8_cnt = nullptr;
    const int64_t q8_stride_t = n_embd / QK8_1;
    static const bool up_v2_q8 = [] { const char * e = getenv("GGML_HC_UP_V2"); return !e || atoi(e) != 0; }();
    if (up_q8 && up_v2_q8 && GGML_PAD(n_embd, MATRIX_ROW_PADDING) == n_embd && n_embd / QK8_1 <= GGML_CUDA_HC_Q8_CNT) {
        bool found = false;
        void * p = ctx.q8_1_cache_get(dst, ctx.curr_stream_no, n_tokens*q8_stride_t*sizeof(block_q8_1),
                                      n_embd, n_tokens, 1, 1, mixed_stride_t, mixed_stride_t*n_tokens, mixed_stride_t*n_tokens, found);
        if (!found) {
            q8     = (block_q8_1 *) p;
            q8_cnt = ctx.hc_q8_counters();
        }
    }
    // A batch wider than the kernels' template band (9-16 tokens: several concurrent speculative streams) runs as
    // chunks of at most HC_FUSED_MAX_TOKENS tokens.  Every token is computed independently (its own xn / lo / output
    // rows, located by the per-token strides), so a chunk is bit-identical to the same tokens in one launch, and the
    // 8-token kernels are faster than one instantiation for 16 (fewer registers per token in flight).
    for (int64_t t0 = 0; t0 < n_tokens; t0 += HC_FUSED_MAX_TOKENS) {
        const int64_t nt_c      = std::min<int64_t>(HC_FUSED_MAX_TOKENS, n_tokens - t0);
        const float * xn_c      = xn + t0*hc_dim;
        float       * lo_c      = lo + t0*hc_lr;
        T           * inject_c  = inject_d ? inject_d + t0*inject_stride_t : (T *) nullptr;
        T           * mixed_c   = dst_d + t0*mixed_stride_t;
        {
            const int nrows_inject = w_inject ? hc : 0;
            const ggml_cuda_kernel_launch_params launch_params = {dim3(hc_lr + nrows_inject), dim3(256), 0, stream};
#define HC_BF16_DOWN(NT) ggml_cuda_kernel_launch((hc_mix_bf16_down_inject<NT, T>), launch_params, \
            (const nv_bfloat16 *) w_down->data, w_inject ? (const nv_bfloat16 *) w_inject->data : nullptr, xn_c, lo_c, \
            inject_c, (int) (hc_dim/2), (int) hc_lr, hc_dim, hc_lr, inject_stride_t, 1.0f / (float) hc)
            switch (nt_c) {
                case 1: HC_BF16_DOWN(1); break;
                case 2: HC_BF16_DOWN(2); break;
                case 3: HC_BF16_DOWN(3); break;
                case 4: HC_BF16_DOWN(4); break;
                case 5: HC_BF16_DOWN(5); break;
                case 6: HC_BF16_DOWN(6); break;
                case 7: HC_BF16_DOWN(7); break;
                case 8: HC_BF16_DOWN(8); break;
                default: GGML_ABORT("hc_mix bf16: unexpected n_tokens %d\n", (int) nt_c);
            }
#undef HC_BF16_DOWN
        }
        {
            // GGML_HC_UP_V2=0: the original row-at-a-time kernel (v2 is bit-identical)
            static const bool up_v2 = [] { const char * e = getenv("GGML_HC_UP_V2"); return !e || atoi(e) != 0; }();
            // at most 448 blocks of 4 warps (the gfx1201 grid-size stall, as mul_mat_vec_f_vb); v2: 256 blocks at rank 320
            // (flat from 128 to 320 at n_embd 2560, slower above), 320 at rank 256 (below), at most HC_UP2_MAXR rows per block
            // rank 256 (Qwen4-35B-A3B, n_embd 2048): 320 blocks (7 rows each) instead of 256 x 8 -- gfx1201 2 x R9700
            // -sm tensor tg128 113.7 -> 114.9 (255 blocks the same, 257 not: the 8-row blocks, not the grid size)
            // (HC_UP2_MAXR rows per block at most in both: s_gate / s_fin are sized for it)
            const int nblk = up_v2 ? (int) std::max<int64_t>(hc_lr == 256 ? 320 : std::min<int64_t>(n_embd, 256), (n_embd + HC_UP2_MAXR - 1)/HC_UP2_MAXR)
                                   : (int) std::min<int64_t>(n_embd, 448);
            const ggml_cuda_kernel_launch_params launch_params = {dim3(nblk), dim3(hc*32), 0, stream};
#define HC_BF16_UP_VB(NT, VB) do { if (up_v2) { ggml_cuda_kernel_launch((hc_mix_bf16_up_collapse2<NT, VB, T>), launch_params, \
            (const nv_bfloat16 *) w_up->data, lo_c, xn_c, mixed_c, (int) n_embd, 1.0f / (float) hc, hc_lr, hc_dim, mixed_stride_t, \
            q8 ? q8 + t0*q8_stride_t : nullptr, q8_cnt, q8_stride_t); } else { \
            ggml_cuda_kernel_launch((hc_mix_bf16_up_collapse<NT, VB, T>), launch_params, \
            (const nv_bfloat16 *) w_up->data, lo_c, xn_c, mixed_c, (int) n_embd, 1.0f / (float) hc, hc_lr, hc_dim, mixed_stride_t); } } while (0)
#define HC_BF16_UP(NT) do { if (hc_lr == 320) { HC_BF16_UP_VB(NT, 160); } else { HC_BF16_UP_VB(NT, 128); } } while (0)
            switch (nt_c) {
                case 1: HC_BF16_UP(1); break;
                case 2: HC_BF16_UP(2); break;
                case 3: HC_BF16_UP(3); break;
                case 4: HC_BF16_UP(4); break;
                case 5: HC_BF16_UP(5); break;
                case 6: HC_BF16_UP(6); break;
                case 7: HC_BF16_UP(7); break;
                case 8: HC_BF16_UP(8); break;
                default: GGML_ABORT("hc_mix bf16: unexpected n_tokens %d\n", (int) nt_c);
            }
#undef HC_BF16_UP
#undef HC_BF16_UP_VB
        }
    }
}

static void ggml_cuda_op_hc_mix_bf16(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * comb = nullptr,
        const hc_shg_args * shg = nullptr) {
    if (dst->type == GGML_TYPE_BF16) {
        ggml_cuda_op_hc_mix_bf16_impl<nv_bfloat16>(ctx, dst, comb, shg);
    } else {
        ggml_cuda_op_hc_mix_bf16_impl<float>(ctx, dst, comb, shg);
    }
}

// Q8_0 hc weights.  comb != nullptr: the HC_COMBINE whose result is x (ggml_cuda_hc_combine_mix_fusable), computed
// here together with the norm (hc_mix_combine_rms_gamma_q8) instead of by its own launch.
static void ggml_cuda_op_hc_mix_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * comb = nullptr,
        const hc_shg_args * shg = nullptr);

// BF16-stream form of the Q8_0 / Q6_K-up mixer.  The unfused chain under --act-type bf16 runs the norm+mul
// and every matmul in BF16, so the fused kernels above (now templated on the stream type) replay its
// per-op BF16 roundings exactly.  Only the exact Q8_0/Q6_K shape family the supports_op probe admits is
// handled here (the generic Q8_0 kernels stay F32-only); an unexpected shape asserts instead of
// silently changing arithmetic.
static void ggml_cuda_op_hc_mix_q8_bf16(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * comb = nullptr,
        const hc_shg_args * shg = nullptr) {
    using T = nv_bfloat16;
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * w_norm   = dst->src[1];
    const ggml_tensor * w_down   = dst->src[2];
    const ggml_tensor * w_up     = dst->src[3];
    const ggml_tensor * w_inject = dst->src[4];


    GGML_ASSERT(x->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(w_norm->type == GGML_TYPE_F32);
    GGML_ASSERT(w_down->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(w_up->type == GGML_TYPE_Q8_0 || w_up->type == GGML_TYPE_Q6_K);
    GGML_ASSERT(w_inject == nullptr || w_inject->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(comb == nullptr || x == comb);

    const int   hc  = ggml_get_op_params_i32(dst, 0);
    const float eps = ggml_get_op_params_f32(dst, 1);
    GGML_ASSERT(hc == 4);
    const int64_t n_embd   = x->ne[0];
    const int64_t hc_dim   = n_embd * hc;
    const int64_t n_tokens = x->ne[2];
    const int64_t hc_lr    = w_down->ne[1];
    const int64_t out_n    = n_embd + (w_inject ? hc : 0);

    GGML_ASSERT(n_tokens >= 1 && n_tokens <= HC_FUSED_MAX_TOKENS);
    GGML_ASSERT(hc_dim % 32 == 0 && hc_lr % 32 == 0);
    GGML_ASSERT(x->ne[1] == hc && x->nb[2] == hc_dim*sizeof(T));
    GGML_ASSERT(ggml_nelements(w_norm) == hc_dim);
    GGML_ASSERT(w_up->ne[0] == hc_lr && w_up->ne[1] == hc_dim);
    GGML_ASSERT(w_inject == nullptr || (w_inject->ne[0] == hc_dim && w_inject->ne[1] == hc));
    GGML_ASSERT(dst->ne[0] == out_n && dst->ne[1] == n_tokens && dst->nb[1] == out_n*sizeof(T));
    GGML_ASSERT(hc_lr == 256 || hc_lr == 320);

    const int  cc_dev  = ggml_cuda_info().devices[ctx.device].cc;
    const int  exact_nw = GGML_CUDA_CC_IS_RDNA4(cc_dev) ? (hc_dim >= 4096 ? 1 : 8) :
                          GGML_CUDA_CC_IS_RDNA3_5(cc_dev) ? 2 :
                          GGML_CUDA_CC_IS_RDNA3_0(cc_dev) ? 8 : 0;
    GGML_ASSERT(exact_nw > 0);

    static const bool up_census = [] { const char * e = getenv("GGML_CUDA_HC_UP_CENSUS"); return e && std::atoi(e); }();
    if (up_census && n_tokens >= 1 && n_tokens <= 8) {
        static unsigned char seen[9] = {};
        if (!seen[n_tokens - 1]) {
            seen[n_tokens - 1] = 1;
            GGML_LOG_INFO("hc up: up=bf16stream-%s nt=%d n_embd=%d hc_lr=%d\n",
                          w_up->type == GGML_TYPE_Q6_K ? "q6k" : "rows",
                          (int) n_tokens, (int) n_embd, (int) hc_lr);
        }
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();
    const int blocks_down = (int) (hc_dim / 32);
    const int blocks_up   = (int) (hc_lr / 32);
    const bool up_q6k     = w_up->type == GGML_TYPE_Q6_K;
    GGML_ASSERT(!up_q6k || (blocks_up == 8 && w_up->nb[1] == sizeof(block_q6_K)));
    GGML_ASSERT(!up_q6k || hc_lr == 256);
    const bool qv = blocks_up == 8;

    ggml_cuda_pool_alloc<float>      xn_alloc(pool, hc_dim*n_tokens);
    ggml_cuda_pool_alloc<block_q8_1> y_xn_alloc(pool, blocks_down*n_tokens);
    ggml_cuda_pool_alloc<float>      lo_alloc(pool, hc_lr*n_tokens);
    ggml_cuda_pool_alloc<block_q8_1> y_v_alloc(pool, blocks_up*n_tokens);
    ggml_cuda_pool_alloc<unsigned int> done_alloc(pool);
    float      * xn   = xn_alloc.get();
    block_q8_1 * y_xn = y_xn_alloc.get();
    float      * lo   = lo_alloc.get();
    block_q8_1 * y_v  = y_v_alloc.get();

    const bool    planar          = ggml_get_op_params_i32(dst, 2) != 0;
    T *           dst_d           = (T *) dst->data;
    T *           inject          = w_inject ? (planar ? dst_d + n_embd*n_tokens : dst_d + n_embd) : nullptr;
    const int64_t inject_stride_t = planar ? hc     : out_n;
    const int64_t mixed_stride_t  = planar ? n_embd : out_n;
    const int64_t x_stride_t      = hc_dim;

    const bool   kn2          = n_embd == 2048;
    const size_t w_down_bytes = ggml_nbytes(w_down);
    const bool   pfc          = kn2 && hc_lr == 256 && hc == 4 && w_down_bytes % 16 == 0 &&
                                ((uintptr_t) w_down->data) % 16 == 0 && w_down_bytes/16 < INT_MAX;
    const int    pfc_n = pfc ? (int) (w_down_bytes/16) : 0;
    const int    pfc_x = pfc ? (int) ((pfc_n + n_tokens*1024*HC_PF_K - 1)/(n_tokens*1024*HC_PF_K)) : 0;

    if (comb != nullptr) {
        const ggml_tensor * residual  = comb->src[0];
        const ggml_tensor * block_out = comb->src[1];
        const ggml_tensor * c_inject  = comb->src[2];
        GGML_ASSERT(residual->type == GGML_TYPE_BF16 && block_out->type == GGML_TYPE_BF16 &&
                    c_inject->type == GGML_TYPE_BF16 && comb->type == GGML_TYPE_BF16);
        const ggml_cuda_kernel_launch_params launch_params = {dim3(hc + pfc_x, n_tokens), dim3(1024), 0, stream};
        ggml_cuda_kernel_launch(kn2 ? (shg ? hc_mix_combine_rms_gamma_q8<true, 2, T> : hc_mix_combine_rms_gamma_q8<false, 2, T>)
                                    : (shg ? hc_mix_combine_rms_gamma_q8<true, 0, T> : hc_mix_combine_rms_gamma_q8<false, 0, T>),
                launch_params,
                (const T *) residual->data, (const T *) block_out->data, (const T *) c_inject->data,
                (T *) comb->data, (const float *) w_norm->data, xn, y_xn, (int) n_embd, hc, eps,
                (int64_t) (residual->nb[2] / sizeof(T)),
                block_out->ne[1] == 1 ? (int64_t) 0 : (int64_t) (block_out->nb[1] / sizeof(T)),
                c_inject->ne[1]  == 1 ? (int64_t) 0 : (int64_t) (c_inject->nb[1]  / sizeof(T)),
                (int64_t) (comb->nb[2] / sizeof(T)), hc_dim, (int64_t) blocks_down, shg ? *shg : hc_shg_args{},
                pfc ? (const int4 *) w_down->data : nullptr, pfc_n);
    } else {
        const ggml_cuda_kernel_launch_params launch_params = {dim3(hc, n_tokens), dim3(1024), 0, stream};
        ggml_cuda_kernel_launch(hc_mix_rms_gamma_quant<T>, launch_params,
                (const T *) x->data, (const float *) w_norm->data, xn, y_xn, (int) n_embd, eps,
                x_stride_t, hc_dim, blocks_down);
    }

    // down / inject exact dots, now with BF16 stream rounding
    unsigned int * done = nullptr;
    if (!qv) {
        done = ctx.hc_down_done_counters();
    }
    {
        const int n_inject_q8 = w_inject ? (int) hc : 0;
        const bool exact_bpr256 = blocks_down == 256;
        const bool exact_bpr320 = blocks_down == 320;
        const bool exact_yv     = !qv;
        const size_t ex_w_up_bytes = ggml_nbytes(w_up);
        const bool   exact_pf = exact_bpr256 && ex_w_up_bytes % 16 == 0 &&
                                ((uintptr_t) w_up->data) % 16 == 0 && ex_w_up_bytes/16 < INT_MAX;
        const int    ex_pf_n      = exact_pf ? (int) (ex_w_up_bytes/16) : 0;
        const int    ex_pf_blocks = exact_pf ? (ex_pf_n + 32*exact_nw*HC_PF_K - 1)/(32*exact_nw*HC_PF_K) : 0;
        const dim3 block_nums(hc_lr + n_inject_q8 + ex_pf_blocks, 1);
        const ggml_cuda_kernel_launch_params launch_params = {block_nums, dim3(32, exact_nw), 0, stream};
#define HC_BF16_DOWN_EXACT(NT, NW, BPR) ggml_cuda_kernel_launch((hc_mix_down_dots_exact<NT, NW, BPR, T>), launch_params, \
                (const block_q8_0 *) w_down->data, lo, (int) hc_lr, \
                n_inject_q8 ? (const block_q8_0 *) w_inject->data : nullptr, inject, n_inject_q8, \
                y_xn, blocks_down, (int64_t) blocks_down, (int64_t) hc_lr, inject_stride_t, 1.0f / (float) hc, \
                exact_pf ? (const int4 *) w_up->data : nullptr, ex_pf_n, ex_pf_blocks, \
                exact_yv ? y_v : nullptr, blocks_up, exact_yv ? done : nullptr)
#define HC_BF16_DOWN_BPR(NT, NW) do { \
            if (exact_bpr256) { HC_BF16_DOWN_EXACT(NT, NW, 256); } \
            else { HC_BF16_DOWN_EXACT(NT, NW, 320); } } while (0)
#define HC_BF16_DOWN_NW(NW) do { \
            switch (n_tokens) { \
                case 1: HC_BF16_DOWN_BPR(1, NW); break; \
                case 2: HC_BF16_DOWN_BPR(2, NW); break; \
                case 3: HC_BF16_DOWN_BPR(3, NW); break; \
                case 4: HC_BF16_DOWN_BPR(4, NW); break; \
                case 5: HC_BF16_DOWN_BPR(5, NW); break; \
                case 6: HC_BF16_DOWN_BPR(6, NW); break; \
                case 7: HC_BF16_DOWN_BPR(7, NW); break; \
                default: HC_BF16_DOWN_BPR(8, NW); break; \
            } } while (0)
        if (exact_nw == 1) { HC_BF16_DOWN_NW(1); }
        else if (exact_nw == 2) { HC_BF16_DOWN_NW(2); }
        else { HC_BF16_DOWN_NW(8); }
#undef HC_BF16_DOWN_NW
#undef HC_BF16_DOWN_BPR
#undef HC_BF16_DOWN_EXACT
    }

    // mixed output + q8_1 epilogue cache
    static const bool q8_epi = [] { const char * e = getenv("GGML_CUDA_HC_Q8_EPI"); return !e || std::atoi(e); }();
    block_q8_1 * q8 = nullptr;
    const int64_t q8_stride_t = n_embd / QK8_1;
    if (q8_epi && (n_tokens == 1 || planar || w_inject == nullptr) &&
        n_embd % QK8_1 == 0 && GGML_PAD(n_embd, MATRIX_ROW_PADDING) == n_embd) {
        bool found = false;
        void * p = ctx.q8_1_cache_get(dst, ctx.curr_stream_no, n_tokens*q8_stride_t*sizeof(block_q8_1),
                                      n_embd, n_tokens, 1, 1, mixed_stride_t, mixed_stride_t*n_tokens, mixed_stride_t*n_tokens, found);
        if (!found) {
            q8 = (block_q8_1 *) p;
        }
    }

    const dim3 block_nums(n_embd / 32);
    if (up_q6k) {
        const size_t smem = (size_t) n_tokens*blocks_up*sizeof(block_q8_1);
        const ggml_cuda_kernel_launch_params lp = {block_nums, dim3(32, 16), smem, stream};
#define HC_BF16_UP_Q6K(NT) ggml_cuda_kernel_launch((hc_mix_up_collapse_q8_exact<NT, true, true, 8, T>), lp, \
                y_v, (const void *) w_up->data, xn, dst_d, (int) n_embd, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t, (const float *) lo)
        switch (n_tokens) {
            case 1: HC_BF16_UP_Q6K(1); break;
            case 2: HC_BF16_UP_Q6K(2); break;
            case 3: HC_BF16_UP_Q6K(3); break;
            case 4: HC_BF16_UP_Q6K(4); break;
            case 5: HC_BF16_UP_Q6K(5); break;
            case 6: HC_BF16_UP_Q6K(6); break;
            case 7: HC_BF16_UP_Q6K(7); break;
            default: HC_BF16_UP_Q6K(8); break;
        }
#undef HC_BF16_UP_Q6K
    } else if (blocks_up == 8) {
        const size_t smem = (size_t) n_tokens*blocks_up*sizeof(block_q8_1);
        const ggml_cuda_kernel_launch_params lp = {block_nums, dim3(32, 16), smem, stream};
#define HC_BF16_UP8(NT) ggml_cuda_kernel_launch((hc_mix_up_collapse_q8_exact<NT, true, false, 8, T>), lp, \
                y_v, (const void *) w_up->data, xn, dst_d, (int) n_embd, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t, (const float *) lo)
        switch (n_tokens) {
            case 1: HC_BF16_UP8(1); break;
            case 2: HC_BF16_UP8(2); break;
            case 3: HC_BF16_UP8(3); break;
            case 4: HC_BF16_UP8(4); break;
            case 5: HC_BF16_UP8(5); break;
            case 6: HC_BF16_UP8(6); break;
            case 7: HC_BF16_UP8(7); break;
            default: HC_BF16_UP8(8); break;
        }
#undef HC_BF16_UP8
    } else {
        const size_t smem = (size_t) n_tokens*blocks_up*sizeof(block_q8_1);
        const ggml_cuda_kernel_launch_params lp = {block_nums, dim3(32, 16), smem, stream};
#define HC_BF16_UP10(NT) ggml_cuda_kernel_launch((hc_mix_up_collapse_q8_exact<NT, false, false, 10, T>), lp, \
                y_v, (const void *) w_up->data, xn, dst_d, (int) n_embd, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t, (const float *) lo)
        switch (n_tokens) {
            case 1: HC_BF16_UP10(1); break;
            case 2: HC_BF16_UP10(2); break;
            case 3: HC_BF16_UP10(3); break;
            case 4: HC_BF16_UP10(4); break;
            case 5: HC_BF16_UP10(5); break;
            case 6: HC_BF16_UP10(6); break;
            case 7: HC_BF16_UP10(7); break;
            default: HC_BF16_UP10(8); break;
        }
#undef HC_BF16_UP10
    }
}

void ggml_cuda_op_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[2]->type == GGML_TYPE_BF16) {
        ggml_cuda_op_hc_mix_bf16(ctx, dst);
        return;
    }
    if (dst->type == GGML_TYPE_BF16) {
        ggml_cuda_op_hc_mix_q8_bf16(ctx, dst);
        return;
    }
    ggml_cuda_op_hc_mix_q8(ctx, dst);
}

static void ggml_cuda_op_hc_mix_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * comb,
        const hc_shg_args * shg) {
    const ggml_tensor * x         = dst->src[0];
    const ggml_tensor * w_norm    = dst->src[1];
    const ggml_tensor * w_down    = dst->src[2];
    const ggml_tensor * w_up      = dst->src[3];
    const ggml_tensor * w_inject  = dst->src[4];

    GGML_ASSERT(x->type        == GGML_TYPE_F32);
    GGML_ASSERT(w_norm->type   == GGML_TYPE_F32);
    GGML_ASSERT(w_down->type   == GGML_TYPE_Q8_0);
    GGML_ASSERT(w_up->type     == GGML_TYPE_Q8_0 || w_up->type == GGML_TYPE_Q6_K);  // Q6_K: the rows8 path only
    GGML_ASSERT(w_inject == nullptr || w_inject->type == GGML_TYPE_F32 || w_inject->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(dst->type      == GGML_TYPE_F32);

    const int   hc  = ggml_get_op_params_i32(dst, 0);
    const float eps = ggml_get_op_params_f32(dst, 1);
    GGML_ASSERT(hc > 0 && hc <= 8);
    GGML_ASSERT(comb == nullptr || x == comb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc_dim   = n_embd * hc;
    const int64_t n_tokens = x->ne[2];
    const int64_t hc_lr    = w_down->ne[1];

    GGML_ASSERT(n_tokens >= 1 && n_tokens <= HC_FUSED_MAX_TOKENS);  // decode/verify band
    GGML_ASSERT(hc_dim % 32 == 0 && hc_lr % 32 == 0);
    GGML_ASSERT(x->ne[1] == hc);
    GGML_ASSERT(x->nb[2] == hc_dim*sizeof(float));  // streams contiguous
    GGML_ASSERT(ggml_nelements(w_norm) == hc_dim);
    GGML_ASSERT(w_up->ne[0] == hc_lr && w_up->ne[1] == hc_dim);
    GGML_ASSERT(w_inject == nullptr || (w_inject->ne[0] == hc_dim && w_inject->ne[1] == hc));
    GGML_ASSERT(dst->ne[0] == n_embd + (w_inject ? hc : 0));
    // dst is [out_n, n_tokens]; its row is the per-token stride for every packed
    // scratch row this op writes (mixed head + F32 inject tail)
    const int64_t out_n = n_embd + (w_inject ? hc : 0);
    GGML_ASSERT(dst->ne[1] == n_tokens);
    GGML_ASSERT(dst->nb[1] == out_n*sizeof(float));

    // F32 inject: the mmvf float2 tail of the collapse launch; Q8_0 inject:
    // extra rows on the down-dots grid (mmvq, bit-identical to the unfused path)
    const bool inject_f32  = w_inject == nullptr || w_inject->type == GGML_TYPE_F32;
    const int  n_inject_q8 = w_inject && !inject_f32 ? (int) hc : 0;

    const float * x_d   = (const float *) x->data;
    const float * wn_d  = (const float *) w_norm->data;
    float * dst_d       = (float *) dst->data;
    // packed (default): a dst row of `out_n` floats per token holds the mixed head then the inject tail.
    // planar (ggml_hc_mix_set_planar; src/models/qwen4exp.cpp sets it, LLAMA_HC_MIX_PLANAR=0 off): the mixed rows
    // [n_embd, T] then the inject rows [hc, T], both contiguous, so the verify band needs no ggml_cont of the head.
    // Only the addresses differ; every value is computed as before.
    const bool    planar          = ggml_get_op_params_i32(dst, 2) != 0;
    float *       inject          = w_inject ? (planar ? dst_d + n_embd*n_tokens : dst_d + n_embd) : nullptr;
    const int64_t inject_stride_t = planar ? hc     : out_n;
    const int64_t mixed_stride_t  = planar ? n_embd : out_n;
    GGML_ASSERT(!planar || w_inject != nullptr);

    // per-token element strides: x streams are contiguous within a token (asserted
    // above), the packed scratch rows are contiguous within their own arrays
    const int64_t x_stride_t   = hc_dim;

    // RDNA3_0 and RDNA4 (Qwen4-35B-A3B shapes, gated below): the combine's loads-first instantiation + w_down L2
    // prefetch, the down dots' compile-time K loop + w_up L2 prefetch, and v = silu(lo/hc) + its Q8_1 in the up
    // launch.  Every value keeps its arithmetic and its order, so GGML_CUDA_HC_MIX_PIPE=0 is the only way to reach
    // the previous kernels.  RDNA4 is in the gate since r475: the candidate came in RDNA3_0-only, on a 2 x R9700
    // `-sm tensor` arm that read ~1 % slower with the draft acceptance MOVING (multi-device MTP acceptance is not a
    // reproducible oracle here), while ONE R9700 reads +0.7 % (MTP-3) with bit-identical text and acceptance --
    // WORKLOG.md 261210.020.
    static const bool hc_pipe_env = [] { const char * e = getenv("GGML_CUDA_HC_MIX_PIPE"); return !e || std::atoi(e); }();
    const bool hc_pipe = hc_pipe_env && (GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[ctx.device].cc) ||
                                         GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc));
    // Exact Q8_0 down/inject dots (shared by the Q8_0-up and Q6_K-up classes): replay the unfused chain's
    // dense Q8_0 MUL_MAT ksplit nwarps: calc_nwarps_weight(Q8_0, ncols <= 8, table, long_k = K >= 4096, small_m)
    // gives RDNA4 1 for long K and the 8-warp short-K override below 4096, RDNA3_5 2, RDNA3_0 8 (its Q8_0
    // small_m band starts at 2048 rows, while the hc_lr rows are 256/320).
    const int  cc_dev  = ggml_cuda_info().devices[ctx.device].cc;
    const int  exact_nw = GGML_CUDA_CC_IS_RDNA4(cc_dev) ? (hc_dim >= 4096 ? 1 : 8) :
                          GGML_CUDA_CC_IS_RDNA3_5(cc_dev) ? 2 :
                          GGML_CUDA_CC_IS_RDNA3_0(cc_dev) ? 8 : 0;
    const bool exact_q6k = w_up->type == GGML_TYPE_Q6_K && exact_nw > 0 && n_tokens >= 1 && n_tokens <= 8 &&
                           (w_inject == nullptr || w_inject->type == GGML_TYPE_Q8_0);

    cudaStream_t stream = ctx.stream();

    const int blocks_down = hc_dim / 32; // xn Q8_1 blocks for the down dots
    const int blocks_up   = hc_lr  / 32; // v  Q8_1 blocks for the up dots

    ggml_cuda_pool & pool = ctx.pool();

    ggml_cuda_pool_alloc<float>      xn_alloc(pool, hc_dim*n_tokens);
    ggml_cuda_pool_alloc<block_q8_1> y_xn_alloc(pool, blocks_down*n_tokens);
    ggml_cuda_pool_alloc<float>      lo_alloc(pool, hc_lr*n_tokens);
    ggml_cuda_pool_alloc<block_q8_1> y_v_alloc(pool, blocks_up*n_tokens);
    // gate_raw is only materialised for the two-launch path: hc_mix_up_collapse_q8 keeps the gates in its block
    ggml_cuda_pool_alloc<float>      gate_alloc(pool);

    float      * xn   = xn_alloc.get();
    block_q8_1 * y_xn = y_xn_alloc.get();
    float      * lo   = lo_alloc.get();
    block_q8_1 * y_v  = y_v_alloc.get();
    float      * gate = nullptr;

    // rows-per-block as the mmvq dispatch chooses: 1 when the K-blocks fill the
    // thread groups, or the short-K override (RDNA2+) that packs RPB rows per
    // block so the item loop is bit-identical to the unfused path.
    constexpr int warp_size = 32;
    constexpr int qi  = QI8_0;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    const auto calc_rpb = [&](int blocks_per_row) {
        const int n_groups = 8 * warp_size * vdr / qi;   // nwarps = 8
        int rpb = 1;
        if (blocks_per_row > 0 && blocks_per_row < n_groups) {
            int fill = (n_groups + blocks_per_row - 1) / blocks_per_row;
            int a = blocks_per_row, b = n_groups;
            while (b) { int t = a % b; a = b; b = t; }
            rpb = std::max(fill, n_groups / a);
            int pp = 1;
            while (pp < rpb) { pp <<= 1; }
            rpb = std::min(pp, 16);
        }
        return rpb;
    };
    const int rpb_down = calc_rpb(blocks_down);
    const int rpb_up   = calc_rpb(blocks_up);

    // n_embd 2048: the loads-first combine instantiation (kn2, the same arithmetic); low rank 256: the blocks past hc
    // prefetch w_down into L2 for the down launch (pfc -- DRAM is otherwise idle here, and with w_down warm the down
    // launch hosts the w_up prefetch instead)
    const bool   kn2          = hc_pipe && comb != nullptr && n_embd == 2048;
    const size_t w_down_bytes = ggml_nbytes(w_down);
    const bool   pfc          = kn2 && hc_lr == 256 && hc == 4 && w_down_bytes % 16 == 0 &&
                                ((uintptr_t) w_down->data) % 16 == 0 && w_down_bytes/16 < INT_MAX;
    const int    pfc_n = pfc ? (int) (w_down_bytes/16) : 0;
    const int    pfc_x = pfc ? (int) ((pfc_n + n_tokens*1024*HC_PF_K - 1)/(n_tokens*1024*HC_PF_K)) : 0;

    // xn = rms(x) * w_norm with the xn Q8_1 quantize merged in (grid hc x 1024 x nt); with comb, the combine that
    // produces x in the same kernel
    if (comb != nullptr) {
        const ggml_tensor * residual  = comb->src[0];
        const ggml_tensor * block_out = comb->src[1];
        const ggml_tensor * c_inject  = comb->src[2];
        const ggml_cuda_kernel_launch_params launch_params = {dim3(hc + pfc_x, n_tokens), dim3(1024), 0, stream};
        ggml_cuda_kernel_launch(kn2 ? (shg ? hc_mix_combine_rms_gamma_q8<true, 2> : hc_mix_combine_rms_gamma_q8<false, 2>)
                                    : (shg ? hc_mix_combine_rms_gamma_q8<true> : hc_mix_combine_rms_gamma_q8<false>), launch_params,
                (const float *) residual->data, (const float *) block_out->data, (const float *) c_inject->data,
                (float *) comb->data, wn_d, xn, y_xn, (int) n_embd, hc, eps,
                (int64_t) (residual->nb[2] / sizeof(float)),
                block_out->ne[1] == 1 ? (int64_t) 0 : (int64_t) (block_out->nb[1] / sizeof(float)),
                c_inject->ne[1]  == 1 ? (int64_t) 0 : (int64_t) (c_inject->nb[1]  / sizeof(float)),
                (int64_t) (comb->nb[2] / sizeof(float)), hc_dim, (int64_t) blocks_down, shg ? *shg : hc_shg_args{}, (const int4 *) w_down->data, pfc_n);
    } else {
        GGML_ASSERT(shg == nullptr);
        const dim3 block_nums(hc, n_tokens);
        const dim3 block_dims(1024);
        const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};
        ggml_cuda_kernel_launch(hc_mix_rms_gamma_quant<float>, launch_params,
                x_d, wn_d, xn, y_xn, (int) n_embd, eps,
                x_stride_t, hc_dim, blocks_down);
    }

    // lo_raw = w_down^T xn: 320 rows x 10240 dots (rpb is always 1 here);
    // a Q8_0 inject appends its hc rows to the same grid
    if (rpb_down != 1) {
        GGML_ABORT("hc_mix: unexpected down rpb %d\n", rpb_down);
    }

    // v = silu(lo/hc) quantized once, by the down-dots blocks, instead of in every up-dot
    // block's prologue (same arithmetic, bit-identical); GGML_CUDA_HC_MIX_PREQ=0 restores the
    // prologue. The band kernel serves all tokens of a >1-token band from one block per RPB rows
    // (bit-identical); GGML_CUDA_HC_MIX_BAND=0 restores the one-block-per-token launch.
    static const bool preq = [] { const char * e = getenv("GGML_CUDA_HC_MIX_PREQ"); return !e || std::atoi(e); }();
    static const bool up_band = [] { const char * e = getenv("GGML_CUDA_HC_MIX_BAND"); return !e || std::atoi(e); }();
    const int n_groups_up = 8 * warp_size * vdr / qi;
    const int maxi_up     = (rpb_up*blocks_up + n_groups_up - 1) / n_groups_up;
    // GGML_CUDA_HC_UP_FUSE: see the up + collapse note below (read here because the low-rank-256 gate below needs it)
    static const int  up_fuse     = [] { const char * e = getenv("GGML_CUDA_HC_UP_FUSE"); return e ? std::atoi(e) : 1; }();
    const bool band       = up_band && n_tokens >= 1 && rpb_up == 16 && maxi_up <= 4 && blocks_up == 10;
    // GGML_CUDA_HC_UP_PRELOAD=0: the previous up band kernel (MAXI 4, runtime blocks_per_row, weights read in the dot)
    static const bool up_preload = [] { const char * e = getenv("GGML_CUDA_HC_UP_PRELOAD"); return !e || std::atoi(e); }();
    // low rank 256 (Qwen4-35B-A3B: 8 Q8 blocks per up row, rpb 8) on the quantize-once + fused up/collapse path that
    // was open to Flash-Next's low rank 320 only (blocks_up == 10).  Its rpb-8 up rows are reduced one warp per row
    // with lane = 4*kblock + phase, which is also how the rpb-16 reference blocks of hc_mix_up_collapse_q8 reduce them
    // (items 8*warp + g and 8*warp + g + 64 -> rows warp and warp + 8), so the gates, the mixed row and its Q8_1 are
    // bit-identical to the generic path (hc_mix_up_silu_dot<8, 8> + collapse).
    // A Q6_K up weight has only the exact rows kernel (hc_mix_up_collapse_q8_exact<NT, QV, true>), so the Q8_0 A/B
    // knobs (PREQ / UP_PRELOAD / UP_FUSE / UP_ROWS) do not apply to it; its shape is checked below.
    const bool up_q6k     = w_up->type == GGML_TYPE_Q6_K;
    const bool k1         = (up_q6k || (preq && up_preload && up_fuse >= 1 && up_fuse <= 3)) && blocks_up == 8 &&
                            rpb_up == 8 && hc == 4 && n_embd % 32 == 0 && hc_dim == 4*n_embd && n_tokens <= 8;
    const bool pre        = (preq || up_q6k) && (band || rpb_up == 16 || k1);
    // the preload / fused instantiations are MAXI 3 (ceil(160 / 32*vdr) is 5/3/2/1 for vdr 1/2/4/8, so 4 is
    // unreachable today, but the MAXI-4 instantiation must not be the one a future VDR silently lands on)
    const bool maxi_ok    = maxi_up <= 3;
    // The rows kernels (hc_mix_up_collapse_q8_rows for low rank 320, _rows8 for 256) keep the butterfly's g-levels
    // in registers and the phase levels in two lane xors, which IS the reference's warp_reduce_sum<32> only in the
    // arms that apply the offsets 16,8,4,2,1 -- the RDNA DPP arm and the plain __shfl_xor fallback.
    // -DGGML_HIP_WARP_REDUCE_UPSTREAM applies them 1,2,4,8,16, so that build must take the reference-block
    // emulation instead (hc_mix_up_collapse_q8 calls warp_reduce_sum, i.e. whatever arm is compiled, and is exact
    // either way).
#if defined(GGML_CUDA_WARP_REDUCE_UPSTREAM)
    constexpr bool up_rows_arm = false;
#else
    constexpr bool up_rows_arm = true;
#endif
    static const bool up_rows_env = up_rows_arm && [] { const char * e = getenv("GGML_CUDA_HC_UP_ROWS"); return !e || std::atoi(e); }();
    // A Q6_K up weight takes the exact rows kernel in every build: it replays no reference reduction (the fused
    // mixer is its own arithmetic), so the butterfly order of the build's warp_reduce_sum does not matter for it, and
    // its rows are the same at every token count either way.
    const bool up_rows = up_rows_env || up_q6k;
    GGML_ASSERT(!up_q6k || (k1 && w_up->ne[0] == QK_K && w_up->nb[1] == sizeof(block_q6_K)));  // the low-rank-256 shape
    // up + collapse in one launch (hc_mix_up_collapse_q8; GGML_CUDA_HC_UP_FUSE 1/2/3 = S 4/2/1 sub-blocks, default 1,
    // 0 = the two launches) and the F32 inject rows on the down-dots grid (GGML_CUDA_HC_INJECT_DOWN=0: their own small
    // launch instead).  gfx1201, UD-IQ4_XS 4-token sites: up 17.6 + collapse_inject 5.6 + down 12.9 -> 18.5 + 13.4 us
    // (S 2: 19.9 fused), bit-identical
    static const bool inject_down = [] { const char * e = getenv("GGML_CUDA_HC_INJECT_DOWN"); return !e || std::atoi(e); }();
    const bool fuse       = (up_fuse >= 1 && up_fuse <= 3 && band && pre && up_preload && maxi_ok && hc == 4 &&
                             blocks_up == 10 && n_embd % 32 == 0 && hc_dim == 4*n_embd && n_tokens <= 8) || k1;
    // The pipelining decision set, computed here so the census line below can name it.  Every value here is
    // bit-identical to the previous kernels, so neither a text arm nor the up-kernel NAME can say which one ran, and
    // a gate that only reads the text cannot see this path stop matching.  These fields are that oracle.
    static const bool down_mt = [] { const char * e = getenv("GGML_CUDA_HC_DOWN_MT"); return !e || std::atoi(e); }();
    // Exact Q8_0-up fused mixer (correctness audit A2): on the default fast paths (low-rank-256 rows8 / low-rank-320
    // rows) the down/inject ksplit dots, the up ksplit butterfly and the non-contracted collapse replay the unfused
    // chain bit for bit.  The old Q8_0 A/B knobs (GGML_CUDA_HC_UP_ROWS=0 / _UP_PRELOAD=0 / _MIX_PREQ=0 / _DOWN_MT=0
    // / ...) keep selecting the previous kernels for A/B evidence; LLAMA_FUSED_HC_MIX=0 is the chain fallback.
    const bool exact_q8   = w_up->type == GGML_TYPE_Q8_0 && exact_nw > 0 && hc == 4 && n_embd % 32 == 0 &&
                            hc_dim == 4*n_embd && n_tokens >= 1 && n_tokens <= 8 &&
                            (w_inject == nullptr || w_inject->type == GGML_TYPE_Q8_0) &&
                            up_rows && fuse && down_mt && (blocks_up == 8 || blocks_up == 10);
    // qv (v = silu(lo/hc) + Q8_1 inside the up launch) is the low-rank-256 shape's path; the low-rank-320
    // rows kernel runs QV=false and takes the separately quantized y_v (hc_mix_quant_v_exact on the exact path),
    // so the 10-group vector is not re-quantized in every one of the n_embd/32 up blocks.
    const bool   qv        = hc_pipe && down_mt && n_tokens <= 8 && blocks_up == 8 &&
                             (exact_q8 || (k1 && up_rows));
    const bool   bpr256    = hc_pipe && blocks_down == 256;
    const size_t w_up_bytes = ggml_nbytes(w_up);
    const bool   pf        = qv && bpr256 && w_up_bytes % 16 == 0 && ((uintptr_t) w_up->data) % 16 == 0 &&
                             w_up_bytes/16 < INT_MAX;
    const int    pf_n      = pf ? (int) (w_up_bytes/16) : 0;
    const int    pf_blocks = pf ? (pf_n + 256*HC_PF_K - 1)/(256*HC_PF_K) : 0;
    // GGML_CUDA_HC_UP_CENSUS=1: one INFO line per (up kernel, n_tokens) actually taken.  The up kernels are
    // BIT-IDENTICAL to one another and to the generic silu-dot they replace, so no text arm can see which one ran:
    // a shape whose admission silently stops matching (a new low rank, a lost quantize-once) reads the same text,
    // and a bench delta is not reproducible enough to be the oracle.  This line is.
    static const bool up_census = [] { const char * e = getenv("GGML_CUDA_HC_UP_CENSUS"); return e && std::atoi(e); }();
    if (up_census && n_tokens >= 1 && n_tokens <= 8) {
        static unsigned char seen[9][7] = {};
        const int var = (exact_q8 && blocks_up == 10) ? 6 :
                        k1 ? (up_rows ? 0 : 1) : fuse ? 2 : band ? 3 : rpb_up == 16 ? 4 : 5;
        if (!seen[n_tokens - 1][var]) {
            seen[n_tokens - 1][var] = 1;
            static const char * const names[7] = {
                "lowrank256-rows8", "lowrank256-emulated", "band320-fused", "band320-unfused",
                "silu-dot16", "silu-dot-generic", "band320-rows-exact"
            };
            GGML_LOG_INFO("hc up: up=%s nt=%d n_embd=%d hc_lr=%d rpb_up=%d blocks_up=%d fuse=%d pipe=%d kn=%d"
                          " pfc=%d bpr=%d pf=%d qv=%d w_up=%s\n",
                          names[var], (int) n_tokens, (int) n_embd, (int) hc_lr, rpb_up, blocks_up, (int) fuse,
                          (int) hc_pipe, kn2 ? 2 : 0, (int) pfc, bpr256 ? 256 : 0, (int) pf, (int) qv, ggml_type_name(w_up->type));
        }
    }
    const bool inj_f32_down = fuse && inject_down && w_inject != nullptr && inject_f32;
    if (!fuse) {
        gate_alloc.alloc(hc_dim*n_tokens);
        gate = gate_alloc.get();
    }

    // per (token, q8_1 group) row counters.  GGML_CUDA_HC_DONE_PERSIST=0: a pool buffer zeroed by a memset every call
    // (the original); default: the per-stream zero-once counters, which the finisher block resets (no memset launch)
    static const bool done_persist = [] { const char * e = getenv("GGML_CUDA_HC_DONE_PERSIST"); return !e || std::atoi(e); }();
    ggml_cuda_pool_alloc<unsigned int> done_alloc(pool);
    unsigned int * done = nullptr;
    if (pre) {
        if (done_persist && n_tokens*blocks_up <= GGML_CUDA_HC_DOWN_DONE) {
            done = ctx.hc_down_done_counters();
        } else {
            done_alloc.alloc(n_tokens*blocks_up);
            CUDA_CHECK(cudaMemsetAsync(done_alloc.get(), 0, n_tokens*blocks_up*sizeof(unsigned int), stream));
            done = done_alloc.get();
        }
    }
    // the exact rows up kernel computes v = silu(lo/hc) and its Q8_1 in the up launch (qv,
    // hc_mix_up_collapse_q8_exact<NT, true, ...>) instead of the down launch's finisher blocks; hc_dim 8192: the
    // compile-time K loop (bpr256); the w_up prefetch by the leading blocks of the down launch (pf).  All identical.
    if (exact_q6k || exact_q8) {
        const bool exact_yv     = pre && !qv;
        const bool exact_bpr256 = blocks_down == 256;
        const bool exact_bpr320 = blocks_down == 320;   // Flash-Next n_embd 2560, hc 4: hc_dim 10240
        const size_t ex_w_up_bytes = ggml_nbytes(w_up);
        const bool   exact_pf = exact_bpr256 && ex_w_up_bytes % 16 == 0 &&
                                ((uintptr_t) w_up->data) % 16 == 0 && ex_w_up_bytes/16 < INT_MAX;
        const int    ex_pf_n      = exact_pf ? (int) (ex_w_up_bytes/16) : 0;
        const int    ex_pf_blocks = exact_pf ? (ex_pf_n + 32*exact_nw*HC_PF_K - 1)/(32*exact_nw*HC_PF_K) : 0;
        const dim3 block_nums(hc_lr + n_inject_q8 + ex_pf_blocks, 1);
        const ggml_cuda_kernel_launch_params launch_params = {block_nums, dim3(32, exact_nw), 0, stream};
#define HC_DOWN_EXACT(NT, NW, BPR) ggml_cuda_kernel_launch(hc_mix_down_dots_exact<NT, NW, BPR>, launch_params, \
                (const block_q8_0 *) w_down->data, lo, (int) hc_lr, \
                n_inject_q8 ? (const block_q8_0 *) w_inject->data : nullptr, inject, n_inject_q8, \
                y_xn, blocks_down, (int64_t) blocks_down, (int64_t) hc_lr, inject_stride_t, 1.0f / (float) hc, \
                exact_pf ? (const int4 *) w_up->data : nullptr, ex_pf_n, ex_pf_blocks, \
                exact_yv ? y_v : nullptr, blocks_up, exact_yv ? done : nullptr)
#define HC_DOWN_EXACT_BPR(NT, NW) do { \
            if (exact_bpr256) { HC_DOWN_EXACT(NT, NW, 256); } \
            else if (exact_bpr320) { HC_DOWN_EXACT(NT, NW, 320); } \
            else { HC_DOWN_EXACT(NT, NW, 0); } } while (0)
#define HC_DOWN_EXACT_NW(NW) do { \
            switch (n_tokens) { \
                case 1: HC_DOWN_EXACT_BPR(1, NW); break; \
                case 2: HC_DOWN_EXACT_BPR(2, NW); break; \
                case 3: HC_DOWN_EXACT_BPR(3, NW); break; \
                case 4: HC_DOWN_EXACT_BPR(4, NW); break; \
                case 5: HC_DOWN_EXACT_BPR(5, NW); break; \
                case 6: HC_DOWN_EXACT_BPR(6, NW); break; \
                case 7: HC_DOWN_EXACT_BPR(7, NW); break; \
                default: HC_DOWN_EXACT_BPR(8, NW); break; \
            } } while (0)
        if (exact_nw == 1) { HC_DOWN_EXACT_NW(1); }
        else if (exact_nw == 2) { HC_DOWN_EXACT_NW(2); }
        else { HC_DOWN_EXACT_NW(8); }
#undef HC_DOWN_EXACT_NW
#undef HC_DOWN_EXACT_BPR
#undef HC_DOWN_EXACT
        if (!qv && !exact_yv) {
            const dim3 qgrid((unsigned) blocks_up, (unsigned) n_tokens, 1);
            const ggml_cuda_kernel_launch_params qlp = {qgrid, dim3(32), 0, stream};
            ggml_cuda_kernel_launch(hc_mix_quant_v_exact<false>, qlp, lo, y_v, blocks_up, (int64_t) hc_lr, (int64_t) blocks_up, 1.0f / (float) hc);
        }
    } else if (down_mt && n_tokens >= 1 && n_tokens <= 8) {
        const dim3 block_nums(pf_blocks + hc_lr + n_inject_q8 + (inj_f32_down ? hc*n_tokens : 0), 1);
        const ggml_cuda_kernel_launch_params launch_params = {block_nums, dim3(32, 8), 0, stream};
#define HC_DOWN_MT(NT) ggml_cuda_kernel_launch(bpr256 ? hc_mix_down_dots_mt<NT, 256> : hc_mix_down_dots_mt<NT>, launch_params, \
                (const block_q8_0 *) w_down->data, lo, (int) hc_lr, \
                n_inject_q8 ? (const block_q8_0 *) w_inject->data : nullptr, inject, n_inject_q8, \
                y_xn, blocks_down, (int64_t) blocks_down, (int64_t) hc_lr, inject_stride_t, \
                pre && !qv ? y_v : nullptr, blocks_up, 1.0f / (float) hc, done, \
                (const float *) xn, inj_f32_down ? (const float *) w_inject->data : nullptr, inj_f32_down ? (int) hc : 0, (int) (hc_dim / 2), hc_dim, (const int4 *) w_up->data, pf_n, pf_blocks)
        switch (n_tokens) {
            case 1: HC_DOWN_MT(1); break;
            case 2: HC_DOWN_MT(2); break;
            case 3: HC_DOWN_MT(3); break;
            case 4: HC_DOWN_MT(4); break;
            case 5: HC_DOWN_MT(5); break;
            case 6: HC_DOWN_MT(6); break;
            case 7: HC_DOWN_MT(7); break;
            default: HC_DOWN_MT(8); break;
        }
#undef HC_DOWN_MT
    } else {
        const dim3 block_nums(hc_lr + n_inject_q8 + (inj_f32_down ? hc : 0), n_tokens);
        const dim3 block_dims(32, 8);
        const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};
        ggml_cuda_kernel_launch(hc_mix_down_dots, launch_params,
                (const block_q8_0 *) w_down->data, lo, hc_lr,
                n_inject_q8 ? (const block_q8_0 *) w_inject->data : nullptr, inject, n_inject_q8,
                y_xn, blocks_down,
                blocks_down, hc_lr, inject_stride_t,
                pre ? y_v : nullptr, blocks_up, 1.0f / (float) hc, done,
                (const float *) xn, inj_f32_down ? (const float *) w_inject->data : nullptr, inj_f32_down ? (int) hc : 0, (int) (hc_dim / 2), hc_dim);
    }

    // mixed at the dst head + the F32 inject at the dst tail in one dispatch:
    // the collapse blocks (n_embd/256) and the hc inject rows share the grid.
    // A Q8_0 inject is already in the tail from the down-dots launch above.
    // Q8_1 of the mixed rows straight into the quantize cache for their mmvq consumers (GGML_CUDA_HC_Q8_EPI=0: off,
    // they run quantize_q8_1).  Registered under dst only where the consumers key on dst: nt == 1 (the head view
    // needs no copy), planar, or no inject (mixed is dst); the packed nt > 1 band reads a ggml_cont of the head.
    static const bool q8_epi = [] { const char * e = getenv("GGML_CUDA_HC_Q8_EPI"); return !e || std::atoi(e); }();
    block_q8_1 * q8 = nullptr;
    const int64_t q8_stride_t = n_embd / QK8_1;
    if (q8_epi && (n_tokens == 1 || planar || w_inject == nullptr) &&
        n_embd % QK8_1 == 0 && GGML_PAD(n_embd, MATRIX_ROW_PADDING) == n_embd) {
        bool found = false;
        void * p = ctx.q8_1_cache_get(dst, ctx.curr_stream_no, n_tokens*q8_stride_t*sizeof(block_q8_1),
                                      n_embd, n_tokens, 1, 1, mixed_stride_t, mixed_stride_t*n_tokens, mixed_stride_t*n_tokens, found);
        if (!found) {
            q8 = (block_q8_1 *) p;
        }
    }
    // gate_raw = w_up^T v: 10240 rows x 320 dots (short K -> rpb override)
    if (fuse) {
        const dim3 block_nums(n_embd / 32);
        const size_t smem = (size_t) n_tokens*blocks_up*sizeof(block_q8_1);
#define HC_UP_FUSE(NT) do { switch (up_fuse) { \
            case 1: ggml_cuda_kernel_launch(hc_mix_up_collapse_q8<NT, 4>, ggml_cuda_kernel_launch_params{block_nums, dim3(32, 32), smem, stream}, y_v, (const block_q8_0 *) w_up->data, xn, dst_d, (int) n_embd, (int) hc_dim, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t); break; \
            case 2: ggml_cuda_kernel_launch(hc_mix_up_collapse_q8<NT, 2>, ggml_cuda_kernel_launch_params{block_nums, dim3(32, 16), smem, stream}, y_v, (const block_q8_0 *) w_up->data, xn, dst_d, (int) n_embd, (int) hc_dim, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t); break; \
            default: ggml_cuda_kernel_launch(hc_mix_up_collapse_q8<NT, 1>, ggml_cuda_kernel_launch_params{block_nums, dim3(32, 8), smem, stream}, y_v, (const block_q8_0 *) w_up->data, xn, dst_d, (int) n_embd, (int) hc_dim, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t); break; \
        } } while (0)
#define HC_UP_FUSE_K1(NT) do { switch (up_fuse) { \
            case 1: ggml_cuda_kernel_launch(hc_mix_up_collapse_q8<NT, 4, 8, 2>, ggml_cuda_kernel_launch_params{block_nums, dim3(32, 32), smem, stream}, y_v, (const block_q8_0 *) w_up->data, xn, dst_d, (int) n_embd, (int) hc_dim, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t); break; \
            case 2: ggml_cuda_kernel_launch(hc_mix_up_collapse_q8<NT, 2, 8, 2>, ggml_cuda_kernel_launch_params{block_nums, dim3(32, 16), smem, stream}, y_v, (const block_q8_0 *) w_up->data, xn, dst_d, (int) n_embd, (int) hc_dim, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t); break; \
            default: ggml_cuda_kernel_launch(hc_mix_up_collapse_q8<NT, 1, 8, 2>, ggml_cuda_kernel_launch_params{block_nums, dim3(32, 8), smem, stream}, y_v, (const block_q8_0 *) w_up->data, xn, dst_d, (int) n_embd, (int) hc_dim, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t); break; \
        } } while (0)
        if (k1 && up_rows) {
            const ggml_cuda_kernel_launch_params lp = {block_nums, dim3(32, 16), smem, stream};
#define HC_UP_ROWS8(NT) ggml_cuda_kernel_launch(up_q6k ? (qv ? hc_mix_up_collapse_q8_exact<NT, true, true> : hc_mix_up_collapse_q8_exact<NT, false, true>) \
                                                       : (qv ? hc_mix_up_collapse_q8_exact<NT, true> : hc_mix_up_collapse_q8_exact<NT>), lp, y_v, (const void *) w_up->data, xn, dst_d, (int) n_embd, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t, (const float *) lo)
            switch (n_tokens) {
                case 1: HC_UP_ROWS8(1); break;
                case 2: HC_UP_ROWS8(2); break;
                case 3: HC_UP_ROWS8(3); break;
                case 4: HC_UP_ROWS8(4); break;
                case 5: HC_UP_ROWS8(5); break;
                case 6: HC_UP_ROWS8(6); break;
                case 7: HC_UP_ROWS8(7); break;
                default: HC_UP_ROWS8(8); break;
            }
#undef HC_UP_ROWS8
        } else if (exact_q8) {
            // low rank 320 (10 Q8 blocks per up row) on the exact rows kernel: the chain's ksplit two-warp map
            const ggml_cuda_kernel_launch_params lp = {block_nums, dim3(32, 16), smem, stream};
#define HC_UP_ROWS10(NT) ggml_cuda_kernel_launch(qv ? hc_mix_up_collapse_q8_exact<NT, true, false, 10> \
                                                     : hc_mix_up_collapse_q8_exact<NT, false, false, 10>, lp, y_v, (const void *) w_up->data, xn, dst_d, (int) n_embd, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t, (const float *) lo)
            switch (n_tokens) {
                case 1: HC_UP_ROWS10(1); break;
                case 2: HC_UP_ROWS10(2); break;
                case 3: HC_UP_ROWS10(3); break;
                case 4: HC_UP_ROWS10(4); break;
                case 5: HC_UP_ROWS10(5); break;
                case 6: HC_UP_ROWS10(6); break;
                case 7: HC_UP_ROWS10(7); break;
                default: HC_UP_ROWS10(8); break;
            }
#undef HC_UP_ROWS10
        } else if (k1) {
            switch (n_tokens) {
                case 1: HC_UP_FUSE_K1(1); break;
                case 2: HC_UP_FUSE_K1(2); break;
                case 3: HC_UP_FUSE_K1(3); break;
                case 4: HC_UP_FUSE_K1(4); break;
                case 5: HC_UP_FUSE_K1(5); break;
                case 6: HC_UP_FUSE_K1(6); break;
                case 7: HC_UP_FUSE_K1(7); break;
                case 8: HC_UP_FUSE_K1(8); break;
                default: GGML_ABORT("hc_mix: unexpected n_tokens %d\n", (int) n_tokens); break;
            }
        } else if (up_rows) {
            const ggml_cuda_kernel_launch_params lp = {block_nums, dim3(32, 16), smem, stream};
#define HC_UP_ROWS(NT) ggml_cuda_kernel_launch(hc_mix_up_collapse_q8_rows<NT>, lp, y_v, (const block_q8_0 *) w_up->data, xn, dst_d, (int) n_embd, hc, 1.0f / (float) hc, hc_dim, mixed_stride_t, q8, q8_stride_t)
            switch (n_tokens) {
                case 1: HC_UP_ROWS(1); break;
                case 2: HC_UP_ROWS(2); break;
                case 3: HC_UP_ROWS(3); break;
                case 4: HC_UP_ROWS(4); break;
                case 5: HC_UP_ROWS(5); break;
                case 6: HC_UP_ROWS(6); break;
                case 7: HC_UP_ROWS(7); break;
                default: HC_UP_ROWS(8); break;
            }
#undef HC_UP_ROWS
        } else
        switch (n_tokens) {
            case 1: HC_UP_FUSE(1); break;
            case 2: HC_UP_FUSE(2); break;
            case 3: HC_UP_FUSE(3); break;
            case 4: HC_UP_FUSE(4); break;
            case 5: HC_UP_FUSE(5); break;
            case 6: HC_UP_FUSE(6); break;
            case 7: HC_UP_FUSE(7); break;
            case 8: HC_UP_FUSE(8); break;
            default: GGML_ABORT("hc_mix: unexpected n_tokens %d\n", (int) n_tokens); break;
        }
#undef HC_UP_FUSE
#undef HC_UP_FUSE_K1
        if (w_inject && inject_f32 && !inj_f32_down) {
            // the F32 inject rows alone (hc_mix_collapse_inject with no collapse blocks)
            const ggml_cuda_kernel_launch_params launch_params = {dim3(hc, n_tokens), dim3(256), 0, stream};
            ggml_cuda_kernel_launch(hc_mix_collapse_inject, launch_params,
                    xn, gate, dst_d, n_embd, hc, 1.0f / (float) hc,
                    (const float *) w_inject->data, inject, (int) (hc_dim / 2), 0,
                    hc_dim, hc_dim, mixed_stride_t, inject_stride_t, (block_q8_1 *) nullptr, q8_stride_t);
        }
        return;
    }
    if (band) {
        const dim3 block_nums((hc_dim + rpb_up - 1) / rpb_up);
        const dim3 block_dims(32, 8);
        const size_t smem = (size_t) n_tokens*blocks_up*sizeof(block_q8_1);
        const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, smem, stream};
#define HC_UP_BAND(NT) (pre \
        ? ((up_preload && maxi_ok) \
            ? ggml_cuda_kernel_launch(hc_mix_up_silu_dot_band<8, 16, NT, 3, 10, true, true>, launch_params, lo, y_v, (const block_q8_0 *) w_up->data, gate, (int) hc_dim, blocks_up, 1.0f / (float) hc, hc_lr, hc_dim) \
            : ggml_cuda_kernel_launch(hc_mix_up_silu_dot_band<8, 16, NT, 4, 10, true>,  launch_params, lo, y_v, (const block_q8_0 *) w_up->data, gate, (int) hc_dim, blocks_up, 1.0f / (float) hc, hc_lr, hc_dim)) \
        : ggml_cuda_kernel_launch(hc_mix_up_silu_dot_band<8, 16, NT, 4, 10, false>, launch_params, lo, y_v, (const block_q8_0 *) w_up->data, gate, (int) hc_dim, blocks_up, 1.0f / (float) hc, hc_lr, hc_dim))
        switch (n_tokens) {
            case 1: HC_UP_BAND(1); break;
            case 2: HC_UP_BAND(2); break;
            case 3: HC_UP_BAND(3); break;
            case 4: HC_UP_BAND(4); break;
            case 5: HC_UP_BAND(5); break;
            case 6: HC_UP_BAND(6); break;
            case 7: HC_UP_BAND(7); break;
            case 8: HC_UP_BAND(8); break;
            default: GGML_ABORT("hc_mix: unexpected n_tokens %d\n", (int) n_tokens); break;
        }
#undef HC_UP_BAND
    } else {
        const dim3 block_nums((hc_dim + rpb_up - 1) / rpb_up, n_tokens);
        const dim3 block_dims(32, 8);
        const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};
        switch (rpb_up) {
            case 1:  ggml_cuda_kernel_launch(hc_mix_up_silu_dot<8, 1>,  launch_params, lo, (const block_q8_0 *) w_up->data, y_v, gate, hc_dim, blocks_up, 1.0f / (float) hc, hc_lr, blocks_up, hc_dim); break;
            case 2:  ggml_cuda_kernel_launch(hc_mix_up_silu_dot<8, 2>,  launch_params, lo, (const block_q8_0 *) w_up->data, y_v, gate, hc_dim, blocks_up, 1.0f / (float) hc, hc_lr, blocks_up, hc_dim); break;
            case 4:  ggml_cuda_kernel_launch(hc_mix_up_silu_dot<8, 4>,  launch_params, lo, (const block_q8_0 *) w_up->data, y_v, gate, hc_dim, blocks_up, 1.0f / (float) hc, hc_lr, blocks_up, hc_dim); break;
            case 8:  ggml_cuda_kernel_launch(hc_mix_up_silu_dot<8, 8>,  launch_params, lo, (const block_q8_0 *) w_up->data, y_v, gate, hc_dim, blocks_up, 1.0f / (float) hc, hc_lr, blocks_up, hc_dim); break;
            case 16:
                if (pre) {
                    ggml_cuda_kernel_launch(hc_mix_up_silu_dot<8, 16, true>, launch_params, lo, (const block_q8_0 *) w_up->data, y_v, gate, hc_dim, blocks_up, 1.0f / (float) hc, hc_lr, blocks_up, hc_dim);
                } else {
                    ggml_cuda_kernel_launch(hc_mix_up_silu_dot<8, 16>,       launch_params, lo, (const block_q8_0 *) w_up->data, y_v, gate, hc_dim, blocks_up, 1.0f / (float) hc, hc_lr, blocks_up, hc_dim);
                }
                break;
            default: GGML_ABORT("hc_mix: unexpected up rpb %d\n", rpb_up); break;
        }
    }

    {
        const int n_collapse_blocks = (int) ((n_embd + 255) / 256);
        const int n_inject_blocks   = w_inject && inject_f32 ? hc : 0;
        const dim3 block_nums(n_collapse_blocks + n_inject_blocks, n_tokens);
        const dim3 block_dims(256);
        const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};
        ggml_cuda_kernel_launch(hc_mix_collapse_inject, launch_params,
                xn, gate, dst_d, n_embd, hc, 1.0f / (float) hc,
                w_inject && inject_f32 ? (const float *) w_inject->data : nullptr, inject,
                (int) (hc_dim / 2), n_collapse_blocks,
                hc_dim, hc_dim, mixed_stride_t,
                inject_stride_t, q8, q8_stride_t);
    }
}

// Fused hyper-connection residual combine for qwen4exp (decode/verify band).
// out[r, c, t] = residual[r, c, t] + block_out[r, t] * w[c, t], with
// w[c, t] = 2 * sigmoid(inject[c, t]) (the SCALE+SIGMOID+SCALE chain of
// build_hc_combine; the 2.0 scalar is exact in f32 so only the sigmoid rounds).
// `inject` is the chain's SCATTER LOGIT, i.e. the dot product ALREADY scaled by
// 1/hc (build_hc_mix emits that SCALE, and ggml_hc_mix's inject tail folds it in),
// never the raw product: dividing here as well double-scales it, which stays
// self-consistent only for a model whose mixer is the fused op.
// The product block_out[r]*w[c] and the residual add keep
// their own roundings because the reference runs separate MUL and ADD ops:
// the products go to an array first so the compiler cannot contract them
// into FMAs. One thread per row handles the hc columns, mirroring the
// collapse kernel. The token index is blockIdx.y and w is recomputed per token
// in registers (identical expression, so the nt == 1 result is unchanged);
// `inject` is often a view into the mix output, so it is read with its own
// per-token stride.
// Token dimension: the op serves the whole decode/verify band, nt <=
// HC_BF16_MAX_TOKENS (the graph gates in src/models/qwen4exp.cpp use the same
// bound), which is what makes the band width-invariant.
template <typename T = float>
static __global__ void hc_combine_kernel(
        const T * residual, const T * block_out, const T * inject,
        T * dst, const int n_embd, const int hc,
        const int64_t res_stride_t, const int64_t bo_stride_t,
        const int64_t inject_stride_t, const int64_t dst_stride_t) {
    constexpr bool bf16 = std::is_same_v<T, nv_bfloat16>;
    const int t = blockIdx.y;

    // w[c] = 2*sigmoid(inject[c]); per-thread registers rather than shared
    // memory so the early return below stays barrier-free
    const T * inj = inject + (int64_t) t*inject_stride_t;
    float w[8];
    for (int c = 0; c < hc; ++c) {
        const float s = hc_stream_load(&inj[c]);
        float sig = 1.0f / (1.0f + expf(-s));
        if constexpr (bf16) sig = hc_bf16_round(sig);
        float wv = sig * 2.0f;
        if constexpr (bf16) wv = hc_bf16_round(wv);
        w[c] = wv;
    }

    const int r = blockIdx.x*blockDim.x + threadIdx.x;
    if (r >= n_embd) {
        return;
    }
    const T * res = residual + (int64_t) t*res_stride_t + r;
    const float   bo  = hc_stream_load(&block_out[(int64_t) t*bo_stride_t + r]);
    T         * dt  = dst + (int64_t) t*dst_stride_t + r;
    float pp[8];
    for (int c = 0; c < hc; ++c) {
        pp[c] = bo * w[c];
        if constexpr (bf16) pp[c] = hc_bf16_round(pp[c]);
    }
    for (int c = 0; c < hc; ++c) {
        float v = hc_stream_load(&res[c*n_embd]) + pp[c];
        if constexpr (bf16) v = hc_bf16_round(v);
        dt[c*n_embd] = ggml_cuda_cast<T>(v);
    }
}

// HC_COMBINE immediately followed by the BF16 HC_MIX that reads its result: one kernel for the combine and the norm
// (hc_mix_combine_rms_gamma), then the mixer as usual.  The combine checks are ggml_cuda_op_hc_combine's.
bool ggml_cuda_hc_combine_mix_fusable(const ggml_tensor * comb, const ggml_tensor * mix) {
    if (comb->op != GGML_OP_HC_COMBINE || mix->op != GGML_OP_HC_MIX || mix->src[0] != comb) {
        return false;
    }
    const ggml_tensor * residual  = comb->src[0];
    const ggml_tensor * block_out = comb->src[1];
    const ggml_tensor * inject    = comb->src[2];
    const int64_t n_embd   = residual->ne[0];
    const int64_t n_tokens = residual->ne[2];
    const int     hc       = ggml_get_op_params_i32(comb, 0);
    const ggml_type st     = residual->type;
    const bool stream_ok   = st == GGML_TYPE_F32 || st == GGML_TYPE_BF16;
    const size_t es        = ggml_type_size(st);
    // the Q8_0 mixer's counterpart of the BF16 arm (the fusion itself is GGML_CUDA_FUSE_HC_COMBINE_MIX, one switch
    // for both weight classes): hc_mix_combine_rms_gamma_q8, within the Q8_0 op's band
    const bool q8 = mix->src[2]->type == GGML_TYPE_Q8_0 &&
        (mix->src[3]->type == GGML_TYPE_Q8_0 ||
         (mix->src[3]->type == GGML_TYPE_Q6_K && mix->src[3]->ne[0] == QK_K && mix->src[2]->ne[1] == QK_K &&
          mix->src[3]->ne[1] == 4*n_embd)) &&
        n_tokens <= HC_FUSED_MAX_TOKENS && n_embd % 32 == 0 &&
        (st != GGML_TYPE_BF16 || (mix->src[4] == nullptr || mix->src[4]->type == GGML_TYPE_Q8_0));
    const bool bf16w = mix->src[2]->type == GGML_TYPE_BF16;
    const int64_t max_tokens = bf16w ? HC_BF16_MAX_TOKENS : HC_FUSED_MAX_TOKENS;
    return stream_ok && (bf16w || q8) && ggml_get_op_params_i32(mix, 0) == hc && hc == 4 &&
        mix->type == st &&
        residual->type == st && block_out->type == st && inject->type == st &&
        comb->type == st && residual->ne[1] == hc && n_tokens >= 1 && n_tokens <= max_tokens &&
        block_out->ne[0] == n_embd && inject->ne[0] == hc &&
        (block_out->ne[1] == n_tokens || block_out->ne[1] == 1) && (inject->ne[1] == n_tokens || inject->ne[1] == 1) &&
        residual->nb[1] == n_embd*es && residual->nb[2] == n_embd*hc*es &&
        comb->nb[1] == n_embd*es && comb->nb[2] == n_embd*hc*es &&
        n_embd <= 8*1024;
}

void ggml_cuda_op_hc_combine_mix(ggml_backend_cuda_context & ctx, ggml_tensor * comb, ggml_tensor * mix, const hc_shg_args * shg) {
    if (mix->src[2]->type == GGML_TYPE_BF16) {
        ggml_cuda_op_hc_mix_bf16(ctx, mix, comb, shg);
    } else if (mix->type == GGML_TYPE_BF16) {
        ggml_cuda_op_hc_mix_q8_bf16(ctx, mix, comb, shg);
    } else {
        ggml_cuda_op_hc_mix_q8(ctx, mix, comb, shg);
    }
}

// The shared-expert gate chain at i -- MUL_MAT(w F32 [K, 1], y) -> UNARY(SIGMOID) -> MUL(x, .) -> ADD(r, .) -- whose ADD
// is the block_out of an HC_COMBINE that the combine+mix fusion takes: the index of that HC_COMBINE (and of the HC_MIX
// in *mix_idx), or -1.  Structure only, so graph_optimize can keep the chain's inputs alive until the combine.
// GGML_CUDA_FUSE_HC_SHEXP_GATE=0: off.  Declines under the BF16 hc streams (LLAMA_HC_BLK16 / LLAMA_HC_RES16).
int ggml_cuda_hc_shexp_fold_pattern(const ggml_cgraph * cgraph, int i, int * mix_idx) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_HC_SHEXP_GATE"); return e == nullptr || atoi(e) != 0; }();
    if (!on || ggml_cuda_mmb_blk16() || ggml_cuda_mmb_res16() || i + 4 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * gate = cgraph->nodes[i];
    const ggml_tensor * sig  = cgraph->nodes[i + 1];
    const ggml_tensor * mul  = cgraph->nodes[i + 2];
    const ggml_tensor * add  = cgraph->nodes[i + 3];
    if (gate->op != GGML_OP_MUL_MAT || gate->src[0]->type != GGML_TYPE_F32 || gate->src[0]->ne[1] != 1 ||
            sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != gate ||
            mul->op != GGML_OP_MUL || (mul->src[0] != sig && mul->src[1] != sig) ||
            add->op != GGML_OP_ADD || (add->src[0] != mul && add->src[1] != mul)) {
        return -1;
    }
    // step over views that do not read the ADD (the hc_inject slice of the layer's mixer output)
    int k = i + 4;
    while (k < cgraph->n_nodes && k <= i + 6 && cgraph->nodes[k]->op == GGML_OP_VIEW &&
           cgraph->nodes[k]->view_src != add && cgraph->nodes[k]->src[0] != add) {
        ++k;
    }
    if (k >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_HC_COMBINE || cgraph->nodes[k]->src[1] != add) {
        return -1;
    }
    const ggml_tensor * comb = cgraph->nodes[k];
    int j = k + 1;
    while (j < cgraph->n_nodes && j <= k + 3 && cgraph->nodes[j]->op == GGML_OP_VIEW &&
           cgraph->nodes[j]->view_src != comb && cgraph->nodes[j]->src[0] != comb) {
        ++j;
    }
    if (j >= cgraph->n_nodes || !ggml_cuda_hc_combine_mix_fusable(comb, cgraph->nodes[j])) {
        return -1;
    }
    if (mix_idx) {
        *mix_idx = j;
    }
    return k;
}

// The fold itself, from ggml_cuda_shexp_gate_sigmoid_try_fuse once that fusion's own checks passed (the gate, the sigmoid
// and the product have no other reader, the ADD does not overlap y or w): the gate launch is dropped and the combine+mix
// computes block_out (hc_shg_sig).  Returns the nodes consumed up to the HC_MIX, 0 to fall back to the gate launch.
int ggml_cuda_hc_shexp_fold_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    int j = -1;
    const int k = ggml_cuda_hc_shexp_fold_pattern(cgraph, i, &j);
    if (k < 0) {
        return 0;
    }
    const ggml_tensor * gate = cgraph->nodes[i];
    const ggml_tensor * sig  = cgraph->nodes[i + 1];
    const ggml_tensor * mul  = cgraph->nodes[i + 2];
    const ggml_tensor * add  = cgraph->nodes[i + 3];
    ggml_tensor       * comb = cgraph->nodes[k];
    ggml_tensor       * mix  = cgraph->nodes[j];
    const ggml_tensor * w    = gate->src[0];
    const ggml_tensor * y    = gate->src[1];
    const ggml_tensor * x    = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * r    = add->src[0] == mul ? add->src[1] : add->src[0];
    const int64_t n_embd     = comb->src[0]->ne[0];
    const int64_t nt         = comb->src[0]->ne[2];
    const int64_t K          = w->ne[0];

    // the mul_mat_vec_f launch this replaces must be a 256-thread block on wave32 (hc_shg_sig is that block)
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (warp_size != 32 || ggml_cuda_mmvf_block_size(K, cc, warp_size) != 256 || K % 2 != 0 || K / 2 > INT_MAX) {
        return 0;
    }
    const ggml_type xr_type = x->type;
    const ggml_type y_type  = y->type;
    const bool xr_bf16 = xr_type == GGML_TYPE_BF16;
    const bool y_bf16  = y_type == GGML_TYPE_BF16;
    if ((xr_type != GGML_TYPE_F32 && !xr_bf16) || (y_type != GGML_TYPE_F32 && !(y_bf16 && xr_bf16)) ||
            r->type != xr_type || add->type != xr_type ||
            y->nb[0] != ggml_type_size(y_type) || y->nb[1] % (2*ggml_type_size(y_type)) != 0 || y->ne[0] != K ||
            y->ne[1] != nt ||
            x->ne[0] != n_embd || r->ne[0] != n_embd || add->ne[0] != n_embd || x->ne[1] != nt || r->ne[1] != nt ||
            add->ne[1] != nt || x->nb[0] != ggml_type_size(xr_type) || r->nb[0] != ggml_type_size(xr_type) ||
            ggml_nrows(x) != nt || ggml_nrows(r) != nt || ggml_nrows(add) != nt ||
            (add->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    // block_out is never stored: nothing but the combine may read the ADD
    for (int n = 0; n < cgraph->n_nodes; ++n) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = cgraph->nodes[n]->src[s];
            if (src != nullptr && (src == add || src->view_src == add) && cgraph->nodes[n] != comb) {
                return 0;
            }
        }
    }
    // the combine's blocks write comb while the others still read w, y, x and r
    const auto disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
    };
    if (!disjoint(comb, w) || !disjoint(comb, y) || !disjoint(comb, x) || !disjoint(comb, r)) {
        return 0;
    }
    hc_shg_args shg{};
    shg.w         = (const float *) w->data;
    shg.y         = y->data;
    shg.x         = x->data;
    shg.r         = r->data;
    shg.y_stride2 = (int64_t) (y->nb[1] / (2*ggml_type_size(y_type)));
    shg.x_stride  = (int64_t) (x->nb[1] / ggml_type_size(xr_type));
    shg.r_stride  = (int64_t) (r->nb[1] / ggml_type_size(xr_type));
    shg.ncols2    = (int) (K / 2);
    shg.one_col   = nt == 1;
    shg.bf16_y    = y_bf16;
    {
        // GGML_CUDA_HC_SHEXP_LOG=1: one line the first time each band folds (proves the fold fires)
        static const bool on = getenv("GGML_CUDA_HC_SHEXP_LOG") != nullptr;
        static bool       seen[2] = { false, false };
        if (on && !seen[nt > 1]) {
            seen[nt > 1] = true;
            GGML_LOG_INFO("hc_shexp_fold: %s %s tokens %d K %d\n", comb->name, ggml_type_name(mix->src[2]->type), (int) nt, (int) K);
        }
    }
    ggml_cuda_op_hc_combine_mix(ctx, comb, mix, &shg);
    return j - i;
}

template <typename T>
static void ggml_cuda_op_hc_combine_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * residual  = dst->src[0];
    const ggml_tensor * block_out = dst->src[1];
    const ggml_tensor * inject    = dst->src[2];

    GGML_ASSERT(residual->type  == dst->type);
    GGML_ASSERT(block_out->type == dst->type);
    GGML_ASSERT(inject->type    == dst->type);
    GGML_ASSERT(dst->type       == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    const int hc = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(hc > 0 && hc <= 8);

    const int64_t n_embd   = residual->ne[0];
    const int64_t n_tokens = residual->ne[2];

    GGML_ASSERT(n_tokens >= 1 && n_tokens <= HC_BF16_MAX_TOKENS);  // decode/verify band (the BF16 models' wider one)
    GGML_ASSERT(residual->ne[1] == hc);
    GGML_ASSERT(block_out->ne[0] == n_embd);
    GGML_ASSERT(inject->ne[0] == hc);
    GGML_ASSERT(residual->nb[1] == n_embd*sizeof(T));   // contiguous rows
    GGML_ASSERT(dst->nb[1]      == n_embd*sizeof(T));
    GGML_ASSERT(residual->nb[2] == n_embd*hc*sizeof(T));  // contiguous tokens
    GGML_ASSERT(dst->nb[2]      == n_embd*hc*sizeof(T));
    GGML_ASSERT(block_out->ne[1] == n_tokens || block_out->ne[1] == 1);  // broadcast allowed
    GGML_ASSERT(inject->ne[1]    == n_tokens || inject->ne[1]    == 1);
    // block_out and inject may be broadcast (ne[1] == 1) and inject is often a
    // view into the mix output, whose row stride is the mix dst stride rather
    // than hc*4: a zero per-token stride expresses the broadcast, otherwise the
    // tensor's own nb[1] is the per-token step
    const int64_t res_stride_t    = residual->nb[2] / sizeof(T);
    const int64_t dst_stride_t    = dst->nb[2]      / sizeof(T);
    const int64_t bo_stride_t     = block_out->ne[1] == 1 ? 0 : block_out->nb[1] / sizeof(T);
    const int64_t inject_stride_t = inject->ne[1]    == 1 ? 0 : inject->nb[1]    / sizeof(T);

    cudaStream_t stream = ctx.stream();

    const dim3 block_nums((n_embd + 255) / 256, n_tokens);
    const dim3 block_dims(256);
    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};
    ggml_cuda_kernel_launch((hc_combine_kernel<T>), launch_params,
            (const T *) residual->data, (const T *) block_out->data,
            (const T *) inject->data, (T *) dst->data,
            (int) n_embd, hc,
            res_stride_t, bo_stride_t, inject_stride_t, dst_stride_t);
}

void ggml_cuda_op_hc_combine(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->type == GGML_TYPE_BF16) {
        ggml_cuda_op_hc_combine_impl<nv_bfloat16>(ctx, dst);
    } else {
        ggml_cuda_op_hc_combine_impl<float>(ctx, dst);
    }
}

// HC_COMBINE -> BF16 HC_MIX (GGML_CUDA_FUSE_HC_COMBINE_MIX=0: off): the combine
// and the mixer's norm in one kernel.  Returns the number of graph nodes consumed
// (the HC_MIX node) when fused, 0 when the pattern does not match.
int ggml_cuda_hc_combine_mix_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse_hc_combine_mix = [] { const char * e = getenv("GGML_CUDA_FUSE_HC_COMBINE_MIX"); return e == nullptr || atoi(e) != 0; }();
    if (!fuse_hc_combine_mix || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * comb = cgraph->nodes[i];
    if (comb->op != GGML_OP_HC_COMBINE) {
        return 0;
    }
    // a merged [hc_down | hc_inject] GGUF (post-#31028 converter) puts the two VIEW nodes of that weight between the
    // combine and its mixer; nothing runs for them, so step over them (Qwen4-35B-A3B: 1 -> 79 fusions per token)
    int k = i + 1;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k]) && !ggml_is_empty(cgraph->nodes[k])) {
        ++k;
    }
    if (k >= cgraph->n_nodes || !ggml_cuda_hc_combine_mix_fusable(comb, cgraph->nodes[k])) {
        return 0;
    }
    ggml_cuda_op_hc_combine_mix(ctx, comb, cgraph->nodes[k]);
    return k - i;
}

#undef HC_PF_K

#include <climits>
#include <algorithm>
#include <initializer_list>
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-rdna-host.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "mmb.cuh"

// RNE f32 -> bf16, bit-identical to mmb.cu's mmb_f2bf.
static __device__ __forceinline__ uint16_t dsv4_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Explicitly rounded mul/add: the unfused chain runs every MUL and ADD as its own kernel, so each
// product is rounded before the add and the fused kernels must not contract them into FMAs.
#if defined(__HIP_PLATFORM_AMD__)
static __device__ __forceinline__ float dsv4_mul_rn(const float a, const float b) {
    float r;
    asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

static __device__ __forceinline__ float dsv4_add_rn(const float a, const float b) {
    float r;
    asm("v_add_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
#else
static __device__ __forceinline__ float dsv4_mul_rn(const float a, const float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ float dsv4_add_rn(const float a, const float b) { return __fadd_rn(a, b); }
#endif


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// The HC pre/post kernels are pure streaming (every element is read/written once, no reuse), so the
// bulk accesses use non-temporal loads/stores: they are value-preserving cache hints only (identical
// results), but they stop these buffers from thrashing the L2/MALL that the surrounding GEMM weight
// streams are using.  Measured in situ (gfx1151, IQ4_XS Flash-Next, pp8192): dsv4_hc_pre 605 -> 493
// us/call (+18.6 %), dsv4_hc_post 691 -> 660 ms; the standalone microbench (no competing traffic)
// shows no difference, which is why this was not visible before.
template <typename T>
static __device__ __forceinline__ float dsv4_hc_load(const T * p) {
    if constexpr (std::is_same_v<T, float>) {
        return GGML_CUDA_NT_LOAD(p);
    } else {
        return ggml_cuda_cast<float>(*p);
    }
}

template <typename T>
static __device__ __forceinline__ void dsv4_hc_store(T * p, float v) {
    if constexpr (std::is_same_v<T, float>) {
        GGML_CUDA_NT_STORE(v, p);
    } else {
        *p = ggml_cuda_cast<T>(v);
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, typename T, bool wbf16, bool xbf16, bool affine>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out,
        uint16_t * dst16 = nullptr,
        bool    store_f32 = true) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        float xv;
        if constexpr (xbf16) {
            // HC16: the xn producer skipped its F32 store; read the bf16 copy instead (exact
            // expansion of the RNE-rounded value, so only the F32->bf16 rounding is new).
            const uint16_t h = GGML_CUDA_NT_LOAD((const uint16_t *) x + i0*sx0 + ih*sx1 + it*sx2);
            xv = __uint_as_float(((uint32_t) h) << 16);
        } else {
            xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        }
        float wv;
        if constexpr (gated) {
            float wr;
            if constexpr (wbf16) {
                // the producer (MMB dense) wrote the gate into its pinned BF16 slot; expand the
                // bf16 back to f32 exactly (round-to-nearest-even on the way in, so this reproduces
                // the value the producer rounded to -- a numerics change vs the F32 chain, approved
                // as a prefill re-baseline).
                const uint16_t h = GGML_CUDA_NT_LOAD((const uint16_t *) weights + i0*sw0 + ih*sw1 + it*sw2);
                wr = __uint_as_float(((uint32_t) h) << 16);
            } else {
                wr = ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2]);
            }
            wv = 1.0f / (1.0f + expf(-wr));
        } else if constexpr (affine) {
            const float v = dsv4_add_rn(dsv4_mul_rn(ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]), w_scale_in[0]), w_base[ih]);
            const float sig = 1.0f / (1.0f + expf(-v));
            wv = dsv4_add_rn(dsv4_mul_rn(w_scale_out, sig), w_bias_out);
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        const float prod = dsv4_mul_rn(xv, wv);
        sum = (ih == 0) ? prod : dsv4_add_rn(sum, prod);
    }

    const float v = dsv4_mul_rn(scale, sum);
    if (store_f32) dsv4_hc_store(dst + i0*sd0 + it*sd1, v);
    if (dst16 != nullptr) {
        GGML_CUDA_NT_STORE(dsv4_f2bf(v), dst16 + i0*sd0 + it*sd1);
    }
}

// Vectorized float4 fast path for contiguous inner dimension (sx0=sw0=sd0=1, n_embd%4==0, 16-byte aligned).
// Eliminates 64-bit integer div/mod per element and uses 128-bit coalesced loads/stores; mathematically bit-exact.
template <bool gated>
static __global__ void dsv4_hc_pre_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        int n_embd4,
        int hc,
        int64_t sx1_4,
        int64_t sx2_4,
        int64_t sw0,
        int64_t sw1_4,
        int64_t sw2_4,
        int64_t sd1_4,
        float   scale,
        uint16_t * __restrict__ dst16,
        bool    store_f32) {
    ggml_cuda_pdl_lc();
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n_embd4) {
        return;
    }
    const int64_t it = blockIdx.y;
    ggml_cuda_pdl_sync();

    const float4 * x4 = (const float4 *) x + it * sx2_4 + i4;
    float s0, s1, s2, s3;
    if constexpr (gated) {
        const float4 * w4 = (const float4 *) weights + it * sw2_4 + i4;
        {
            const float4 xv = x4[0];
            const float4 wr = w4[0];
            s0 = dsv4_mul_rn(xv.x, 1.0f / (1.0f + expf(-wr.x)));
            s1 = dsv4_mul_rn(xv.y, 1.0f / (1.0f + expf(-wr.y)));
            s2 = dsv4_mul_rn(xv.z, 1.0f / (1.0f + expf(-wr.z)));
            s3 = dsv4_mul_rn(xv.w, 1.0f / (1.0f + expf(-wr.w)));
        }
        for (int ih = 1; ih < hc; ++ih) {
            const float4 xv = x4[ih * sx1_4];
            const float4 wr = w4[ih * sw1_4];
            s0 = dsv4_add_rn(s0, dsv4_mul_rn(xv.x, 1.0f / (1.0f + expf(-wr.x))));
            s1 = dsv4_add_rn(s1, dsv4_mul_rn(xv.y, 1.0f / (1.0f + expf(-wr.y))));
            s2 = dsv4_add_rn(s2, dsv4_mul_rn(xv.z, 1.0f / (1.0f + expf(-wr.z))));
            s3 = dsv4_add_rn(s3, dsv4_mul_rn(xv.w, 1.0f / (1.0f + expf(-wr.w))));
        }
    } else {
        {
            const float4 xv = x4[0];
            const float wv = weights[it * sw1_4];
            s0 = dsv4_mul_rn(xv.x, wv);
            s1 = dsv4_mul_rn(xv.y, wv);
            s2 = dsv4_mul_rn(xv.z, wv);
            s3 = dsv4_mul_rn(xv.w, wv);
        }
        for (int ih = 1; ih < hc; ++ih) {
            const float4 xv = x4[ih * sx1_4];
            const float wv = weights[ih * sw0 + it * sw1_4];
            s0 = dsv4_add_rn(s0, dsv4_mul_rn(xv.x, wv));
            s1 = dsv4_add_rn(s1, dsv4_mul_rn(xv.y, wv));
            s2 = dsv4_add_rn(s2, dsv4_mul_rn(xv.z, wv));
            s3 = dsv4_add_rn(s3, dsv4_mul_rn(xv.w, wv));
        }
    }
    const float v0 = dsv4_mul_rn(scale, s0);
    const float v1 = dsv4_mul_rn(scale, s1);
    const float v2 = dsv4_mul_rn(scale, s2);
    const float v3 = dsv4_mul_rn(scale, s3);
    if (store_f32) {
        float * dp = (float *) ((float4 *) dst + it * sd1_4 + i4);
        GGML_CUDA_NT_STORE(v0, dp + 0);
        GGML_CUDA_NT_STORE(v1, dp + 1);
        GGML_CUDA_NT_STORE(v2, dp + 2);
        GGML_CUDA_NT_STORE(v3, dp + 3);
    }
    if (dst16 != nullptr) {
        uint16_t * hp = dst16 + (it * sd1_4 + i4) * 4;
        GGML_CUDA_NT_STORE(dsv4_f2bf(v0), hp + 0);
        GGML_CUDA_NT_STORE(dsv4_f2bf(v1), hp + 1);
        GGML_CUDA_NT_STORE(dsv4_f2bf(v2), hp + 2);
        GGML_CUDA_NT_STORE(dsv4_f2bf(v3), hp + 3);
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        const float inner = dsv4_mul_rn(gate_scale_in, p);
        const float sig = 1.0f / (1.0f + expf(-inner));
        p = dsv4_mul_rn(gate_scale_out, sig);
    }

    float sum = dsv4_mul_rn(dsv4_hc_load(x + i0*sx0 + it*sx1), p);
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            const float prod = dsv4_mul_rn(dsv4_hc_load(residual + i0*sr0 + isrc*sr1 + it*sr2),
                    ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]));
            sum = dsv4_add_rn(sum, prod);
        }
    } else {
        sum = dsv4_add_rn(sum, dsv4_hc_load(residual + i0*sr0 + idst*sr1 + it*sr2));
    }

    dsv4_hc_store(dst + i0*sd0 + idst*sd1 + it*sd2, sum);
}


// 16-byte vector paths for prompts (32 tokens and more): dim 0 contiguous, n_embd and the row strides multiples of the vector width.
// One thread per 16 bytes of a row; the per-element math and its order match the scalar kernels above.
template <typename T> struct hc_vec { static constexpr int n = 16 / sizeof(T); using type = int4; };

template <typename T>
static __device__ __forceinline__ void hc_load(const T * p, float (&v)[hc_vec<T>::n]) {
    const int4 raw = *reinterpret_cast<const int4 *>(p);
    const T * e = reinterpret_cast<const T *>(&raw);
#pragma unroll
    for (int j = 0; j < hc_vec<T>::n; ++j) {
        v[j] = ggml_cuda_cast<float>(e[j]);
    }
}

template <typename T>
static __device__ __forceinline__ void hc_store(T * p, const float (&v)[hc_vec<T>::n]) {
    int4 raw;
    T * e = reinterpret_cast<T *>(&raw);
#pragma unroll
    for (int j = 0; j < hc_vec<T>::n; ++j) {
        e[j] = ggml_cuda_cast<T>(v[j]);
    }
    *reinterpret_cast<int4 *>(p) = raw;
}

// grid.x = token, grid.y = chunk of n_embd/V
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre_vec(
        const T * x, const T * weights, T * dst,
        int n_embd, int hc, int64_t sx1, int64_t sx2, int64_t sw0, int64_t sw1, int64_t sw2, int64_t sd1, float scale,
        const float * w_scale_in, const float * w_base, float w_scale_out, float w_bias_out) {
    constexpr int V = hc_vec<T>::n;
    ggml_cuda_pdl_lc();
    const int     i0 = (blockIdx.y * blockDim.x + threadIdx.x) * V;
    const int64_t it = blockIdx.x;
    if (i0 >= n_embd) {
        return;
    }
    ggml_cuda_pdl_sync();

    float sum[V];
#pragma unroll
    for (int j = 0; j < V; ++j) {
        sum[j] = 0.0f;
    }
    for (int ih = 0; ih < hc; ++ih) {
        float xv[V];
        hc_load(x + i0 + ih*sx1 + it*sx2, xv);
        if constexpr (gated) {
            float wv[V];
            hc_load(weights + i0 + ih*sw1 + it*sw2, wv);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                const float prod = dsv4_mul_rn(xv[j], 1.0f / (1.0f + expf(-wv[j])));
                sum[j] = ih == 0 ? prod : dsv4_add_rn(sum[j], prod);
            }
        } else if constexpr (affine) {
            const float v   = dsv4_add_rn(dsv4_mul_rn(ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]), w_scale_in[0]), w_base[ih]);
            const float sig = 1.0f / (1.0f + expf(-v));
            const float wv  = dsv4_add_rn(dsv4_mul_rn(w_scale_out, sig), w_bias_out);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                const float prod = dsv4_mul_rn(xv[j], wv);
                sum[j] = ih == 0 ? prod : dsv4_add_rn(sum[j], prod);
            }
        } else {
            const float wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                const float prod = dsv4_mul_rn(xv[j], wv);
                sum[j] = ih == 0 ? prod : dsv4_add_rn(sum[j], prod);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < V; ++j) {
        sum[j] = dsv4_mul_rn(scale, sum[j]);
    }
    hc_store(dst + i0 + it*sd1, sum);
}

// grid.x = token*hc + stream, grid.y = chunk of n_embd/V
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post_vec(
        const T * x, const T * residual, const T * post, const T * comb, T * dst,
        int n_embd, int hc, int64_t sx1, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2, int64_t sd1, int64_t sd2,
        float gate_scale_in, float gate_scale_out) {
    constexpr int V = hc_vec<T>::n;
    ggml_cuda_pdl_lc();
    const int     i0   = (blockIdx.y * blockDim.x + threadIdx.x) * V;
    const int64_t idst = blockIdx.x % hc;
    const int64_t it   = blockIdx.x / hc;
    if (i0 >= n_embd) {
        return;
    }
    ggml_cuda_pdl_sync();

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        const float sig = 1.0f / (1.0f + expf(-dsv4_mul_rn(gate_scale_in, p)));
        p = dsv4_mul_rn(gate_scale_out, sig);
    }

    float xv[V], sum[V];
    hc_load(x + i0 + it*sx1, xv);
#pragma unroll
    for (int j = 0; j < V; ++j) {
        sum[j] = dsv4_mul_rn(xv[j], p);
    }
    if constexpr (has_comb) {
        for (int isrc = 0; isrc < hc; ++isrc) {
            const float c = ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
            float rv[V];
            hc_load(residual + i0 + isrc*sr1 + it*sr2, rv);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                sum[j] = dsv4_add_rn(sum[j], dsv4_mul_rn(rv[j], c));
            }
        }
    } else {
        float rv[V];
        hc_load(residual + i0 + idst*sr1 + it*sr2, rv);
#pragma unroll
        for (int j = 0; j < V; ++j) {
            sum[j] = dsv4_add_rn(sum[j], rv[j]);
        }
    }
    hc_store(dst + i0 + idst*sd1 + it*sd2, sum);
}

static bool hc_vec_ok(int64_t n_embd, std::initializer_list<const void *> ptrs, std::initializer_list<int64_t> strides, int V) {
    if (n_embd % V != 0) {
        return false;
    }
    for (const void * p : ptrs) {
        if ((uintptr_t) p % 16 != 0) {
            return false;
        }
    }
    for (int64_t st : strides) {
        if (st % V != 0) {
            return false;
        }
    }
    return true;
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    // If the graph marked the gate producer BF16-only, the MMB dense kernel wrote the gate into its
    // pinned BF16 slot; read that copy instead of the (not-written) F32 tensor.  The lookup is null
    // when no BF16 copy exists (MMB off, producer not taken, or threshold not met), so the F32 path
    // runs and the result is bit-identical to before.
    const ggml_tensor * w_root = weights->view_src ? weights->view_src : weights;
    const uint16_t * w16 = (std::is_same_v<T, float> && gated && ggml_cuda_mmb_is_bf16_only(w_root)) ? ggml_cuda_mmb_cache_lookup(w_root) : nullptr;

    // HC16: the normalized stream xn (src[0]) may have been marked BF16-only by the graph optimizer
    // when every consumer (this op and the two F32 inject GEMMs) reads the bf16 copy.  Then its
    // producer skipped the F32 store and only the bf16 slot holds data.  NOTE: x is a double view
    // (mul -> reshape_2d -> reshape_3d) and the mark is on the mul root, so walk the whole view chain.
    const ggml_tensor * x_root = x;
    while (x_root->view_src) x_root = x_root->view_src;
    const uint16_t * x16 = (std::is_same_v<T, float> && ggml_cuda_mmb_is_bf16_only(x_root)) ? ggml_cuda_mmb_cache_lookup(x_root) : nullptr;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    auto kernel = gated ? (w16 ? (x16 ? dsv4_hc_pre<true, T, true, true, false>  : dsv4_hc_pre<true, T, true, false, false>)
                               : (x16 ? dsv4_hc_pre<true, T, false, true, false> : dsv4_hc_pre<true, T, false, false, false>))
                        : (affine ? (x16 ? dsv4_hc_pre<false, T, false, true, true> : dsv4_hc_pre<false, T, false, false, true>)
                                  : (x16 ? dsv4_hc_pre<false, T, false, true, false> : dsv4_hc_pre<false, T, false, false, false>));
    const void * xptr = x16 ? (const void *) x16 : (const void *) x->data;
    const void * wptr = w16 ? (const void *) w16 : (const void *) weights->data;
    // HC16: if this mixed stream is an MMB GEMM activation, also emit the BF16 copy the GEMM will
    // read (RNE-rounded exactly as mmb_cvt_f32_bf16), so it skips its own conversion pass.  The F32
    // output is still written, so every other consumer is unaffected (bit-identical).
    uint16_t * dst16 = nullptr;
    bool store_f32 = true;
    if constexpr (std::is_same_v<T, float>) {
        if (ggml_cuda_mmb_is_bf16_only(dst)) {
            dst16 = ggml_cuda_mmb_reserve_auto(ctx, dst, (size_t) ggml_nelements(dst));
            store_f32 = false;
        } else if (ggml_cuda_mmb_wants_bf16_copy(dst)) {
            dst16 = ggml_cuda_mmb_reserve_auto(ctx, dst, (size_t) ggml_nelements(dst));
        }
        // no MMB copy: leave the mixed stream's BF16 copy for the cuBLAS BF16 GEMMs that read it (router, indexer, beta/alpha)
        if (dst16 == nullptr && store_f32 && ggml_cuda_bf16_producer_mode() != 0 && ggml_cuda_bf16_src1_cache_on() &&
                dst->view_src == nullptr && ggml_is_contiguous(dst) && n_tokens >= 64 &&
                nbd0 == sizeof(float) && nbd1 == (size_t) n_embd*sizeof(float)) {
            dst16 = (uint16_t *) ctx.bf16_src1_cache_put(dst, ggml_nelements(dst));
        }
        const bool vec4_ok = !affine && !x16 && !w16 && n_embd > 0 && n_tokens > 0 && nbx0 == sizeof(float) && nbd0 == sizeof(float) &&
            (n_embd % 4) == 0 && (nbx1 % 16) == 0 && (nbx2 % 16) == 0 && (nbd1 % 16) == 0 &&
            (!gated || (nbw0 == sizeof(float) && (nbw1 % 16) == 0 && (nbw2 % 16) == 0)) &&
            (((uintptr_t) xptr | (uintptr_t) dst->data) & 15) == 0 &&
            (!gated || (((uintptr_t) wptr) & 15) == 0) &&
            n_tokens <= 65535;
        if (vec4_ok) {
            const int n_embd4 = (int) (n_embd / 4);
            const dim3 vgrid((n_embd4 + block_size - 1) / block_size, (unsigned int) n_tokens, 1);
            const ggml_cuda_kernel_launch_params vlp = ggml_cuda_kernel_launch_params(vgrid, block_dims, 0, ctx.stream());
            if (gated) {
                ggml_cuda_kernel_launch(dsv4_hc_pre_f32_vec4<true>, vlp,
                    (const float *) xptr, (const float *) wptr, (float *) dst->data, n_embd4, (int) hc,
                    (int64_t) (nbx1 / 16), (int64_t) (nbx2 / 16),
                    (int64_t) (nbw0 / sizeof(float)), (int64_t) (nbw1 / 16), (int64_t) (nbw2 / 16),
                    (int64_t) (nbd1 / 16), scale, dst16, store_f32);
            } else {
                ggml_cuda_kernel_launch(dsv4_hc_pre_f32_vec4<false>, vlp,
                    (const float *) xptr, (const float *) wptr, (float *) dst->data, n_embd4, (int) hc,
                    (int64_t) (nbx1 / 16), (int64_t) (nbx2 / 16),
                    (int64_t) (nbw0 / sizeof(float)), (int64_t) (nbw1 / sizeof(float)), 0LL,
                    (int64_t) (nbd1 / 16), scale, dst16, store_f32);
            }
            return;
        }
    }

    {
        constexpr int V = hc_vec<T>::n;
        const int64_t sx0 = nbx0 / sizeof(T), sx1 = nbx1 / sizeof(T), sx2 = nbx2 / sizeof(T);
        const int64_t sw0 = nbw0 / sizeof(T), sw1 = nbw1 / sizeof(T), sw2 = nbw2 / sizeof(T);
        const int64_t sd0 = nbd0 / sizeof(T), sd1 = nbd1 / sizeof(T);
        const bool w_ok = gated ? (sw0 == 1 && sw1 % V == 0 && sw2 % V == 0 && (uintptr_t) weights->data % 16 == 0) : true;
        // small token counts are latency bound: the scalar kernel spreads them over more blocks.
        // The 16-byte path does not handle the BF16 side copies (x16 / w16 in, dst16 out); leave
        // those cases to the scalar kernel (the vec4 path above handles dst16/store_f32 itself).
        if (n_tokens >= 32 && !x16 && !w16 && dst16 == nullptr && store_f32 &&
                sx0 == 1 && sd0 == 1 && w_ok && n_embd <= INT_MAX && hc <= INT_MAX && n_tokens <= INT_MAX &&
                hc_vec_ok(n_embd, { x->data, dst->data }, { sx1, sx2, sd1 }, V)) {
            const int nv = (int) (n_embd / V);
            const int bs = std::min(nv, 256);
            const dim3 grid_v((unsigned) n_tokens, (nv + bs - 1) / bs, 1);
            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid_v, dim3(bs, 1, 1), 0, ctx.stream());
            auto kv = gated ? dsv4_hc_pre_vec<true, false, T> : (affine ? dsv4_hc_pre_vec<false, true, T> : dsv4_hc_pre_vec<false, false, T>);
            ggml_cuda_kernel_launch(kv, lp, (const T *) x->data, (const T *) weights->data, (T *) dst->data,
                    (int) n_embd, (int) hc, sx1, sx2, sw0, sw1, sw2, sd1, scale,
                    affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
                    affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
            return;
        }
    }
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) xptr, (const T *) wptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f,
            dst16, store_f32);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    {
        constexpr int V = hc_vec<T>::n;
        const int64_t sx0 = nbx0 / sizeof(T), sx1 = nbx1 / sizeof(T);
        const int64_t sr0 = nbr0 / sizeof(T), sr1 = nbr1 / sizeof(T), sr2 = nbr2 / sizeof(T);
        const int64_t sd0 = nbd0 / sizeof(T), sd1 = nbd1 / sizeof(T), sd2 = nbd2 / sizeof(T);
        if (n_tokens >= 32 && sx0 == 1 && sr0 == 1 && sd0 == 1 && n_embd <= INT_MAX && hc <= INT_MAX && hc * n_tokens <= INT_MAX &&
                hc_vec_ok(n_embd, { x->data, residual->data, dst->data }, { sx1, sr1, sr2, sd1, sd2 }, V)) {
            const int nv = (int) (n_embd / V);
            const int bs = std::min(nv, 256);
            const dim3 grid_v((unsigned) (hc * n_tokens), (nv + bs - 1) / bs, 1);
            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid_v, dim3(bs, 1, 1), 0, ctx.stream());
            auto kv = comb ? (gated ? dsv4_hc_post_vec<true,  true, T> : dsv4_hc_post_vec<true,  false, T>)
                           : (gated ? dsv4_hc_post_vec<false, true, T> : dsv4_hc_post_vec<false, false, T>);
            ggml_cuda_kernel_launch(kv, lp, (const T *) x->data, (const T *) residual->data,
                    (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
                    (int) n_embd, (int) hc, sx1, sr1, sr2, nbp0 / sizeof(T), nbp1 / sizeof(T),
                    nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T), sd1, sd2, gate_in, gate_out);
            return;
        }
    }

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

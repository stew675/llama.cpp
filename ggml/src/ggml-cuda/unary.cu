#include "common-reduce.cuh"
#include <vector>
#include <atomic>
#include "common-context.cuh"
#include "common-launch.cuh"
#include "unary.cuh"
#include "gdn-norm-gate.cuh"
#include "fusion-predicates.cuh"   // ggml_cuda_sigmoid_mul_add_fusable: shared with mmvf's arm (F2)

#include "convert.cuh"
#include "mmb.cuh"
#include "common-rdna-dev.cuh"

// RNE f32 -> bf16, bit-identical to mmb.cu's mmb_f2bf.
static __device__ __forceinline__ uint16_t unary_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static __device__ __forceinline__ float op_abs(float x) {
    return fabsf(x);
}

static __device__ __forceinline__ float op_sgn(float x) {
    return (x > 0.f ? 1.f : ((x < 0.f ? -1.f : 0.f)));
}

static __device__ __forceinline__ float op_neg(float x) {
    return -x;
}

static __device__ __forceinline__ float op_step(float x) {
    return x > 0.0f;
}

static __device__ __forceinline__ float op_gelu(float x) {
    return ggml_cuda_op_gelu_single(x);
}

static __device__ __forceinline__ float op_gelu_erf(float x) {
    const float SQRT_2_INV = 0.70710678118654752440084436210484f;

    if (x < -5.5f) {
        return 0.5f*x*erfcf(-x*SQRT_2_INV);
    }
    return 0.5f*x*(1.0f + erff(x*SQRT_2_INV));
}

static __device__ __forceinline__ float op_gelu_quick(float x) {
    const float GELU_QUICK_COEF = -1.702f;

    return x * (1.0f / (1.0f + expf(GELU_QUICK_COEF * x)));
}

static __device__ __forceinline__ float op_silu(float x) {
    return ggml_cuda_op_silu_single(x);
}

static __device__ __forceinline__ float op_tanh(float x) {
    return tanhf(x);
}

static __device__ __forceinline__ float op_relu(float x) {
    return fmaxf(x, 0);
}

static __device__ __forceinline__ float op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float op_hardsigmoid(float x) {
    return fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_hardswish(float x) {
    return x * fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_exp(float x) {
    return expf(x);
}

static __device__ __forceinline__ float op_sqr(float x) {
    return x * x;
}

static __device__ __forceinline__ float op_relu_sqr(float x) {
    const float r = fmaxf(x, 0.0f);
    return r * r;
}

static __device__ __forceinline__ float op_sqrt(float x) {
    return sqrtf(x);
}

static __device__ __forceinline__ float op_sin(float x) {
    return sinf(x);
}

static __device__ __forceinline__ float op_cos(float x) {
    return cosf(x);
}

static __device__ __forceinline__ float op_log(float x) {
    return logf(x);
}

static __device__ __forceinline__ float op_expm1(float x) {
    return expm1f(x);
}

static __device__ __forceinline__ float op_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float op_elu(float x) {
    return (x > 0.f) ? x : expm1f(x);
}

static __device__ __forceinline__ float op_floor(float x) {
    return floorf(x);
}

static __device__ __forceinline__ float op_ceil(float x) {
    return ceilf(x);
}

static __device__ __forceinline__ float op_round(float x) {
    return roundf(x);
}

static __device__ __forceinline__ float op_trunc(float x) {
    return trunc(x);
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel(const T * x, T * dst, const int k, uint16_t * dst16 = nullptr, bool store_f32 = true) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    const float v = op(ggml_cuda_cast<float>(x[i]));
    if (store_f32) dst[i] = ggml_cuda_cast<T>(v);
    if (dst16 != nullptr) {
        dst16[i] = unary_f2bf(v);
    }
}

template <float (*op)(float)>
static __global__ void unary_op_kernel_f32_vec4(const float4 * __restrict__ x, float4 * __restrict__ dst, const int k4, uint16_t * __restrict__ dst16, bool store_f32) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k4) {
        return;
    }
    ggml_cuda_pdl_sync();
    const float4 xv = x[i];
    const float4 rv = make_float4(op(xv.x), op(xv.y), op(xv.z), op(xv.w));
    if (store_f32) {
        dst[i] = rv;
    }
    if (dst16 != nullptr) {
        uint16_t * hp = dst16 + i * 4;
        hp[0] = unary_f2bf(rv.x);
        hp[1] = unary_f2bf(rv.y);
        hp[2] = unary_f2bf(rv.z);
        hp[3] = unary_f2bf(rv.w);
    }
}

template <float (*op)(float)>
static __global__ void unary_op_kernel_strided_2d_f32_vec4(
        const float * __restrict__ x, float * __restrict__ dst,
        const int ne00_4, const int64_t sx1_4, const int64_t sd1_4,
        uint16_t * __restrict__ dst16, bool store_f32) {
    ggml_cuda_pdl_lc();
    const int i4 = blockDim.x*blockIdx.x + threadIdx.x;
    if (i4 >= ne00_4) {
        return;
    }
    const int64_t r = blockIdx.y;
    ggml_cuda_pdl_sync();
    const float4 xv = ((const float4 *) x)[r * sx1_4 + i4];
    const float4 rv = make_float4(op(xv.x), op(xv.y), op(xv.z), op(xv.w));
    if (store_f32) {
        ((float4 *) dst)[r * sd1_4 + i4] = rv;
    }
    if (dst16 != nullptr) {
        uint16_t * hp = dst16 + (r * ne00_4 + i4) * 4;
        hp[0] = unary_f2bf(rv.x);
        hp[1] = unary_f2bf(rv.y);
        hp[2] = unary_f2bf(rv.z);
        hp[3] = unary_f2bf(rv.w);
    }
}

template <float (*op)(float), typename T>
static void unary_cuda(const T * x, T * dst, const int k, cudaStream_t stream, uint16_t * dst16 = nullptr, bool store_f32 = true) {
    if constexpr (std::is_same_v<T, float>) {
        if (k > 0 && (k & 3) == 0 && ((((uintptr_t) x) | ((uintptr_t) dst)) & 15) == 0) {
            const int k4 = k >> 2;
            const int num_blocks = (k4 + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
            ggml_cuda_kernel_launch(unary_op_kernel_f32_vec4<op>, launch_params, (const float4 *) x, (float4 *) dst, k4, dst16, store_f32);
            return;
        }
    }
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel<op, T>, launch_params, x, dst, k, dst16, store_f32);
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        uint16_t * dst16 = nullptr, bool store_f32 = true) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    int64_t rem = i;
    const int64_t i0 = rem % ne00; rem /= ne00;
    const int64_t i1 = rem % ne01; rem /= ne01;
    const int64_t i2 = rem % ne02;
    const int64_t i3 = rem / ne02;
    const size_t src_byte_offset = i0 * nb00 + i1 * nb01 + i2 * nb02 + i3 * nb03;
    const size_t dst_byte_offset = i0 * nb0  + i1 * nb1  + i2 * nb2  + i3 * nb3;
    const T * src_ptr = (const T *)((const char *)x   + src_byte_offset);
          T * dst_ptr = (      T *)((      char *)dst + dst_byte_offset);

    ggml_cuda_pdl_sync();
    // A strided source is still a *linear* destination: the dst element order is the tensor's own, so
    // the BF16 side copy the HC16 graph optimizer asked for is written at the same index the contiguous
    // kernel uses.  Dropping it here (as this kernel used to) is a correctness defect, not a missed
    // optimisation: the producer has already published (root, data) in its BF16 producer slot, so the
    // consumer GEMM finds that slot and reads uninitialised memory instead of converting the F32 --
    // the qwen4exp hc gate activation (silu of a row view of the merged hc_down|hc_inject GEMM) is
    // strided on every prefill, which is the long-prefill corruption of issue #431.
    // The F32 store is indexed by the DST's own byte strides (upstream #33322), so an in-place unary on a
    // strided view writes its elements and not the padding between them.
    const float v = op(ggml_cuda_cast<float>(*src_ptr));
    if (store_f32) *dst_ptr = ggml_cuda_cast<T>(v);
    if (dst16 != nullptr) dst16[i] = unary_f2bf(v);
}

template <float (*op)(float), typename T>
static void unary_cuda_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        cudaStream_t stream, uint16_t * dst16 = nullptr, bool store_f32 = true) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel_strided<op, T>, launch_params,
        x, dst, k, ne00, ne01, ne02, nb00, nb01, nb02, nb03, nb0, nb1, nb2, nb3, dst16, store_f32);
}

template <float (*op)(float)>
void ggml_cuda_op_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    // HC16: if this unary output is an MMB GEMM activation, also emit the BF16 copy the GEMM will
    // read (RNE-rounded exactly as mmb_cvt_f32_bf16), so it skips its own conversion pass.  The F32
    // output is still written, so every other consumer is unaffected (bit-identical).
    uint16_t * dst16 = nullptr;
    bool store_f32 = true;
    if (ggml_cuda_mmb_is_bf16_only(dst)) {
        dst16 = ggml_cuda_mmb_reserve_auto(ctx, dst, (size_t) ggml_nelements(dst));
        store_f32 = false;
    } else if (ggml_cuda_mmb_wants_bf16_copy(dst)) {
        dst16 = ggml_cuda_mmb_reserve_auto(ctx, dst, (size_t) ggml_nelements(dst));
    }
    // A strided DST takes the strided path too (upstream #33322): an in-place unary on a row view must
    // write its elements, not the linear index that lands in the padding between them.
    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), stream, dst16, store_f32);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), stream, dst16, store_f32);
        } else {
            unary_cuda<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), stream, dst16, store_f32);
        }
    } else {
        // The HC16 BF16 side copy and the F32 elision must be honoured on this path too (see the
        // kernel's comment): the producer slot is already published, so a copy that is not written is
        // read back by the consumer GEMM as uninitialised memory (issue #431).
        // DIAGNOSTIC (test hook, never a supported configuration; DIAGNOSTIC.md section 10): keep the
        // producer slot published but write no copy -- the pre-r426 behaviour, on purpose.  It is
        // scripts/gate-mmb-hc16.sh's non-vacuity control: the shipped build must be coherent and this
        // arm must reproduce the run of one character, or the gate cannot see the defect it pins.
        static const bool hc16_skip_fill = getenv("GGML_CUDA_MMB_HC16_SKIP_FILL") != nullptr;
        uint16_t * dst16_strided = hc16_skip_fill ? nullptr : dst16;
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda_strided<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream, dst16_strided, store_f32);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda_strided<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream, dst16_strided, store_f32);
        } else {
            if (src0->ne[0] > 0 && src0->ne[1] > 0 && src0->ne[2] == 1 && src0->ne[3] == 1 && src0->ne[1] <= 65535 &&
                    src0->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
                    (src0->ne[0] & 3) == 0 && (src0->nb[1] & 15) == 0 && (dst->nb[1] & 15) == 0 &&
                    ((((uintptr_t) src0_d) | ((uintptr_t) dst_d)) & 15) == 0) {
                const int ne00_4 = (int) (src0->ne[0] >> 2);
                const dim3 grid((ne00_4 + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE, (unsigned int) src0->ne[1], 1);
                const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid, CUDA_NEG_BLOCK_SIZE, 0, stream);
                ggml_cuda_kernel_launch(unary_op_kernel_strided_2d_f32_vec4<op>, lp,
                    (const float *) src0_d, (float *) dst_d, ne00_4,
                    (int64_t) (src0->nb[1] >> 4), (int64_t) (dst->nb[1] >> 4), dst16_strided, store_f32);
            } else {
                unary_cuda_strided<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0),
                    src0->ne[0], src0->ne[1], src0->ne[2],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream, dst16_strided, store_f32);
            }
        }
    }
}

void ggml_cuda_op_abs(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_abs>(ctx, dst);
}

void ggml_cuda_op_sgn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sgn>(ctx, dst);
}

void ggml_cuda_op_neg(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_neg>(ctx, dst);
}

void ggml_cuda_op_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_step>(ctx, dst);
}

void ggml_cuda_op_gelu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu>(ctx, dst);
}

void ggml_cuda_op_gelu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_gelu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_quick>(ctx, dst);
}

void ggml_cuda_op_silu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_silu>(ctx, dst);
}

void ggml_cuda_op_tanh(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_tanh>(ctx, dst);
}

void ggml_cuda_op_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_relu>(ctx, dst);
}

// sigmoid(g) * x + y for a per-row (ne[0] == 1) gate g, as the UNARY(sigmoid) -> MUL(x, s) -> ADD(y, .) chain computes
// it (qwen4exp shared-expert gate: ffn_out = moe_out + ffn_shexp * sigmoid(gate)): the same op_sigmoid, the product
// rounded before the add (no contraction), so bit-identical to the three kernels.
static __global__ void sigmoid_mul_add_f32(const float * g, const float * x, const float * y, float * dst, const int ne0,
        const int64_t g_s1, const int64_t x_s1, const int64_t y_s1, const int64_t dst_s1) {
    const int64_t t = blockIdx.y;
    const int     i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ne0) {
        return;
    }
    const float s = op_sigmoid(g[t*g_s1]);
    {
#pragma clang fp contract(off)
        dst[t*dst_s1 + i] = y[t*y_s1 + i] + x[t*x_s1 + i] * s;
    }
}

// BF16-stream form: sigmoid stays F32 (the gate is an F32 projection), while the MUL and ADD are BF16.
// The chain rounds the MUL result to BF16 before the ADD, then rounds the ADD result to BF16.
static __global__ void sigmoid_mul_add_bf16(const float * g, const nv_bfloat16 * x, const nv_bfloat16 * y, nv_bfloat16 * dst,
        const int ne0, const int64_t g_s1, const int64_t x_s1, const int64_t y_s1, const int64_t dst_s1) {
    const int64_t t = blockIdx.y;
    const int     i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ne0) {
        return;
    }
    const float s = op_sigmoid(g[t*g_s1]);
    const float prod = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(ggml_cuda_cast<float>(x[t*x_s1 + i]) * s));
    const float sum = ggml_cuda_cast<float>(y[t*y_s1 + i]) + prod;
    dst[t*dst_s1 + i] = ggml_cuda_cast<nv_bfloat16>(sum);
}

void ggml_cuda_op_sigmoid_mul_add(ggml_backend_cuda_context & ctx, ggml_tensor * sig, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * g = sig->src[0];
    const ggml_tensor * x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * y = add->src[0] == mul ? add->src[1] : add->src[0];
    const int     ne0  = (int) add->ne[0];
    const int64_t nrow = add->ne[1];
    const dim3 grid((ne0 + 255) / 256, nrow);
    if (x->type == GGML_TYPE_BF16) {
        sigmoid_mul_add_bf16<<<grid, 256, 0, ctx.stream()>>>((const float *) g->data,
                (const nv_bfloat16 *) x->data, (const nv_bfloat16 *) y->data, (nv_bfloat16 *) add->data,
                ne0, g->nb[1] / sizeof(float),
                x->nb[1] / sizeof(nv_bfloat16), y->nb[1] / sizeof(nv_bfloat16), add->nb[1] / sizeof(nv_bfloat16));
    } else {
        sigmoid_mul_add_f32<<<grid, 256, 0, ctx.stream()>>>((const float *) g->data, (const float *) x->data, (const float *) y->data,
                (float *) add->data, ne0, g->nb[1] / sizeof(float), x->nb[1] / sizeof(float), y->nb[1] / sizeof(float),
                add->nb[1] / sizeof(float));
    }
}

// UNARY(sigmoid) -> MUL -> ADD with a per-row gate (GGML_CUDA_FUSE_SIGMOID_MUL_ADD=0: off): one
// kernel.  Returns the number of nodes consumed (2) when fused, 0 otherwise.
int ggml_cuda_sigmoid_mul_add_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse_sig_mul_add = [] { const char * e = getenv("GGML_CUDA_FUSE_SIGMOID_MUL_ADD"); return e == nullptr || atoi(e) != 0; }();
    ggml_tensor * node = cgraph->nodes[i];
    if (!fuse_sig_mul_add || node->op != GGML_OP_UNARY || i + 2 >= cgraph->n_nodes ||
            !(ggml_cuda_sigmoid_mul_add_fusable(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]) ||
              ggml_cuda_sigmoid_mul_add_fusable_bf16(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) ||
            !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) {
        return 0;
    }
    // memory overlap is checked by the matcher (the in-place ADD the allocator picks is allowed)
    ggml_cuda_op_sigmoid_mul_add(ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
    return 2;
}

void ggml_cuda_op_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sigmoid>(ctx, dst);
}

void ggml_cuda_op_hardsigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardsigmoid>(ctx, dst);
}

void ggml_cuda_op_hardswish(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardswish>(ctx, dst);
}

void ggml_cuda_op_exp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_exp>(ctx, dst);
}

void ggml_cuda_op_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqr>(ctx, dst);
}

void ggml_cuda_op_sqrt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqrt>(ctx, dst);
}

void ggml_cuda_op_sin(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sin>(ctx, dst);
}

void ggml_cuda_op_cos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_cos>(ctx, dst);
}

void ggml_cuda_op_log(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_log>(ctx, dst);
}

void ggml_cuda_op_elu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_elu>(ctx, dst);
}

void ggml_cuda_op_floor(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_floor>(ctx, dst);
}

void ggml_cuda_op_ceil(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_ceil>(ctx, dst);
}

void ggml_cuda_op_round(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_round>(ctx, dst);
}

void ggml_cuda_op_trunc(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_trunc>(ctx, dst);
}

void ggml_cuda_op_expm1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_expm1>(ctx, dst);
}

// GDN gate chain, softplus(x + dt) * a with dt and a broadcast over the tokens (ADD -> SOFTPLUS -> MUL).
// Decode fuses it into ssm_gate_beta; for the verify band the three elementwise kernels become one.
// Same operations in the same order as k_bin_bcast(add), op_softplus and k_bin_bcast(mul): bit-identical.
static __global__ void add_softplus_mul_bcast_f32(const float * x, const float * dt, const float * a, float * dst,
                                                  const int64_t n, const int64_t ne0) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int64_t c = i % ne0;
    dst[i] = op_softplus(x[i] + dt[c]) * a[c];
}

bool ggml_cuda_op_add_softplus_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * add, const ggml_tensor * sp,
                                   ggml_tensor * mul) {
    if (ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != add || add->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * x  = add->src[0];
    const ggml_tensor * dt = add->src[1];
    const ggml_tensor * a  = mul->src[0] == sp ? mul->src[1] : (mul->src[1] == sp ? mul->src[0] : nullptr);
    if (a == nullptr || x->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32 || sp->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || !ggml_is_contiguous(mul) ||
            !ggml_are_same_shape(x, add) || !ggml_are_same_shape(mul, add) ||
            ggml_nelements(dt) != x->ne[0] || ggml_nelements(a) != x->ne[0] || dt->ne[0] != x->ne[0] || a->ne[0] != x->ne[0]) {
        return false;
    }
    // the unfused MUL computes softplus * a when softplus is src0, a * softplus otherwise; both are one
    // IEEE multiply, so the operand order does not change the result.
    const int64_t n = ggml_nelements(mul);
    const int64_t num_blocks = (n + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    add_softplus_mul_bcast_f32<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) dt->data, (const float *) a->data, (float *) mul->data, n, x->ne[0]);
    return true;
}

void ggml_cuda_op_softplus(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_softplus>(ctx, dst);
}
/* gated ops */

template <float (*op)(float), typename T>
static __global__ void unary_gated_op_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, uint16_t * dst16 = nullptr, bool store_f32 = true) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    ggml_cuda_pdl_sync();
    // streaming loads only (the dst is consumed immediately, so its store stays cached); -38 ms on
    // this kernel in situ at gfx1151 pp8192.  `ggml_cuda_nt_load` no-ops for the non-f32 instantiations.
    const float v = op((float)ggml_cuda_nt_load(x + j0)) * (float)ggml_cuda_nt_load(g + j1);
    if (store_f32) dst[i] = ggml_cuda_cast<T>(v);
    if (dst16 != nullptr) {
        dst16[i] = unary_f2bf(v);
    }
}

// Same as unary_gated_op_kernel but writes the Q8_1 quantized product into the
// per-graph quantize arena instead of the F32 output. Each warp covers 32
// consecutive flat elements (one Q8_1 block), matching quantize_row_q8_1_cuda
// bit-for-bit; k must be a multiple of QK8_1 so the last block is complete.
template <float (*op)(float), typename T>
static __global__ void unary_gated_q8_1_op_kernel(const T * x, const T * g, block_q8_1 * y,
        const int64_t k, const int64_t n, const int64_t o0, const int64_t o1,
        const int64_t row_len, T * dst_f32) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    const float v = op((float)x[j0]) * (float)g[j1];
    if (dst_f32 != nullptr) {
        dst_f32[i] = (T)v; // GLU -> Q8_1: the F32 output is written too
    }

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    // Write the padded per-row layout expected by quantize_row_q8_1_cuda:
    // each row (row_len = the matmul's ne00, the flat length of one
    // batch/channel element) occupies GGML_PAD(row_len, 512)/32 consecutive
    // Q8_1 blocks, so rows do not collide at the padding offset. The mmvq dot
    // only reads the unpadded row_len/32 blocks of each row, so the pad
    // blocks may stay unwritten.
    const int64_t blocks_per_row = (GGML_PAD(row_len, MATRIX_ROW_PADDING)) / QK8_1;
    const int64_t ib = (i / row_len) * blocks_per_row + (i % row_len) / QK8_1;

    float amax = fabsf(v);
    amax = warp_reduce_max<32>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    const int sum = warp_reduce_sum<32, true>((int) q);

    y[ib].qs[lane] = q;
    if (lane == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
}

// Gating MUL (unary BF16 result * F32 other -> BF16) feeding a single MMVQ matmul: writes the Q8_1 rows of the BF16
// product for the per-graph arena.  The unary result was computed by its own node (the gate buffer can be reused by the
// attention output before the MUL), so this reads the already-gated BF16 tensor and the F32 operand, rounds the product
// to BF16 as the unfused MUL stores it, then quantizes the BF16-rounded value exactly as quantize_q8_1<bf16> does.
static __global__ void unary_mul_bf16_f32_q8_1_kernel(const nv_bfloat16 * x, const float * g, block_q8_1 * y,
        const int64_t k, const int64_t row_len) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const float v = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(ggml_cuda_cast<float>(x[i]) * g[i]));

    const int64_t blocks_per_row = (GGML_PAD(row_len, MATRIX_ROW_PADDING)) / QK8_1;
    const int64_t ib = (i / row_len) * blocks_per_row + (i % row_len) / QK8_1;
    const int lane = threadIdx.x % 32;

    float amax = fabsf(v);
    amax = warp_reduce_max<32>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    const int sum = warp_reduce_sum<32, true>((int) q);

    y[ib].qs[lane] = q;
    if (lane == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
}

// unary_gated_q8_1_op_kernel whose `other` operand is the GDN output norm, RMS_NORM(xn) * w over 128-wide rows, computed
// here instead of by rms_norm_f32<256, true>: a 256-thread block holds rows 2b and 2b+1 (warps 0-3, 4-7).  rms_norm_f32
// puts 0 + x*x on threads 0..127 and 0 on 128..255, butterflies each warp, then butterflies the 8 warp sums (lanes 8..31
// the 0 sentinel); here the row's 4 warp sums sit in lanes 0..3 and 0 in the rest: the same values in the same lanes,
// so the same mean, scale and (scale * x) * w.  The product and the Q8_1 block are unary_gated_q8_1_op_kernel's.
// k % 256 == 0, so no thread leaves before the barrier.
// x: the gate operand, head row h of token t at t*o0 + h*128 (o0 = 128*nh when contiguous)
template <float (*op)(float)>
static __global__ void unary_gated_q8_1_norm_kernel(const float * x, const int64_t o0, const float * xn, const int nh,
        const int64_t sn1, const int64_t sn2, const float * w, const float eps, block_q8_1 * y,
        const int64_t k, const int64_t row_len) {
    // one 128-wide row per 256-thread block, as rms_norm_f32<256, true> runs it: threads 128..255 only reduce
    ggml_cuda_pdl_lc();
    const int64_t r   = blockIdx.x;
    const int     tid = threadIdx.x;
    extern __shared__ float s_sum[];
    const float * xc = xn + (r / nh)*sn2 + (r % nh)*sn1;
    float tmp = tid < 128 ? gdn_ng_sq(xc[tid]) : 0.0f;
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);
    const float scale = gdn_ng_scale(tmp, eps);
    if (tid >= 128) {
        return;
    }
    gdn_ng_q8_1<op>(xc[tid], x[(r / nh)*o0 + (r % nh)*128 + tid], w[tid], scale, y, r*128 + tid, row_len, tid % 32);
    GGML_UNUSED(k);
}

// unary_gated_q8_1_norm_kernel for a BF16 gate stream (qwen4exp/qwen35 GDN output gate with BF16 activations): the
// norm input/formals are the F32 ones (rms_norm of the F32 GDN output, weight F32), the gate operand and the gated MUL
// result are BF16, so the sigmoid and the product are rounded to BF16 at the chain's boundaries before the Q8_1 block is
// built from the BF16-rounded value -- bit-identical to the separate rms_norm_f32 + unary + k_bin_bcast + quantize_q8_1
// launches it replaces.
template <float (*op)(float)>
static __global__ void unary_gated_q8_1_norm_bf16_kernel(const nv_bfloat16 * x, const int64_t o0, const float * xn, const int nh,
        const int64_t sn1, const int64_t sn2, const float * w, const float eps, block_q8_1 * y,
        const int64_t k, const int64_t row_len) {
    // one 128-wide row per 256-thread block, as unary_gated_q8_1_norm_kernel (the F32 gate) runs it
    ggml_cuda_pdl_lc();
    const int64_t r   = blockIdx.x;
    const int     tid = threadIdx.x;
    extern __shared__ float s_sum[];
    const float * xc = xn + (r / nh)*sn2 + (r % nh)*sn1;
    float tmp = tid < 128 ? gdn_ng_sq(xc[tid]) : 0.0f;
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);
    const float scale = gdn_ng_scale(tmp, eps);
    if (tid >= 128) {
        return;
    }
    const float xv  = xc[tid];
    const float zv  = ggml_cuda_cast<float>(x[(r / nh)*o0 + (r % nh)*128 + tid]);
    const float gb  = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(op(zv)));
    const float g   = scale * xv * w[tid];
    const float v   = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(gb * g));

    const int64_t blocks_per_row = (GGML_PAD(row_len, MATRIX_ROW_PADDING)) / QK8_1;
    const int64_t i  = r*128 + tid;
    const int64_t ib = (i / row_len) * blocks_per_row + (i % row_len) / QK8_1;

    float amax = fabsf(v);
    amax = warp_reduce_max<32>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    const int sum = warp_reduce_sum<32, true>((int) q);

    const int lane = tid % 32;
    y[ib].qs[lane] = q;
    if (lane == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
    GGML_UNUSED(k);
}

// Elementwise gating MUL (unary * other) feeding a single mmvq matmul: write
// the Q8_1 quantized product into the per-graph arena; the matmul launcher
// finds it via the cache and skips its own quantize.
// The quantize-cache entry of the matmul mm's activation (src1), which its launcher looks up and finds filled:
// cached = someone already wrote it.
void * ggml_cuda_mm_q8_1_entry(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, bool & cached) {
    const ggml_tensor * src1 = mm->src[1]; // the activation the matmul quantizes
    const size_t ts_src1 = ggml_type_size(src1->type);

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s13 = src1->nb[3] / ts_src1;

    const ggml_tensor * src1_key = src1;
    // The cache identity is the root's data pointer, but the buffer is filled from this
    // tensor's pointer, so only offset-free views may take the root's entry.
    while (src1_key->view_src != nullptr && src1->data == src1_key->view_src->data) {
        src1_key = src1_key->view_src;
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t q8_1_size = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    cached = false;
    return ctx.q8_1_cache_get(src1_key, ctx.curr_stream_no, q8_1_size,
                              ne10, ne11, ne12, ne13, s11, s12, s13, cached);
}

template <float (*op)(float)>
static void ggml_cuda_op_unary_mul_q8_1_impl(ggml_backend_cuda_context & ctx,
                                             ggml_tensor * unary_node, ggml_tensor * mul_node,
                                             const ggml_tensor * mm, const ggml_tensor * unary_view = nullptr,
                                             const ggml_tensor * norm = nullptr) {
    cudaStream_t stream = ctx.stream();
    bool cached = false;
    void * y = ggml_cuda_mm_q8_1_entry(ctx, mm, cached);
    if (cached) {
        return; // already quantized elsewhere; the F32 output is unused
    }

    // unary_view: read the unary operand from this (row-strided) view instead of its CONT copy (unary_node->src[0])
    const ggml_tensor * unary_src = unary_view ? unary_view : unary_node->src[0];
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    const bool norm_bf16 = norm != nullptr && unary_src->type == GGML_TYPE_BF16 && other_src->type == GGML_TYPE_F32 &&
                           mul_node->type == GGML_TYPE_BF16;
    const bool mixed_bf16 = norm == nullptr && unary_src->type == GGML_TYPE_BF16 && other_src->type == GGML_TYPE_F32 &&
                            mul_node->type == GGML_TYPE_BF16;
    GGML_ASSERT(norm_bf16 || mixed_bf16 ||
                (unary_src->type == GGML_TYPE_F32 && other_src->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32));
    // the norm form reads its gate operand per (token, head) row: a token stride is fine there (see below);
    // the mixed BF16 form reads the already-gated BF16 tensor (the gate view buffer may alias the attention output)
    GGML_ASSERT((norm != nullptr || mixed_bf16 || ggml_is_contiguous_1(unary_src)) && ggml_is_contiguous_1(other_src));

    const int64_t k  = ggml_nelements(mul_node);
    const int64_t nc = unary_src->ne[0];
    const int64_t unary_stride = unary_src->nb[1];
    const int64_t other_stride = unary_view ? nc*(int64_t) sizeof(float) : other_src->nb[1];
    GGML_ASSERT(!unary_view || ggml_is_contiguous(other_src));

    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
    const int64_t row_len = mm->src[1]->ne[0]; // the matmul's quantize row (flat per channel)
    if (norm) {
        // other_src = MUL(RMS_NORM(xn), w), not computed (ggml_cuda_gdn_norm_gate_skip)
        const ggml_tensor * xn = norm->src[0];
        const ggml_tensor * w  = other_src->src[1];
        float eps;
        memcpy(&eps, norm->op_params, sizeof(float));
        GGML_ASSERT(nc == 128 && k % 128 == 0 && unary_src->ne[3] == 1 &&
                    unary_src->ne[1] == xn->ne[1] &&
                    (unary_src->ne[2] == 1 || unary_src->nb[2] >= (size_t) unary_src->ne[1]*unary_src->nb[1]));
        // Stale-source guard (see q8_1_src_range_ok): abort loudly instead of faulting on a
        // reallocated compute buffer.
        if (!ctx.q8_1_src_range_ok(unary_src, unary_src->data) || !ctx.q8_1_src_range_ok(xn, xn->data) ||
            !ctx.q8_1_src_range_ok(w, w->data)) {
            GGML_ABORT("fatal error");
        }
        const ggml_cuda_kernel_launch_params lpn = ggml_cuda_kernel_launch_params((dim3) (k/128), 256, 32*sizeof(float), stream);
        if (norm_bf16) {
            GGML_ASSERT(unary_stride == 128*(int64_t) sizeof(nv_bfloat16) && xn->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32);
            ggml_cuda_kernel_launch(unary_gated_q8_1_norm_bf16_kernel<op>, lpn,
                    (const nv_bfloat16 *) unary_src->data, (int64_t) (unary_src->nb[2] / sizeof(nv_bfloat16)), (const float *) xn->data, (int) xn->ne[1],
                    (int64_t) (xn->nb[1] / sizeof(float)), (int64_t) (xn->nb[2] / sizeof(float)), (const float *) w->data, eps,
                    (block_q8_1 *) y, k, row_len);
            return;
        }
        GGML_ASSERT(unary_stride == 128*(int64_t) sizeof(float));
        ggml_cuda_kernel_launch(unary_gated_q8_1_norm_kernel<op>, lpn,
                (const float *) unary_src->data, (int64_t) (unary_src->nb[2] / sizeof(float)), (const float *) xn->data, (int) xn->ne[1],
                (int64_t) (xn->nb[1] / sizeof(float)), (int64_t) (xn->nb[2] / sizeof(float)), (const float *) w->data, eps,
                (block_q8_1 *) y, k, row_len);
        return;
    }
    // Stale-source guard (see q8_1_src_range_ok): abort loudly instead of faulting on a reallocated
    // compute buffer.
    if (!ctx.q8_1_src_range_ok(mixed_bf16 ? unary_node : unary_src, mixed_bf16 ? unary_node->data : unary_src->data) ||
        !ctx.q8_1_src_range_ok(other_src, other_src->data)) {
        GGML_ABORT("fatal error");
    }
    if (mixed_bf16) {
        GGML_ASSERT(unary_node->nb[0] == sizeof(nv_bfloat16) && ggml_is_contiguous(unary_node) &&
                    ggml_is_contiguous(other_src) && ggml_are_same_shape(unary_node, other_src) &&
                    k % QK8_1 == 0 && row_len % QK8_1 == 0);
        ggml_cuda_kernel_launch(unary_mul_bf16_f32_q8_1_kernel, lp,
                (const nv_bfloat16 *) unary_node->data, (const float *) other_src->data, (block_q8_1 *) y,
                k, row_len);
        return;
    }
    ggml_cuda_kernel_launch(unary_gated_q8_1_op_kernel<op, float>, lp,
            (const float *) unary_src->data, (const float *) other_src->data, (block_q8_1 *) y,
            k, nc, unary_stride / sizeof(float), other_stride / sizeof(float), row_len, (float *) nullptr);
}

void ggml_cuda_op_unary_mul_q8_1(ggml_backend_cuda_context & ctx,
                                 ggml_tensor * unary_node, ggml_tensor * mul_node,
                                 const ggml_tensor * mm, const ggml_tensor * unary_view, const ggml_tensor * norm) {
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:      ggml_cuda_op_unary_mul_q8_1_impl<op_silu>(ctx, unary_node, mul_node, mm, unary_view, norm); break;
        case GGML_UNARY_OP_SIGMOID:   ggml_cuda_op_unary_mul_q8_1_impl<op_sigmoid>(ctx, unary_node, mul_node, mm, unary_view, norm); break;
        case GGML_UNARY_OP_SOFTPLUS:  ggml_cuda_op_unary_mul_q8_1_impl<op_softplus>(ctx, unary_node, mul_node, mm, unary_view, norm); break;
        default: GGML_ABORT("unsupported unary op");
    }
}

template <float (*op)(float), typename T>
static void unary_gated_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, cudaStream_t stream, uint16_t * dst16 = nullptr, bool store_f32 = true) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_gated_op_kernel<op, T>, launch_params, x, g, dst, k, n, o0, o1, dst16, store_f32);
}

template <float (*op)(float)>
void ggml_cuda_op_unary_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ((const int32_t *) dst->op_params)[1];

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (half *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        nv_bfloat16 * src0_p = (nv_bfloat16 *) src0_d;
        nv_bfloat16 * src1_p = (nv_bfloat16 *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (nv_bfloat16 *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(nv_bfloat16), src1_o / sizeof(nv_bfloat16), stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        // GLU -> Q8_1 (GGML_CUDA_FUSE_GLU_Q8_1): ggml_cuda_try_fuse marked this GLU, whose consumer mm is a verify-band
        // mmvq matmul; also write the Q8_1 blocks mm would quantize, keyed like its own quantize
        const ggml_tensor * mm = ctx.glu_q8_1_node == dst ? ctx.glu_q8_1_mm : nullptr;
        ctx.glu_q8_1_node = nullptr;
        ctx.glu_q8_1_mm   = nullptr;
        if (mm != nullptr) {
            const ggml_tensor * a = mm->src[1];
            const ggml_tensor * a_key = a;
            // The cache identity is the root's data pointer, but the buffer is filled from this
            // tensor's pointer, so only offset-free views may take the root's entry.
            while (a_key->view_src != nullptr && a->data == a_key->view_src->data) {
                a_key = a_key->view_src;
            }
            const int64_t ne10_padded = GGML_PAD(a->ne[0], MATRIX_ROW_PADDING);
            const size_t q8_1_size = a->ne[3]*a->ne[2] * a->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
            bool cached = false;
            void * y = ctx.q8_1_cache_get(a_key, ctx.curr_stream_no, q8_1_size, a->ne[0], a->ne[1], a->ne[2], a->ne[3],
                                          a->nb[1]/sizeof(float), a->nb[2]/sizeof(float), a->nb[3]/sizeof(float), cached);
            if (!cached) {
                // Stale-source guard (see q8_1_src_range_ok): the fused launch reads this op's own two
                // inputs (the second is the first when the GLU is a single input), so validate them
                // exactly as the unfused quantize path does.
                if (!ctx.q8_1_src_range_ok(src0, src0->data) || (src1 && !ctx.q8_1_src_range_ok(src1, src1->data))) {
                    GGML_ABORT("fatal error");
                }
                const int64_t k = ggml_nelements(dst);
                const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
                const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
                ggml_cuda_kernel_launch(unary_gated_q8_1_op_kernel<op, float>, lp,
                        (const float *) src0_p, (const float *) src1_p, (block_q8_1 *) y,
                        k, nc, src0_o / sizeof(float), src1_o / sizeof(float), a->ne[0], (float *) dst_d);
                return;
            }
        }

        unary_gated_cuda<op>(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), stream);
    }
}

void ggml_cuda_op_reglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_relu>(ctx, dst);
}

void ggml_cuda_op_geglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu>(ctx, dst);
}

void ggml_cuda_op_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_silu>(ctx, dst);
}

void ggml_cuda_op_geglu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_geglu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_quick>(ctx, dst);
}

// swiglu_oai

template <typename T>
static __global__ void swiglu_oai_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float alpha, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    float xi = x[j0];
    float gi = g[j1];

    dst[i] = ggml_cuda_op_swiglu_oai_single(xi, gi, alpha, limit);
}

template <typename T>
static void swiglu_oai_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float alpha, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_oai_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, g, dst, k, n, o0, o1, alpha, limit);
}

void ggml_cuda_op_swiglu_oai(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    //const int32_t swapped = ((const int32_t *) dst->op_params)[1];
    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    float * src0_p = (float *) src0_d;
    float * src1_p = (float *) src1_d;

    if (!src1) {
        src0_p += swapped ? nc : 0;
        src1_p += swapped ? 0 : nc;
    }

    swiglu_oai_cuda(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), alpha, limit, stream);
}

// swiglu_clamp

template <typename T>
static __global__ void swiglu_clamp_kernel(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    dst[i] = (T) ggml_cuda_op_swiglu_clamp_single((float) gate[j0], (float) up[j1], limit);
}

template <typename T>
static void swiglu_clamp_cuda(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_clamp_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(gate, up, dst, k, n, o0, o1, limit);
}

void ggml_cuda_op_swiglu_clamp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float limit = ggml_get_op_params_f32(dst, 3);

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (half *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), limit, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), limit, stream);
    }
}

/* CUDA kernel + launcher for xIELU */

template <typename T>
static __global__ void xielu_kernel(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const float xi = ggml_cuda_cast<float>(x[i]);

    const float gate_pos = (xi > 0.0f);
    const float y_pos = alpha_p * xi * xi + beta * xi;
    const float min_v_eps = fminf(xi, eps);
    const float y_neg = (expm1f(min_v_eps) - xi) * alpha_n + beta * xi;
    const float out = gate_pos * y_pos + (1.0f - gate_pos) * y_neg;

    dst[i] = ggml_cuda_cast<T>(out);
}

template <typename T>
static void xielu_cuda(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_XIELU_BLOCK_SIZE) / CUDA_XIELU_BLOCK_SIZE;
    xielu_kernel<<<num_blocks, CUDA_XIELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, alpha_n, alpha_p, beta, eps);
}

void ggml_cuda_op_xielu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16 ||  dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);

    const float alpha_n = ggml_get_op_params_f32(dst, 1);
    const float alpha_p = ggml_get_op_params_f32(dst, 2);
    const float beta    = ggml_get_op_params_f32(dst, 3);
    const float eps     = ggml_get_op_params_f32(dst, 4);

    if (src0->type == GGML_TYPE_F16) {
        xielu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        xielu_cuda((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else {
        xielu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    }
}



/* silu_back */

static __device__ __forceinline__ float op_silu_back(float grad, float x) {
    const float s = 1.0f / (1.0f + expf(-x));
    return grad * s * (1.0f + x * (1.0f - s));
}

template <class T>
static __global__ void silu_back_kernel(const T * grad, const T * xf, T * dst, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_silu_back((float)grad[i], (float)xf[i]);
}

template <class T>
static void silu_back_cuda(const T * grad, const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SILU_BACK_BLOCK_SIZE - 1) / CUDA_SILU_BLOCK_SIZE;
    silu_back_kernel<<<num_blocks, CUDA_SILU_BACK_BLOCK_SIZE, 0, stream>>>(grad, x, dst, k);
}

void ggml_cuda_op_silu_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // input from forward pass
    const ggml_tensor * src1 = dst->src[1]; // grads of forward pass output

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    if (src0->type == GGML_TYPE_F16) {
        silu_back_cuda((const half *)src0_d, (const half *)src1_d, (half *)dst_d, ggml_nelements(src0), stream);
    } else {
        silu_back_cuda((const float*)src0_d, (const float*)src1_d, (float *)dst_d, ggml_nelements(src0), stream);
    }
}

/* leaky relu */

static __device__ __forceinline__ float op_leaky_relu(float x, const float negative_slope) {
    return fmaxf(x, 0) + fminf(x, 0.0f) * negative_slope;
}

template <class T>
static __global__ void leaky_relu_kernel(const T * x, T * dst, const int k, const float negative_slope) {
    const int i  = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_leaky_relu((float)x[i], negative_slope);
}

template <class T>
static void leaky_relu_cuda(const T * x, T * dst, const int k, const float negative_slope, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_RELU_BLOCK_SIZE - 1) / CUDA_RELU_BLOCK_SIZE;
    leaky_relu_kernel<<<num_blocks, CUDA_RELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, negative_slope);
}

void ggml_cuda_op_leaky_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    if (src0->type == GGML_TYPE_F16) {
        leaky_relu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), negative_slope, stream);
    } else {
        leaky_relu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), negative_slope, stream);
    }
}

/* fused unary + mul */

template <float (*op)(float)>
static void ggml_cuda_op_unary_mul_impl(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node, uint16_t * dst16, bool store_f32) {
    // unary_node: UNARY op applied to unary_node->src[0]
    // mul_node:   MUL(a, b) where one of a/b is unary_node
    // Output goes to mul_node->data

    const ggml_tensor * unary_src = unary_node->src[0];  // input to the unary op
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    GGML_ASSERT(ggml_is_contiguous_1(unary_src));
    GGML_ASSERT(unary_src->nb[0] == ggml_element_size(unary_src));
    GGML_ASSERT(ggml_is_contiguous_1(other_src));
    GGML_ASSERT(other_src->nb[0] == ggml_element_size(other_src));
    GGML_ASSERT(ggml_are_same_shape(unary_src, other_src));

    GGML_ASSERT(unary_src->type == GGML_TYPE_F32 || unary_src->type == GGML_TYPE_F16 || unary_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(unary_src->type == other_src->type);
    GGML_ASSERT(unary_src->type == mul_node->type);

    cudaStream_t stream = ctx.stream();

    const int64_t k  = ggml_nelements(mul_node);
    const int64_t nc = unary_src->ne[0];
    const int64_t unary_stride = unary_src->nb[1];
    const int64_t other_stride = other_src->nb[1];

    if (unary_src->type == GGML_TYPE_F16) {
        unary_gated_cuda<op>((const half *) unary_src->data, (const half *) other_src->data,
                             (half *) mul_node->data, k, nc,
                             unary_stride / sizeof(half), other_stride / sizeof(half), stream, dst16, store_f32);
    } else if (unary_src->type == GGML_TYPE_BF16) {
        unary_gated_cuda<op>((const nv_bfloat16 *) unary_src->data, (const nv_bfloat16 *) other_src->data,
                             (nv_bfloat16 *) mul_node->data, k, nc,
                             unary_stride / sizeof(nv_bfloat16), other_stride / sizeof(nv_bfloat16), stream, dst16, store_f32);
    } else {
        unary_gated_cuda<op>((const float *) unary_src->data, (const float *) other_src->data,
                             (float *) mul_node->data, k, nc,
                             unary_stride / sizeof(float), other_stride / sizeof(float), stream, dst16, store_f32);
    }
}

void ggml_cuda_op_unary_mul(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    // HC16: if this gated product is an MMB GEMM activation, also emit the BF16 copy the GEMM will
    // read (RNE-rounded exactly as mmb_cvt_f32_bf16), so it skips its own conversion pass.  When the
    // graph marked it BF16-only the F32 output is dead and is not written at all.
    uint16_t * dst16 = nullptr;
    bool store_f32 = true;
    if (ggml_cuda_mmb_is_bf16_only(mul_node)) {
        dst16 = ggml_cuda_mmb_reserve_auto(ctx, mul_node, (size_t) ggml_nelements(mul_node));
        store_f32 = false;
    } else if (ggml_cuda_mmb_wants_bf16_copy(mul_node)) {
        dst16 = ggml_cuda_mmb_reserve_auto(ctx, mul_node, (size_t) ggml_nelements(mul_node));
    }
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            ggml_cuda_op_unary_mul_impl<op_silu>(ctx, unary_node, mul_node, dst16, store_f32);
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_unary_mul_impl<op_sigmoid>(ctx, unary_node, mul_node, dst16, store_f32);
            break;
        case GGML_UNARY_OP_SOFTPLUS:
            ggml_cuda_op_unary_mul_impl<op_softplus>(ctx, unary_node, mul_node, dst16, store_f32);
            break;
        default:
            GGML_ABORT("Unsupported unary op for fused unary+mul");
    }
}

/* fused relu + sqr */

void ggml_cuda_op_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * relu_node, ggml_tensor * sqr_node) {
    const ggml_tensor * src = relu_node->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);
    GGML_ASSERT(src->type == sqr_node->type);

    const int k = ggml_nelements(src);
    if (src->type == GGML_TYPE_F16) {
        unary_cuda<op_relu_sqr>((const half *)src->data, (half *)sqr_node->data, k, stream);
    } else {
        unary_cuda<op_relu_sqr>((const float *)src->data, (float *)sqr_node->data, k, stream);
    }
}

/* fused scale + unary (qwen4exp hc low-rank gate, silu(x/hc) etc.)
 * halo-box/strix-llama.cpp port: when a SCALE node feeds a SILU/SIGMOID unary,
 * apply the activation while scaling - one kernel, one memory pass, no
 * intermediate. Numerically identical to the two separate kernels
 * (dst = op(scale*x + bias), same per-element expression and order).
 */

template <float (*op)(float)>
static __global__ void scale_unary_kernel(const float * x, float * dst, const float scale, const float bias, const int k, uint16_t * dst16 = nullptr, bool store_f32 = true) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    const float v = op(scale * x[i] + bias);
    if (store_f32) dst[i] = v;
    if (dst16 != nullptr) {
        dst16[i] = unary_f2bf(v);
    }
}

template <float (*op)(float)>
static void scale_unary_cuda(const float * x, float * dst, const float scale, const float bias, const int k, cudaStream_t stream, uint16_t * dst16 = nullptr, bool store_f32 = true) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(scale_unary_kernel<op>, launch_params, x, dst, scale, bias, k, dst16, store_f32);
}

void ggml_cuda_op_scale_unary(ggml_backend_cuda_context & ctx, ggml_tensor * scale_node, ggml_tensor * unary_node) {
    const ggml_tensor * src = scale_node->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src->type == GGML_TYPE_F32 && scale_node->type == GGML_TYPE_F32 && unary_node->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(unary_node));
    GGML_ASSERT(unary_node->src[0] == scale_node);

    const float scale = ggml_get_op_params_f32(scale_node, 0);
    const float bias  = ggml_get_op_params_f32(scale_node, 1);
    const int   k     = ggml_nelements(src);

    // HC16: if this fused scale+unary output is an MMB GEMM activation, also emit the BF16 copy the
    // GEMM will read (RNE-rounded exactly as mmb_cvt_f32_bf16), so it skips its own conversion pass.
    // The F32 output is still written, so every other consumer is unaffected (bit-identical).
    uint16_t * dst16 = nullptr;
    bool store_f32 = true;
    if (ggml_cuda_mmb_is_bf16_only(unary_node)) {
        dst16 = ggml_cuda_mmb_reserve_auto(ctx, unary_node, (size_t) ggml_nelements(unary_node));
        store_f32 = false;
    } else if (ggml_cuda_mmb_wants_bf16_copy(unary_node)) {
        dst16 = ggml_cuda_mmb_reserve_auto(ctx, unary_node, (size_t) ggml_nelements(unary_node));
    }

    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            scale_unary_cuda<op_silu>((const float *) src->data, (float *) unary_node->data, scale, bias, k, stream, dst16, store_f32);
            break;
        case GGML_UNARY_OP_SIGMOID:
            scale_unary_cuda<op_sigmoid>((const float *) src->data, (float *) unary_node->data, scale, bias, k, stream, dst16, store_f32);
            break;
        default:
            GGML_ABORT("unsupported unary op for fused scale+unary");
    }
}

// GDN gate chain (verify band): ADD(dt) -> SOFTPLUS -> MUL(a) with per-head broadcasts, one kernel.
// Returns 2 when fused, 0 otherwise.  GGML_CUDA_FUSE_GDN_GATE=0 turns it off.
int ggml_cuda_add_softplus_mul_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool fuse_gdn_gate = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_GATE"); return e == nullptr || atoi(e) != 0; }();
    ggml_tensor * node = cgraph->nodes[i];
    if (!fuse_gdn_gate || node->op != GGML_OP_ADD || i + 2 >= cgraph->n_nodes ||
            cgraph->nodes[i + 1]->op != GGML_OP_UNARY || cgraph->nodes[i + 2]->op != GGML_OP_MUL ||
            !ggml_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }) ||
            !ggml_cuda_op_add_softplus_mul(ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        return 0;
    }
    return 2;
}

// scale -> silu/sigmoid unary (qwen4exp hyper-connection low-rank gate, e.g. silu(x / hc) in
// build_hc_mix's prefill path): apply the activation while scaling.  Numerically identical
// (same per-element expression).  Opt-out: GGML_CUDA_SCALE_UNARY=0.
int ggml_cuda_scale_unary_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_scale_unary = [] { const char * e = getenv("GGML_CUDA_SCALE_UNARY"); return e != nullptr && std::atoi(e) == 0; }();
    ggml_tensor * node = cgraph->nodes[i];
    if (disable_scale_unary || node->op != GGML_OP_SCALE || node->type != GGML_TYPE_F32 || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * next = cgraph->nodes[i + 1];
    if (next->op == GGML_OP_UNARY && next->type == GGML_TYPE_F32 && next->src[0] == node &&
            node->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[0]) &&
            (ggml_get_unary_op(next) == GGML_UNARY_OP_SILU || ggml_get_unary_op(next) == GGML_UNARY_OP_SIGMOID) &&
            ggml_can_fuse(cgraph, i, (const enum ggml_op[]) { GGML_OP_SCALE, GGML_OP_UNARY }, 2)) {
        // No ggml_cuda_check_fusion_memory_ranges gate here: the fused kernel is PURELY ELEMENTWISE
        // (dst[i] = op(scale*x[i] + bias)), so even when the unary dst aliases the scale's src
        // (in-place scale) the kernel is in-place-safe - each thread reads only its own index.
        ggml_cuda_op_scale_unary(ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }
    return 0;
}

// NemoChonk GDN tail at one token (ggml_cuda_nc_gdn_tail_try_fuse): block h = head row h (ncols <= 256 columns, a
// multiple of 32) of the last-step view o.  g = op_silu(z) * o as unary_gated_op_kernel computes it; RMS_NORM(g) as
// rms_norm_f32<256, 1, false> (the has_dst16 instance off RDNA2, same arithmetic) runs it at these widths (0 + g*g on threads 0..ncols-1, gdn_ng_sq's shape, 0 on the
// rest, block_reduce, tmp / ncols, rsqrtf(mean + eps), scale * g); times the norm weight as the MUL launch does; stored
// F32 and quantized to Q8_1 as quantize_q8_1 does (one warp = one 32-block).  Warps past ncols write the matmul row's
// zero padding blocks (quantize_q8_1 quantizes those from 0).  y == nullptr: the Q8_1 copy was already written.
// Verify width (T tokens): blockIdx.y = token t; o's token stride o_s2, z / dst rows of row_len = nh*ncols, the norm
// weight one row, and Q8_1 row t starting at block t*(nblk_data + npad) as quantize_q8_1 lays a T-column activation out.
static __global__ void nc_gdn_tail_q8_1_kernel(const float * o, const int64_t o_s1, const int64_t o_s2, const float * z,
        const float * w, const float eps, const int ncols, float * dst, block_q8_1 * y, const int nblk_data, const int npad) {
    ggml_cuda_pdl_lc();
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];
    ggml_cuda_pdl_sync();
    const int64_t row_len = (int64_t) gridDim.x*ncols;
    const int64_t ew = (int64_t) h*ncols + tid;
    const int64_t e  = (int64_t) t*row_len + ew;
    float g = 0.0f;
    if (tid < ncols) {
        g = op_silu(z[e]) * o[h*o_s1 + t*o_s2 + tid];
    }
    float tmp = tid < ncols ? gdn_ng_sq(g) : 0.0f;
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);
    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);
    const int lane = tid % 32;
    float v = 0.0f;
    int64_t ib = -1;
    const int64_t ib0 = (int64_t) t*(nblk_data + npad);
    if (tid < ncols) {
        const float r = scale * g;
        v = r * w[ew];
        dst[e] = v;
        ib = ib0 + ew / QK8_1;
    } else {
        const int p = h*((256 - ncols) / 32) + (tid - ncols) / 32;
        if (p < npad) {
            ib = ib0 + nblk_data + p;
        }
    }
    if (y == nullptr || ib < 0) {
        return; // whole warps: ncols % 32 == 0
    }
    float amax = fabsf(v);
    amax = warp_reduce_max<QK8_1>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    const int sum = warp_reduce_sum<QK8_1, true>((int) q);
    y[ib].qs[lane] = q;
    if (lane == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
}

// FFN activation build_relu_clamp + LLM_FFN_RELU_SQR (SCALE -> TANH -> SCALE -> RELU -> SQR) feeding a decode matmul
// (ggml_cuda_ffn_act_q8_1_try_fuse): softcap_f32's expression, then op_relu_sqr's, stored F32 and quantized to Q8_1 as
// quantize_q8_1 does (one warp = one 32-block; k is a multiple of 512, so whole blocks and no row padding).
// y == nullptr: the Q8_1 copy was already written.
static __global__ void ffn_act_q8_1_kernel(const float * x, const float scale, const float softcap, float * dst,
        block_q8_1 * y, const int64_t k) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    ggml_cuda_pdl_sync();
    const float v = tanhf(scale * x[i]) * softcap;
    const float r = fmaxf(v, 0.0f);
    float xi = r * r;
    // quantize_q8_1 reads the value back from memory: keep it out of any later contraction
    asm volatile("" : "+v"(xi));
    dst[i] = xi;
    if (y == nullptr) {
        return;
    }
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const int sum = warp_reduce_sum<QK8_1, true>((int) q);
    const int64_t ib  = i / QK8_1;
    const int     iqs = (int) (i % QK8_1);
    y[ib].qs[iqs] = q;
    if (iqs > 0) {
        return;
    }
    y[ib].ds = make_half2(d, d * sum);
}

void ggml_cuda_ffn_act_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const float scale, const float softcap,
        ggml_tensor * dst, const ggml_tensor * mm) {
    bool cached = false;
    block_q8_1 * y = (block_q8_1 *) ggml_cuda_mm_q8_1_entry(ctx, mm, cached);
    const int64_t k = ggml_nelements(dst);
    GGML_ASSERT(k % MATRIX_ROW_PADDING == 0 && mm->src[1]->ne[0] % MATRIX_ROW_PADDING == 0 && ggml_nelements(mm->src[1]) == k);
    // Stale-source guard (see q8_1_src_range_ok): abort loudly instead of faulting on a reallocated compute buffer.
    if (!ctx.q8_1_src_range_ok(x, x->data)) {
        GGML_ABORT("fatal error");
    }
    static std::atomic<long long> n_mm{0}, n_mmid{0};
    static const bool log = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
    if (log && (mm->op == GGML_OP_MUL_MAT_ID ? n_mmid : n_mm).fetch_add(1) == 0) {
        fprintf(stderr, "ffn_act_q8_1: %s rows %lld x %lld\n", mm->op == GGML_OP_MUL_MAT_ID ? "MUL_MAT_ID" : "MUL_MAT",
                (long long) (k / mm->src[1]->ne[0]), (long long) mm->src[1]->ne[0]);
    }
    const ggml_cuda_kernel_launch_params lp((dim3) (k / 256), (dim3) 256, 0, ctx.stream());
    ggml_cuda_kernel_launch(ffn_act_q8_1_kernel, lp, (const float *) x->data, scale, softcap, (float *) dst->data,
        cached ? nullptr : y, k);
}

// F32-only variant of the chain above (no Q8_1 side output).
static __global__ void ffn_act_f32_kernel(const float * x, const float scale, const float softcap, float * dst, const int64_t k,
        uint16_t * dst16, const bool write_dst) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    ggml_cuda_pdl_sync();
    const float v = tanhf(scale * x[i]) * softcap;
    const float r = fmaxf(v, 0.0f);
    const float xi = r * r;
    if (write_dst) {
        dst[i] = xi;
    }
    if (dst16 != nullptr) {
        dst16[i] = unary_f2bf(xi);
    }
}

void ggml_cuda_ffn_act_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const float scale, const float softcap,
        ggml_tensor * dst, uint16_t * dst16, bool write_dst) {
    const int64_t k = ggml_nelements(dst);
    const ggml_cuda_kernel_launch_params lp((dim3) ((k + 255) / 256), (dim3) 256, 0, ctx.stream());
    ggml_cuda_kernel_launch(ffn_act_f32_kernel, lp, (const float *) x->data, scale, softcap, (float *) dst->data, k, dst16, write_dst);
}

void ggml_cuda_nc_gdn_tail_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * o, const ggml_tensor * z,
        const ggml_tensor * w, const float eps, ggml_tensor * dst, const ggml_tensor * mm) {
    bool cached = false;
    block_q8_1 * y = (block_q8_1 *) ggml_cuda_mm_q8_1_entry(ctx, mm, cached);
    const int ncols = (int) o->ne[0];
    const int nh    = (int) o->ne[1];
    const int nt    = (int) o->ne[2];
    const int64_t row_len = mm->src[1]->ne[0];
    const int nblk_data = (int) (row_len / QK8_1);
    const int npad = (int) (GGML_PAD(row_len, MATRIX_ROW_PADDING) / QK8_1) - nblk_data;
    GGML_ASSERT(row_len == (int64_t) ncols*nh && ncols % QK8_1 == 0 && ncols <= 256 && npad <= nh*((256 - ncols) / 32) &&
                mm->src[1]->ne[1] == nt && nt >= 1 && nt <= 8);
    static std::atomic<long long> n_launch[9];   // one-shot census per token width (1..8)
    static const bool log = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
    if (log && n_launch[nt].fetch_add(1) == 0) {
        fprintf(stderr, "nc_gdn_tail: %d heads x %d, row %lld, %d pad blocks, %d tokens\n", nh, ncols, (long long) row_len,
                npad, nt);
    }
    const ggml_cuda_kernel_launch_params lp(dim3(nh, nt), (dim3) 256, 32*sizeof(float), ctx.stream());
    ggml_cuda_kernel_launch(nc_gdn_tail_q8_1_kernel, lp, (const float *) o->data, (int64_t) (o->nb[1] / sizeof(float)),
        (int64_t) (o->nb[2] / sizeof(float)), (const float *) z->data, (const float *) w->data, eps, ncols,
        (float *) dst->data, cached ? nullptr : y, nblk_data, npad);
}

// NemoChonk GDN front at one token (ggml_cuda_nc_gdn_front_try_fuse): blocks 0..nh-1 = the q head rows, nh..nh+nk-1 = the
// k rows (k row j: head j % nh, step j / nh).  Each row's l2 norm is rms_norm_f32<256, 1, false, do_scale> at 128 columns
// (0 + x*x on threads 0..127, gdn_ng_sq's shape, 0 on the rest, block_reduce, tmp / ncols, rsqrtf(mean + eps),
// scale_out * (scale * x)).  q goes to the last of its r steps (pad_ext before: steps 0..r-2 are 0); a k block also copies
// the value row of the same head and step into its 128-wide padded row (columns past nv are 0); block 0 writes the gate
// padded to r steps (step 0 the gate, the rest 0).  The pads are copies of zeros and values, as pad_f32 writes them.
// Verify width (T tokens): blockIdx.y = token t; the input views' token strides q_s3 / k_s3 / v_s3 and the gate's g_s2,
// the contiguous outputs offset by one token's rows (q / k / v: r*nh*ncols, gate: nh*r).
template <int NTHREADS>
static __global__ void nc_gdn_front_kernel(
        const float * q, const int64_t q_s1, const int64_t q_s3,
        const float * k, const int64_t k_s1, const int64_t k_s2, const int64_t k_s3,
        const float * v, const int64_t v_s1, const int64_t v_s2, const int64_t v_s3, const int nv,
        const float * g, const int64_t g_s2, const int nh, const int r, const int ncols,
        const float eps_q, const float sq, const float eps_k, const float sk,
        float * q_out, float * k_out, float * v_out, float * g_out) {
    ggml_cuda_pdl_lc();
    const int b   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];
    ggml_cuda_pdl_sync();
    {
        const int64_t tok = (int64_t) t*r*nh*ncols;
        q += t*q_s3;
        k += t*k_s3;
        v += t*v_s3;
        g += t*g_s2;
        q_out += tok;
        k_out += tok;
        v_out += tok;
        g_out += (int64_t) t*nh*r;
    }
    const bool is_q = b < nh;
    const int  j    = is_q ? b : b - nh;
    const int  h    = j % nh;
    const int  s    = j / nh;
    const float * x = is_q ? q + h*q_s1 : k + h*k_s1 + s*k_s2;
    const float xi  = tid < ncols ? x[tid] : 0.0f;
    float tmp = tid < ncols ? gdn_ng_sq(xi) : 0.0f;
    tmp = block_reduce<block_reduce_method::SUM, NTHREADS>(tmp, s_sum);
    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + (is_q ? eps_q : eps_k));
    if (tid < ncols) {
        if (is_q) {
            const float o = sq * (scale * xi);
            for (int st = 0; st < r; ++st) {
                q_out[((int64_t) st*nh + h)*ncols + tid] = st == r - 1 ? o : 0.0f;
            }
        } else {
            k_out[((int64_t) s*nh + h)*ncols + tid] = sk * (scale * xi);
            v_out[((int64_t) s*nh + h)*ncols + tid] = tid < nv ? v[h*v_s1 + s*v_s2 + tid] : 0.0f;
        }
    }
    if (b == 0 && tid < nh*r) {
        const int gh = tid % nh;
        const int gs = tid / nh;
        g_out[tid] = gs == 0 ? g[gh] : 0.0f;
    }
}

void ggml_cuda_nc_gdn_front(ggml_backend_cuda_context & ctx, const ggml_tensor * q, const ggml_tensor * k,
        const ggml_tensor * v, const ggml_tensor * g, const float eps_q, const float sq, const float eps_k, const float sk,
        ggml_tensor * q_out, ggml_tensor * k_out, ggml_tensor * v_out, ggml_tensor * g_out) {
    const int ncols = (int) q->ne[0];
    const int nh    = (int) q->ne[1];
    const int r     = (int) k->ne[2];
    const int nt    = (int) q->ne[3];
    static std::atomic<long long> n_launch[10];   // one-shot census per token width (1..8) and >8 (prefill)
    static const bool log = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
    const int tk = nt <= 8 ? nt : 9;
    if (log && n_launch[tk].fetch_add(1) == 0) {
        fprintf(stderr, "nc_gdn_front: %d heads x %d, %d steps, value %d, %d tokens\n", nh, ncols, r, (int) v->ne[0], nt);
    }
    // WIP STEP 6 bit 2: the fold's rows are ncols = 128 wide, so the 256-thread norm block left half its
    // threads idle.  A 128-thread block reduces the same four warp sums in the same order (warps 4..7 of the
    // 256 form are the zero sentinel), so the result is bit-identical; only where the gate row fits.
    static const bool step6_128 = (ggml_cuda_nemochonk_step6_mode() & 4) != 0;
    const bool use128 = step6_128 && ncols == 128 && nh*r <= 128;
    if (use128) {
        static const bool census = [] {
            const char * e = getenv("LLAMA_NEMOCHONK_STEP6_CENSUS");
            return e != nullptr && e[0] != '\0' && atoi(e) != 0;
        }();
        if (census) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_INFO("NEMOCHONK_STEP6 gdn_front_b128 nt=%d heads=%d steps=%d ncols=%d nthreads=128\n",
                    nt, nh, r, ncols);
            }
        }
        const ggml_cuda_kernel_launch_params lp(dim3(nh + nh*r, nt), (dim3) 128, 32*sizeof(float), ctx.stream());
        ggml_cuda_kernel_launch(nc_gdn_front_kernel<128>, lp,
            (const float *) q->data, (int64_t) (q->nb[1] / sizeof(float)), (int64_t) (q->nb[3] / sizeof(float)),
            (const float *) k->data, (int64_t) (k->nb[1] / sizeof(float)), (int64_t) (k->nb[2] / sizeof(float)),
            (int64_t) (k->nb[3] / sizeof(float)),
            (const float *) v->data, (int64_t) (v->nb[1] / sizeof(float)), (int64_t) (v->nb[2] / sizeof(float)),
            (int64_t) (v->nb[3] / sizeof(float)), (int) v->ne[0],
            (const float *) g->data, (int64_t) (g->nb[2] / sizeof(float)), nh, r, ncols, eps_q, sq, eps_k, sk,
            (float *) q_out->data, (float *) k_out->data, (float *) v_out->data, (float *) g_out->data);
    } else {
        const ggml_cuda_kernel_launch_params lp(dim3(nh + nh*r, nt), (dim3) 256, 32*sizeof(float), ctx.stream());
        ggml_cuda_kernel_launch(nc_gdn_front_kernel<256>, lp,
            (const float *) q->data, (int64_t) (q->nb[1] / sizeof(float)), (int64_t) (q->nb[3] / sizeof(float)),
            (const float *) k->data, (int64_t) (k->nb[1] / sizeof(float)), (int64_t) (k->nb[2] / sizeof(float)),
            (int64_t) (k->nb[3] / sizeof(float)),
            (const float *) v->data, (int64_t) (v->nb[1] / sizeof(float)), (int64_t) (v->nb[2] / sizeof(float)),
            (int64_t) (v->nb[3] / sizeof(float)), (int) v->ne[0],
            (const float *) g->data, (int64_t) (g->nb[2] / sizeof(float)), nh, r, ncols, eps_q, sq, eps_k, sk,
            (float *) q_out->data, (float *) k_out->data, (float *) v_out->data, (float *) g_out->data);
    }
}

#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "ggml-moe-weighted-reduction.h"
#include "mmb.cuh"
#include "mmvq.cuh"   // ggml_cuda_mwr_fold_serve_ok: the fold's own node conditions
#include "convert.cuh"

// HIP's float4 is a struct, and __builtin_nontemporal_load/_store only accept builtin scalar or
// vector types, so use an ext_vector_type view of the same 16 bytes for the streaming access.
//
// The expert-row read is the streaming bulk (each element read once), so it uses a non-temporal
// LOAD; the small weights/expert_scale stay cached, and the dst STORE stays a normal store (a
// non-temporal store here measured +32 ms: it evicts the output the next op wants).  Measured
// -40 ms on this kernel at gfx1151 pp8192 (session 14).
typedef float moe_nt_f4 __attribute__((ext_vector_type(4)));

// The reduction's arithmetic, one knob (see moe-weighted-reduction.cuh).  Reading it also names the arm under
// GGML_CUDA_MWR_DEBUG, so a census can never grade an arm the run did not take.
bool ggml_cuda_mwr_exact() {
    static const bool exact = [] {
        const char * e = getenv("GGML_CUDA_MWR_EXACT");
        const bool   on = e == nullptr || atoi(e) != 0;
        if (getenv("GGML_CUDA_MWR_DEBUG") != nullptr) {
            GGML_LOG_INFO("MWR EXACT %s\n", on ? "exact" : "contracted");
        }
        return on;
    }();
    return exact;
}

// sum + (x * scale) * w.  exact: no fma contraction, i.e. the graph's MUL (expert x weight) and each ADD of the
// reduction round on their own, as the unfused MUL / VIEW / ADD chain does (HIP clang contracts the plain
// expression, and contracted the reduction read KLD 0.0035-0.0082 against that chain on Qwen3.6-35B-A3B /
// Qwen3-30B-A3B prefill); the down + reduction fold (mmvq-moe.cu) computes the same.  !exact: the old expression.
// The pragma needs HIP clang's default -ffp-contract=fast-honor-pragmas; under plain `fast` (clang-CUDA) or nvcc
// both variants compile the same, i.e. non-HIP backends keep their existing arithmetic either way.
template <bool exact>
static __device__ __forceinline__ float mwr_acc(const float sum, const float x, const float scale, const float w) {
    if constexpr (exact) {
#pragma clang fp contract(off)
        return sum + (x * scale) * w;
    } else {
        return sum + (x * scale) * w;
    }
}

// float4 quad variant: only valid when every expert row starts 16B-aligned, i.e. when
// n_embd % 4 == 0 (checked by the launcher). Real models have n_embd % 4 == 0, so the
// aligned path below covers them unchanged; the scalar kernel is the fallback for
// n_embd % 4 != 0, where a vectorized kernel could neither cover the trailing 1-3
// columns nor assume per-row alignment.
template <bool exact>
static __global__ void moe_weighted_reduction_f32_vec4(const float * __restrict__ experts,
                                                       const float * __restrict__ expert_scale,
                                                       const float * __restrict__ weights,
                                                       float * __restrict__ dst,
                                                       const int64_t n_embd,
                                                       const int     n_expert_used) {
    const int64_t n_embd4 = n_embd / 4;
    const int64_t token   = blockIdx.x;
    const int64_t i4      = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (i4 >= n_embd4) {
        return;
    }

    const int64_t col        = i4 * 4;
    const uint64_t first_row = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float4 sum;
    {
        const moe_nt_f4 e = GGML_CUDA_NT_LOAD(reinterpret_cast<const moe_nt_f4 *>(experts + first_row * n_embd + col));
        const float  w = weights[first_row];
        sum.x = (e[0] * first_scale) * w;
        sum.y = (e[1] * first_scale) * w;
        sum.z = (e[2] * first_scale) * w;
        sum.w = (e[3] * first_scale) * w;
    }

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const moe_nt_f4 e   = GGML_CUDA_NT_LOAD(reinterpret_cast<const moe_nt_f4 *>(experts + row * n_embd + col));
        const float   w     = weights[row];
        sum.x = mwr_acc<exact>(sum.x, e[0], scale, w);
        sum.y = mwr_acc<exact>(sum.y, e[1], scale, w);
        sum.z = mwr_acc<exact>(sum.z, e[2], scale, w);
        sum.w = mwr_acc<exact>(sum.w, e[3], scale, w);
    }
    reinterpret_cast<float4 *>(dst + token * n_embd + col)[0] = sum;
}

// BF16 expert outputs (GGML_CUDA_MMB_DOWN16): identical arithmetic, the inputs are the BF16-rounded
// down-GEMM results.  The producer (MUL_MAT_ID) stored BF16 in place over its F32 buffer, so the
// tensor metadata stays F32 while the bytes are BF16 - the caller checks ggml_cuda_mmb_is_bf16_only.
static __device__ __forceinline__ float moe_bf2f(const uint16_t h) { return __uint_as_float(((uint32_t) h) << 16); }

static __global__ void moe_weighted_reduction_bf16_v4(const uint16_t * __restrict__ experts,
                                                      const float * __restrict__ expert_scale,
                                                      const float * __restrict__ weights,
                                                      float * __restrict__ dst,
                                                      const int64_t n_embd,
                                                      const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col4  = ((int64_t) blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (col4 >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    const float    w0          = weights[first_row];
    const ushort4  h0          = *(const ushort4 *)(experts + first_row * n_embd + col4);
    float4 sum;
    sum.x = (moe_bf2f(h0.x) * first_scale) * w0;
    sum.y = (moe_bf2f(h0.y) * first_scale) * w0;
    sum.z = (moe_bf2f(h0.z) * first_scale) * w0;
    sum.w = (moe_bf2f(h0.w) * first_scale) * w0;

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float    w     = weights[row];
        const ushort4  h     = *(const ushort4 *)(experts + row * n_embd + col4);
        sum.x += (moe_bf2f(h.x) * scale) * w;
        sum.y += (moe_bf2f(h.y) * scale) * w;
        sum.z += (moe_bf2f(h.z) * scale) * w;
        sum.w += (moe_bf2f(h.w) * scale) * w;
    }
    reinterpret_cast<float4 *>(dst + token * n_embd + col4)[0] = sum;
}

__device__ __forceinline__ uint16_t moe_f2bf(const float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

static __device__ __forceinline__ float moe_bf16_round(const float f) {
    return ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(f));
}

// BF16 activation stream (--act-type bf16): the graph chain is experts (BF16) * weights (F32) -> BF16,
// then one VIEW + ADD per expert.  The MUL rounds each expert product to BF16.  The default graph
// then fuses the ADD chain into one F32 reduction (`ggml_cuda_op_fused_add`), which accumulates
// the BF16-rounded terms in F32 in left-to-right order and rounds once at the store; with
// GGML_CUDA_DISABLE_FUSED_ADDMUL each ADD is its own kernel and rounds after every step.  Mirror
// the arithmetic of the chain the graph actually runs:
//   add_fused: term_e = bf16_round(experts_e * w_e); sum in F32; store bf16_round(sum).
//   !add_fused: term_e = bf16_round(...); sum = bf16_round(sum + term_e) per step.
static __global__ void moe_weighted_reduction_bf16_chain_v4(const nv_bfloat16 * __restrict__ experts,
                                                            const float * __restrict__ weights,
                                                            nv_bfloat16 * __restrict__ dst,
                                                            const int64_t n_embd,
                                                            const int     n_expert_used,
                                                            const int     add_fused) {
    const int64_t token = blockIdx.x;
    const int64_t col4  = ((int64_t) blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (col4 >= n_embd) {
        return;
    }
    const uint64_t first_row = (uint64_t) token * n_expert_used;
    auto term = [&](const ushort4 & h, const float w) {
        float4 t;
        t.x = moe_bf16_round(moe_bf2f(h.x) * w);
        t.y = moe_bf16_round(moe_bf2f(h.y) * w);
        t.z = moe_bf16_round(moe_bf2f(h.z) * w);
        t.w = moe_bf16_round(moe_bf2f(h.w) * w);
        return t;
    };
    float4 sum = term(*(const ushort4 *) (experts + first_row * n_embd + col4), weights[first_row]);
    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row = first_row + expert;
        const float4   t   = term(*(const ushort4 *) (experts + row * n_embd + col4), weights[row]);
        if (add_fused) {
            sum.x += t.x;
            sum.y += t.y;
            sum.z += t.z;
            sum.w += t.w;
        } else {
            sum.x = moe_bf16_round(sum.x + t.x);
            sum.y = moe_bf16_round(sum.y + t.y);
            sum.z = moe_bf16_round(sum.z + t.z);
            sum.w = moe_bf16_round(sum.w + t.w);
        }
    }
    nv_bfloat16 * d = dst + token * n_embd + col4;
    d[0] = ggml_cuda_cast<nv_bfloat16>(sum.x);
    d[1] = ggml_cuda_cast<nv_bfloat16>(sum.y);
    d[2] = ggml_cuda_cast<nv_bfloat16>(sum.z);
    d[3] = ggml_cuda_cast<nv_bfloat16>(sum.w);
}

// BF16 in, BF16 out: the only consumer is the fused HC combine, which reads block_out as BF16.
// `merge` (the other operand of the shared-expert ADD, F32) is folded into the same pass when set.
static __global__ void moe_weighted_reduction_bf16_v4_out(const uint16_t * __restrict__ experts,
                                                          const float * __restrict__ expert_scale,
                                                          const float * __restrict__ weights,
                                                          uint16_t * __restrict__ dst,
                                                          const float * __restrict__ merge,
                                                          const int64_t n_embd,
                                                          const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col4  = ((int64_t) blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (col4 >= n_embd) {
        return;
    }
    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    const float    w0          = weights[first_row];
    const ushort4  h0          = *(const ushort4 *)(experts + first_row * n_embd + col4);
    float4 sum;
    sum.x = (moe_bf2f(h0.x) * first_scale) * w0;
    sum.y = (moe_bf2f(h0.y) * first_scale) * w0;
    sum.z = (moe_bf2f(h0.z) * first_scale) * w0;
    sum.w = (moe_bf2f(h0.w) * first_scale) * w0;

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float    w     = weights[row];
        const ushort4  h     = *(const ushort4 *)(experts + row * n_embd + col4);
        sum.x += (moe_bf2f(h.x) * scale) * w;
        sum.y += (moe_bf2f(h.y) * scale) * w;
        sum.z += (moe_bf2f(h.z) * scale) * w;
        sum.w += (moe_bf2f(h.w) * scale) * w;
    }
    if (merge != nullptr) {
        const float4 m = *(const float4 *)(merge + token * n_embd + col4);
        sum.x += m.x; sum.y += m.y; sum.z += m.z; sum.w += m.w;
    }
    *(ushort4 *)(dst + token * n_embd + col4) =
        make_ushort4(moe_f2bf(sum.x), moe_f2bf(sum.y), moe_f2bf(sum.z), moe_f2bf(sum.w));
}

// F32 experts, BF16 out (same merge semantics as above)
static __global__ void moe_weighted_reduction_f32in_bf16out_v4(const float * __restrict__ experts,
                                                               const float * __restrict__ expert_scale,
                                                               const float * __restrict__ weights,
                                                               uint16_t * __restrict__ dst,
                                                               const float * __restrict__ merge,
                                                               const int64_t n_embd,
                                                               const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col4  = ((int64_t) blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (col4 >= n_embd) {
        return;
    }
    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    const float    w0          = weights[first_row];
    const float4   e0          = *(const float4 *)(experts + first_row * n_embd + col4);
    float4 sum;
    sum.x = (e0.x * first_scale) * w0;
    sum.y = (e0.y * first_scale) * w0;
    sum.z = (e0.z * first_scale) * w0;
    sum.w = (e0.w * first_scale) * w0;

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float    w     = weights[row];
        const float4   e     = *(const float4 *)(experts + row * n_embd + col4);
        sum.x += (e.x * scale) * w;
        sum.y += (e.y * scale) * w;
        sum.z += (e.z * scale) * w;
        sum.w += (e.w * scale) * w;
    }
    if (merge != nullptr) {
        const float4 m = *(const float4 *)(merge + token * n_embd + col4);
        sum.x += m.x; sum.y += m.y; sum.z += m.z; sum.w += m.w;
    }
    *(ushort4 *)(dst + token * n_embd + col4) =
        make_ushort4(moe_f2bf(sum.x), moe_f2bf(sum.y), moe_f2bf(sum.z), moe_f2bf(sum.w));
}

// scalar kernel, bounds-checked per column (upstream body): correct for any n_embd.
template <bool exact>
static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (GGML_CUDA_NT_LOAD(experts + first_row * n_embd + col) * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum = mwr_acc<exact>(sum, GGML_CUDA_NT_LOAD(experts + row * n_embd + col), scale, weights[row]);
    }
    dst[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    const bool exact = ggml_cuda_mwr_exact();
    constexpr int threads = 256;
    // both instantiations are kept so the arm is a runtime choice (one process can A/B it)
    if (n_embd % 4 == 0) {
        const int64_t n_embd4 = n_embd / 4;
        const dim3 blocks(n_tokens, (n_embd4 + threads - 1) / threads, 1);
        if (exact) {
            moe_weighted_reduction_f32_vec4<true>
                <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
        } else {
            moe_weighted_reduction_f32_vec4<false>
                <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
        }
    } else {
        const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
        if (exact) {
            moe_weighted_reduction_f32<true>
                <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
        } else {
            moe_weighted_reduction_f32<false>
                <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
        }
    }
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         const ggml_tensor *         merge) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(experts->type == dst->type);
    GGML_ASSERT(merge == nullptr || merge->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(merge == nullptr || ggml_is_contiguous(merge));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    if (dst->type == GGML_TYPE_BF16) {
        GGML_ASSERT(experts->type == GGML_TYPE_BF16 && expert_scale == nullptr && merge == nullptr);
        GGML_ASSERT(n_embd % 4 == 0);
        constexpr int threads = 256;
        const dim3 blocks(n_tokens, (n_embd / 4 + threads - 1) / threads, 1);
        static const bool add_fused = [] { const char * e = getenv("GGML_CUDA_DISABLE_FUSED_ADDMUL"); return e == nullptr || atoi(e) == 0; }();
        moe_weighted_reduction_bf16_chain_v4<<<blocks, threads, 0, stream>>>((const nv_bfloat16 *) experts->data,
                (const float *) weights->data, (nv_bfloat16 *) dst->data, n_embd, (int) n_expert_used, add_fused ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // BF16 routed-down output for the BF16 HC block_out stream (LLAMA_HC_BLK16, default OFF): the
    // producer stored BF16 in place over the F32 buffer and the graph marked the tensor bf16-only,
    // and the fused HC combine reads it as BF16.  A shared-expert ADD after the reduction is folded
    // in as `merge` (the other ADD operand).
    if (ggml_cuda_mmb_blk16() && ggml_cuda_mmb_is_bf16_only(dst)) {
        GGML_ASSERT(n_embd % 4 == 0);
        const bool ein = ggml_cuda_mmb_is_bf16_only(experts);
        constexpr int threads = 256;
        const dim3 blocks(n_tokens, (n_embd / 4 + threads - 1) / threads, 1);
        const float * mrg = merge ? (const float *) merge->data : nullptr;
        if (ein) {
            moe_weighted_reduction_bf16_v4_out<<<blocks, threads, 0, stream>>>((const uint16_t *) experts->data,
                    expert_scale ? (const float *) expert_scale->data : nullptr,
                    (const float *) weights->data, (uint16_t *) dst->data, mrg,
                    n_embd, (int) n_expert_used);
        } else {
            moe_weighted_reduction_f32in_bf16out_v4<<<blocks, threads, 0, stream>>>((const float *) experts->data,
                    expert_scale ? (const float *) expert_scale->data : nullptr,
                    (const float *) weights->data, (uint16_t *) dst->data, mrg,
                    n_embd, (int) n_expert_used);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    GGML_ASSERT(merge == nullptr && "shared-expert merge is only fused on the BF16 output path");

    // BF16 routed-down output (GGML_CUDA_MMB_DOWN16, default OFF): the producer stored BF16 in place
    // over the F32 buffer and the graph marked the tensor bf16-only.
    if (ggml_cuda_mmb_down16() && ggml_cuda_mmb_is_bf16_only(experts)) {
        GGML_ASSERT(n_embd % 4 == 0);
        constexpr int threads = 256;
        const dim3 blocks(n_tokens, (n_embd / 4 + threads - 1) / threads, 1);
        moe_weighted_reduction_bf16_v4<<<blocks, threads, 0, stream>>>((const uint16_t *) experts->data,
                expert_scale ? (const float *) expert_scale->data : nullptr,
                (const float *) weights->data, (float *) dst->data,
                n_embd, (int) n_expert_used);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}

// GGML_CUDA_MWR_DEBUG: the fold census.  FOLD = the mmvq launch wrote the reduction; FOLD ASIDE = the MUL-only down
// fold stepped back for it; FOLD DECLINE = the pattern matched but the fold cannot serve the node (the MUL fold was
// NOT asked to step back); FUSED = the standalone reduction kernel ran.
bool ggml_cuda_mwr_debug() {
    static const bool on = getenv("GGML_CUDA_MWR_DEBUG") != nullptr;
    return on;
}

// MoE weighted expert reduction (the MUL over the expert weights): returns the number of graph
// nodes to skip when fused, 0 otherwise.  GGML_CUDA_DISABLE_MWR=1 turns it off.
int ggml_cuda_moe_weighted_reduction_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_mwr = [] { const char * e = getenv("GGML_CUDA_DISABLE_MWR"); return e != nullptr && std::atoi(e); }();
    if (disable_mwr || cgraph->nodes[i]->op != GGML_OP_MUL) {
        return 0;
    }
    ggml_moe_weighted_reduction_match match;
    if (!ggml_match_moe_weighted_reduction(cgraph, i, match)) {
        return 0;
    }
    if (match.dst->type == GGML_TYPE_BF16 && (match.experts->ne[0] % 4 != 0 || match.expert_scale != nullptr)) {
        return 0;   // the BF16 chain kernel needs the vec4 width and the single-MUL form
    }
    int count = match.node_count;
    const ggml_tensor * merge = nullptr;
    // shared-expert merge (LLAMA_HC_BLK16, default OFF): the ADD(reduction, ffn_shexp_gated)
    // right after is folded into the reduction, which then writes the BF16 block_out stream.
    if (ggml_cuda_mmb_blk16()) {
        const int nadd = i + match.node_count;
        if (nadd < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i + match.node_count - 1, 1)) {
            const ggml_tensor * add = cgraph->nodes[nadd];
            if (add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 && ggml_is_contiguous(add) &&
                    ggml_are_same_shape(add, match.dst) && ggml_cuda_mmb_is_bf16_only(add)) {
                const ggml_tensor * o = add->src[0] == match.dst ? add->src[1] :
                                        (add->src[1] == match.dst ? add->src[0] : nullptr);
                if (o && o->type == GGML_TYPE_F32 && ggml_is_contiguous(o) && ggml_are_same_shape(o, match.dst)) {
                    merge = o;
                    match.dst = const_cast<ggml_tensor *>(add);
                    count = match.node_count + 1;
                }
            }
        }
    }
    const int output_idx = i + count - 1;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, count, &output_idx, 1)) {
        return 0;
    }
    // the down projection's mmvq launch already wrote this reduction (ggml_cuda_mwr_fold_mark)
    if (ctx.mwr_done_graph == cgraph && ctx.mwr_done_idx == i && merge == nullptr) {
        ctx.mwr_done_graph = nullptr;
        ctx.mwr_done_idx   = -1;
        return count - 1;
    }
    if (ggml_cuda_mwr_debug()) GGML_LOG_INFO("MWR FUSED %s\n", cgraph->nodes[i]->name);
    ggml_cuda_op_moe_weighted_reduction(ctx, match.experts, match.expert_scale, match.weights, match.dst, merge);
    return count - 1;
}

// MoE down + weighted reduction fold: arm the context when node i is a 1-token MUL_MAT_ID whose output is exactly the experts
// operand of the weighted reduction at node i + 1 (no shared-expert merge); its mmvq launch then writes the reduction and the
// reduction fusion launches nothing.  Runs for every node (it clears the arming).  GGML_CUDA_MWR_FOLD=0: off.
void ggml_cuda_mwr_fold_mark(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MWR_FOLD"); return e == nullptr || atoi(e) != 0; }();
    static const bool disable_mwr = [] { const char * e = getenv("GGML_CUDA_DISABLE_MWR"); return e != nullptr && std::atoi(e); }();
    (void) ggml_cuda_mwr_exact();   // names the arm under GGML_CUDA_MWR_DEBUG even when both paths are switched off
    ctx.mwr_fold_experts = nullptr;
    const ggml_tensor * node = cgraph->nodes[i];
    const bool bf16_chain = node->type == GGML_TYPE_BF16;
    if (!on || disable_mwr || node->op != GGML_OP_MUL_MAT_ID ||
            (node->type != GGML_TYPE_F32 && !bf16_chain) || node->ne[2] != 1 ||
            i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_MUL || ggml_cuda_mmb_blk16()) {
        return;
    }
    ggml_moe_weighted_reduction_match match;
    if (!ggml_match_moe_weighted_reduction(cgraph, i + 1, match) || match.experts != node) {
        return;
    }
    if (bf16_chain && (match.dst->type != GGML_TYPE_BF16 || match.expert_scale != nullptr)) {
        return;   // BF16 chain fold serves the unscaled single-MUL form only; the standalone MWR kernel covers the rest
    }
    const int output_idx = i + 1 + match.node_count - 1;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i + 1, match.node_count, &output_idx, 1)) {
        return;
    }
    // the fold writes match.dst during the down launch, whose later blocks still read the expert ids
    const ggml_tensor * ids = node->src[2];
    const char * d0 = (const char *) match.dst->data;
    const char * i0 = (const char *) ids->data;
    if (d0 < i0 + ggml_nbytes(ids) && i0 < d0 + ggml_nbytes(match.dst)) {
        return;
    }
    // Arm only a node the fold can actually serve (the predicate mmvq reads): ggml_cuda_moe_down_fold_try_fuse
    // stands aside for an armed node, so arming one the fold declines would cost the MUL-only fold and buy nothing.
    if (!ggml_cuda_mwr_fold_serve_ok(ctx, node)) {
        if (ggml_cuda_mwr_debug()) GGML_LOG_INFO("MWR FOLD DECLINE %s\n", node->name);
        return;
    }
    // The down matmul's own weight scale (upstream a38695013 moved the scale onto the matmul operand).  The graph applies
    // it as an in-place post-pass over the MUL_MAT_ID output (ggml_cuda_op_mul_mat_scale, unless the launch folds it
    // itself -- which disqualifies this fold anyway, through x_scale) and this fold READS that output in-register, so it
    // owes the same operand or it silently drops it (issue #408: a gemma4 MXFP4 down carries a per-expert scale).
    // Per-tensor and per-expert forms are foldable; the per-channel x per-expert form is not, so the fold declines there
    // rather than run without its operand (TODO #405, T-47).
    const ggml_tensor * wscale = ggml_get_src_scale(node, 0);
    bool wscale_per_expert = false;
    if (bf16_chain && wscale != nullptr) {
        return;   // weight scale post-pass would add another BF16 rounding; leave to the standalone kernel
    }
    if (wscale != nullptr) {
        const bool per_tensor = ggml_is_scalar(wscale);
        const bool per_expert = ggml_is_vector(wscale) && ggml_is_contiguous(wscale) &&
                                wscale->ne[0] == node->src[0]->ne[2];
        if (!per_tensor && !per_expert) {
            if (ggml_cuda_mwr_debug()) GGML_LOG_INFO("MWR FOLD DECLINE %s (weight scale %s is not per-tensor or per-expert)\n",
                    node->name, wscale->name);
            return;
        }
        wscale_per_expert = per_expert;
    }
    ctx.mwr_fold_experts = node;
    ctx.mwr_fold_weights = match.weights;
    ctx.mwr_fold_scale   = match.expert_scale;
    ctx.mwr_fold_wscale  = wscale;
    ctx.mwr_fold_wscale_per_expert = wscale_per_expert;
    ctx.mwr_fold_ids     = ids;
    ctx.mwr_fold_dst     = match.dst;
    ctx.mwr_fold_graph   = cgraph;
    ctx.mwr_fold_idx     = i + 1;
    // The reduction's arithmetic knob and its census, decided HERE (this file owns them) and carried to the mmvq
    // launcher through the context: the launcher must not name a kernel-family symbol (patch-restructure T4).
    ctx.mwr_fold_contract = !ggml_cuda_mwr_exact();
    static const bool add_fused = [] { const char * e = getenv("GGML_CUDA_DISABLE_FUSED_ADDMUL"); return e == nullptr || atoi(e) == 0; }();
    ctx.mwr_fold_bf16_add_fused = add_fused;
    ctx.mwr_fold_log      = ggml_cuda_mwr_debug();
}

#include "q4k-strips.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "mm.cuh"
#include "ggml-cuda-instrument.cuh"
#include "common-rdna-host.cuh"
#include "ggml-cuda-try-fuse.cuh"
#include "convert.cuh"
#include "fp8.cuh"
#include "fwht.cuh"
#include "getrows.cuh"
#include "graph.cuh"
#include "mmb.cuh"
#include "mmf.cuh"
#include "mmf32.cuh"
#include "moe-expert-cache.h"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mm-small-k.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "mm-small-k.cuh"
#include "mm-small-m.cuh"
#include "mmvq-wmma.cuh"
#include "tq.cuh"
#include "moe-weighted-reduction.cuh"

#include <cctype>
#include <vector>
#include <atomic>
#include <cstring>

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// GGML_CUDA_BF16_SRC1_CACHE=0 disables the per-graph BF16 src1 reuse (bf16_src1_cache in common.cuh).

// GGML_CUDA_BF16_PRODUCER=2 (debug): compare a cached BF16 src1 with the conversion it replaced, element by element.
static __global__ void ggml_cuda_bf16_src1_cmp(const nv_bfloat16 * a, const nv_bfloat16 * b, int64_t n, unsigned long long * bad) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        if (__bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i])) atomicAdd(bad, 1ull);
    }
}
static void ggml_cuda_bf16_src1_verify(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const nv_bfloat16 * cached, int64_t n, cudaStream_t stream) {
    static unsigned long long hits = 0, bad_total = 0, skipped = 0;
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    CUDA_CHECK(hipStreamIsCapturing(stream, &cap));
    const bool capturing = cap != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
    const bool capturing = cap != cudaStreamCaptureStatusNone;
#endif
    if (capturing) {   // a graph capture cannot synchronize: those hits are not checked
        ++skipped;
        return;
    }
    ggml_cuda_pool_alloc<nv_bfloat16> ref(ctx.pool(), n);
    ggml_get_to_bf16_cuda(GGML_TYPE_F32)(src1->data, ref.get(), n, stream);
    ggml_cuda_pool_alloc<unsigned long long> cnt(ctx.pool(), 1);
    unsigned long long * dbad = cnt.get();
    CUDA_CHECK(cudaMemsetAsync(dbad, 0, sizeof(*dbad), stream));
    ggml_cuda_bf16_src1_cmp<<<256, 256, 0, stream>>>(cached, ref.get(), n, dbad);
    unsigned long long bad = 0;
    CUDA_CHECK(cudaMemcpyAsync(&bad, dbad, sizeof(bad), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ++hits; bad_total += bad;
    if (bad != 0 || hits % 500 == 1) {
        GGML_LOG_WARN("BF16_PRODUCER verify: %s n=%lld mismatches %llu (hits %llu, total mismatches %llu, %llu captured hits not checked)\n",
                      src1->name, (long long) n, bad, hits, bad_total, skipped);
    }
}

template<ggml_type compute_type>

static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    // WIP STEP 5 bit 2: a NemoChonk q|k|v projection may write straight into the concat destination at a row
    // offset with the concat's leading dimension (the two CONCAT nodes are skipped by the graph matcher).
    float * nmx_dst_ov = nullptr;
    int64_t nmx_ldc_ov = 0;
    for (int k = 0; k < ctx.nmx_cat_n; ++k) {
        if (ctx.nmx_cat_node[k] == dst) {
            nmx_dst_ov = ctx.nmx_cat_ptr[k];
            nmx_ldc_ov = ctx.nmx_cat_ldc[k];
            break;
        }
    }
    bool nmx_direct = nmx_dst_ov != nullptr;
    if (nmx_direct) {
        const int cc0 = ggml_cuda_info().devices[ctx.device].cc;
        const bool pref_f32 = compute_type == GGML_TYPE_F32 ||
            (compute_type == GGML_TYPE_F16 && (cc0 == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc0) || GGML_CUDA_CC_IS_CDNA(cc0))) ||
            (compute_type == GGML_TYPE_BF16 && !GGML_CUDA_CC_IS_RDNA3(cc0) && !GGML_CUDA_CC_IS_RDNA4_M(cc0) && !GGML_CUDA_CC_IS_CDNA(cc0));
        GGML_ASSERT(pref_f32 && "qkv direct-store needs the direct F32 GEMM output path");
    }

    const int64_t ldc = nmx_direct ? nmx_ldc_ov : nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
#if defined(_WIN32) && defined(GGML_USE_HIP)
    if (ctx.cublas_handles[ctx.device][ctx.curr_stream_no] == nullptr) {
        ggml_cuda_win32_flush_active_comm(/*cublas=*/2);
    }
#endif
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = nmx_direct ? nmx_dst_ov : (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    // BF16 GEMMs of a multi-token graph that share an F32 src1 convert it once, and a fused producer may have
    // written the BF16 copy already (see bf16_src1_cache).  Keyed by the view root, so a reshape of a cached
    // tensor (hc_norm is a reshape of the combine+norm output) finds it.
    //
    // The block is RESERVED HERE, before any plain pool allocation in this scope (TODO #298): it is registered
    // on the pool stack and lives to the end of the graph, and the device pool is a LIFO stack, so a long-lived
    // block allocated after a plain temporary is freed last while that temporary is still live -- the
    // out-of-order abort.  It bites whenever this function takes the cached path with a src0 that needs its own
    // conversion (`src0_alloc` below), e.g. an F16 src0 at BF16 compute: `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`
    // on an F16 model aborted on the first prefill.  The conversions stay where they are, so the stream order of
    // the two of them is unchanged.
    void *        src1_bf16     = nullptr;   // the cached block (nv_bfloat16 *), when the cache is in play
    int64_t       src1_bf16_n   = 0;
    bool          src1_bf16_new = false;     // the put created it, so this call must fill it
    if constexpr (compute_type == GGML_TYPE_BF16) {
        const ggml_tensor * root = src1;
        while (root->view_src) {
            root = root->view_src;
        }
        const int64_t n = ggml_nelements(src1);
        if (ggml_cuda_bf16_src1_cache_on() && src1->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(src1) &&
                ne11*ne12*ne13 >= 64 && src1->data == root->data && ggml_nelements(root) == n) {
            const auto & c = ctx.bf16_src1_cache;
            if (c.buf && c.src1 == root && c.data == root->data && c.stream_no == ctx.curr_stream_no && c.n == n) {
                src1_bf16 = c.buf->get();
            } else {
                src1_bf16     = ctx.bf16_src1_cache_put(root, n);
                src1_bf16_new = true;
            }
            src1_bf16_n = n;
        }
    }

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    const int64_t t_cb0 = g_cgc_on ? ggml_time_us() : 0;
    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }
    if (t_cb0) { const int64_t d = ggml_time_us() - t_cb0; g_cb_us[0] += d; g_cb_n[0]++;
                 if (d > g_cb_worst_us) { g_cb_worst_us = d; snprintf(g_cb_worst, sizeof(g_cb_worst), "src0=%s n=%lld type=%s", src0->name, (long long) ggml_nelements(src0), ggml_type_name(src0->type)); } }

    const int64_t t_cb1 = g_cgc_on ? ggml_time_us() : 0;
    bool src1_bf16_cached = false;
    if constexpr (compute_type == GGML_TYPE_BF16) {
        // reserved (and, on a miss, converted) above -- see the pool-order note there
        if (src1_bf16 != nullptr) {
            if (ggml_cuda_bf16_producer_mode() == 2 && !src1_bf16_new) {
                // a HIT: the block was filled by a fused producer (or an earlier conversion of the same src1);
                // re-derive it with the conversion this path would have run and compare element by element
                ggml_cuda_bf16_src1_verify(ctx, src1, (const nv_bfloat16 *) src1_bf16, src1_bf16_n, main_stream);
            }
            if (src1_bf16_new) {
                const auto convert_func = traits::convert(src1->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src1->data, (nv_bfloat16 *) src1_bf16, src1_bf16_n, main_stream);
            }
            src1_ptr = (const cuda_t *) src1_bf16;
            src1_bf16_cached = true;
        }
    }
    if (src1_bf16_cached) {
        // F32 -> BF16 keeps the element strides (block size 1)
    } else if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }
    if (t_cb1) { g_cb_us[1] += ggml_time_us() - t_cb1; g_cb_n[1]++; }

    const int64_t t_cb2 = g_cgc_on ? ggml_time_us() : 0;
    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    if (t_cb2) { g_cb_us[2] += ggml_time_us() - t_cb2; g_cb_n[2]++; }

    const int64_t t_cb3 = g_cgc_on ? ggml_time_us() : 0;
    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
#if defined(GGML_USE_HIP)
        // block 06: the F32 skinny prefill GEMM.  Taking this shape out of rocBLAS/hipBLASLt is what makes
        // the prefill logits reproducible on 35B-A3B and gemma4 (GREEDY-PURITY.md §44/§47), and it is
        // faster, because the heuristic's solution for these shapes is the slowest in the pool.  The
        // guards are the layouts the kernel assumes; anything else keeps the rocBLAS call below.
        if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                s01 == ne10 && s11 == ne10 && dst->nb[0] == sizeof(float) &&
                ggml_cuda_mmf32_supported(cc, ne01, ne11, ne10, ldc)) {
            ggml_cuda_mul_mat_f32_skinny(ctx, ne01, ne11, ne10, ldc,
                                         (const float *) src0_ptr, (const float *) src1_ptr, (float *) dst_ptr);
        } else
#endif
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && ne03 == 1 && ne02 > 1 && is_src0_cont_2 && is_src1_cont_2) {
        // src0 is broadcast across dim 3 only and src0, src1 are contiguous across dim 2
        // use one cublasGemmStridedBatchedEx per dim 3 index.
        // nbd2 is the byte stride of the ACTUAL C buffer (dst or the BF16/F16 dst_temp),
        // so divide by the element size of the C type passed to cuBLAS, not dst->type:
        // a BF16 dtemp on RDNA3 is half of dst's F32 stride and dividing by 4 again
        // truncates stride_c (TODO #506).
        const size_t c_ts = cu_data_type == CUDA_R_32F ? sizeof(float) : sizeof(cuda_t);
        const int64_t stride_c = nbd2 / c_ts;
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            CUBLAS_CHECK(
            cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr,           cu_data_type_a, s01, s02,       // strideA
                           src1_ptr + i13*s13, cu_data_type_b, s11, s12,       // strideB
                    beta,   dst_ptr + i13*nbd3, cu_data_type,   ldc, stride_c, // strideC
                    ne12,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else {
        const size_t nb02_eff = s02 * sizeof(cuda_t);
        const size_t nb03_eff = s03 * sizeof(cuda_t);
        const size_t nb12_eff = s12 * sizeof(cuda_t);
        const size_t nb13_eff = s13 * sizeof(cuda_t);

        // cublasGemmBatchedEx receives device pointer arrays and cannot inspect per-batch alignment on the host;
        // on architectures with 16-byte-aligned kernels (e.g. Blackwell TMA), unaligned batch pointers silently corrupt results.
        const bool batched_ptrs_aligned =
            ((uintptr_t) src0_ptr % 16 == 0) && (ne02 == 1 || nb02_eff % 16 == 0) && (ne03 == 1 || nb03_eff % 16 == 0) &&
            ((uintptr_t) src1_ptr % 16 == 0) && (ne12 == 1 || nb12_eff % 16 == 0) && (ne13 == 1 || nb13_eff % 16 == 0) &&
            ((uintptr_t)  dst_ptr % 16 == 0) && (ne12 == 1 || nbd2     % 16 == 0) && (ne13 == 1 || nbd3     % 16 == 0);

        if (batched_ptrs_aligned) {
            // use cublasGemmBatchedEx
            const int64_t ne23 = ne12*ne13;

            ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
            ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

            const int threads_x = 16;
            const int threads_y = 16;
            const dim3 block_dims(threads_x, threads_y);

            const dim3 grid_dims(
                (ne13 + threads_x - 1) / threads_x,
                (ne12 + threads_y - 1) / threads_y
            );
            k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                    src0_ptr, src1_ptr, dst_ptr,
                    ptrs_src.get(), ptrs_dst.get(),
                    ne12, ne13,
                    ne23,
                    nb02_eff, nb03_eff,
                    nb12_eff, nb13_eff,
                    nbd2, nbd3,
                    r2, r3);

            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(
            cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                           (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                    beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                    ne23,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                const int64_t i03 = i13 / r3;
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const int64_t i02 = i12 / r2;
                    const char * a_i = (const char *) src0_ptr + i02*nb02_eff + i03*nb03_eff;
                    const char * b_i = (const char *) src1_ptr + i12*nb12_eff + i13*nb13_eff;
                          char * c_i = (      char *)  dst_ptr + i12*nbd2     + i13*nbd3;
                    if (compute_type == GGML_TYPE_F32) {
                        CUBLAS_CHECK(
                            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    (const float *) alpha, (const float *) a_i, s01,
                                                           (const float *) b_i, s11,
                                    (const float *) beta,  (float       *) c_i, ldc));
                    } else {
                        CUBLAS_CHECK(
                            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    alpha, a_i, cu_data_type_a, s01,
                                           b_i, cu_data_type_b, s11,
                                    beta,  c_i, cu_data_type,   ldc,
                                    cu_compute_type,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                }
            }
        }
    }

    if (t_cb3) { g_cb_us[3] += ggml_time_us() - t_cb3; g_cb_n[3]++; }

    const int64_t t_cb5 = g_cgc_on ? ggml_time_us() : 0;
    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
    if (t_cb5) { g_cb_us[4] += ggml_time_us() - t_cb5; g_cb_n[4]++; }
}

// r496 (issue #485): where a context's library residency actually lands, measured rather than assumed.  The
// first mul_mat that reaches cuBLAS in a context creates the handle AND pulls in rocBLAS/hipBLASLt, so the
// free-VRAM delta around that one call is the whole residency cost (the libraries allocate once per process,
// so the SECOND context's delta is its own handle + workspace only).  One line per context, before/after.
// GGML_CUDA_CUBLAS_MEM_LOG=1; a diagnostic (DIAGNOSTIC.md), never needed to run the delivery.
static bool ggml_cuda_cublas_mem_log_on() {
    static const bool on = getenv("GGML_CUDA_CUBLAS_MEM_LOG") != nullptr;
    return on;
}

// returns true the first time it is called for this CONTEXT, so the caller can bracket its first GEMM
static bool ggml_cuda_cublas_mem_log_first(const ggml_backend_cuda_context & ctx) {
    static const void * seen[GGML_CUDA_MAX_DEVICES][8] = {};
    const int d = ctx.device;
    if (d < 0 || d >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    for (int i = 0; i < 8; ++i) {
        if (seen[d][i] == &ctx) {
            return false;
        }
        if (seen[d][i] == nullptr) {
            seen[d][i] = &ctx;
            break;
        }
    }
    size_t f = 0, t = 0;
    CUDA_CHECK(cudaMemGetInfo(&f, &t));
    GGML_LOG_INFO("ggml_cuda (device %d): first cuBLAS GEMM in this context: free %.1f MiB before the handle "
                  "exists (workspace %d MiB of ours, rocBLAS device memory %ld MiB, hipBLASLt ~33 MiB)\n",
                  d, f/1048576.0, ggml_cuda_cublas_ws_mib(), ggml_cuda_rocblas_devmem_mib());
    fflush(stderr);
    return true;
}

static void ggml_cuda_cublas_mem_log_after(ggml_backend_cuda_context & ctx) {
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    size_t f = 0, t = 0;
    CUDA_CHECK(cudaMemGetInfo(&f, &t));
    GGML_LOG_INFO("ggml_cuda (device %d): first cuBLAS GEMM done: free %.1f MiB (the difference from the line "
                  "above is what the libraries took for this context)\n", ctx.device, f/1048576.0);
    fflush(stderr);
}

// For a matmul route that writes another type than dst: run the route on a temporary tensor of that type, then convert the result into dst.
template <typename mul_mat_t>
static void ggml_cuda_mul_mat_via_type(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_type type, const mul_mat_t & mul_mat) {
    GGML_ASSERT(type != dst->type && ggml_is_contiguous(dst));

    ggml_cuda_pool_alloc<char> dst_alloc(ctx.pool(), ggml_row_size(type, ggml_nelements(dst)));
    ggml_tensor dst_tmp = *dst;
    dst_tmp.type  = type;
    dst_tmp.data  = dst_alloc.get();
    dst_tmp.nb[0] = ggml_type_size(type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        dst_tmp.nb[i] = dst_tmp.nb[i - 1]*dst_tmp.ne[i - 1];
    }

    mul_mat(&dst_tmp);
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_get_to_fp32_cuda(type)(dst_tmp.data, (float *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        case GGML_TYPE_BF16:
            ggml_get_to_bf16_cuda(type)(dst_tmp.data, (nv_bfloat16 *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        default:
            GGML_ABORT("fatal error");
    }
    // The inner route may have reserved graph-lived pool stack buffers above dst_alloc: the BF16
    // src1 cache, MMB's per-graph activation cache/slots, or MMB FP8 activations.  They must be
    // yielded before this scope ends or dst_alloc's LIFO free aborts (reached whenever a BF16
    // activation destination runs an MMB route on an F32 activation operand).
    ctx.bf16_src1_cache_clear();
    ggml_cuda_mmb_yield_caches(&ctx);
}

// True iff ggml_cuda_mul_mat() below runs this MUL_MAT through ggml_cuda_mul_mat_cublas with the BF16
// compute type that consults ctx.bf16_src1_cache (the cache conditions in the cublas impl mirrored).
bool ggml_cuda_mul_mat_uses_bf16_src1_cache(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_MUL_MAT || dst->type != GGML_TYPE_F32) return false;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (!src0 || !src1 || src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32) return false;
    if (!ggml_cuda_bf16_producer_mode() || !ggml_cuda_bf16_src1_cache_on()) return false;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fast_bf16_hardware_available(cc)) return false;
    if (ggml_prec_get_acc(dst) == GGML_PREC_F32) return false;
    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string s(env_c);
        for (char & c : s) c = std::tolower((unsigned char) c);
        if (s == "f32" || s == "fp32" || s == "f16" || s == "fp16") return false;
    }
    // cublas impl's cache conditions
    const int64_t n = ggml_nelements(src1);
    const ggml_tensor * root = src1;
    while (root->view_src) root = root->view_src;
    if (!ggml_is_contiguously_allocated(src1) || src1->ne[1]*src1->ne[2]*src1->ne[3] < 64 ||
            src1->data != root->data || ggml_nelements(root) != n) return false;
    // the dispatch route must reach ggml_cuda_mul_mat_cublas
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear) return false;
    if (ggml_cuda_mmb_supported_mm(src0, src1, dst, ctx.device, ctx.capturing)) return false;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int64_t ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const int64_t ne11_mmvf = ne11 <= MMVF_MAX_BATCH_SIZE_FLAT ? 1 : ne11;
    if (ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, ne11_mmvf, /*mul_mat_id =*/ false, ne12*ne13)) return false;
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) return false;
    if (ggml_cuda_tiny_k_mode() == 1 && ggml_cuda_should_use_mm_small_k(src0, src1, dst)) return false;
    if (ggml_cuda_mul_mat_tiny_k_ok(src0, src1, dst)) return false;
    return true;
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (dst->type == GGML_TYPE_BF16) {
        ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
            ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst_f32);
        });
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool mem_log = ggml_cuda_cublas_mem_log_on() && ggml_cuda_cublas_mem_log_first(ctx);
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        // r483: the dense Q4_K/Q6_K large-batch route of ggml_cuda_should_use_mmq() hands these GEMMs to this
        // path, and BF16 is the compute type that route is measured with -- +4.0 % over F16 on gfx1201 / ROCm
        // 10.2, because the BF16 arm fills ctx.bf16_src1_cache for a shared RMSNorm src1 (gate/up, Q/K/V) and
        // BF16 keeps the F32 exponent range.  Gated on the ROUTE's own predicate so the kill switch and the
        // ROCBLAS_USE_HIPBLASLT=0 control restore the pre-r483 arithmetic here as well (mmq.cuh).
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc ||
                ((GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) && fast_bf16_hardware_available(cc) &&
                 (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) &&
                 ggml_is_contiguously_allocated(src0) && ggml_cuda_rdna4_kquant_cublas() &&
                 (GGML_CUDA_CC_IS_RDNA4(cc) || ggml_cuda_rdna3_5_kquant_cublas_shape(src0->ne[0], src1->ne[1])))) {
            compute_type = GGML_TYPE_BF16;
        }
        // FP8 weights without the native FP8 GEMM (all of HIP): the per-tensor weight scale is applied after this
        // GEMM, so the unscaled E4M3 values (up to 448) times the activations overflow F16 into inf/NaN.  E4M3
        // converts to BF16 exactly and BF16 keeps the F32 exponent range.
        if (src0->type == GGML_TYPE_F8_E4M3 && !fp8_mma_hardware_available(cc)) {
            compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    // Parse GGML_CUDA_CUBLAS_COMPUTE_TYPE once: this runs for every cuBLAS matmul, and getenv() is
    // expensive on Windows (whose getenv returns a pointer that must not be retained across calls).
    static const ggml_type cublas_compute_type_env = []() -> ggml_type {
        const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        if (env_c == nullptr) {
            return GGML_TYPE_COUNT;
        }
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            return GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            return GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            return GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
        return GGML_TYPE_COUNT;
    }();
    if (cublas_compute_type_env != GGML_TYPE_COUNT) {
        compute_type = cublas_compute_type_env;
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
    if (mem_log) {
        ggml_cuda_cublas_mem_log_after(ctx);
    }
}

bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias,
                                          const ggml_tensor * ffn_gate_bias,
                                          const bool          thread_scale) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    // F32 or BF16 result streams: the MMVQ/MMVF fused arms write either and read F32 or BF16 biases;
    // the MMQ fused arm still requires F32 (ggml_cuda_mul_mat_q_fusion_matches checks its own result types).
    const bool out_f32  = ffn_up->type == GGML_TYPE_F32  && ffn_gate->type == GGML_TYPE_F32  && glu->type == GGML_TYPE_F32;
    const bool out_bf16 = ffn_up->type == GGML_TYPE_BF16 && ffn_gate->type == GGML_TYPE_BF16 && glu->type == GGML_TYPE_BF16;
    if (!out_f32 && !out_bf16) {
        return false;
    }
    if (has_bias && (ffn_up_bias->type != GGML_TYPE_F32 || ffn_gate_bias->type != GGML_TYPE_F32)) {
        return false;
    }

    // A scaled pair is fused only by the callers whose arm THREADS the weight scale into its kernel (the gate+up
    // epilogues, TODO #405), and only for the forms a kernel can apply.  Declining is exact -- the plain matmuls
    // plus ggml_cuda_op_mul_mat_scale are the same numbers.
    if ((ggml_cuda_mm_scaled(ffn_up) || ggml_cuda_mm_scaled(ffn_gate)) &&
            !(thread_scale && ggml_cuda_mm_scale_foldable(ffn_up) && ggml_cuda_mm_scale_foldable(ffn_gate))) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

// The fusion dispatcher (and the matchers it needs, e.g. ggml_cuda_should_fuse_mul_mat_vec_f and
// ggml_cuda_rdna3_5_dense_glu_disabled) lives in ggml-cuda-try-fuse.cu; declared in ggml-cuda-try-fuse.cuh.

// verify_band: callers that only pre-fill the mmvq Q8_1 activation cache (norm -> Q8_1, gated unary -> Q8_1)
// and leave the matmul itself unchanged.  Their kernels are row-generic, so on RDNA4 and RDNA3_0 the verify band
// (2..8 tokens) takes them too; the quantized values are the ones quantize_q8_1 would write, so W = 1..8
// stay bit-identical.  GGML_CUDA_FUSE_Q8_1_VERIFY=0 turns it off.
// `ggml_cuda_should_fuse_mul_mat_vec_q()` and `ggml_cuda_match_shared_expert()` live in mmvq.cu now
// (block 09 extracted them for the shared-expert fusion); declared in mmvq.cuh.  Upstream's two later
// refinements -- the VOLTA floor and the few-row-MMQ early-out -- are carried in mmvq.cu's copies.

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16) ||
            up->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= ggml_cuda_mmvq_get_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0, x_up->ne[0], x_up->ne[1])) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

// True iff ggml_cuda_mul_mat() below would run this MUL_MAT through ggml_cuda_mul_mat_q: the same
// predicate chain in the same order.  Keep the two in sync.
bool ggml_cuda_mul_mat_takes_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int64_t ne11 = src1->ne[1];
    if (ggml_cuda_mmb_supported_mm(src0, src1, dst, ctx.device, ctx.capturing)) {
        return false;
    }
    const int64_t ne11_mmvf = ne11 <= MMVF_MAX_BATCH_SIZE_FLAT ? 1 : ne11;
    if (ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, ne11_mmvf, /*mul_mat_id =*/ false) || src0->ne[1] == 1) {
        return false;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        return false;
    }
    // the few-row MMQ takes the shape before every MMVQ/MMQ arm below, and it reads src1 itself: a fold that
    // elides src1's producer (`ggml_cuda_mul_mat_q_swiglu_dense_try_fuse`) would leave that tensor unwritten.
    if (ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc)) {
        return false;
    }
    bool use_mmvq = ggml_cuda_should_use_mmvq(src0->type, cc, ne11);
    static const bool dense_band_off = getenv("GGML_CUDA_DISABLE_MMVQ_DENSE_BAND") != nullptr;
    if (!use_mmvq && !dense_band_off && (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) && ggml_is_quantized(src0->type) && ne11 <= MMVQ_MOE_MAX_BATCH_SIZE && src0->ne[1] % 128 != 0) {
        use_mmvq = true;
    }
    return !use_mmvq && ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0, src0->ne[0], src0->ne[1]);
}

// MMF reads an F32 src1 as float2 and F16/BF16 weights in pairs
static bool ggml_cuda_mmf_can_read(const ggml_tensor * src0, const ggml_tensor * src1) {
    return src1->type == GGML_TYPE_F32 && ggml_cuda_is_aligned(src0, 4) && ggml_cuda_is_aligned(src1, 2*sizeof(float));
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue, cuBLASLt fp8 fold or cuBLAS alpha),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
// Tiny-K F32 matmul: dst[m, n] = sum_k src0[k, m] * src1[k, n] for K = src0->ne[0] and M = src0->ne[1] in {1, 3}, 2-D.
// NemoChonk's hyper-connection stream mixes are such matmuls (K = n_stream = 3, or 1 for the write outer product,
// N = n_embd*n_tokens columns); they fell through to the cuBLAS F32 GEMM (cublasSgemm, OP_T/OP_N), a ~3 us Tensile
// launch for a few microseconds of memory traffic.  One thread per column n; per output an FMA chain from +0 over
// ascending k.  GGML_CUDA_TINY_K_MM=0: off (cuBLAS); =2: verify -- run cuBLAS into dst and this kernel into a scratch
// buffer, compare the bits on the host (synchronous: run with GGML_CUDA_DISABLE_GRAPHS=1; calls made while
// capturing are not compared) and report the mismatch count at exit.  The first hit per device logs one line.
template <int K>
static __global__ void mul_mat_tiny_k_f32(const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int M, const int64_t N, const int64_t s01, const int64_t s11, const int64_t ldc) {
    const int64_t n = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }
    float yk[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        yk[k] = y[n*s11 + k];
    }
    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            acc = fmaf(x[m*s01 + k], yk[k], acc);
        }
        dst[n*ldc + m] = acc;
    }
}

int ggml_cuda_tiny_k_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_TINY_K_MM");
        return e == nullptr ? 1 : atoi(e);
    }();
    return mode;
}

static std::atomic<long long> g_tiny_k_hits[GGML_CUDA_MAX_DEVICES];
static std::atomic<long long> g_tiny_k_checked{0}, g_tiny_k_bad_calls{0}, g_tiny_k_bad_values{0};

static void ggml_cuda_tiny_k_report() {
    // verify mode always reports its comparison; the launch census is a diagnostic (GGML_CUDA_GDN_EPI_LOG), so a
    // default run does not print anything on stderr (a log-based text hash must not move with a switch counter)
    if (ggml_cuda_tiny_k_mode() != 2 && getenv("GGML_CUDA_GDN_EPI_LOG") == nullptr) {
        return;
    }
    for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
        fprintf(stderr, "ggml_cuda_tiny_k: device %d: %lld tiny-K matmul launches\n", d, (long long) g_tiny_k_hits[d].load());
    }
    if (ggml_cuda_tiny_k_mode() == 2) {
        fprintf(stderr, "ggml_cuda_tiny_k: verify: %lld calls compared, %lld differ, %lld values differ\n",
                (long long) g_tiny_k_checked.load(), (long long) g_tiny_k_bad_calls.load(), (long long) g_tiny_k_bad_values.load());
    }
}

// The shapes verified against cuBLAS (GGML_CUDA_TINY_K_MM=2, hipBLASLt and rocBLAS, decode to 2K-token prefill): K and M
// in {1, 3}, N >= 64 (below that, or with an even K, other arms of ggml_cuda_mul_mat may take the matmul first).  A
// scaled or FWHT-hinted matmul is never taken.  Shared by the dispatch and the hc write fusion, so both take exactly the
// matmuls this kernel was checked on.
bool ggml_cuda_mul_mat_tiny_k_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           (src0->ne[0] == 1 || src0->ne[0] == 3) && (src0->ne[1] == 1 || src0->ne[1] == 3) && src1->ne[1] >= 64 &&
           !ggml_cuda_mm_scaled(dst) && !ggml_cuda_op_mul_mat_use_fwht(dst) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
           src1->ne[0] == src0->ne[0] && dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] &&
           src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
           src0->nb[1] % sizeof(float) == 0 && src1->nb[1] % sizeof(float) == 0 && dst->nb[1] % sizeof(float) == 0;
}

static void ggml_cuda_mul_mat_tiny_k_launch(cudaStream_t stream, const ggml_tensor * src0, const ggml_tensor * src1,
        float * dst_d, const int64_t ldc) {
    const int     K   = (int) src0->ne[0];
    const int     M   = (int) src0->ne[1];
    const int64_t N   = src1->ne[1];
    const int64_t s01 = src0->nb[1] / sizeof(float);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const float * x   = (const float *) src0->data;
    const float * y   = (const float *) src1->data;
    const dim3 block(256);
    const dim3 grid((unsigned) ((N + 255) / 256));
    switch (K) {
        case 1: mul_mat_tiny_k_f32<1><<<grid, block, 0, stream>>>(x, y, dst_d, M, N, s01, s11, ldc); break;
        default: mul_mat_tiny_k_f32<3><<<grid, block, 0, stream>>>(x, y, dst_d, M, N, s01, s11, ldc); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

// true when the tiny-K path computed dst (verify mode: cuBLAS computed it and the kernel was compared)
static bool ggml_cuda_mul_mat_tiny_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int mode = ggml_cuda_tiny_k_mode();
    const int cc_tk = ggml_cuda_info().devices[ctx.device].cc;
    if (mode == 0 || !(GGML_CUDA_CC_IS_RDNA3(cc_tk) || GGML_CUDA_CC_IS_RDNA4(cc_tk)) ||
            !ggml_cuda_mul_mat_tiny_k_ok(src0, src1, dst)) {
        return false;
    }
    static const bool armed = [] { atexit(ggml_cuda_tiny_k_report); return true; }();
    (void) armed;
    if (g_tiny_k_hits[ctx.device]++ == 0) {
        GGML_LOG_INFO("%s: device %d: first tiny-K F32 matmul (M %lld, K %lld, N %lld)%s\n", __func__, ctx.device,
                (long long) src0->ne[1], (long long) src0->ne[0], (long long) src1->ne[1], mode == 2 ? ", verify mode" : "");
    }
    const int64_t ldc = dst->nb[1] / sizeof(float);
    if (mode != 2) {
        ggml_cuda_mul_mat_tiny_k_launch(ctx.stream(), src0, src1, (float *) dst->data, ldc);
        return true;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    if (ctx.capturing) {
        return true;
    }
    const int64_t M = src0->ne[1], N = src1->ne[1];
    const int64_t n_el = (N - 1)*ldc + M;
    ggml_cuda_pool_alloc<float> tmp(ctx.pool(), n_el);
    ggml_cuda_mul_mat_tiny_k_launch(ctx.stream(), src0, src1, tmp.get(), ldc);
    std::vector<uint32_t> a(n_el), b(n_el);
    CUDA_CHECK(cudaMemcpyAsync(a.data(), dst->data, n_el*sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(b.data(), tmp.get(), n_el*sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    long long bad = 0;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
            bad += a[n*ldc + m] != b[n*ldc + m];
        }
    }
    g_tiny_k_checked++;
    if (bad) {
        if (g_tiny_k_bad_calls++ < 8) {
            for (int64_t n = 0, shown = 0; n < N && shown < 4; ++n) {
                for (int64_t m = 0; m < M && shown < 4; ++m) {
                    const uint32_t ua = a[n*ldc + m], ub = b[n*ldc + m];
                    if (ua != ub) {
                        float fa, fb;
                        memcpy(&fa, &ua, 4); memcpy(&fb, &ub, 4);
                        GGML_LOG_WARN("%s: verify: M %lld K %lld N %lld [%lld,%lld] cublas %.9g (%08x) tiny %.9g (%08x)\n", __func__,
                                (long long) M, (long long) src0->ne[0], (long long) N, (long long) m, (long long) n, fa, ua, fb, ub);
                        shown++;
                    }
                }
            }
        }
        g_tiny_k_bad_values += bad;
    }
    return true;
}

// NemoChonk hyper-connection write and the read after it (ggml_cuda_hc_write_try_fuse, ggml-cuda-try-fuse.cu), per
// column n of the n_stream = M streams:
//   B[m] = w[m]*u[n] (the K = 1 update product), A[m] = sum_k mix[k, m]*s[k, n] (the K = M stream mix),
//   out[m, n] = B[m] + A[m] in the ADD's operand order, and, with a read, c[n] = sum_k r[k]*out[k, n].
// Every product and sum is the tiny-K kernel's (mul_mat_tiny_k_f32: an FMA chain from +0 over ascending k) and
// k_bin_bcast's (one rounded add), written with fmaf / __fadd_rn so nothing is contracted across them.
template <int M>
static __global__ void hc_write_f32(
        const float * __restrict__ w, const int64_t sw, const float * u, const int64_t su,
        const float * __restrict__ mix, const int64_t smix, const float * __restrict__ s, const int64_t ss,
        float * __restrict__ out, const int64_t so, const bool b_first,
        const float * __restrict__ r, float * c, const int64_t sc, const int64_t N) {   // c may be u (same layout)
    const int64_t n = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }
    float sk[M];
#pragma unroll
    for (int k = 0; k < M; ++k) {
        sk[k] = s[n*ss + k];
    }
    const float un = u[n*su];
    float o[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float b = fmaf(w[m*sw], un, 0.0f);
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < M; ++k) {
            a = fmaf(mix[m*smix + k], sk[k], a);
        }
        o[m] = b_first ? __fadd_rn(b, a) : __fadd_rn(a, b);
        out[n*so + m] = o[m];
    }
    if (c != nullptr) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < M; ++k) {
            acc = fmaf(r[k], o[k], acc);
        }
        c[n*sc] = acc;
    }
}

static std::atomic<long long> g_hc_write_launches[GGML_CUDA_MAX_DEVICES], g_hc_write_reads[GGML_CUDA_MAX_DEVICES];

static void ggml_cuda_hc_write_report() {
    if (getenv("GGML_CUDA_GDN_EPI_LOG") == nullptr) {
        return;
    }
    for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
        fprintf(stderr, "ggml_cuda_hc_write: device %d: %lld fused writes, %lld with the read\n", d,
                (long long) g_hc_write_launches[d].load(), (long long) g_hc_write_reads[d].load());
    }
}

// B = w x u (MUL_MAT, src0 [1, M]), A = mix x s (MUL_MAT, src0 [M, M]), add = B + A or A + B, c = r x add or nullptr;
// the caller (ggml_cuda_hc_write_try_fuse) checked shapes, strides, uses and overlaps.
void ggml_cuda_hc_write(ggml_backend_cuda_context & ctx, const ggml_tensor * B, const ggml_tensor * A, ggml_tensor * add,
        const ggml_tensor * c) {
    static const bool armed = [] { atexit(ggml_cuda_hc_write_report); return true; }();
    (void) armed;
    const int     M  = (int) A->ne[0];
    const int64_t N  = A->ne[1];
    const bool    bf = add->src[0] == B;
    if (g_hc_write_launches[ctx.device]++ == 0) {
        GGML_LOG_INFO("%s: device %d: first fused hyper-connection write (M %d, N %lld%s)\n", __func__, ctx.device, M,
                (long long) N, c ? ", with the read" : "");
    }
    if (c) {
        g_hc_write_reads[ctx.device]++;
    }
    const float * w   = (const float *) B->src[0]->data;
    const float * u   = (const float *) B->src[1]->data;
    const float * mix = (const float *) A->src[0]->data;
    const float * s   = (const float *) A->src[1]->data;
    const int64_t sw = B->src[0]->nb[1] / sizeof(float), su = B->src[1]->nb[1] / sizeof(float);
    const int64_t smix = A->src[0]->nb[1] / sizeof(float), ss = A->src[1]->nb[1] / sizeof(float);
    const int64_t so = add->nb[1] / sizeof(float);
    const float * r  = c ? (const float *) c->src[0]->data : nullptr;
    float *       cd = c ? (float *) c->data : nullptr;
    const int64_t sc = c ? c->nb[1] / sizeof(float) : 0;
    const dim3 block(256);
    const dim3 grid((unsigned) ((N + 255) / 256));
    cudaStream_t st = ctx.stream();
    float * o = (float *) add->data;
    switch (M) {
        case 1: hc_write_f32<1><<<grid, block, 0, st>>>(w, sw, u, su, mix, smix, s, ss, o, so, bf, r, cd, sc, N); break;
        default: hc_write_f32<3><<<grid, block, 0, st>>>(w, sw, u, su, mix, smix, s, ss, o, so, bf, r, cd, sc, N); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                              bool allow_q8_1_cache = true) {
    GGML_TENSOR_BINARY_OP_LOCALS
    // TQ and FWHT write F32 only; keep the established F32 temp + convert for those rare BF16-result routes.
    if (dst->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_TQ1_0 || src0->type == GGML_TYPE_TQ2_0)) {
        bool scale_folded = false;
        ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
            scale_folded = ggml_cuda_mul_mat(ctx, src0, src1, dst_f32, allow_q8_1_cache);
        });
        return scale_folded;
    }

    if (src0->type == GGML_TYPE_Q4_K_STRIPS) {
        GGML_ASSERT(ggml_cuda_q4k_strips_supported(src0, src1, dst));
        // the tiles of mmb.cu take over where they do for Q4_K, and above the token limit in any case;
        // the dedicated strips kernels write F32 from an F32 activation only
        if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                ne11 <= ggml_cuda_q4k_strips_max_tokens() &&
                !ggml_cuda_mmb_supported_mm(src0, src1, dst, ctx.device, ctx.capturing)) {
            ggml_cuda_mul_mat_q4k_strips(ctx, src0, src1, dst);
        } else {
            ggml_cuda_mul_mat_mmb(ctx, src0, src1, dst);
        }
        return false;
    }
    if (src0->type == GGML_TYPE_TQ1_0 || src0->type == GGML_TYPE_TQ2_0) {
        ggml_cuda_mul_mat_tq(ctx, src0, src1, dst);   // supports_op admits only what it takes (tq.cuh)
        return false;   // the TQ kernel reads its own quantized scale form; no weight-scale fold
    }

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16)) {
        MMB_T(ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst), 6);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // Q4KW: on RDNA4 (default ON; GGML_CUDA_Q4KW=0 disables) eligible Q4_K/Q5_K/Q6_K dense MUL_MATs take
    // the layout-preserving prefill path above the guarded decode/narrow-width bands; on RDNA3/RDNA3.5 it is
    // opt-in (GGML_CUDA_Q4KW=1) for Q4_K weights only.
    if (ggml_cuda_q4kw_should_use(src0, src1, dst, cc)) {
        ggml_cuda_q4kw_mul_mat(ctx, src0, src1, dst);
        return false;
    }

    // MMB: bf16-WMMA dequant weight GEMM (pwilkin strix-halo port). Prefill-only: the predicate
    // requires T >= GGML_CUDA_MMB_MIN_T (default 512), so the whole decode/verify band
    // (n_tokens <= 8) stays on the existing kernels and W = 1..8 is bit-identical either way.
    // BF16 dense weights on RDNA4 take MMB from 33 tokens (MMVF_MAX_BATCH_SIZE_FLAT + 1) while hipBLASLt is
    // off (ROCBLAS_USE_HIPBLASLT=0): rocBLAS's own Tensile kernels are much slower on these shapes
    // (GGML_CUDA_MMB_BF16_DENSE / GGML_CUDA_MMB_BF16_MIN_T).
    if (ggml_cuda_mmb_supported_mm(src0, src1, dst, ctx.device, ctx.capturing)) {
        MMB_T(ggml_cuda_mul_mat_mmb(ctx, src0, src1, dst), 0);
        return false;   // MMB does not fold the weight scale
    }
    ggml_cuda_mmb_fp8_note_declined(ctx.device, src0, src1, dst);

    // few src1 columns and skinny weights: the kernels assume 32-lane warps
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (dst->type == GGML_TYPE_F32 && ggml_cuda_should_use_gemv16(src0, src1, dst)) {
            ggml_cuda_mul_mat_gemv16(ctx, src0, src1, dst);
            return false;
        }
        if (dst->type == GGML_TYPE_F32 && ggml_cuda_should_use_mm_small_m(src0, src1, dst, ggml_cuda_info().devices[ctx.device].nsm)) {
            ggml_cuda_mul_mat_small_m(ctx, src0, src1, dst);
            return false;
        }
    }

    // Speculative verify batches (ne11 = n_q <= 8) must run the same kernel as
    // decode (ne11 = 1): decode uses the MMVF kernel, while a larger batch can
    // fall through to MMF, which accumulates differently and produces different
    // logits. Use the decode (ne11 = 1) config for all small batches.
    // The QSA indexer score flattens heads*tokens into ne11 (4*n_tps for qwen4exp), so the
    // decode/verify band can reach ne11 = MMVF_MAX_BATCH_SIZE_FLAT while its token count is
    // still <= MMVF_MAX_BATCH_SIZE.  Keep the whole band on the decode family (MMVF) or the
    // verify batch falls through to MMF and accumulates differently.
    const int64_t ne11_mmvf = ne11 <= MMVF_MAX_BATCH_SIZE_FLAT ? 1 : ne11;
    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ
    const bool use_mmq_few = dst->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);
    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, ne11_mmvf, /*mul_mat_id =*/ false, ne12*ne13)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        MMB_T(ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst), 1);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (dst->type == GGML_TYPE_F32 && ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        MMB_T(ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec), 2);
        return false;
    }
    if (ggml_cuda_mmf_can_read(src0, src1) && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        if (dst->type != GGML_TYPE_F32) {
            // MMF writes only F32
            ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                MMB_T(ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst_f32), 3);
            });
            return false;
        }
        MMB_T(ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst), 3);
        return false;
    }
    bool use_mmvq = ggml_cuda_should_use_mmvq(src0->type, cc, ne11);
    // RDNA4/RDNA3_5: a dense weight whose output-row count is not a multiple of 128 takes MMQ's slow
    // non-128-row "fallback" config (~3x per launch versus the ksplit MMVQ kernel at these small
    // column counts; the qwen4exp n_tokens = 9 verify step).  Keep the ksplit band for those rows.
    // GGML_CUDA_DISABLE_MMVQ_DENSE_BAND=1 is the bisect/A-B kill-switch (default on).
    // R11 re-base: this promotion runs AFTER upstream's few-row-MMQ gate, so it only decides the shapes
    // `ggml_cuda_should_use_mmq_few()` declines; the delivery-vs-upstream few-row ordering is D5's
    // deferred `llama-bench` arm at R18.
    static const bool dense_band_off = getenv("GGML_CUDA_DISABLE_MMVQ_DENSE_BAND") != nullptr;
    if (!use_mmvq && !dense_band_off && (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) && ggml_is_quantized(src0->type) && ne11 <= MMVQ_MOE_MAX_BATCH_SIZE && src0->ne[1] % 128 != 0) {
        use_mmvq = true;
    }
    if (!use_mmq_few && use_mmvq) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst, false, true);
        MMB_T(ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr, allow_q8_1_cache), 4);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0, src0->ne[0], src0->ne[1])) {
        MMB_T(ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr), 5);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    if (ggml_cuda_mul_mat_tiny_k(ctx, src0, src1, dst)) {
        return false;
    }
    // upstream #35314 (issue #605): F32/F16/BF16 weights with a tiny K and at most 16 rows (NemoChonk's
    // hyper-connection read/mix/write) avoid cuBLAS/rocBLAS, whose very wide gfx12 GEMM can leave output
    // unwritten (ROCm/rocm-libraries#14983).  The tiny-K F32 arm above keeps its own verified shapes first.
    if (ggml_cuda_tiny_k_mode() == 1 && ggml_cuda_should_use_mm_small_k(src0, src1, dst)) {
        ggml_cuda_mul_mat_small_k(ctx, src0, src1, dst);
        return false;
    }
    MMB_T(ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst), 6);
    return false;
}

// The routed-expert (MUL_MAT_ID) MMVF arm reads src1 as an F32 pair, or as a BF16 pair for BF16 and FP8
// weights (upstream 09c141064; MMF cannot read a BF16 src1, so those experts must take MMVF).
// Shared by the dispatch and by ggml_cuda_mul_mat_id_needs_sync, which has to agree with it exactly.
static inline bool mmvf_src1_ok(const ggml_tensor * src0, const ggml_tensor * src1) {
    return src1->type == GGML_TYPE_F32 ||
           (src1->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3));
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return true;
    }

    // Quantized routed experts keep the dedicated MoE MMVQ kernel over the whole verify band, so the
    // band no longer caps the no-sync answer at MMVQ_MAX_BATCH_SIZE (block 10); upstream's FP8 MMVF
    // arm is kept ahead of the generic AMD arm.
    if (ggml_is_quantized(src0->type)) {
        if (dst->ne[2] <= ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc)) {
            return false;
        }
    } else if (src0->type == GGML_TYPE_F8_E4M3 &&
            ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
        return false;
    } else if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE && mmvf_src1_ok(src0, src1) &&
            ((GGML_CUDA_CC_IS_AMD(cc) && src0->ne[0] % 2 == 0) ||
             ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true))) {
        // the even-column test is upstream's MMVF requirement, and it must be modelled here too: this
        // predicate has to return true EXACTLY when ggml_cuda_mul_mat_id() falls through to the
        // sort/scatter fallback (the assert on that path checks it, and CUDA-graph capture depends on it).
        return false;
    }

    // These two mirror the dispatch's own dst-type gates: only an F32 result takes few-row MMQ and
    // MMF, so a BF16 result falls through to the sort/scatter sync path and must report needs_sync.
    if (dst->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2], src0->ne[0], src0->ne[1])) {
        return false;
    }

    if (ggml_cuda_mmf_can_read(src0, src1) && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    // wip/moe-heatmap-persistence (R2): the device-side prefill routing tally.  Run at the OUTER entry
    // only: the cache's slot-remap redirect below re-enters this function with a stack `src0` whose
    // `buffer` is null and whose `dst->src[2]` is the slot remap (not the routing), while the outer
    // entry always carries the graph's true raw ids - for every path (identity, eager, staged prefill).
    // The tally itself is band-gated (prefill only) and a no-op unless MOE_EXPERT_HEATMAP is set.
    if (moe_cache_enabled() && src0->buffer != nullptr && ids != nullptr) {
        moe_cache_heat_observe(dst, src0, ids, ctx.stream(), ctx.device);
    }

    // wip/moe-expert-cache slot-remap consumer: if the scheduler handed this expert table to the
    // cache (the backend iface `moe_cache_update` returned true), read the compact arena and the
    // slot-remapped ids instead of the full expert table.  `src0` is the redirected `input_cpy`,
    // which the cache aliased; `moe_cache_get_table` maps it to the arena.  The shallow `src0`/
    // `ids` copies are re-dispatched through this same function, whose cache check then misses
    // (the copies are stack pointers), so the normal kernel selection runs on the compact table.
    if (moe_cache_enabled()) {
        void *    arena   = nullptr;
        void *    remap   = nullptr;
        int64_t   n_slots = 0;
        int64_t   nu = 0;
        int64_t   nt = 0;
        size_t    eb = 0;
        size_t    slot_stride = 0;
        const bool served = moe_cache_get_table(dst, src0, ctx.device, &arena, &n_slots, &eb, &remap, &nu, &nt,
                                                &slot_stride) &&
                            (remap == nullptr || (nu == ids->ne[0] && nt == ids->ne[1]));
        if (served) {
            // Keep `ne[2]`/`nb` exactly as the full table so the dispatcher's kernel-family
            // heuristics (which read `ne[2]`/`n_experts`) are unchanged and the arithmetic stays
            // bit-identical; only the base pointer moves to the arena, and the remapped ids stay
            // below `slots`, so the kernel never reads an expert outside the arena.  Unused expert
            // slots are never referenced by the ids and are only skipped over.
            // expert-bundles Stage 4: `slot_stride` is the paired bundle slot record stride (== expert_bytes
            // for per-table fallback); every routed kernel already derives its expert channel stride from
            // nb[2], so writing it here is what makes a paired arena readable with no kernel change.
            GGML_UNUSED(n_slots);
            GGML_UNUSED(eb);
            ggml_tensor src0c = *src0;
            src0c.data = arena;
            src0c.nb[2] = slot_stride;
            src0c.nb[3] = (size_t) src0c.ne[2] * slot_stride;
            // The arena is a raw cudaMalloc, not a ggml buffer; drop `buffer` so the mmvq
            // compute-buffer padding clear (which would offset by `ggml_nbytes(src0)` = the FULL
            // expert count) is skipped and cannot memset past the compact arena.
            src0c.buffer = nullptr;
            ggml_tensor idsc = *ids;
            if (remap != nullptr) {
                idsc.data   = remap;
                // the remap buffer is contiguous (`n_used x n_tok`), while `ids` is a strided view
                idsc.nb[0]  = sizeof(int32_t);
                idsc.nb[1]  = (size_t) ids->ne[0] * sizeof(int32_t);
            }   // else: identity fast path - the raw routing ids already index the arena

            ggml_tensor * saved_s0 = dst->src[0];
            ggml_tensor * saved_s2 = dst->src[2];
            dst->src[0] = &src0c;
            dst->src[2] = &idsc;
            const bool folded = ggml_cuda_mul_mat_id(ctx, dst);
            dst->src[0] = saved_s0;
            dst->src[2] = saved_s2;
            return folded;
        }
    }
    // P7b last resort (GGML_SCHED_MOE_IDENTITY_NOSPLIT): a routed weight the scheduler left OUT of its split is the
    // host master itself, and the cache redirect above serves it from the identity arena while the table is healthy.
    // If the cache no longer serves it (its arena was stood down / released after the split), never let a kernel read
    // a host pointer: stage the whole table into stream-ordered pool memory, with a zeroed 512-byte quantized tail,
    // and re-dispatch on it.  This is a last resort -- it logs loudly so a scheduler/cache bug is not masked.
    if (src0->buffer != nullptr && ggml_backend_buffer_is_host(src0->buffer) &&
        !ggml_cuda_info().devices[ctx.device].integrated) {
        // A tensor-split collapsed table (`-sm tensor`, Meta identity no-split) arrives as a metadata-only
        // per-device slice descriptor: its ne/nb are the device slice, but its buffer is still the host master's.
        // Stage THIS device's slice from the host master using the registered geometry instead of requiring a
        // contiguous whole table.  Fused slice lists are declined at the Meta no-split hook, so this must not see
        // one; an unknown/unsupported slice geometry aborts loudly rather than handing a host pointer to a kernel.
        size_t slice_total = 0, slice_host_bytes = 0, slice_expert_bytes = 0, slice_off = 0, slice_host_pitch = 0;
        int slice_axis = -1, slice_n_experts = 0;
        const bool sliced = moe_cache_nosplit_slice_geometry(dst, src0, ctx.device,
                &slice_total, &slice_host_bytes, &slice_expert_bytes, &slice_off, &slice_host_pitch,
                &slice_axis, &slice_n_experts);
        // Only a contiguous whole routed-weight master (unsplit) or a known slice geometry may be staged this way.
        // Anything else is a contract violation: fail loudly instead of copying the wrong bytes (or handing a
        // host pointer to a kernel).
        const bool unsplit_stageable = !sliced && src0->view_src == nullptr && src0->data != nullptr &&
                                       src0->ne[2] > 1 && ggml_is_contiguous(src0) &&
                                       ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        const bool slice_stageable = sliced && slice_total > 0 &&
                                     ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        if (!unsplit_stageable && !slice_stageable) {
            GGML_ABORT("%s: %s is a host tensor on device %d the MoE cache cannot serve and cannot stage per op "
                       "(view_src=%p ne[2]=%lld contiguous=%d usage=%d sliced=%d)\n", __func__, src0->name, ctx.device,
                       (void *) src0->view_src, (long long) src0->ne[2], (int) ggml_is_contiguous(src0),
                       (int) ggml_backend_buffer_get_usage(src0->buffer), (int) sliced);
        }
#if defined(GGML_USE_HIP)
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        const bool capturing = hipStreamIsCapturing(ctx.stream(), &cap) == hipSuccess && cap != hipStreamCaptureStatusNone;
#else
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(ctx.stream(), &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
#endif
        if (capturing) {
            GGML_ABORT("%s: %s is a host expert table the scheduler left uncopied (identity no-split) and the MoE "
                       "cache no longer serves it, inside a graph capture; rerun with GGML_SCHED_MOE_IDENTITY_NOSPLIT=0\n",
                       __func__, src0->name);
        }
        const size_t nbytes = sliced ? slice_total : ggml_nbytes(src0);
        // Cap the staged table at 4 GiB: a larger host tensor is not a routed-expert master, and silently trying to
        // allocate it would turn a bug into an OOM.
        if (nbytes == 0 || nbytes > ((size_t) 4 << 30)) {
            GGML_ABORT("%s: refusing to stage %s (%.1f MiB) per op: not a routed-expert table size\n",
                       __func__, src0->name, (double) nbytes / (1024.0 * 1024.0));
        }
        static int n_logged = 0;
        if (n_logged < 4) {
            n_logged++;
            GGML_LOG_WARN("%s: %s (%.1f MiB%s) is a host expert table the MoE cache no longer serves; staging it per op "
                          "(identity no-split last resort)\n", __func__, src0->name, (double) nbytes / (1024.0 * 1024.0),
                          sliced ? ", device slice" : "");
        }
        // Same 512-byte zeroed tail as the arena and a device buffer's padding: quantized kernels may read past the
        // last expert, and src0c.buffer = nullptr below turns the MMVQ padding clear off.
        const size_t pad = ggml_is_quantized(src0->type) ? 512 : 0;
        ggml_cuda_pool_alloc<char> wcopy(ctx.pool(), nbytes + pad);
        if (sliced) {
            if (!moe_cache_nosplit_stage_slice(wcopy.get(), dst, src0, ctx.device, ctx.stream())) {
                GGML_ABORT("%s: failed to stage a host-expert slice for %s on device %d\n",
                           __func__, src0->name, ctx.device);
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(wcopy.get(), src0->data, nbytes, cudaMemcpyHostToDevice, ctx.stream()));
        }
        if (pad > 0) {
            CUDA_CHECK(cudaMemsetAsync(wcopy.get() + nbytes, 0, pad, ctx.stream()));
        }
        ggml_tensor src0c = *src0;
        src0c.data   = wcopy.get();
        src0c.buffer = nullptr;   // pool memory, not a ggml buffer (same contract as the arena redirect)
        ggml_tensor * saved_s0 = dst->src[0];
        dst->src[0] = &src0c;
        const bool folded = ggml_cuda_mul_mat_id(ctx, dst);
        dst->src[0] = saved_s0;
        return folded;
    }
    // TODO #335/#336: the cache declined this table (or was disabled mid-pass by `moe_cache_release_arena`).
    // If a take-over hook had told the scheduler to skip `input_cpy` for it, that buffer holds stale or
    // uninitialised bytes; re-fill it from the host master.  Fast-path atomic check: zero work when no
    // promise is outstanding.
    if (moe_cache_has_pending_promises()) {
        moe_cache_repair_copy(src0, ctx.device, ctx.stream());
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4, few-row mmq for F8_E4M3. Not in the expert cache's
    // redirected re-entry (src0 is the arena copy, buffer == nullptr): its ids may be cache slots, and the kernels index
    // the scale by the ids they read, so there the caller's ggml_cuda_op_mul_mat_scale applies it with the raw ids.
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL && src0->buffer != nullptr &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16)) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = dst->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        // Quantized routed experts take the dedicated MoE MMVQ kernel over the whole verify band
        // (MMVQ_MOE_MAX_BATCH_SIZE); the F32/F16 expert path keeps the 8-column MMVF band.
        // R11 re-base: upstream's FP8 MMVF arm is kept between the two.  A BF16 src1 is admitted by
        // upstream 09c141064 for BF16/FP8 experts (MMF cannot read it), which the type-aware MMVF
        // predicate below decides.
        if (ggml_is_quantized(src0->type)) {
            const int mmvq_mmid_max = ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc);
            if (ne2 <= mmvq_mmid_max) {
                if (moe_cache_has_prefill_l1_staged()) {
                    moe_cache_materialize_prefill_l1(src0->data, ctx.device, ctx.stream());
                }
                // an MWR-armed down node keeps its down + reduction fold, which declines an x_scale (the scale pass runs)
                const bool fold = scale_fold && ctx.mwr_fold_experts != dst && ggml_cuda_should_fuse_mul_mat_vec_q(dst, false, true);
                ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                // The down + weighted-reduction fold applied the weight scale while writing the reduction
                // destination (red_dst_step / the lean weighted kernel); the intermediate experts tensor is
                // dead once the reduction node is served, so the separate mul_mat_scale_id pass is skipped.
                if (ctx.mwr_done_graph != nullptr) {
                    return true;
                }
                return fold;
            }
        } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
            if (moe_cache_has_prefill_l1_staged()) {
                moe_cache_materialize_prefill_l1(src0->data, ctx.device, ctx.stream());
            }
            ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
            return false;
        } else if (ne2 <= MMVQ_MAX_BATCH_SIZE && mmvf_src1_ok(src0, src1)) {
            // MMVF reads src0 in pairs of values, so it needs an even number of columns
            if (GGML_CUDA_CC_IS_AMD(cc) && ne00 % 2 == 0) {
                if (moe_cache_has_prefill_l1_staged()) {
                    moe_cache_materialize_prefill_l1(src0->data, ctx.device, ctx.stream());
                }
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            } else if (ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                if (moe_cache_has_prefill_l1_staged()) {
                    moe_cache_materialize_prefill_l1(src0->data, ctx.device, ctx.stream());
                }
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        // upstream's few-row MMQ (#32065) is NVIDIA-only (mmq-few.cu is compiled out under HIP), and MMB is
        // RDNA-only, so the two predicates are disjoint by backend; upstream's keeps its precedence.
        if (use_mmq_few) {
            if (moe_cache_has_prefill_l1_staged()) {
                moe_cache_materialize_prefill_l1(src0->data, ctx.device, ctx.stream());
            }
            const bool fold = scale_fold && src0->type == GGML_TYPE_F8_E4M3;
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
            return fold;
        }

        if (ggml_cuda_mmb_supported_mmid(src0, src1, ids, dst)) {
            const void *    l1_arena = nullptr;
            const int32_t * l1_prs   = nullptr;
            int             l1_slots = 0;
            if (moe_cache_has_prefill_l1_staged()) {
                if (!moe_cache_get_prefill_l1(src0, ctx.device, &l1_arena, &l1_prs, &l1_slots, nullptr)) {
                    moe_cache_materialize_prefill_l1(src0->data, ctx.device, ctx.stream());
                }
            }
            const bool nmx_act = ctx.nmx_up_act_up == dst && ctx.nmx_up_act_out != nullptr &&
                (ggml_cuda_nemochonk_mxfp4_expert_mode() & 9) == 9;
            if (nmx_act) {
                ggml_cuda_mul_mat_id_mmb(ctx, src0, src1, ids, dst, l1_arena, l1_prs, l1_slots,
                    ctx.nmx_up_act_out, ctx.nmx_up_act_scale, ctx.nmx_up_act_softcap);
                ctx.nmx_up_act_fused = true;
            } else {
                ggml_cuda_mul_mat_id_mmb(ctx, src0, src1, ids, dst, l1_arena, l1_prs, l1_slots);
            }
            return false;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02, src0->ne[0], src0->ne[1])) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (moe_cache_has_prefill_l1_staged()) {
            moe_cache_materialize_prefill_l1(src0->data, ctx.device, ctx.stream());
        }

        if (ggml_cuda_mmf_can_read(src0, src1) && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            if (dst->type != GGML_TYPE_F32) {
                // MMF writes only F32
                ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                    ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst_f32);
                });
                return false;
            }
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    if (moe_cache_has_prefill_l1_staged()) {
        moe_cache_materialize_prefill_l1(src0->data, ctx.device, ctx.stream());
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_buf_host(2*ne_get_rows);
    int32_t * ids_to_sorted_host   = ids_buf_host.data() + 0*ne_get_rows;
    int32_t * ids_from_sorted_host = ids_buf_host.data() + 1*ne_get_rows;

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
#if defined(_WIN32) && defined(GGML_USE_HIP)
    ggml_cuda_win32_flush_active_comm(/*sync=*/1);
#endif
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
            GGML_ASSERT(expert_to_use >= -1 && expert_to_use < ne02);
            if (expert_to_use >= 0) {
                tokens_per_expert[expert_to_use]++;
            }
        }
    }

    std::vector<int32_t> expert_offsets(ne02);
    int64_t ne_sorted = 0;
    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        expert_offsets[i02] = ne_sorted;
        ne_sorted += tokens_per_expert[i02];
    }
    GGML_ASSERT(ne_sorted <= ne_get_rows);

    // the skipped slots have no sorted row, they take the zero row after the sorted rows
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
            if (expert_to_use >= 0) {
                const int32_t pos = expert_offsets[expert_to_use]++;
                ids_from_sorted_host[i12*n_expert_used + iex] = pos;
                ids_to_sorted_host[pos] = i12*ne11 + iex % ne11;
            } else {
                ids_from_sorted_host[i12*n_expert_used + iex] = ne_sorted;
            }
        }
    }
    if (ne_sorted < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_buf_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
#if defined(_WIN32) && defined(GGML_USE_HIP)
    ggml_cuda_win32_flush_active_comm(/*sync=*/1);
#endif
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // only the slots that are not skipped have a sorted row
    if (ne_sorted > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        // src1_slice/dst_slice are stack-local per-expert views of transient pool buffers: each is
        // consumed once and dead on return, so they must never enter the q8_1 cache (which keys on
        // the tensor address and tracks its root by pointer).  Use the uncached pool-scratch path.
        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice, /*allow_q8_1_cache=*/false);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);

    // The cuBLAS BF16 arm reserves a GRAPH-LIVED `bf16_src1_cache` block on the pool stack, while this function
    // holds three PLAIN pool allocations (`ids_buf_dev`, `src1_sorted`, `dst_sorted`) across the matmul calls
    // above.  The device pool is a LIFO, so a graph-lived block allocated above a plain temporary makes that
    // temporary's destructor free out of order -- the `pool free OUT OF ORDER` abort at the VMM pool's free
    // (ggml_cuda_pool_vmm).  bf16_src1_cache_put()'s own rule (reserve the block before the plain allocations
    // of ITS scope) cannot see these three, so drop the cache here, while it is still the newest live block:
    // the pop is LIFO-correct and the destructors below then unwind.
    //
    // This is the only scope in the backend that holds plain pool blocks across a matmul, and it is reached
    // whenever compute_type is BF16 with a src0 that needs its own conversion: an F8_E4M3 or NVFP4 expert
    // table at BF16 compute (a BF16 *weight* skips the src0 conversion, which is why only a converted src0
    // trips it), an F16 src0 under `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`, or a device whose
    // `prefer_fp32_acc` selects BF16.  Measured on gfx1201: `test-backend-ops -o MUL_MAT_ID` aborts here
    // without this line and passes 1097/1097 with it.
    ctx.bf16_src1_cache_clear();
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
template <ggml_type type_dst>
static __global__ void mul_mat_scale_dense(ggml_cuda_float_type_t<type_dst> * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + si));
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
template <ggml_type type_dst>
static __global__ void mul_mat_scale_id(ggml_cuda_float_type_t<type_dst> * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride));
}

template <ggml_type type_dst>
static void ggml_cuda_op_mul_mat_scale_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    dst_t       * dst_d   = (dst_t       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_F32>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_BF16>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool scale_folded = dst->op == GGML_OP_MUL_MAT_ID ?
        ggml_cuda_mul_mat_id(ctx, dst) : ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
    if (ggml_get_src_scale(dst, 0) != nullptr && !scale_folded) {
        ggml_cuda_op_mul_mat_scale(ctx, dst);
    }
}

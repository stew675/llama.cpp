#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "concat.cuh"

#include <stdint.h>

static constexpr int concat_transposed_tile_y(int cc) {
    return GGML_CUDA_CC_IS_RDNA3_5(cc) ? 16 : 8;
}

static_assert(concat_transposed_tile_y(GGML_CUDA_CC_RDNA3_5) == 16);
static_assert(concat_transposed_tile_y(GGML_CUDA_CC_RDNA3) == 8);

// contiguous kernels
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE) concat_cont(const T * x,
                                                                             const T * y,
                                                                             T *       dst,
                                                                             int64_t   ne00,
                                                                             int64_t   ne01,
                                                                             int64_t   ne02,
                                                                             int64_t   ne0,
                                                                             int64_t   ne1,
                                                                             int64_t   ne2,
                                                                             int64_t   ne3,
                                                                             size_t    stride_x,
                                                                             size_t    stride_y,
                                                                             size_t    stride_dst) {
    static_assert(dim >= 0 && dim <= 2, "dim must be in [0, 2]");

    const int64_t n = ne0 * ne1 * ne2;

    ggml_cuda_pdl_sync();
    for (int64_t i3 = blockIdx.y; i3 < ne3; i3 += gridDim.y) {
        const T * x_slice   = x + i3 * stride_x;
        const T * y_slice   = y + i3 * stride_y;
        T *       dst_slice = dst + i3 * stride_dst;

        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
            if constexpr (dim == 0) {
                const int64_t row = i / ne0;
                const int64_t i0  = i - row * ne0;

                if (i0 < ne00) {
                    dst_slice[i] = x_slice[row * ne00 + i0];
                } else {
                    dst_slice[i] = y_slice[row * (ne0 - ne00) + (i0 - ne00)];
                }
            } else if constexpr (dim == 1) {
                const int64_t dst_plane  = ne0 * ne1;
                const int64_t src0_plane = ne0 * ne01;
                const int64_t src1_plane = dst_plane - src0_plane;
                const int64_t i2         = i / dst_plane;
                const int64_t i01        = i - i2 * dst_plane;

                if (i01 < src0_plane) {
                    dst_slice[i] = x_slice[i2 * src0_plane + i01];
                } else {
                    dst_slice[i] = y_slice[i2 * src1_plane + (i01 - src0_plane)];
                }
            } else {
                const int64_t src0_size = ne0 * ne1 * ne02;

                if (i < src0_size) {
                    dst_slice[i] = x_slice[i];
                } else {
                    dst_slice[i] = y_slice[i - src0_size];
                }
            }
        }
    }
}

// WIP W2: 16-byte vectorised fast paths for the contiguous 4-byte-element concat (I32 top-k index
// lists and F32 GDN q|k|v projections).  Every vector is still a plain copy: the result is
// bit-identical to concat_cont.  =0 restores the scalar kernel (GGML_CUDA_CONCAT_CONT_VEC).
template <typename T>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE) concat_cont_vec_dim0(
        const T * __restrict__ x, const T * __restrict__ y, T * __restrict__ dst,
        int64_t ne00, int64_t ne0, int64_t rows, int64_t ne3,
        size_t stride_x, size_t stride_y, size_t stride_dst) {
    static_assert(sizeof(T) == 4, "concat_cont_vec_dim0 is the 4-byte-element fast path");
    using V = uint4;
    constexpr int VN = 16 / (int) sizeof(T);
    const int64_t n0    = ne00 / VN;
    const int64_t n1    = (ne0 - ne00) / VN;
    const int64_t total = n0 + n1;
    ggml_cuda_pdl_sync();
    for (int64_t i3 = blockIdx.z; i3 < ne3; i3 += gridDim.z) {
        const V * xv = reinterpret_cast<const V *>(x + i3 * stride_x);
        const V * yv = reinterpret_cast<const V *>(y + i3 * stride_y);
        V *       dv = reinterpret_cast<V *>(dst + i3 * stride_dst);
        for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
            const V * xr = xv + r * n0;
            const V * yr = yv + r * n1;
            V *       dr = dv + r * total;
            for (int64_t v = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; v < total;
                    v += (int64_t) blockDim.x * gridDim.x) {
                dr[v] = v < n0 ? xr[v] : yr[v - n0];
            }
        }
    }
}

template <typename T>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE) concat_cont_vec_dim1(
        const T * __restrict__ x, const T * __restrict__ y, T * __restrict__ dst,
        int64_t n0, int64_t n1, int64_t ne2, int64_t ne3,
        size_t stride_x, size_t stride_y, size_t stride_dst) {
    static_assert(sizeof(T) == 4, "concat_cont_vec_dim1 is the 4-byte-element fast path");
    using V = uint4;
    ggml_cuda_pdl_sync();
    const int64_t total = n0 + n1;
    for (int64_t i3 = blockIdx.z; i3 < ne3; i3 += gridDim.z) {
        const V * xv = reinterpret_cast<const V *>(x + i3 * stride_x);
        const V * yv = reinterpret_cast<const V *>(y + i3 * stride_y);
        V *       dv = reinterpret_cast<V *>(dst + i3 * stride_dst);
        for (int64_t i2 = blockIdx.y; i2 < ne2; i2 += gridDim.y) {
            const V * xp = xv + i2 * n0;
            const V * yp = yv + i2 * n1;
            V *       dp = dv + i2 * total;
            for (int64_t v = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; v < n0;
                    v += (int64_t) blockDim.x * gridDim.x) {
                dp[v] = xp[v];
            }
            for (int64_t v = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; v < n1;
                    v += (int64_t) blockDim.x * gridDim.x) {
                dp[n0 + v] = yp[v];
            }
        }
    }
}

template <typename T>
static bool concat_cont_vec_ok(const void * x, const void * y, const void * d) {
    if constexpr (sizeof(T) != 4) {
        GGML_UNUSED(x); GGML_UNUSED(y); GGML_UNUSED(d);
        return false;
    }
    const uintptr_t a = (uintptr_t) x | (uintptr_t) y | (uintptr_t) d;
    return (a & 15u) == 0u;
}

template <typename T>
static void concat_cont_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                             int dim, cudaStream_t stream) {
    const T * x     = (const T *) src0->data;
    const T * y     = (const T *) src1->data;
    T *       dst_d = (T *) dst->data;

    const int64_t ne00 = ggml_row_size(src0->type, src0->ne[0]) / sizeof(T);
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne0  = ggml_row_size(dst->type, dst->ne[0]) / sizeof(T);
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];
    const int64_t ne3  = dst->ne[3];

    const size_t stride_x   = src0->nb[3] / sizeof(T);
    const size_t stride_y   = src1->nb[3] / sizeof(T);
    const size_t stride_dst = dst->nb[3] / sizeof(T);
    const int64_t n         = ne0 * ne1 * ne2;
    const int64_t blocks_x  = (n + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;
    // Each block strides over additional slices when the outer extent exceeds the grid Y limit.
    const dim3 grid(static_cast<unsigned int>(std::min<int64_t>(blocks_x, INT32_MAX)),
                    static_cast<unsigned int>(std::min<int64_t>(ne3, 65535)));

    static const bool vec_on = [] {
        const char * e = getenv("GGML_CUDA_CONCAT_CONT_VEC");
        return e == nullptr || atoi(e) != 0;
    }();
    static const bool census = [] {
        const char * e = getenv("GGML_CUDA_CONCAT_CONT_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    if constexpr (sizeof(T) == 4) {
        constexpr int64_t VN = 4;
        if (vec_on && concat_cont_vec_ok<T>(x, y, dst_d)) {
            if (dim == 0) {
                const int64_t rows = ne1 * ne2;
                if (ne00 % VN == 0 && (ne0 - ne00) % VN == 0 &&
                        (ne3 == 1 || (stride_x % VN == 0 && stride_y % VN == 0 && stride_dst % VN == 0))) {
                    const int64_t nvec = ne0 / VN;
                    const dim3 vg(static_cast<unsigned int>(std::min<int64_t>((nvec + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE, 65535)),
                                  static_cast<unsigned int>(std::min<int64_t>(rows, 65535)),
                                  static_cast<unsigned int>(std::min<int64_t>(ne3, 65535)));
                    const ggml_cuda_kernel_launch_params launch_params(vg, CUDA_CONCAT_BLOCK_SIZE, 0, stream);
                    if (census) {
                        static bool logged = false;
                        if (!logged) { logged = true; GGML_LOG_INFO("concat_cont vec: dim=0 elem=%zu\n", sizeof(T)); }
                    }
                    ggml_cuda_kernel_launch(concat_cont_vec_dim0<T>, launch_params, x, y, dst_d,
                                            ne00, ne0, rows, ne3, stride_x, stride_y, stride_dst);
                    return;
                }
            } else if (dim == 1) {
                const int64_t p0 = ne0 * ne01;
                const int64_t p1 = ne0 * (ne1 - ne01);
                if (p0 % VN == 0 && p1 % VN == 0 &&
                        (ne2 == 1 || (stride_x % VN == 0 && stride_y % VN == 0 && stride_dst % VN == 0)) &&
                        (ne3 == 1 || (stride_x % VN == 0 && stride_y % VN == 0 && stride_dst % VN == 0))) {
                    const int64_t n0 = p0 / VN, n1 = p1 / VN;
                    const int64_t nvec = std::max(n0, n1);
                    const dim3 vg(static_cast<unsigned int>(std::min<int64_t>((nvec + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE, 65535)),
                                  static_cast<unsigned int>(std::min<int64_t>(ne2, 65535)),
                                  static_cast<unsigned int>(std::min<int64_t>(ne3, 65535)));
                    if (census) {
                        static bool logged = false;
                        if (!logged) { logged = true; GGML_LOG_INFO("concat_cont vec: dim=1 elem=%zu\n", sizeof(T)); }
                    }
                    concat_cont_vec_dim1<T><<<vg, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst_d, n0, n1, ne2, ne3,
                                                                                      stride_x, stride_y, stride_dst);
                    return;
                }
            }
        }
    }

    if (dim == 0) {
        const ggml_cuda_kernel_launch_params launch_params(grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(concat_cont<T, 0>, launch_params, x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                stride_x, stride_y, stride_dst);
        return;
    }
    if (dim == 1) {
        concat_cont<T, 1><<<grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                                                     stride_x, stride_y, stride_dst);
        return;
    }
    concat_cont<T, 2><<<grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                                                 stride_x, stride_y, stride_dst);
}

// The routed-expert concat is a pure streaming transpose (each element read once, written once), so
// its global LOADS use non-temporal hints to stop it thrashing the L2/MALL the surrounding GEMM
// weight streams need.  LOADS ONLY: the dst stays cached for its immediate consumer, and a
// non-temporal store here measured +41 ms (session 13/14, gfx1151, pp8192).
template <typename T>
static __global__ void concat_transposed_src1_dim0(
        const char * src0, const char * src1, char * dst,
        int64_t ne00, int64_t ne10, int64_t ne11,
        uint64_t nb00, uint64_t nb01, uint64_t nb02,
        uint64_t nb10, uint64_t nb11, uint64_t nb12,
        uint64_t nb0, uint64_t nb1, uint64_t nb2) {
    constexpr int tile = 32;
    __shared__ T values[tile][tile + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t channel0 = blockIdx.x * tile;
    const int64_t token0 = blockIdx.y * tile;
    const int64_t i2 = blockIdx.z;

    ggml_cuda_pdl_sync();

    for (int j = 0; j < tile; j += blockDim.y) {
        const int64_t token = token0 + ty + j;
        const int64_t channel = channel0 + tx;
        if (token < ne10 && channel < ne11) {
            values[ty + j][tx] = GGML_CUDA_NT_LOAD(reinterpret_cast<const T *>(src1 + i2 * nb12 + channel * nb11 + token * nb10));
        }
    }
    __syncthreads();

    for (int j = 0; j < tile; j += blockDim.y) {
        const int64_t token = token0 + tx;
        const int64_t channel = channel0 + ty + j;
        if (token < ne10 && channel < ne11) {
            *reinterpret_cast<T *>(dst + i2 * nb2 + channel * nb1 + (ne00 + token) * nb0) = values[tx][ty + j];
        }
    }

    if (blockIdx.y == 0) {
        for (int j = 0; j < tile; j += blockDim.y) {
            const int64_t channel = channel0 + ty + j;
            if (channel < ne11) {
                for (int64_t state = tx; state < ne00; state += tile) {
                    *reinterpret_cast<T *>(dst + i2 * nb2 + channel * nb1 + state * nb0) =
                        GGML_CUDA_NT_LOAD(reinterpret_cast<const T *>(src0 + i2 * nb02 + channel * nb01 + state * nb00));
                }
            }
        }
    }
}

template <typename T, int dim>
static __device__ __forceinline__ void concat_non_cont_copy_elem(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3,
           int64_t   i0,
           int64_t   i1,
           int64_t   i2,
           int64_t   i3) {
    static_assert(dim >= 0 && dim <= 3, "dim must be in [0, 3]");

    bool is_src0 = false;
    if constexpr (dim == 0) {
        is_src0 = i0 < ne00;
    } else if constexpr (dim == 1) {
        is_src0 = i1 < ne01;
    } else if constexpr (dim == 2) {
        is_src0 = i2 < ne02;
    } else {
        is_src0 = i3 < ne03;
    }

    const T * x;
    if (is_src0) {
        x = (const T *) (src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
    } else {
        if constexpr (dim == 0) {
            x = (const T *) (src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
        } else if constexpr (dim == 1) {
            x = (const T *) (src1 + i3*nb13 + i2*nb12 + (i1 - ne01)*nb11 + i0*nb10);
        } else if constexpr (dim == 2) {
            x = (const T *) (src1 + i3*nb13 + (i2 - ne02)*nb12 + i1*nb11 + i0*nb10);
        } else {
            x = (const T *) (src1 + (i3 - ne03)*nb13 + i2*nb12 + i1*nb11 + i0*nb10);
        }
    }

    T * y = (T *) (dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);
    *y = *x;
}

// Flat 1D non-contiguous kernel for small dst->ne[0] (<= CUDA_CONCAT_BLOCK_SIZE / 2),
// avoiding mostly-idle thread blocks when rows are much shorter than the block size.
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont_flat(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
          uint32_t   total,
             uint3   ne0_fd,
             uint3   ne1_fd,
             uint3   ne2_fd,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    ggml_cuda_pdl_sync();
    for (uint32_t idx = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (uint32_t) blockDim.x * gridDim.x) {
        const uint2 dm0 = fast_div_modulo(idx,   ne0_fd);
        const uint2 dm1 = fast_div_modulo(dm0.x, ne1_fd);
        const uint2 dm2 = fast_div_modulo(dm1.x, ne2_fd);

        concat_non_cont_copy_elem<T, dim>(
            src0, src1, dst,
            ne00, ne01, ne02, ne03,
            nb00, nb01, nb02, nb03,
            nb10, nb11, nb12, nb13,
            nb0, nb1, nb2, nb3,
            dm0.y, dm1.y, dm2.y, dm2.x);
    }
}

// non-contiguous kernel (slow)
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
           int64_t /*ne10*/,
           int64_t /*ne11*/,
           int64_t /*ne12*/,
           int64_t /*ne13*/,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t /*ne1*/,
           int64_t   ne2,
           int64_t   ne3,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3,
               int   nsplit) {
    // gridDim.x == ne1*nsplit: nsplit blocks share a row (few rows: the verify-width conv tail), each taking every
    // nsplit-th 256-element slice of it
    const int64_t i1 = blockIdx.x / nsplit;
    const int64_t i0_start = (int64_t) (blockIdx.x % nsplit)*blockDim.x + threadIdx.x;
    const int64_t i0_step  = (int64_t) nsplit*blockDim.x;

    // gridDim.y and gridDim.z are capped at 65535, loop over the rest of ne2 and ne3
    for (int64_t i3 = blockIdx.z; i3 < ne3; i3 += gridDim.z) {
        for (int64_t i2 = blockIdx.y; i2 < ne2; i2 += gridDim.y) {
            for (int64_t i0 = i0_start; i0 < ne0; i0 += i0_step) {
                concat_non_cont_copy_elem<T, dim>(
                    src0, src1, dst,
                    ne00, ne01, ne02, ne03,
                    nb00, nb01, nb02, nb03,
                    nb10, nb11, nb12, nb13,
                    nb0, nb1, nb2, nb3,
                    i0, i1, i2, i3);
            }
        }
    }
}

template <typename T>
static void concat_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int dim, cudaStream_t stream) {
    // The tiled transpose is bounds-checked per token, so the speculative verify band (2..8 tokens of the
    // GDN conv input) takes it too: ~320 blocks instead of one mostly idle block per channel in
    // concat_non_cont (13 -> ~3 us per layer).  A pure copy, so bit-identical.  GGML_CUDA_CONCAT_VERIFY=0: off.
    static const bool concat_verify = [] { const char * e = getenv("GGML_CUDA_CONCAT_VERIFY"); return e == nullptr || atoi(e) != 0; }();
    const int64_t min_tokens = concat_verify ? 2 : 32;
    if (dim == 0 && src1->ne[0] >= min_tokens && src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[3] == 1 &&
            src0->nb[0] == sizeof(T) && src0->nb[1] == src0->ne[0] * sizeof(T) &&
            src1->nb[1] == sizeof(T) && src1->nb[0] == src1->ne[1] * sizeof(T) &&
            dst->nb[0] == sizeof(T) && dst->nb[1] == dst->ne[0] * sizeof(T) &&
            src0->ne[1] == src1->ne[1] && src0->ne[2] == src1->ne[2] && src1->ne[2] <= 65535 /* grid z */) {
        constexpr int tile = 32;
        const int tile_y = concat_transposed_tile_y(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
        const dim3 block_dims(tile, tile_y, 1);
        const dim3 block_nums((src1->ne[1] + tile - 1) / tile, (src1->ne[0] + tile - 1) / tile, src1->ne[2]);
        concat_transposed_src1_dim0<T><<<block_nums, block_dims, 0, stream>>>(
            (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
            src0->ne[0], src1->ne[0], src1->ne[1],
            src0->nb[0], src0->nb[1], src0->nb[2],
            src1->nb[0], src1->nb[1], src1->nb[2],
            dst->nb[0], dst->nb[1], dst->nb[2]);
        return;
    }

    if (dim != 3 && ggml_is_contiguous_to_3(src0) && ggml_is_contiguous_to_3(src1)) {
        concat_cont_cuda<T>(src0, src1, dst, dim, stream);
    } else if (dim == 3 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const size_t size0 = ggml_nbytes(src0);
        const size_t size1 = ggml_nbytes(src1);

        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream));
    } else {
        GGML_ASSERT(!ggml_is_quantized(src0->type));

        const int64_t total_elems = ggml_nelements(dst);
        const bool use_flat = dst->ne[0] <= CUDA_CONCAT_BLOCK_SIZE / 2
            && total_elems > 0
            && total_elems <= INT32_MAX;
        // fewer than 256 rows leave most CUs idle with one block per row (a [channels, 6] conv tail at the verify
        // width: 6 blocks, ~7 us): split each row over up to 256 / rows blocks.  A copy, so bit-identical.
        // GGML_CUDA_CONCAT_SPLIT=0: one block per row.
        static const bool split = [] { const char * e = getenv("GGML_CUDA_CONCAT_SPLIT"); return e == nullptr || atoi(e) != 0; }();
        const int64_t rows = dst->ne[1]*std::min<int64_t>(dst->ne[2], 65535)*std::min<int64_t>(dst->ne[3], 65535);
        const int nsplit = split && rows > 0 && rows < 256 && !use_flat ?
            (int) std::max<int64_t>(1, std::min<int64_t>((dst->ne[0] + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE, 256 / rows)) : 1;

        auto launch_kernel = [&](auto dim) {
            if (use_flat) {
                const uint3 ne0_fd = init_fastdiv_values((uint64_t) dst->ne[0]);
                const uint3 ne1_fd = init_fastdiv_values((uint64_t) dst->ne[1]);
                const uint3 ne2_fd = init_fastdiv_values((uint64_t) dst->ne[2]);
                const int flat_blocks = (int) std::min<int64_t>(
                    (total_elems + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE, 65535);
                concat_non_cont_flat<T, dim><<<flat_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    (uint32_t) total_elems, ne0_fd, ne1_fd, ne2_fd,
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            } else {
                dim3 grid_dim(dst->ne[1]*nsplit, std::min<int64_t>(dst->ne[2], 65535), std::min<int64_t>(dst->ne[3], 65535));
                concat_non_cont<T, dim><<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3], nsplit);
            }
        };
        switch (dim) {
            case 0:
                launch_kernel(std::integral_constant<int, 0>{});
                break;
            case 1:
                launch_kernel(std::integral_constant<int, 1>{});
                break;
            case 2:
                launch_kernel(std::integral_constant<int, 2>{});
                break;
            case 3:
                launch_kernel(std::integral_constant<int, 3>{});
                break;
            default:
                GGML_ABORT("Invalid dim: %d", dim);
        }
    }
}

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    cudaStream_t stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    GGML_ASSERT(src0->type == src1->type);
    GGML_ASSERT(dst->type  == src0->type);

    if (ggml_is_quantized(src0->type)) {
        if (dim == 3) {
            GGML_ASSERT(ggml_is_contiguous(src0));
            GGML_ASSERT(ggml_is_contiguous(src1));
        } else {
            GGML_ASSERT(ggml_is_contiguous_to_3(src0));
            GGML_ASSERT(ggml_is_contiguous_to_3(src1));
        }
        GGML_ASSERT(src0->ne[0] % ggml_blck_size(src0->type) == 0);
        GGML_ASSERT(src1->ne[0] % ggml_blck_size(src1->type) == 0);

        // if first 3 dimensions are contiguous and ne[0] is multiple of the block size we can concat both tensors as byte tensors
        concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
    } else {
        GGML_ASSERT(ggml_blck_size(src0->type) == 1);

        switch (ggml_type_size(src0->type)) {
            case 1:
                concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
                break;
            case 2:
                concat_cuda<uint16_t>(src0, src1, dst, dim, stream);
                break;
            case 4:
                concat_cuda<uint32_t>(src0, src1, dst, dim, stream);
                break;
            case 8:
                concat_cuda<uint64_t>(src0, src1, dst, dim, stream);
                break;
            default:
                GGML_ABORT("Unsupported type size: %zu", ggml_type_size(src0->type));
        }
    }
}

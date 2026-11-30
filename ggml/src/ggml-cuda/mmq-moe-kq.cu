#include "common-context.cuh"
// Routed-expert k-quant GEMM in int8: the Q4_K / Q5_K expert matrices of a MUL_MAT_ID batch, in place of the routed MMQ compact
// kernel (mul_mat_q_routed_compact, J = 32), with the same values: the arithmetic of load_tiles_q4_K / q5_K and
// vec_dot_q8_1_q8_1_mma (mmq-load-tiles.cuh, mmq-vec-dot.cuh), the same roundings in the same order, so the output is the same bit
// for bit.  What differs is the data movement: each wave reads its own weight rows straight into the WMMA A registers (no LDS for
// the weights or their scales; the scales go from lane to lane by DPP), a workgroup covers 256 rows for the same 32 tokens, and a
// lane writes its 8 consecutive rows of a token with two 16-byte stores.  Q6_K declines (see ggml_cuda_moe_kq_launch).
// See mmq-moe-kq.cuh for the switches.
//
// The whole TU is AMD-only: it uses clang/HIP device builtins (`__builtin_amdgcn_mov_dpp`), `half2` and the gfx12 WMMA path.  A
// CUDA (nvcc) pass of a hybrid tree compiles this backend too, so the host API is a stub outside GGML_USE_HIP and every
// routed-expert launch keeps the MMQ kernel (AGENTS.md scope policy / INVARIANTS.md 261208.015).

#include "mmq-moe-kq.cuh"

#include <cstdlib>

#if defined(GGML_USE_HIP)

#include "mmq.cuh"

using namespace ggml_cuda_mma;

// The switch, evaluated once per process: 0 off (nothing taken), 1 on, 2 check (MMQ runs, then this kernel into a NaN-filled copy
// of dst and the values that differ are counted).  Which DEVICE is asked is decided per launch, where the device's cc is known
// (`GGML_CUDA_CC_IS_RDNA4`), so this answers for the build and the environment only -- several devices included.
int ggml_cuda_moe_kq_mode() {
    static const int mode = [] {
        const char * d = getenv("GGML_CUDA_DISABLE_MOE_KQ_GEMM");
        if (d != nullptr && atoi(d) != 0) {
            return 0;
        }
        const char * c = getenv("GGML_CUDA_MOE_KQ_GEMM_CHECK");
        if (c != nullptr && atoi(c) != 0) {
            return 2;
        }
        return 1;
    }();
    return mode;
}

// The sub-block scale pairs of one Q4_K block for sub-blocks 4*ksc .. 4*ksc + 3, from its first 16 bytes (dm, scales[12]):
// load_tiles_q4_K's values (unpack_scales_q45_K for ksc and ksc + 2, half2(d, -dmin) * half2(sc, m) in half), written
// without taking the address of a local, so nothing lands in scratch.
static __device__ __forceinline__ void mkq_q4k_scales(const int4 h, const int ksc, half2 out[4]) {
    const int s0 = h.y, s1 = h.z, s2 = h.w;
    const int sc32 = ksc ? ((s2 & 0x0F0F0F0F) | ((s0 >> 2) & 0x30303030))        : (s0 & 0x3F3F3F3F);
    const int  m32 = ksc ? (((s2 >> 4) & 0x0F0F0F0F) | ((s1 >> 2) & 0x30303030)) : (s1 & 0x3F3F3F3F);
    const half2 dm = __builtin_bit_cast(half2, h.x) * make_half2(1.0f, -1.0f);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        out[l] = dm*make_half2(uint8_t((sc32 >> (8*l)) & 0xFF), uint8_t((m32 >> (8*l)) & 0xFF));
    }
}

// The activation int4s are moved as a native vector: an int4 (HIP_vector_type) copy became a memcpy global -> private -> LDS
// that SROA left in scratch.
typedef int mkq_v4i __attribute__((ext_vector_type(4)));

// DPP row_share:src (every lane of a 16-lane row gets lane src of that row); src folds to a constant once the loops unroll
static __device__ __forceinline__ int mkq_row_share(const int v, const int src) {
    switch (src) {
#define MKQ_RS(N) case N: return __builtin_amdgcn_mov_dpp(v, 0x150 + N, 0xF, 0xF, true);
        MKQ_RS(0) MKQ_RS(1) MKQ_RS(2)  MKQ_RS(3)  MKQ_RS(4)  MKQ_RS(5)  MKQ_RS(6)  MKQ_RS(7)
        MKQ_RS(8) MKQ_RS(9) MKQ_RS(10) MKQ_RS(11) MKQ_RS(12) MKQ_RS(13) MKQ_RS(14) MKQ_RS(15)
#undef MKQ_RS
        default: return v;
    }
}

// Q4_K / Q5_K.  The C tile gives lane 16h + m rows 8h + l (l = 0..7); DPP row_share:N hands every lane of a 16-lane row the value
// of lane N of that row.  So lane 16h + m holds the sub-block scale pairs of row 8h + (m % 8), sub-blocks 4*(m / 8) .. + 3, and the
// pair of row 8h + l, sub-block s is row_share:(l + 8*(s/4)) of register s % 4.  The activations' (d, s) come as one int4 per
// (128-value half, column).  Per 32 values: sum += dA.x*dB.x*C, sum += dA.y*dB.y, as vec_dot_q8_1_q8_1_mma.
template <int NW, int NT, int QT>
__launch_bounds__(NW*32, 1)
static __global__ void mkq_moe_q45k_kernel(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const uint32_t * __restrict__ descriptors, const int max_descriptors,
        float * __restrict__ dst, const int nrows_x, const int stride_row_x, const int64_t stride_channel_x,
        const int ncols_y, const int stride_col_dst, const int nkb, const moe_cache_l1_src l1) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int J  = 32;
    constexpr int I  = NW*NT*16;
    constexpr int SZ = sizeof(block_q8_1_mmq) / sizeof(int);   // 36 = MMQ_TILE_Y_K
    static_assert(SZ == MMQ_TILE_Y_K, "block_q8_1_mmq");
    constexpr int YT  = 2*J*SZ;
    constexpr int YT4 = YT/4;
    constexpr int NY  = (YT4 + NW*32 - 1) / (NW*32);

    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  8, int, input_layout>        tile_A;
    typedef tile<16,  8, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;
    static_assert(tile_C::ne == 8, "C tile: 8 rows per lane");
    // QT 0: Q4_K (144 bytes: dm, scales[12], qs[128]); 1: Q5_K (176 bytes: dm, scales[12], qh[32], qs[128]).  Same header, same
    // sub-block scale pairs, same vec_dot (vec_dot_q8_1_q8_1_mma); Q5_K's values get their 5th bit from qh (load_tiles_q5_K).
    constexpr int BS     = QT ? int(sizeof(block_q5_K)) : int(sizeof(block_q4_K));
    constexpr int QS_OFF = QT ? 48 : 16;
    static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q5_K) == 176, "block sizes");

    __shared__ int    ids_sh[J];
    __shared__ mkq_v4i ytile4[2][YT4];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int * yb = y + (col_low + jt*J)*SZ;
        const int row0 = it*I + wave*NT*16;
        const int32_t l1_slot = l1.prs != nullptr ? l1.prs[zt] : -1;
        const char * x_exp = (l1_slot >= 0 && l1_slot < l1.slots)
            ? (l1.arena + (size_t) l1_slot * l1.stride)
            : (x + (size_t) zt * (size_t) stride_channel_x * (size_t) BS);
        const char * xrow[NT];   // qs (and qh): row lane % 16
        const char * srow[NT];   // scales: row 8*(lane/16) + lane % 8
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row  = min(row0 + n*16 + lane % 16, nrows_x - 1);
            const int rows = min(row0 + n*16 + 8*(lane / 16) + lane % 8, nrows_x - 1);
            xrow[n] = x_exp + int64_t(row)*stride_row_x*BS;
            srow[n] = x_exp + int64_t(rows)*stride_row_x*BS;
        }
        const int ksc = (lane % 16) / 8;

        mkq_v4i yr[NY];
        int4 qn[NT][4];
        int4 hn[NT];
        int4 qhn[NT];   // Q5_K: qh ints 4*(lane/16) + 0..3 (bit s of byte l is the 5th bit of sub-block s)
        auto fetch = [&](const int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int r = 0; r < NY; ++r) {
                const int l = min(tid + r*NW*32, YT4 - 1);
                const int h = l / (YT4/2);
                yr[r] = ((const mkq_v4i *) (yb + ncols_y*(2*kb + h)*SZ))[l - h*(YT4/2)];
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int4 * qs4 = (const int4 *) (xrow[n] + int64_t(kb)*BS + QS_OFF);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    qn[n][p] = qs4[2*p + lane / 16];
                }
                if (QT) {
                    qhn[n] = ((const int4 *) (xrow[n] + int64_t(kb)*BS + 16))[lane / 16];
                }
                hn[n] = *(const int4 *) (srow[n] + int64_t(kb)*BS);
            }
        };

        float sum[2*NT*tile_C::ne] = {0.0f};

        fetch(0);
        for (int kb = 0; kb < nkb; ++kb) {
            const int buf = kb & 1;
#pragma unroll
            for (int r = 0; r < NY; ++r) {
                const int l = tid + r*NW*32;
                if (l < YT4) {
                    ytile4[buf][l] = yr[r];
                }
            }
            int qc[NT][4][4];
            int qh[NT][4];
            int sreg[NT][4];   // half2 scale pairs of row 8*(lane/16) + lane % 8, sub-blocks 4*ksc + 0..3
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    qc[n][p][0] = qn[n][p].x; qc[n][p][1] = qn[n][p].y; qc[n][p][2] = qn[n][p].z; qc[n][p][3] = qn[n][p].w;
                }
                qh[n][0] = qhn[n].x; qh[n][1] = qhn[n].y; qh[n][2] = qhn[n].z; qh[n][3] = qhn[n].w;
                half2 sdm[4];
                mkq_q4k_scales(hn[n], ksc, sdm);
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sreg[n][l] = __builtin_bit_cast(int, sdm[l]);
                }
            }
            __syncthreads();
            if (kb + 1 < nkb) {   // in flight while this block is computed
                fetch(kb + 1);
            }
            const int * ytile = (const int *) ytile4[buf];
            const int * y_qs  = ytile + 4;
            // (d, s) of this lane's column, per 128-value half and 16-column tile: 4 half2 (sub-blocks 4*hh + 0..3)
            int4 yds[2][J/16];
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
                for (int t = 0; t < J/16; ++t) {
                    yds[hh][t] = *(const int4 *) (ytile + hh*J*SZ + (16*t + tile_C::get_j(0))*MMQ_TILE_Y_K);
                }
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int hh  = s / 4;
                const int k01 = (s % 4) * QI8_1;

                tile_A A[NT];
                float2 dmA[NT][tile_C::ne];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
#pragma unroll
                    for (int l = 0; l < tile_A::ne; ++l) {
                        A[n].x[l] = (qc[n][s / 2][l] >> (4*(s % 2))) & 0x0F0F0F0F;
                        if (QT) {
                            A[n].x[l] |= ((qh[n][l] >> s) << 4) & 0x10101010;
                        }
                    }
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const int v = mkq_row_share(sreg[n][s % 4], l + 8*(s / 4));
                        dmA[n][l] = __half22float2(__builtin_bit_cast(half2, v));
                    }
                }

#pragma unroll
                for (int j0 = 0; j0 < J; j0 += tile_C::J) {
                    tile_B B;
                    load_ldmatrix(B, y_qs + hh*J*SZ + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

                    const int4 d4 = yds[hh][j0/16];
                    const int  dv = (s % 4) == 0 ? d4.x : (s % 4) == 1 ? d4.y : (s % 4) == 2 ? d4.z : d4.w;
                    const float2 dsB = __half22float2(__builtin_bit_cast(half2, dv));

#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        tile_C C;
                        mma(C, A[n], B);

#pragma unroll
                        for (int l = 0; l < tile_C::ne; ++l) {
                            const float cf = float(C.x[l]);
                            sum[(j0/tile_C::J*NT + n)*tile_C::ne + l] += dmA[n][l].x*dsB.x*cf;
                            sum[(j0/tile_C::J*NT + n)*tile_C::ne + l] += dmA[n][l].y*dsB.y;
                        }
                    }
                }
            }
        }

        // write-back: a lane holds rows 8h + 0..7 of one column (token), i.e. 8 consecutive floats of one dst row: two 16-byte
        // stores when they are all in range and aligned, else one by one
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += tile_C::J) {
            const int j = j0 + tile_C::get_j(0);
            if (jt*J + j >= col_diff) {
                continue;
            }
            float * drow = dst + int64_t(ids_sh[j])*stride_col_dst;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int i0 = row0 + n*16 + tile_C::get_i(0);
                const float * sv = sum + (j0/tile_C::J*NT + n)*tile_C::ne;
                if (i0 + tile_C::ne <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0], sv[1], sv[2], sv[3]);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4], sv[5], sv[6], sv[7]);
                } else {
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const int i = row0 + n*16 + tile_C::get_i(l);
                        if (i < nrows_x) {
                            drow[i] = sv[l];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x, stride_row_x, stride_channel_x,
                     ncols_y, stride_col_dst, nkb, l1);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
}

// workgroup shape measured on gfx1201 (A3B gate / up 2048 -> 512, down 512 -> 2048): Q4_K / Q5_K 8 waves x 32 rows.
template <int NW, int NT, int QT>
static void mkq_moe_q45k_launch(const ggml_cuda_moe_kq_args & a, cudaStream_t stream) {
    constexpr int I = NW*NT*16;
    const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
    const dim3 block(32, NW, 1);
    mkq_moe_q45k_kernel<NW, NT, QT><<<grid, block, 0, stream>>>(a.x, a.y, a.ids_dst, a.expert_bounds, a.descriptors, a.max_descriptors,
        a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.ncols_y, a.stride_col_dst, a.nkb, a.l1);
}

// Q6_K is NOT handled here: a Q6_K variant of this kernel (16 waves x 16 rows, and 8 x 2 as well) measured 2.27-2.37x SLOWER
// than MMQ's compact routed kernel on every launch it took (2.76 ms against 1.16 ms on Qwen4-35B-A3B Q4_K_XL, 2.85 against
// 1.26 on Qwen3.6 Q4_K_M, `rocprofv3 --kernel-trace`), it spills (Scratch 492 B, VGPR at the cap) and Qwen4 mixes enough Q6_K
// expert tensors that it turned this kernel's net prefill effect negative there; `ggml_cuda_moe_kq_launch` therefore declines
// Q6_K and MMQ keeps it (the delivery's own measurement, WORKLOG.md r480).  The f16 kernel (mmq-moe-kq-f16.cu) does handle it.
bool ggml_cuda_moe_kq_launch(const ggml_cuda_moe_kq_args & a, cudaStream_t stream) {
    switch (a.qtype) {
        case 0: mkq_moe_q45k_launch<8, 2, 0>(a, stream); return true;
        case 1: mkq_moe_q45k_launch<8, 2, 1>(a, stream); return true;
        default: return false;
    }
}

// the dst columns the routed kernels write: ids_dst[expert_bounds[0] .. expert_bounds[n_experts]); a slot without an expert
// (a negative id) has no column there, and neither kernel writes it
static __global__ void mkq_moe_mark_cols(const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const int n_experts, const int64_t ncols, unsigned char * __restrict__ written) {
    const int64_t j = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const int64_t n = int64_t(expert_bounds[n_experts]) - expert_bounds[0];
    if (j >= n) {
        return;
    }
    const int64_t col = ids_dst[expert_bounds[0] + j];
    if (col >= 0 && col < ncols) {
        written[col] = 1;
    }
}

// out[0]: written values that differ bit for bit, out[1]: the largest |diff| (as bits), out[2]: values of columns no expert writes
static __global__ void mkq_moe_compare(const float * __restrict__ a, const float * __restrict__ b, const int64_t n,
        const int stride_col, const unsigned char * __restrict__ written, unsigned long long * __restrict__ out) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    if (!written[i / stride_col]) {
        atomicAdd(&out[2], 1ull);
        return;
    }
    if (__float_as_uint(a[i]) != __float_as_uint(b[i])) {
        atomicAdd(&out[0], 1ull);
        atomicMax(&out[1], (unsigned long long) __float_as_uint(fabsf(a[i] - b[i])));
    }
}

void ggml_cuda_moe_kq_check(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_kq_args & a, cudaStream_t stream) {
    static int calls = 0;
    const int64_t ncols = a.n_dst / a.stride_col_dst;
    ggml_cuda_pool_alloc<float> tmp(ctx.pool(), a.n_dst);
    ggml_cuda_pool_alloc<unsigned char> written(ctx.pool(), ncols);
    ggml_cuda_pool_alloc<unsigned long long> res(ctx.pool(), 3);
    // NaN everywhere first: a value this kernel does not write, in a column an expert writes, counts as a difference too
    CUDA_CHECK(cudaMemsetAsync(tmp.get(), 0xFF, a.n_dst*sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(written.get(), 0, ncols, stream));
    mkq_moe_mark_cols<<<(ncols + 255) / 256, 256, 0, stream>>>(a.ids_dst, a.expert_bounds, a.n_experts, ncols, written.get());
    ggml_cuda_moe_kq_args b = a;
    b.dst = tmp.get();
    ggml_cuda_moe_kq_launch(b, stream);
    CUDA_CHECK(cudaMemsetAsync(res.get(), 0, 3*sizeof(unsigned long long), stream));
    mkq_moe_compare<<<(a.n_dst + 255) / 256, 256, 0, stream>>>(a.dst, tmp.get(), a.n_dst, a.stride_col_dst, written.get(), res.get());
    unsigned long long h[3];
    CUDA_CHECK(cudaMemcpyAsync(h, res.get(), sizeof(h), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float maxdiff;
    const uint32_t mb = (uint32_t) h[1];
    memcpy(&maxdiff, &mb, sizeof(maxdiff));
    ++calls;
    if (calls <= 8 || h[0] != 0 || calls % 200 == 0) {
        GGML_LOG_WARN("MOE_KQ_GEMM_CHECK: call %d, type %s, rows %d, nkb %d: %llu of %lld values differ bit for bit, max |diff| %g "
                      "(%llu values in slots without an expert, written by neither kernel, not compared)\n",
                      calls, a.qtype == 1 ? "q5_K" : "q4_K", a.nrows_x, a.nkb, h[0],
                      (long long) (a.n_dst - (int64_t) h[2]), (double) maxdiff, h[2]);
    }
}

#else // !defined(GGML_USE_HIP)

// A CUDA/nvcc pass of a hybrid tree (or any non-HIP backend) reaches none of the above: the kernel is AMD-only, so the host API
// declines and every routed-expert MMQ launch keeps the routed compact kernel.  Nothing here changes a value.
int ggml_cuda_moe_kq_mode() {
    return 0;
}

bool ggml_cuda_moe_kq_launch(const ggml_cuda_moe_kq_args & a, cudaStream_t stream) {
    GGML_UNUSED_VARS(a, stream);
    return false;
}

void ggml_cuda_moe_kq_check(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_kq_args & a, cudaStream_t stream) {
    GGML_UNUSED_VARS(ctx, a, stream);
}

#endif // defined(GGML_USE_HIP)

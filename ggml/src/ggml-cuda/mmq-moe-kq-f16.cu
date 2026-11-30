// Routed-expert k-quant GEMM in f16: the Q4_K / Q5_K / Q6_K expert matrices of a MUL_MAT_ID batch on RDNA4 in place of the
// q8_1 quantize and the routed MMQ kernel.  Each wave reads its own weight rows straight into registers and dequantizes them to
// f16 there: a Q4_K / Q5_K value is put in the mantissa of the half 1024 + q (0x6400 | q) and w = (q) * (d*sc) + (-dmin*m) in one
// packed half fma, with the scale pair in half as load_tiles_q4_K computes it; a Q6_K value is (q - 32) * (d*sc) in half.  The
// activations are the f32 rows of src1, rounded once to f16 when they are staged in LDS (gate / up, where src1 is one row per
// token, through a small f16 pre-pass instead).  f16 WMMA accumulates in f32 over the whole row: no per-sub-block scaling of
// integer dot products.  K is permuted the same way in A and B (each lane takes 8 consecutive values).  A workgroup covers 256
// rows for the 32 tokens of one (expert, tile) descriptor; a lane writes its 8 consecutive rows of a token with two 16-byte
// stores.  See mmq-moe-kq-f16.cuh for the switch.

#include "mmq-moe-kq-f16.cuh"

#include <cstdlib>

// The whole TU is AMD-only: clang/HIP device builtins (`__builtin_amdgcn_perm`), `_Float16`, `half2`/`make_half2` and the gfx12 WMMA
// path.  A CUDA (nvcc) pass of a hybrid tree compiles this backend too, so the host API is a stub outside GGML_USE_HIP and nothing
// takes a routed-expert launch (AGENTS.md scope policy / INVARIANTS.md 261208.015).

#if defined(GGML_USE_HIP)

#include "mmq.cuh"

// ON by default since r494 (the maintainer's decision, 2026-12-12): r486's occupancy work (single-buffered ytile, the has_t1
// skip, the fused gate+up+SwiGLU) makes this kernel the fastest routed-expert path on gfx1201, and its product is closer to f32
// than the int8 MMQ one it replaces (measured PPL 6.4835 vs 6.5028 on Qwen4-35B-A3B Q4_K_M, wikitext; DIAGNOSTIC.md §53).
// `GGML_CUDA_MOE_KQ_F16=0` is the kill switch and the A/B arm: it restores the q8_1 quantize + routed MMQ chain exactly.
int ggml_cuda_moe_kq_f16_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_MOE_KQ_F16");
        return e == nullptr || atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

bool ggml_cuda_moe_kq_f16_glu_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE_KQ_F16_GLU");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

typedef int      mkqf_v4i __attribute__((ext_vector_type(4)));
typedef _Float16 mkqf_h2  __attribute__((ext_vector_type(2)));
typedef _Float16 mkqf_h8  __attribute__((ext_vector_type(8)));
typedef float    mkqf_f8  __attribute__((ext_vector_type(8)));

// The sub-block scale pairs of one Q4_K / Q5_K block for sub-blocks 4*ksc .. 4*ksc + 3, from its first 16 bytes (dm, scales[12]):
// load_tiles_q4_K's values (unpack_scales_q45_K for ksc and ksc + 2, half2(d, -dmin) * half2(sc, m) in half), written without
// taking the address of a local, so nothing lands in scratch.
static __device__ __forceinline__ void mkqf_q4k_scales(const int4 h, const int ksc, half2 out[4]) {
    const int s0 = h.y, s1 = h.z, s2 = h.w;
    const int sc32 = ksc ? ((s2 & 0x0F0F0F0F) | ((s0 >> 2) & 0x30303030))        : (s0 & 0x3F3F3F3F);
    const int  m32 = ksc ? (((s2 >> 4) & 0x0F0F0F0F) | ((s1 >> 2) & 0x30303030)) : (s1 & 0x3F3F3F3F);
    const half2 dm = __builtin_bit_cast(half2, h.x) * make_half2(1.0f, -1.0f);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        out[l] = dm*make_half2(uint8_t((sc32 >> (8*l)) & 0xFF), uint8_t((m32 >> (8*l)) & 0xFF));
    }
}

// bytes b, b + 1 of w (values 0..63) as the halves 1024 + v (0x6400 | v), minus 1024: exact
static __device__ __forceinline__ mkqf_h2 mkqf_byte_pair_h2(const unsigned int w, const int b) {
    const unsigned int t = __builtin_amdgcn_perm(0x64646464u, w, b == 0 ? 0x04010400u : 0x04030402u);   // [b, 0x64, b+1, 0x64]
    return __builtin_bit_cast(mkqf_h2, t) - (mkqf_h2) {(_Float16) 1024.0f, (_Float16) 1024.0f};
}

// QT 0 Q4_K, 1 Q5_K, 2 Q6_K.  ASRC 1: f16 rows yh[row*K], row = ids_dst[column] / ydiv; 2: f32 rows of src1 read directly and
// rounded to f16 when staged (row (token, slot) of ids_dst: token = e / ydiv, slot = (e % ydiv) % yne11).
template <int NW, int NT, int QT, int ASRC>
__launch_bounds__(NW*32, 2)
static __global__ void mkqf_moe_kernel(
        const char * __restrict__ x, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst, const int nrows_x,
        const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst, const int nkb,
        const _Float16 * __restrict__ yh, const int ydiv, const float * __restrict__ yf32, const int64_t ys11, const int64_t ys12,
        const int yne11) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int I   = NW*NT*16;
    constexpr int J   = 32;
    constexpr int KS  = 256 + 8;                                // halves per column in LDS (16 bytes of padding)
    constexpr int NU  = 2*J*8;                                  // staging units: (column, 16 values)
    constexpr int UPT = (NU + NW*32 - 1) / (NW*32);
    // Q6_K: ql[128], qh[64], scales[16], d: 210 bytes, 2-byte aligned
    constexpr int BS     = QT == 2 ? int(sizeof(block_q6_K)) : QT ? int(sizeof(block_q5_K)) : int(sizeof(block_q4_K));
    constexpr int QS_OFF = QT ? 48 : 16;

    __shared__ int ids_sh[J];
    // Single-buffered ytile keeps LDS at 16.9 KiB (<= 32 KiB) so RDNA4 runs 2-3 WGs/CU instead of 1 WG/CU.
    __shared__ __attribute__((aligned(16))) _Float16 ytile[J][KS];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int h    = lane / 16;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        const bool has_t1  = jt*J + 16 < col_diff;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int row0 = it*I + wave*NT*16;
        const char * xrow[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = min(row0 + n*16 + lane % 16, nrows_x - 1);
            xrow[n] = x + (zt*stride_channel_x + int64_t(row)*stride_row_x)*BS;
        }

        mkqf_v4i yv[UPT][2];                // ASRC 1: 16 halves of one column
        float4 yf[UPT][4];                 // ASRC 2: 16 floats of one column
        const _Float16 * yrow[UPT];
        const float    * yrowf[UPT];
        {
            const int K = nkb*256;
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = min(tid + u*NW*32, NU - 1);
                const int c = min(jt*J + unit / 16, col_diff - 1);   // columns past the expert's end read its last one (not stored)
                const int e = ids_dst[col_low + c];
                if (ASRC == 1) {
                    yrow[u] = yh + int64_t(e / ydiv)*K + 16*(unit % 16);
                } else {
                    yrowf[u] = yf32 + int64_t(e / ydiv)*ys12 + int64_t((e % ydiv) % yne11)*ys11 + 16*(unit % 16);
                }
            }
        }
        int4 qn[NT][4];       // Q4_K / Q5_K: qs; Q6_K: ql, [half][g % 2]
        int4 hn[NT];          // Q4_K / Q5_K: dm and scales; Q6_K: the 16 int8 scales
        int4 qhn[NT];         // Q5_K: qh; Q6_K: qh of half 0
        int4 qh6[NT];         // Q6_K: qh of half 1
        unsigned short d6[NT];
        auto fetch = [&](const int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                if (ASRC == 1) {
                    yv[u][0] = ((const mkqf_v4i *) (yrow[u] + kb*256))[0];
                    yv[u][1] = ((const mkqf_v4i *) (yrow[u] + kb*256))[1];
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        yf[u][q] = ((const float4 *) (yrowf[u] + kb*256))[q];
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const char * b = xrow[n] + int64_t(kb)*BS;
                if (QT == 2) {
                    // this lane's 16 positions l = 16h .. 16h + 15 of each 32-value group: ql bytes 64*half + 32*(g%2) + l,
                    // qh bytes 128 + 32*half + l (unaligned 16-byte loads)
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                        for (int a = 0; a < 2; ++a) {
                            __builtin_memcpy(&qn[n][2*nn + a], __builtin_assume_aligned(b + 64*nn + 32*a + 16*h, 2), 16);
                        }
                    }
                    __builtin_memcpy(&qhn[n], __builtin_assume_aligned(b + 128 + 16*h, 2), 16);
                    __builtin_memcpy(&qh6[n], __builtin_assume_aligned(b + 160 + 16*h, 2), 16);
                    __builtin_memcpy(&hn[n],  __builtin_assume_aligned(b + 192, 2), 16);
                    __builtin_memcpy(&d6[n],  __builtin_assume_aligned(b + 208, 2), 2);
                    continue;
                }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    qn[n][p] = ((const int4 *) (b + QS_OFF))[2*p + h];
                }
                if (QT) {
                    qhn[n] = ((const int4 *) (b + 16))[h];
                }
                hn[n] = *(const int4 *) b;
            }
        };

        mkqf_f8 acc[2][NT];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        fetch(0);
        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                if (ASRC == 1 && unit < NU) {
                    mkqf_v4i * dstp = (mkqf_v4i *) &ytile[unit / 16][16*(unit % 16)];
                    dstp[0] = yv[u][0];
                    dstp[1] = yv[u][1];
                } else if (ASRC == 2 && unit < NU) {
                    mkqf_h8 * dstp = (mkqf_h8 *) &ytile[unit / 16][16*(unit % 16)];
                    const float4 f0 = yf[u][0], f1 = yf[u][1], f2 = yf[u][2], f3 = yf[u][3];
                    dstp[0] = (mkqf_h8) {(_Float16) f0.x, (_Float16) f0.y, (_Float16) f0.z, (_Float16) f0.w,
                                        (_Float16) f1.x, (_Float16) f1.y, (_Float16) f1.z, (_Float16) f1.w};
                    dstp[1] = (mkqf_h8) {(_Float16) f2.x, (_Float16) f2.y, (_Float16) f2.z, (_Float16) f2.w,
                                        (_Float16) f3.x, (_Float16) f3.y, (_Float16) f3.z, (_Float16) f3.w};
                }
            }
            int qc[NT][4][4];
            int qh[NT][4];
            int qhb[NT][4];        // Q6_K: qh of half 1
            half2 sd[NT][8];
            _Float16 s6[NT][8];    // Q6_K: half(d)*half(sc) of the 8 scales this lane's positions use (16-value groups 8*half + 2g + h)
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    qc[n][p][0] = qn[n][p].x; qc[n][p][1] = qn[n][p].y; qc[n][p][2] = qn[n][p].z; qc[n][p][3] = qn[n][p].w;
                }
                qh[n][0] = qhn[n].x; qh[n][1] = qhn[n].y; qh[n][2] = qhn[n].z; qh[n][3] = qhn[n].w;
                if (QT == 2) {
                    qhb[n][0] = qh6[n].x; qhb[n][1] = qh6[n].y; qhb[n][2] = qh6[n].z; qhb[n][3] = qh6[n].w;
                    const _Float16 dh = __builtin_bit_cast(_Float16, d6[n]);
                    const int sw[4] = {hn[n].x, hn[n].y, hn[n].z, hn[n].w};
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int si = 8*(t / 4) + 2*(t % 4) + h;      // t = 4*half + g
                        s6[n][t] = dh * (_Float16) int8_t((sw[si / 4] >> (8*(si % 4))) & 0xFF);
                    }
                    continue;
                }
                mkqf_q4k_scales(hn[n], 0, &sd[n][0]);
                mkqf_q4k_scales(hn[n], 1, &sd[n][4]);
            }
            __syncthreads();
            if (kb + 1 < nkb) {
                fetch(kb + 1);
            }

            if constexpr (QT == 2) {
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
#pragma unroll
                        for (int k2 = 0; k2 < 2; ++k2) {
                            mkqf_h8 A[NT];
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                const int * ql = qc[n][2*nn + g % 2];
                                const int * qq = nn ? qhb[n] : qh[n];
                                const unsigned int w0 = (((unsigned int) ql[2*k2 + 0] >> (4*(g / 2))) & 0x0F0F0F0Fu) |
                                                        ((((unsigned int) qq[2*k2 + 0] >> (2*g)) & 0x03030303u) << 4);
                                const unsigned int w1 = (((unsigned int) ql[2*k2 + 1] >> (4*(g / 2))) & 0x0F0F0F0Fu) |
                                                        ((((unsigned int) qq[2*k2 + 1] >> (2*g)) & 0x03030303u) << 4);
                                const _Float16 sv = s6[n][4*nn + g];
                                const mkqf_h2 sc2 = {sv, sv};
                                const mkqf_h2 m32 = {(_Float16) 32.0f, (_Float16) 32.0f};
                                const mkqf_h2 a0 = (mkqf_byte_pair_h2(w0, 0) - m32) * sc2;   // (v - 32) exact, one rounding
                                const mkqf_h2 a1 = (mkqf_byte_pair_h2(w0, 2) - m32) * sc2;
                                const mkqf_h2 a2 = (mkqf_byte_pair_h2(w1, 0) - m32) * sc2;
                                const mkqf_h2 a3 = (mkqf_byte_pair_h2(w1, 2) - m32) * sc2;
                                A[n] = (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
                            }
                            const int koff = 128*nn + 32*g + 16*h + 8*k2;
                            {
                                const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                                }
                            }
                            if (has_t1) {
                                const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                                }
                            }
                        }
                    }
                }
                continue;
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int s = 2*p + hi;
#pragma unroll
                    for (int k2 = 0; k2 < 2; ++k2) {
                        mkqf_h8 A[NT];
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            unsigned int w0 = ((unsigned int) qc[n][p][2*k2 + 0] >> (4*hi)) & 0x0F0F0F0Fu;
                            unsigned int w1 = ((unsigned int) qc[n][p][2*k2 + 1] >> (4*hi)) & 0x0F0F0F0Fu;
                            if (QT) {
                                w0 |= (((unsigned int) qh[n][2*k2 + 0] >> s) << 4) & 0x10101010u;
                                w1 |= (((unsigned int) qh[n][2*k2 + 1] >> s) << 4) & 0x10101010u;
                            }
                            const _Float16 dx = __builtin_bit_cast(mkqf_h2, sd[n][s]).x;
                            const _Float16 dy = __builtin_bit_cast(mkqf_h2, sd[n][s]).y;
                            const mkqf_h2 sx = {dx, dx};
                            const mkqf_h2 sy = {dy, dy};
                            const mkqf_h2 a0 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w0, 0), sx, sy);
                            const mkqf_h2 a1 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w0, 2), sx, sy);
                            const mkqf_h2 a2 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w1, 0), sx, sy);
                            const mkqf_h2 a3 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w1, 2), sx, sy);
                            A[n] = (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
                        }
                        const int koff = 64*p + 32*hi + 16*h + 8*k2;
                        {
                            const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                            }
                        }
                        if (has_t1) {
                            const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                            }
                        }
                    }
                }
            }
        }

        // write-back: lane holds rows 8h + 0..7 of column (token) lane % 16 of each 16-column tile
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int j = 16*t + lane % 16;
            if (jt*J + j >= col_diff) {
                continue;
            }
            float * drow = dst + int64_t(ids_sh[j])*stride_col_dst;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int i0 = row0 + n*16 + 8*h;
                const mkqf_f8 sv = acc[t][n];
                if (i0 + 8 <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0], sv[1], sv[2], sv[3]);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4], sv[5], sv[6], sv[7]);
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if (i0 + l < nrows_x) {
                            drow[i0 + l] = sv[l];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, ids_dst, expert_bounds, descriptors, max_descriptors, dst, nrows_x, stride_row_x, stride_channel_x,
                     stride_col_dst, nkb, yh, ydiv, yf32, ys11, ys12, yne11);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
}

// Fused gate + up + SwiGLU routed-expert GEMM in f16: reads yh into ytile ONCE per K-block and overlaps
// gate/up weight loads against each other's WMMA loops, applying silu(gate) * up in registers at write-back.
template <int NW, int NT, int QT>
__launch_bounds__(NW*32, 2)
static __global__ void mkqf_moe_glu_kernel(
        const char * __restrict__ x_gate, const char * __restrict__ x_up,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const uint32_t * __restrict__ descriptors, const int max_descriptors, float * __restrict__ dst_glu,
        const int nrows_x, const int stride_row_x, const int64_t stride_channel_x, const int stride_col_dst,
        const int nkb, const _Float16 * __restrict__ yh, const int ydiv) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    constexpr int I   = NW*NT*16;
    constexpr int J   = 32;
    constexpr int KS  = 256 + 8;
    constexpr int NU  = 2*J*8;
    constexpr int UPT = (NU + NW*32 - 1) / (NW*32);
    constexpr int BS     = QT == 2 ? int(sizeof(block_q6_K)) : QT ? int(sizeof(block_q5_K)) : int(sizeof(block_q4_K));
    constexpr int QS_OFF = QT ? 48 : 16;

    __shared__ int ids_sh[J];
    __shared__ __attribute__((aligned(16))) _Float16 ytile[J][KS];

    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int tid  = wave*32 + lane;
    const int it   = blockIdx.x;
    const int h    = lane / 16;

    for (int di = blockIdx.y; di < max_descriptors; di += gridDim.y) {
        const uint32_t desc = descriptors[di];
        if (desc == UINT32_MAX) {
            return;
        }
        const int zt = desc & 0xFFFF;
        const int jt = desc >> 16;
        const int col_low  = expert_bounds[zt + 0];
        const int col_diff = expert_bounds[zt + 1] - col_low;
        const bool has_t1  = jt*J + 16 < col_diff;

        if (di != int(blockIdx.y)) {
            __syncthreads();
        }
        if (tid < J) {
            ids_sh[tid] = jt*J + tid < col_diff ? ids_dst[col_low + jt*J + tid] : 0;
        }

        const int row0 = it*I + wave*NT*16;
        const char * xrow_g[NT];
        const char * xrow_u[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int row = min(row0 + n*16 + lane % 16, nrows_x - 1);
            const int64_t off = (zt*stride_channel_x + int64_t(row)*stride_row_x)*BS;
            xrow_g[n] = x_gate + off;
            xrow_u[n] = x_up   + off;
        }

        mkqf_v4i yv[UPT][2];
        const _Float16 * yrow[UPT];
        {
            const int K = nkb*256;
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = min(tid + u*NW*32, NU - 1);
                const int c = min(jt*J + unit / 16, col_diff - 1);
                const int e = ids_dst[col_low + c];
                yrow[u] = yh + int64_t(e / ydiv)*K + 16*(unit % 16);
            }
        }

        int4 qn[NT][4];
        int4 hn[NT];
        int4 qhn[NT];
        int4 qh6[NT];
        unsigned short d6[NT];

        auto fetch_y = [&](const int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                yv[u][0] = ((const mkqf_v4i *) (yrow[u] + kb*256))[0];
                yv[u][1] = ((const mkqf_v4i *) (yrow[u] + kb*256))[1];
            }
        };
        auto fetch_w = [&](const char * const xrow[NT], const int kb) __attribute__((always_inline)) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const char * b = xrow[n] + int64_t(kb)*BS;
                if constexpr (QT == 2) {
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                        for (int a = 0; a < 2; ++a) {
                            __builtin_memcpy(&qn[n][2*nn + a], __builtin_assume_aligned(b + 64*nn + 32*a + 16*h, 2), 16);
                        }
                    }
                    __builtin_memcpy(&qhn[n], __builtin_assume_aligned(b + 128 + 16*h, 2), 16);
                    __builtin_memcpy(&qh6[n], __builtin_assume_aligned(b + 160 + 16*h, 2), 16);
                    __builtin_memcpy(&hn[n],  __builtin_assume_aligned(b + 192, 2), 16);
                    __builtin_memcpy(&d6[n],  __builtin_assume_aligned(b + 208, 2), 2);
                } else {
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        qn[n][p] = ((const int4 *) (b + QS_OFF))[2*p + h];
                    }
                    if constexpr (QT == 1) {
                        qhn[n] = ((const int4 *) (b + 16))[h];
                    }
                    hn[n] = *(const int4 *) b;
                }
            }
        };

        int qc[NT][4][4];
        int qh[NT][4];
        int qhb[NT][4];
        half2 sd[NT][8];
        _Float16 s6[NT][8];

        auto unpack_hdr = [&]() __attribute__((always_inline)) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    qc[n][p][0] = qn[n][p].x; qc[n][p][1] = qn[n][p].y; qc[n][p][2] = qn[n][p].z; qc[n][p][3] = qn[n][p].w;
                }
                if constexpr (QT >= 1) {
                    qh[n][0] = qhn[n].x; qh[n][1] = qhn[n].y; qh[n][2] = qhn[n].z; qh[n][3] = qhn[n].w;
                }
                if constexpr (QT == 2) {
                    qhb[n][0] = qh6[n].x; qhb[n][1] = qh6[n].y; qhb[n][2] = qh6[n].z; qhb[n][3] = qh6[n].w;
                    const _Float16 dh = __builtin_bit_cast(_Float16, d6[n]);
                    const int sw[4] = {hn[n].x, hn[n].y, hn[n].z, hn[n].w};
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int si = 8*(t / 4) + 2*(t % 4) + h;
                        s6[n][t] = dh * (_Float16) int8_t((sw[si / 4] >> (8*(si % 4))) & 0xFF);
                    }
                } else {
                    mkqf_q4k_scales(hn[n], 0, &sd[n][0]);
                    mkqf_q4k_scales(hn[n], 1, &sd[n][4]);
                }
            }
        };

        auto wmma_body = [&](mkqf_f8 acc[2][NT]) __attribute__((always_inline)) {
            if constexpr (QT == 2) {
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
#pragma unroll
                        for (int k2 = 0; k2 < 2; ++k2) {
                            mkqf_h8 A[NT];
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                const int * ql = qc[n][2*nn + g % 2];
                                const int * qq = nn ? qhb[n] : qh[n];
                                const unsigned int w0 = (((unsigned int) ql[2*k2 + 0] >> (4*(g / 2))) & 0x0F0F0F0Fu) |
                                                        ((((unsigned int) qq[2*k2 + 0] >> (2*g)) & 0x03030303u) << 4);
                                const unsigned int w1 = (((unsigned int) ql[2*k2 + 1] >> (4*(g / 2))) & 0x0F0F0F0Fu) |
                                                        ((((unsigned int) qq[2*k2 + 1] >> (2*g)) & 0x03030303u) << 4);
                                const _Float16 sv = s6[n][4*nn + g];
                                const mkqf_h2 sc2 = {sv, sv};
                                const mkqf_h2 m32 = {(_Float16) 32.0f, (_Float16) 32.0f};
                                const mkqf_h2 a0 = (mkqf_byte_pair_h2(w0, 0) - m32) * sc2;
                                const mkqf_h2 a1 = (mkqf_byte_pair_h2(w0, 2) - m32) * sc2;
                                const mkqf_h2 a2 = (mkqf_byte_pair_h2(w1, 0) - m32) * sc2;
                                const mkqf_h2 a3 = (mkqf_byte_pair_h2(w1, 2) - m32) * sc2;
                                A[n] = (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
                            }
                            const int koff = 128*nn + 32*g + 16*h + 8*k2;
                            {
                                const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                                }
                            }
                            if (has_t1) {
                                const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                                }
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi) {
                        const int s = 2*p + hi;
#pragma unroll
                        for (int k2 = 0; k2 < 2; ++k2) {
                            mkqf_h8 A[NT];
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                unsigned int w0 = ((unsigned int) qc[n][p][2*k2 + 0] >> (4*hi)) & 0x0F0F0F0Fu;
                                unsigned int w1 = ((unsigned int) qc[n][p][2*k2 + 1] >> (4*hi)) & 0x0F0F0F0Fu;
                                if constexpr (QT == 1) {
                                    w0 |= (((unsigned int) qh[n][2*k2 + 0] >> s) << 4) & 0x10101010u;
                                    w1 |= (((unsigned int) qh[n][2*k2 + 1] >> s) << 4) & 0x10101010u;
                                }
                                const _Float16 dx = __builtin_bit_cast(mkqf_h2, sd[n][s]).x;
                                const _Float16 dy = __builtin_bit_cast(mkqf_h2, sd[n][s]).y;
                                const mkqf_h2 sx = {dx, dx};
                                const mkqf_h2 sy = {dy, dy};
                                const mkqf_h2 a0 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w0, 0), sx, sy);
                                const mkqf_h2 a1 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w0, 2), sx, sy);
                                const mkqf_h2 a2 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w1, 0), sx, sy);
                                const mkqf_h2 a3 = __builtin_elementwise_fma(mkqf_byte_pair_h2(w1, 2), sx, sy);
                                A[n] = (mkqf_h8) {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y};
                            }
                            const int koff = 64*p + 32*hi + 16*h + 8*k2;
                            {
                                const mkqf_h8 B0 = *(const mkqf_h8 *) &ytile[lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B0, acc[0][n]);
                                }
                            }
                            if (has_t1) {
                                const mkqf_h8 B1 = *(const mkqf_h8 *) &ytile[16 + lane % 16][koff];
#pragma unroll
                                for (int n = 0; n < NT; ++n) {
                                    acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A[n], B1, acc[1][n]);
                                }
                            }
                        }
                    }
                }
            }
        };

        mkqf_f8 acc_g[2][NT];
        mkqf_f8 acc_u[2][NT];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc_g[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                acc_u[t][n] = (mkqf_f8) {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        fetch_y(0);
        fetch_w(xrow_g, 0);
        for (int kb = 0; kb < nkb; ++kb) {
            if (kb > 0) {
                __syncthreads();
            }
#pragma unroll
            for (int u = 0; u < UPT; ++u) {
                const int unit = tid + u*NW*32;
                if (!has_t1 && unit >= 256) {
                    continue;
                }
                if (unit < NU) {
                    mkqf_v4i * dstp = (mkqf_v4i *) &ytile[unit / 16][16*(unit % 16)];
                    dstp[0] = yv[u][0];
                    dstp[1] = yv[u][1];
                }
            }
            unpack_hdr();
            __syncthreads();
            fetch_w(xrow_u, kb);
            wmma_body(acc_g);
            unpack_hdr();
            if (kb + 1 < nkb) {
                fetch_y(kb + 1);
                fetch_w(xrow_g, kb + 1);
            }
            wmma_body(acc_u);
        }

#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int j = 16*t + lane % 16;
            if (jt*J + j >= col_diff) {
                continue;
            }
            float * drow = dst_glu + int64_t(ids_sh[j])*stride_col_dst;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int i0 = row0 + n*16 + 8*h;
                const mkqf_f8 sg = acc_g[t][n];
                const mkqf_f8 su = acc_u[t][n];
                float sv[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float g = sg[l];
                    sv[l] = (g / (1.0f + expf(-g))) * su[l];
                }
                if (i0 + 8 <= nrows_x && ((stride_col_dst | i0) & 3) == 0) {
                    *(float4 *) (drow + i0 + 0) = make_float4(sv[0], sv[1], sv[2], sv[3]);
                    *(float4 *) (drow + i0 + 4) = make_float4(sv[4], sv[5], sv[6], sv[7]);
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if (i0 + l < nrows_x) {
                            drow[i0 + l] = sv[l];
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_gate, x_up, ids_dst, expert_bounds, descriptors, max_descriptors, dst_glu,
                     nrows_x, stride_row_x, stride_channel_x, stride_col_dst, nkb, yh, ydiv);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
}

struct mkqf_args {
    const char     * x;                  // weights, all experts
    const char     * x_up;               // non-null when fused gate + up + SwiGLU
    const int32_t  * ids_dst;
    const int32_t  * expert_bounds;
    const uint32_t * descriptors;        // (expert, 32-column tile) pairs, UINT32_MAX ends the list
    int              max_descriptors;
    int              descriptor_blocks;
    float          * dst;
    int              nrows_x;            // rows of one expert's weight matrix
    int              stride_row_x;       // in blocks
    int64_t          stride_channel_x;   // in blocks, one expert to the next
    int              stride_col_dst;
    int              nkb;                // blocks of 256 values per row
    int              qtype;              // 0 Q4_K, 1 Q5_K, 2 Q6_K
    const _Float16 * yh;                 // f16 activation rows (nullptr: the f32 rows of src1 in yf32)
    int              ydiv;               // row = ids_dst[column] / ydiv
    const float    * yf32;
    int64_t          ys11, ys12;         // src1 slot / token strides in floats
    int              yne11;              // src1->ne[1]
};

template <int QT>
static void mkqf_moe_launch(const mkqf_args & a, cudaStream_t stream) {
    constexpr int NW = 8;
    const dim3 block(32, NW, 1);
    if (a.x_up != nullptr) {
        constexpr int NT = 1;
        constexpr int I  = NW*NT*16;
        const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
        mkqf_moe_glu_kernel<NW, NT, QT><<<grid, block, 0, stream>>>(a.x, a.x_up, a.ids_dst, a.expert_bounds,
            a.descriptors, a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
            a.nkb, a.yh, a.ydiv);
        return;
    }
    constexpr int NT = 2;
    constexpr int I  = NW*NT*16;
    const dim3 grid((a.nrows_x + I - 1) / I, a.descriptor_blocks, 1);
    if (a.yh != nullptr) {
        mkqf_moe_kernel<NW, NT, QT, 1><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst, a.nkb,
            a.yh, a.ydiv, nullptr, 0, 0, 1);
    } else {
        mkqf_moe_kernel<NW, NT, QT, 2><<<grid, block, 0, stream>>>(a.x, a.ids_dst, a.expert_bounds, a.descriptors,
            a.max_descriptors, a.dst, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst, a.nkb,
            nullptr, a.ydiv, a.yf32, a.ys11, a.ys12, a.yne11);
    }
}

// the activation rows this kernel reads, as f16: row r is token r (per_token: gate / up, src1 broadcast to the experts); one rounding
static __global__ void mkqf_rows_to_f16(const float * __restrict__ src1, const int64_t s12, const int K, _Float16 * __restrict__ yh) {
    const int64_t r = blockIdx.x;
    const int k = (blockIdx.y*blockDim.x + threadIdx.x)*4;
    if (k >= K) {
        return;
    }
    const float4 v = *(const float4 *) (src1 + r*s12 + k);
    _Float16 * o = yh + r*K + k;
    o[0] = (_Float16) v.x; o[1] = (_Float16) v.y; o[2] = (_Float16) v.z; o[3] = (_Float16) v.w;
}

static bool mkqf_glu_shape_ok(const ggml_tensor * const * src0s, const ggml_tensor * src1, const int64_t n_expert_used,
        const ggml_tensor * glu_dst) {
    if (glu_dst == nullptr || !ggml_cuda_moe_kq_f16_glu_enabled()) {
        return false;
    }
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1];
    if (src1->type != GGML_TYPE_F32 || src1->ne[3] != 1 || ne11 != 1 || ne10 % 256 != 0 ||
            src1->nb[0] != sizeof(float) || (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0) {
        return false;
    }
    const int64_t n_experts = src0s[0]->ne[2];
    if (!mmq_rdna3_5_id_n_experts_ok(n_experts)) {
        return false;
    }
    const ggml_tensor * wg = src0s[0];
    const ggml_tensor * wu = src0s[1];
    if ((wg->type != GGML_TYPE_Q4_K && wg->type != GGML_TYPE_Q5_K && wg->type != GGML_TYPE_Q6_K) ||
            wg->type != wu->type || wg->ne[0] != ne10 || wg->ne[3] != 1 ||
            !ggml_are_same_shape(wg, wu) || !ggml_are_same_stride(wg, wu)) {
        return false;
    }
    if (glu_dst->type != GGML_TYPE_F32 || glu_dst->nb[0] != sizeof(float) ||
            glu_dst->nb[2] != n_expert_used * glu_dst->nb[1]) {
        return false;
    }
    return true;
}

bool ggml_cuda_moe_kq_f16_glu_ok(const ggml_tensor * const * src0s, const ggml_tensor * src1, const int64_t n_expert_used,
        const ggml_tensor * glu_dst, const bool eligible) {
    return eligible && ggml_cuda_moe_kq_f16_mode() == 1 && mkqf_glu_shape_ok(src0s, src1, n_expert_used, glu_dst);
}

static bool mkqf_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, const int n,
        const ggml_tensor * src1, const int64_t n_expert_used, const int32_t * ids_dst, const int32_t * expert_bounds, cudaStream_t stream,
        ggml_tensor * glu_dst) {
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2];
    if (src1->type != GGML_TYPE_F32 || src1->ne[3] != 1 || ne10 % 256 != 0 || src1->nb[0] != sizeof(float) ||
            (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0) {
        return false;
    }
    const int64_t n_experts = src0s[0]->ne[2];
    if (!mmq_rdna3_5_id_n_experts_ok(n_experts)) {
        return false;
    }
    const bool fused_glu = n == 2 && glu_dst != nullptr;
    if (fused_glu) {
        if (!mkqf_glu_shape_ok(src0s, src1, n_expert_used, glu_dst)) {
            return false;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const ggml_tensor * w = src0s[i];
            const ggml_tensor * d = dsts[i];
            if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K) || w->ne[0] != ne10 ||
                    w->ne[2] != n_experts || w->ne[3] != 1 || d->nb[2] != n_expert_used*d->nb[1] || d->nb[0] != sizeof(float)) {
                return false;
            }
        }
    }
    const int64_t ne_get_rows = ne12*n_expert_used;
    // gate / up (src1 one row per token, broadcast to the experts): an f16 pre-pass, read by token in the GEMM; down (one row per
    // (token, slot)): the f32 rows read in the GEMM
    const bool per_token = ne11 == 1;
    ggml_cuda_pool_alloc<_Float16> yh(ctx.pool());
    if (per_token) {
        yh.alloc(ne12*ne10);
        const dim3 grid(ne12, (ne10/4 + 63) / 64, 1);
        mkqf_rows_to_f16<<<grid, 64, 0, stream>>>((const float *) src1->data, src1->nb[2] / sizeof(float), int(ne10), yh.get());
    }
    const int max_descriptors = int((ne_get_rows + 31) / 32 + n_experts);
    ggml_cuda_pool_alloc<uint32_t> descriptors(ctx.pool(), max_descriptors);
    build_mmq_routed_descriptors<32><<<1, MMQ_ROUTED_MAX_EXPERTS, 0, stream>>>(expert_bounds, descriptors.get(), int(n_experts), max_descriptors);

    if (fused_glu) {
        const ggml_tensor * wg = src0s[0];
        const ggml_tensor * wu = src0s[1];
        const size_t ts = ggml_type_size(wg->type);
        mkqf_args a = {};
        a.x = (const char *) wg->data;
        a.x_up = (const char *) wu->data;
        a.ids_dst = ids_dst;
        a.expert_bounds = expert_bounds;
        a.descriptors = descriptors.get();
        a.max_descriptors = max_descriptors;
        a.descriptor_blocks = int((ne_get_rows + 31) / 32);
        a.dst = (float *) glu_dst->data;
        a.nrows_x = int(wg->ne[1]);
        a.stride_row_x = int(wg->nb[1] / ts);
        a.stride_channel_x = int64_t(wg->nb[2] / ts);
        a.stride_col_dst = int(glu_dst->nb[1] / sizeof(float));
        a.nkb = int(ne10 / 256);
        a.ydiv = int(n_expert_used);
        a.yh = yh.get();
        if (wg->type == GGML_TYPE_Q6_K) {
            mkqf_moe_launch<2>(a, stream);
        } else if (wg->type == GGML_TYPE_Q5_K) {
            mkqf_moe_launch<1>(a, stream);
        } else {
            mkqf_moe_launch<0>(a, stream);
        }
        return true;
    }

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * w = src0s[i];
        ggml_tensor * d = dsts[i];
        const size_t ts = ggml_type_size(w->type);
        mkqf_args a = {};
        a.x = (const char *) w->data;
        a.ids_dst = ids_dst;
        a.expert_bounds = expert_bounds;
        a.descriptors = descriptors.get();
        a.max_descriptors = max_descriptors;
        a.descriptor_blocks = int((ne_get_rows + 31) / 32);
        a.dst = (float *) d->data;
        a.nrows_x = int(w->ne[1]);
        a.stride_row_x = int(w->nb[1] / ts);
        a.stride_channel_x = int64_t(w->nb[2] / ts);
        a.stride_col_dst = int(d->nb[1] / sizeof(float));
        a.nkb = int(ne10 / 256);
        a.ydiv = int(n_expert_used);
        if (per_token) {
            a.yh = yh.get();
        } else {
            a.yf32 = (const float *) src1->data;
            a.ys11 = int64_t(src1->nb[1] / sizeof(float));
            a.ys12 = int64_t(src1->nb[2] / sizeof(float));
            a.yne11 = int(ne11);
        }
        if (w->type == GGML_TYPE_Q6_K) {
            mkqf_moe_launch<2>(a, stream);
        } else if (w->type == GGML_TYPE_Q5_K) {
            mkqf_moe_launch<1>(a, stream);
        } else {
            mkqf_moe_launch<0>(a, stream);
        }
    }
    return true;
}

bool ggml_cuda_moe_kq_f16_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, const int n,
        const ggml_tensor * src1, const int64_t n_expert_used, const int32_t * ids_dst, const int32_t * expert_bounds, const bool eligible,
        cudaStream_t stream, ggml_tensor * glu_dst) {
    if (ggml_cuda_moe_kq_f16_mode() != 1) {
        return false;
    }
    const bool took = eligible && mkqf_mul_mat_id(ctx, src0s, dsts, n, src1, n_expert_used, ids_dst, expert_bounds, stream, glu_dst);
    ctx.moe_kq_census[took ? 5 : 6]++;
    if (took && glu_dst != nullptr) {
        // [7]: the triple fusion {MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU} really ran, and the graph skipped the GLU node.  A
        // bit-identical kernel is invisible to a text arm, so this counter is the only oracle that says the fusion fired
        // (AGENTS.md: "the census is the oracle, not the text").
        ctx.moe_kq_census[7]++;
    }
    return took;
}

#else // !defined(GGML_USE_HIP)

// A CUDA/nvcc pass of a hybrid tree (or any non-HIP backend) reaches none of the above: the f16 kernel is AMD-only and opt-in, so
// the host API declines and every routed-expert MMQ launch keeps its q8_1 quantize and the MMQ kernel.
int ggml_cuda_moe_kq_f16_mode() {
    return 0;
}

bool ggml_cuda_moe_kq_f16_glu_enabled() {
    return false;
}

bool ggml_cuda_moe_kq_f16_glu_ok(const ggml_tensor * const * src0s, const ggml_tensor * src1, const int64_t n_expert_used,
        const ggml_tensor * glu_dst, const bool eligible) {
    GGML_UNUSED_VARS(src0s, src1, n_expert_used, glu_dst, eligible);
    return false;
}

bool ggml_cuda_moe_kq_f16_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0s, ggml_tensor * const * dsts, const int n,
        const ggml_tensor * src1, const int64_t n_expert_used, const int32_t * ids_dst, const int32_t * expert_bounds, const bool eligible,
        cudaStream_t stream, ggml_tensor * glu_dst) {
    GGML_UNUSED_VARS(ctx, src0s, dsts, n, src1, n_expert_used, ids_dst, expert_bounds, eligible, stream, glu_dst);
    return false;
}

#endif // defined(GGML_USE_HIP)

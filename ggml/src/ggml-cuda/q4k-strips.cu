#include "q4k-strips.cuh"
#include "common.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "ggml-cuda-try-fuse.cuh"
#include "quantize.cuh"
#include "common-reduce.cuh"

// Layout after kazuho/citri-museglimmer15-rx7900xtx (MIT), muse_rows.comp.

#if defined(GGML_USE_HIP)
// ---- repacking ----

static __device__ __forceinline__ void q4k_scales(const block_q4_K * b, uint32_t (&ls)[8], uint32_t (&lm)[8]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t s = b->scales[j], m = b->scales[4 + j], h = b->scales[8 + j];
        ls[j]     = s & 63;
        lm[j]     = m & 63;
        ls[4 + j] = (h & 15) | ((s >> 6) << 4);
        lm[4 + j] = (h >> 4) | ((m >> 6) << 4);
    }
}

static __global__ void q4k_strips_check(const block_q4_K * w, const int64_t n, int * bad) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    uint32_t ls[8], lm[8];
    q4k_scales(w + i, ls, lm);
    bool ok = true;
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        ok = ok && ls[j] == ls[0] && lm[j] == lm[0];
    }
    if (!ok) {
        *bad = 1;
    }
}

// src: whole strips in the Q4_K layout; dst: the same strips.  One super-block per thread.
static __global__ void q4k_strips_pack(const block_q4_K * src, uint32_t * dst, const int G, const int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int row = i / G, g = i % G, r = row & 15;
    const block_q4_K * b  = src + i;
    const uint32_t *   qs = (const uint32_t *) b->qs;
    uint32_t *         st = dst + (size_t) (row >> 4)*G*Q4K_STRIP_WORDS;
#pragma unroll
    for (int bl = 0; bl < 8; ++bl) {
        const int sh = 4*(bl & 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t lo = (qs[(bl >> 1)*8 + 2*j]     >> sh) & 0x0F0F0F0Fu;
            const uint32_t hi = (qs[(bl >> 1)*8 + 2*j + 1] >> sh) & 0x0F0F0F0Fu;
            st[((8*g + bl)*16 + r)*4 + j] = lo | (hi << 4);
        }
    }
    uint32_t ls[8], lm[8];
    q4k_scales(b, ls, lm);
    const float2 dm = __half22float2(b->dm);
    ((float2 *) (st + (size_t) G*512))[g*16 + r] = make_float2(dm.x*(float) ls[0], -(dm.y*(float) lm[0]));
}

// ---- activations ----

// per super-block g of K and group of L tokens: [block 8][half 2][token L][4] int8x4, [block 8][token L] d, [token L] sum of d*bsum
static constexpr int q4k_strips_gw(const int L) {
    return 73*L;
}

// lanes L = ncols for up to 8 tokens; 16 above, in groups of 16 tokens, the missing ones 0.
// One block of 32 values per thread; 8 adjacent lanes hold a super-block of a token.  n is a multiple of 8.
static __global__ void q4k_strips_pack_y(const block_q8_1 * y, uint32_t * r, const int G, const int stride_col, const int ncols, const int L, const int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int b = i & 7, t = (i >> 3) % L, g = (i >> 3) / L % G, grp = (i >> 3) / L / G, col = grp*L + t;
    uint32_t * yg = r + ((size_t) grp*G + g)*q4k_strips_gw(L);
    uint32_t q[8] = {0};
    float d = 0.0f, ds = 0.0f;
    if (col < ncols) {
        const block_q8_1 * p = y + (size_t) col*stride_col + 8*g + b;
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            q[j] = ((const uint32_t *) p->qs)[j];
            sum  = ggml_cuda_dp4a(0x01010101, q[j], sum);
        }
        d  = __low2float(p->ds);
        ds = d*(float) sum;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        yg[(8*b + 4*(j >> 2))*L + 4*t + (j & 3)] = q[j];
    }
    ((float *) yg)[(64 + b)*L + t] = d;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        ds += ggml_cuda_shfl_xor(ds, o);
    }
    if (b == 0) {
        ((float *) yg)[72*L + t] = ds;
    }
}

// q4k_strips_pack_y on the F32 activations: the Q8_1 codes and scales of quantize_q8_1, written in the packed layout.
// 8 values per thread; a wave holds a super-block of a token, 4 adjacent lanes a block.  n is a multiple of 32.
static __global__ void q4k_strips_quant_y(const float * x, uint32_t * r, const int G, const int64_t s01, const int ncols, const int L, const int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int k = i & 3, b = (i >> 2) & 7, t = (i >> 5) % L, g = (i >> 5) / L % G, grp = (i >> 5) / L / G, col = grp*L + t;
    uint32_t * yg = r + ((size_t) grp*G + g)*q4k_strips_gw(L);
    uint32_t q[2] = {0, 0};
    float d = 0.0f, ds = 0.0f;
    if (col < ncols) {
        const float * p = x + (size_t) col*s01 + 256*g + 32*b + 8*k;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = p[j];
        }
        float amax = fabsf(v[0]);   // not 0: a block of NaN stays NaN, as in quantize_q8_1
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            amax = fmaxf(amax, fabsf(v[j]));
        }
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 1));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 2));
        const float dq = amax / 127.0f;
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t c = amax == 0.0f ? 0 : roundf(v[j] / dq);
            q[j >> 2] |= (uint32_t) (uint8_t) c << (8*(j & 3));
            sum += c;
        }
        sum += ggml_cuda_shfl_xor(sum, 1);
        sum += ggml_cuda_shfl_xor(sum, 2);
        d  = __low2float(make_half2(dq, dq));
        ds = d*(float) sum;
    }
    yg[(8*b + 4*(k >> 1))*L + 4*t + 2*(k & 1)]     = q[0];
    yg[(8*b + 4*(k >> 1))*L + 4*t + 2*(k & 1) + 1] = q[1];
    if (k == 0) {
        ((float *) yg)[(64 + b)*L + t] = d;
    }
#pragma unroll
    for (int o = 16; o > 2; o >>= 1) {
        ds += ggml_cuda_shfl_xor(ds, o);
    }
    if ((i & 31) == 0) {
        ((float *) yg)[72*L + t] = ds;
    }
}

// ---- kernels ----

#if defined(RDNA3_0)
typedef const __attribute__((address_space(4))) uint32_t * q4k_cu32;
typedef const __attribute__((address_space(4))) float *    q4k_cf32;
typedef int q4k_v4i __attribute__((ext_vector_type(4)));
typedef int q4k_v8i __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ int q4k_dot(const uint32_t w, const uint32_t x, const int a) {
    return __builtin_amdgcn_sudot4(false, w, true, x, a, false);
}
#endif

// 1..8 tokens: a block computes 32 rows, one per lane; S waves take alternate super-blocks.
// A token's result must not depend on T: every width sums the same 16 parts (super-blocks g % 16) in the same order, with the
// same explicit fused multiply-adds.  With S = 8 a wave computes two of the parts, one after the other.
// GRP: all loads of a super-block go out together; else the compiler orders them (two blocks at a time from 4 tokens on).
template <int T, int S, bool GRP = false>
__launch_bounds__(32*S, 1)
static __global__ void mul_mat_q4k_strips_vec(const uint32_t * GGML_CUDA_RESTRICT w, const uint32_t * GGML_CUDA_RESTRICT y,
        float * GGML_CUDA_RESTRICT dst, const int G, const int stride_dst) {
#if defined(RDNA3_0)
    constexpr int NP = 16;
    __shared__ float part[NP][T][32];
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int row = 32*blockIdx.x + lane, sr = row & 15;
    const uint32_t * ws = w + (size_t) (row >> 4)*G*Q4K_STRIP_WORDS;
    const float2 *   wf = (const float2 *) (ws + (size_t) G*512);
    q4k_cu32 yc = (q4k_cu32) (uintptr_t) y;
#pragma clang loop unroll(disable)
    for (int p = wave; p < NP; p += S) {
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = 0.0f;
        }
        for (int g = p; g < G; g += NP) {
            q4k_v4i q[8];
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                q[b] = *(const q4k_v4i *) (ws + ((8*g + b)*16 + sr)*4);
            }
            float2 f = wf[g*16 + sr];
            if (GRP) {
                asm volatile("" : "+v"(q[0]), "+v"(q[1]), "+v"(q[2]), "+v"(q[3]), "+v"(q[4]), "+v"(q[5]), "+v"(q[6]), "+v"(q[7]), "+v"(f.x), "+v"(f.y));
            }
            q4k_cu32 yg = yc + g*q4k_strips_gw(T);
            float sf[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sf[t] = 0.0f;
            }
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint32_t v[4] = { (uint32_t) q[b][0], (uint32_t) q[b][1], (uint32_t) q[b][2], (uint32_t) q[b][3] };
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lo[j] = v[j] & 0x0F0F0F0Fu;
                    hi[j] = (v[j] >> 4) & 0x0F0F0F0Fu;
                }
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    int s = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        s = q4k_dot(lo[j], yg[(8*b + 4*(j/2))*T + 4*t + 2*(j%2)],     s);
                        s = q4k_dot(hi[j], yg[(8*b + 4*(j/2))*T + 4*t + 2*(j%2) + 1], s);
                    }
                    sf[t] = __builtin_fmaf(((q4k_cf32) yg)[(64 + b)*T + t], (float) s, sf[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = __builtin_fmaf(f.y, ((q4k_cf32) yg)[72*T + t], __builtin_fmaf(f.x, sf[t], acc[t]));
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            part[p][t][lane] = acc[t];
        }
    }
    __syncthreads();
    for (int t = wave; t < T; t += S) {
        float s = 0.0f;
#pragma unroll
        for (int u = 0; u < NP; ++u) {
            s += part[u][t][lane];
        }
        dst[(size_t) t*stride_dst + row] = s;
    }
#else
    GGML_UNUSED_VARS(w, y, dst, G, stride_dst);
    NO_DEVICE_CODE;
#endif
}

// 16 tokens on the int8 matrix instructions: a block computes one strip, S waves take alternate super-blocks.  Lane l holds
// row l % 16 of the weights and token l % 16 (both halves of a wave load the same); element e of a result is row 2e + l/16,
// token l % 16.  ncols are stored.  S = 13 gives every wave the same work at K = 6656 and 19968.
// NB: the loads of 2 or 8 blocks go out together.  8 is faster at K = 4096, where a wave has one or two super-blocks.
template <int S, int NB>
__launch_bounds__(32*S, 1)
static __global__ void mul_mat_q4k_strips_wmma(const uint32_t * GGML_CUDA_RESTRICT w, const uint32_t * GGML_CUDA_RESTRICT y,
        float * GGML_CUDA_RESTRICT dst, const int G, const int stride_dst, const int ncols) {
#if defined(RDNA3_0)
    constexpr int T = 16;
    __shared__ float part[S][256];
    const int lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t * ws = w + (size_t) blockIdx.x*G*Q4K_STRIP_WORDS;
    float acc[8] = {0.0f};
    for (int g = wave; g < G; g += S) {
        const uint32_t * yg = y + (size_t) g*q4k_strips_gw(T);
        float sf[8] = {0.0f};
        float m = ((const float *) yg)[72*T + l16];
        const auto block = [&](q4k_v4i q, const q4k_v4i B0, const q4k_v4i B1, const float d) {
            if (NB == 8) {
                asm volatile("" : "+v"(q));   // unpack the nibbles of a block here, not all blocks ahead
            }
            const uint32_t v[4] = { (uint32_t) q[0], (uint32_t) q[1], (uint32_t) q[2], (uint32_t) q[3] };
            q4k_v8i sum = 0;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                q4k_v4i A = { (int) (v[2*k]     & 0x0F0F0F0Fu), (int) ((v[2*k]     >> 4) & 0x0F0F0F0Fu),
                              (int) (v[2*k + 1] & 0x0F0F0F0Fu), (int) ((v[2*k + 1] >> 4) & 0x0F0F0F0Fu) };
                asm volatile("v_wmma_i32_16x16x16_iu8 %0, %1, %2, %0 neg_lo:[1,1,0]" : "+v"(sum) : "v"(A), "v"(k == 0 ? B0 : B1));
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sf[e] += d*(float) sum[e];
            }
        };
        if (NB == 8) {
            q4k_v4i q[8], B[16];
            float d[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = *(const q4k_v4i *) (ws + ((8*g + i)*16 + l16)*4);
                d[i] = ((const float *) yg)[(64 + i)*T + l16];
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                B[i] = *(const q4k_v4i *) (yg + 4*i*T + 4*l16);
            }
            // a super-block at a time: its loads go out together and are complete here
            asm volatile("" : "+v"(q[0]), "+v"(q[1]), "+v"(q[2]), "+v"(q[3]), "+v"(q[4]), "+v"(q[5]), "+v"(q[6]), "+v"(q[7]),
                "+v"(d[0]), "+v"(d[1]), "+v"(d[2]), "+v"(d[3]), "+v"(d[4]), "+v"(d[5]), "+v"(d[6]), "+v"(d[7]), "+v"(m));
            asm volatile("" : "+v"(B[0]), "+v"(B[1]), "+v"(B[2]), "+v"(B[3]), "+v"(B[4]), "+v"(B[5]), "+v"(B[6]), "+v"(B[7]),
                "+v"(B[8]), "+v"(B[9]), "+v"(B[10]), "+v"(B[11]), "+v"(B[12]), "+v"(B[13]), "+v"(B[14]), "+v"(B[15]));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                block(q[i], B[2*i], B[2*i + 1], d[i]);
            }
        } else {
#pragma unroll
            for (int b2 = 0; b2 < 8; b2 += 2) {
                q4k_v4i q[2], B[4];
                float d[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    q[i] = *(const q4k_v4i *) (ws + ((8*g + b2 + i)*16 + l16)*4);
                    d[i] = ((const float *) yg)[(64 + b2 + i)*T + l16];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    B[i] = *(const q4k_v4i *) (yg + 4*(2*b2 + i)*T + 4*l16);
                }
                // two blocks at a time: their loads go out together and are complete here
                if (b2 == 0) {
                    asm volatile("" : "+v"(q[0]), "+v"(q[1]), "+v"(B[0]), "+v"(B[1]), "+v"(B[2]), "+v"(B[3]), "+v"(d[0]), "+v"(d[1]), "+v"(m));
                } else {
                    asm volatile("" : "+v"(q[0]), "+v"(q[1]), "+v"(B[0]), "+v"(B[1]), "+v"(B[2]), "+v"(B[3]), "+v"(d[0]), "+v"(d[1]));
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    block(q[i], B[2*i], B[2*i + 1], d[i]);
                }
            }
        }
        q4k_cf32 fc = (q4k_cf32) (uintptr_t) (ws + (size_t) G*512 + g*32);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float a0 = fc[4*e], b0 = fc[4*e + 1], a1 = fc[4*e + 2], b1 = fc[4*e + 3];
            acc[e] += (hi ? a1 : a0)*sf[e] + (hi ? b1 : b0)*m;
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        part[wave][(2*e + hi)*16 + l16] = acc[e];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += 32*S) {
        if ((i & 15) >= ncols) {
            continue;
        }
        float v = 0.0f;
#pragma unroll
        for (int u = 0; u < S; ++u) {
            v += part[u][i];
        }
        dst[(size_t) (i & 15)*stride_dst + 16*blockIdx.x + (i >> 4)] = v;
    }
#else
    GGML_UNUSED_VARS(w, y, dst, G, stride_dst, ncols);
    NO_DEVICE_CODE;
#endif
}

template <int T>
static void q4k_strips_launch_vec(const ggml_tensor * src0, const uint32_t * y, ggml_tensor * dst, const int G, cudaStream_t stream) {
    const dim3 grid(src0->ne[1]/32);
    const uint32_t * w = (const uint32_t *) src0->data;
    const int stride_dst = (int) (dst->nb[1]/sizeof(float));
    if (T >= 3 && grid.x <= 288 && (G <= 16 || (T <= 4 && G <= 32))) {
        // a short launch: fewer round trips to memory per wave.  Measured at 4 tokens (K 4096 and 6656) and at 8 (K 4096 only).
        ggml_cuda_kernel_launch((mul_mat_q4k_strips_vec<T, 8, true>), ggml_cuda_kernel_launch_params(grid, dim3(256), 0, stream), w, y, (float *) dst->data, G, stride_dst);
    } else if (T == 1 || (T <= 4 && G >= 64)) {
        ggml_cuda_kernel_launch(mul_mat_q4k_strips_vec<T, 16>, ggml_cuda_kernel_launch_params(grid, dim3(512), 0, stream), w, y, (float *) dst->data, G, stride_dst);
    } else {
        ggml_cuda_kernel_launch(mul_mat_q4k_strips_vec<T,  8>, ggml_cuda_kernel_launch_params(grid, dim3(256), 0, stream), w, y, (float *) dst->data, G, stride_dst);
    }
}
#endif // defined(GGML_USE_HIP)

// ---- host ----

bool ggml_cuda_q4k_strips_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return dst->op == GGML_OP_MUL_MAT && dst->src[2] == nullptr && ggml_is_matrix(src0) && ggml_is_matrix(src1) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) &&
        (dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16) &&
        ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        ggml_is_contiguous(src0) && src0->view_src == nullptr;
}

bool ggml_cuda_q4k_strips_convert(ggml_tensor * t, const int device) {
#if defined(GGML_USE_HIP)
    if (t->type != GGML_TYPE_Q4_K || t->view_src != nullptr || !ggml_is_matrix(t) || !ggml_is_contiguous(t) ||
            t->ne[0] < 4096 || t->ne[0] % MATRIX_ROW_PADDING != 0 || t->ne[1] % 32 != 0 || ggml_nelements(t) < 16*1000*1000) {
        return false;
    }
    // K 4096 (7900 XTX, 6656 rows) as strips: 12 % slower at 1 token (0.5 % of a pass), 2 to 10 % faster at 2 to 8, 1 % slower at 9 to 16
    if (ggml_cuda_info().device_count != 1 || !GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaDeviceSynchronize());

    const int     G        = (int) (t->ne[0]/QK_K);
    const int64_t nstrips  = t->ne[1]/16;
    const size_t  strip    = (size_t) 16*G*sizeof(block_q4_K);
    const int64_t per_pass = std::max<int64_t>(1, (4 << 20)/strip);
    char * scratch = nullptr;
    if (cudaMalloc((void **) &scratch, per_pass*strip) != cudaSuccess) {
        return false;
    }
    int bad = 0;
    CUDA_CHECK(cudaMemcpy(scratch, &bad, sizeof(int), cudaMemcpyHostToDevice));
    const int64_t nblocks = t->ne[1]*G;
    q4k_strips_check<<<dim3((nblocks + 255)/256), 256, 0, cudaStreamPerThread>>>((const block_q4_K *) t->data, nblocks, (int *) scratch);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    CUDA_CHECK(cudaMemcpy(&bad, scratch, sizeof(int), cudaMemcpyDeviceToHost));
    if (!bad) {
        for (int64_t s = 0; s < nstrips; s += per_pass) {
            const int64_t n = std::min(per_pass, nstrips - s);
            char * p = (char *) t->data + s*strip;
            CUDA_CHECK(cudaMemcpyAsync(scratch, p, n*strip, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            const int nb = (int) (n*16*G);
            q4k_strips_pack<<<dim3((nb + 255)/256), 256, 0, cudaStreamPerThread>>>((const block_q4_K *) scratch, (uint32_t *) p, G, nb);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        t->type = GGML_TYPE_Q4_K_STRIPS;
    }
    CUDA_CHECK(cudaFree(scratch));
    return !bad;
#else
    GGML_UNUSED_VARS(t, device);
    return false;
#endif
}

void ggml_cuda_mul_mat_q4k_strips(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && src0->ne[0] % MATRIX_ROW_PADDING == 0);
    cudaStream_t  stream = ctx.stream();
    const int64_t K = src0->ne[0], ncols = src1->ne[1], s11 = src1->nb[1]/ggml_type_size(src1->type);
    const int     G = (int) (K/QK_K);
    const int     stride_col = (int) (K/QK8_1);

    const ggml_tensor * key = src1;
    while (key->view_src != nullptr && src1->data == key->view_src->data) {
        key = key->view_src;
    }
    const int    L     = ncols <= 8 ? (int) ncols : 16;
    const int    ngrp  = (int) ((ncols + L - 1)/L);
    const size_t gsize = (size_t) G*q4k_strips_gw(L)*sizeof(uint32_t);
    const int64_t s12 = src1->nb[2]/ggml_type_size(src1->type), s13 = src1->nb[3]/ggml_type_size(src1->type);
    const size_t qsize = ncols*stride_col*sizeof(block_q8_1);
    const auto pack = [&](const void * q, char * y) {
        const int n = 8*L*G*ngrp;
        ggml_cuda_kernel_launch(q4k_strips_pack_y, ggml_cuda_kernel_launch_params(dim3((n + 255)/256), dim3(256), 0, stream),
            (const block_q8_1 *) q, (uint32_t *) y, G, stride_col, (int) ncols, L, n);
    };
    const auto quantize = [&](void * q) {
        GGML_ASSERT(ctx.q8_1_src_range_ok(src1, src1->data));
        quantize_row_q8_1_cuda(src1->data, src1->type, q, K, s11, s12, s13, K, ncols, 1, 1, stream);
    };
    char * y;
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    if (ncols > 16) {
        // not in the cache: its arena keeps every activation of the graph, more than 1 GB at 128 tokens
        y = tmp.alloc(ngrp*gsize + qsize);
        quantize(y + ngrp*gsize);
        pack(y + ngrp*gsize, y);
    } else {
        bool cached = false;
        y = (char *) ctx.q8_1_cache_get(key, ctx.curr_stream_no, ngrp*gsize, K, ncols, 1, 1, s11, s12, s13, cached, /*layout=*/ L == 16 ? 3 : 2);
        if (!cached) {
            const void * q = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
            if (q == nullptr && L == 16 && src1->type == GGML_TYPE_F32) {
                // one launch quantizes and packs
                GGML_ASSERT(ctx.q8_1_src_range_ok(src1, src1->data));
                const int n = 32*L*G*ngrp;
                ggml_cuda_kernel_launch(q4k_strips_quant_y, ggml_cuda_kernel_launch_params(dim3((n + 255)/256), dim3(256), 0, stream),
                    (const float *) src1->data, (uint32_t *) y, G, s11, (int) ncols, L, n);
            } else if (q == nullptr && L == 16) {
                quantize(tmp.alloc(qsize));   // only the packed copy stays in the arena
                pack(tmp.get(), y);
            } else if (q == nullptr) {
                const size_t arena_y = y - ctx.q8_1_arena;
                bool q_cached = false;
                void * qb = ctx.q8_1_cache_get(key, ctx.curr_stream_no, qsize, K, ncols, 1, 1, s11, s12, s13, q_cached);
                if (!q_cached) {
                    quantize(qb);
                }
                y = ctx.q8_1_arena + arena_y;   // the second entry may have moved the arena
                pack(qb, y);
            } else {
                pack(q, y);
            }
        }
    }

    switch (ncols) {
        case 1: q4k_strips_launch_vec<1>(src0, (const uint32_t *) y, dst, G, stream); return;
        case 2: q4k_strips_launch_vec<2>(src0, (const uint32_t *) y, dst, G, stream); return;
        case 3: q4k_strips_launch_vec<3>(src0, (const uint32_t *) y, dst, G, stream); return;
        case 4: q4k_strips_launch_vec<4>(src0, (const uint32_t *) y, dst, G, stream); return;
        case 5: q4k_strips_launch_vec<5>(src0, (const uint32_t *) y, dst, G, stream); return;
        case 6: q4k_strips_launch_vec<6>(src0, (const uint32_t *) y, dst, G, stream); return;
        case 7: q4k_strips_launch_vec<7>(src0, (const uint32_t *) y, dst, G, stream); return;
        case 8: q4k_strips_launch_vec<8>(src0, (const uint32_t *) y, dst, G, stream); return;
        default: break;
    }
    const int stride_dst = (int) (dst->nb[1]/sizeof(float));
    for (int i = 0; i < ngrp; ++i) {
        const ggml_cuda_kernel_launch_params lp(dim3(src0->ne[1]/16), dim3(416), 0, stream);
        const uint32_t * yi = (const uint32_t *) (y + i*gsize);
        float *          di = (float *) dst->data + (size_t) i*16*stride_dst;
        const int        nc = (int) std::min<int64_t>(16, ncols - 16*i);
        if (G <= 16) {
            ggml_cuda_kernel_launch((mul_mat_q4k_strips_wmma<13, 8>), lp, (const uint32_t *) src0->data, yi, di, G, stride_dst, nc);
        } else {
            ggml_cuda_kernel_launch((mul_mat_q4k_strips_wmma<13, 2>), lp, (const uint32_t *) src0->data, yi, di, G, stride_dst, nc);
        }
    }
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    GGML_ABORT("Q4_K strips need the HIP build");
#endif
}

#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "inkling2.cuh"

#include <algorithm>
#include <map>
#include <string>

// the fused kernels keep the operation order of the unfused graph where it is cheap to do so,
// __fmul_rn/__fadd_rn stop the compiler from contracting a separate MUL and ADD into one FMA

// T: the type of gate, up and dst (float or nv_bfloat16), the math is F32
template <typename T>
static __global__ void situ(
        const T * gate, const T * up, T * dst, const int ne0, const int ne1, const int ne2, const int64_t nrows,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3, const int64_t u_s1, const int64_t u_s2, const int64_t u_s3,
        const float s0, const float b0, const float s1, const float b1, const float s2, const float b2, const float s3, const float b3) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i0 >= ne0) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / ((int64_t) ne1*ne2);

        const float g = ggml_cuda_cast<float>(gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0]);
        const float u = ggml_cuda_cast<float>(up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0]);

        const float act = s1*tanhf(s0*g + b0) + b1;
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = s3*tanhf(s2*u + b2) + b3;

        dst[row*ne0 + i0] = ggml_cuda_cast<T>(__fmul_rn(__fmul_rn(act, sig), lin));
    }
}

template <typename T>
static void situ_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    const int64_t ne0   = gate->ne[0];
    const int64_t nrows = ggml_nrows(gate);
    const size_t  ts    = sizeof(T);

    const int  block_size = 256;
    const dim3 grid((ne0 + block_size - 1)/block_size, std::min<int64_t>(nrows, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(situ<T>, params,
            (const T *) gate->data, (const T *) up->data, (T *) dst->data, (int) ne0, (int) gate->ne[1], (int) gate->ne[2], nrows,
            (int64_t) (gate->nb[1]/ts), (int64_t) (gate->nb[2]/ts), (int64_t) (gate->nb[3]/ts),
            (int64_t) (up->nb[1]/ts), (int64_t) (up->nb[2]/ts), (int64_t) (up->nb[3]/ts),
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 || gate->type == GGML_TYPE_BF16);
    GGML_ASSERT(up->type == gate->type && dst->type == gate->type);
    GGML_ASSERT(gate->nb[0] == ggml_type_size(gate->type) && up->nb[0] == ggml_type_size(up->type) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst));

    if (gate->type == GGML_TYPE_BF16) {
        situ_launch<nv_bfloat16>(ctx, gate, up, s, b, dst);
    } else {
        situ_launch<float>(ctx, gate, up, s, b, dst);
    }
}

// one thread per (channel, run of tokens of one sequence). the last K columns of x stay in registers, right-aligned in
// M = GGML_CUDA_SHORT_CONV_MAX_K slots with zero weights in front, so K needs no template and the sums keep their order.
// a thread reads cur at a token before it writes dst there and never again, so dst may be cur itself when a thread has
// the whole sequence
template <bool has_dyn, bool has_res>
static __global__ void short_conv_f32(const ggml_cuda_short_conv_args a) {
    ggml_cuda_pdl_lc();
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int K  = a.K;
    const int K1 = K - 1;
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= a.C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? a.w[c*K + m - (M - K)] : 0.0f;
    }

    const int n_runs = (a.Ts + a.run - 1)/a.run;
    for (int r = blockIdx.y; r < a.S*n_runs; r += gridDim.y) {
        const int s  = r / n_runs;
        const int t0 = (r - s*n_runs)*a.run;
        const int t1 = min(t0 + a.run, a.Ts);

        const float * pc = a.past + c*a.past_s1 + s*a.past_s2;
        const float * xc = a.cur + (int64_t) s*a.Ts*a.C + c;

        // x[M - K + k] is column ts + k of [past; cur^T]
        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m] = j < 0 ? 0.0f : j < K1 ? pc[j] : xc[(int64_t) (j - K1)*a.C];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s*a.Ts + ts;

            x[M - 1] = xc[(int64_t) ts*a.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m]*w[m];
            }

            if constexpr (has_dyn) {
                const float * d = a.dyn + t*a.dyn_s1 + (c / (a.C / a.n_heads))*K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], d[lag]));
                    }
                }
            }

            float o = a.scale*__fadd_rn(x[M - 1], y) + a.bias;
            if constexpr (has_res) {
                o = __fadd_rn(a.res[t*a.C + c], o);
            }
            a.dst[t*a.C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            // x now holds the K - 1 columns that end at token ts: the conv state of slot Ts - 1 - ts, if it is kept
            if (ts >= a.Ts - a.kw) {
                float * st = a.state + (a.Ts - 1 - ts)*a.state_slot_s + c*a.state_ch_s + s*a.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    }
}

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_CUDA_SHORT_CONV_MAX_K);

    const int  block_size = 128;
    const int  n_runs     = (a.Ts + a.run - 1)/a.run;
    const dim3 grid((a.C + block_size - 1)/block_size, std::min(a.S*n_runs, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    if (a.dyn) {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<true, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<true, false>, params, a);
        }
    } else {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<false, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<false, false>, params, a);
        }
    }
}

// ggml_cuda_memcpy_1 is not used here: its __restrict__ pointers give read-only loads, which are not safe with PDL
template <int VEC, typename T>
static __device__ __forceinline__ void depth_mix_load(float (&v)[VEC], const T * x) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>, "depth_mix: T must be float or nv_bfloat16");
    if constexpr (VEC == 4 && std::is_same_v<T, float>) {
        const float4 x4 = *(const float4 *) x;
        v[0] = x4.x;
        v[1] = x4.y;
        v[2] = x4.z;
        v[3] = x4.w;
    } else if constexpr (VEC == 4) {
        __align__(8) nv_bfloat162 x4[2];
        *(uint2 *) x4 = *(const uint2 *) x;
        const float2 lo = ggml_cuda_cast<float2>(x4[0]);
        const float2 hi = ggml_cuda_cast<float2>(x4[1]);
        v[0] = lo.x;
        v[1] = lo.y;
        v[2] = hi.x;
        v[3] = hi.y;
    } else {
        v[0] = ggml_cuda_cast<float>(x[0]);
    }
}

template <int VEC, typename T>
static __device__ __forceinline__ void depth_mix_store(T * x, const float (&v)[VEC]) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>, "depth_mix: T must be float or nv_bfloat16");
    if constexpr (VEC == 4 && std::is_same_v<T, float>) {
        *(float4 *) x = make_float4(v[0], v[1], v[2], v[3]);
    } else if constexpr (VEC == 4) {
        const __align__(8) nv_bfloat16 x4[4] = {
            ggml_cuda_cast<nv_bfloat16>(v[0]), ggml_cuda_cast<nv_bfloat16>(v[1]), ggml_cuda_cast<nv_bfloat16>(v[2]), ggml_cuda_cast<nv_bfloat16>(v[3]) };
        *(uint2 *) x = *(const uint2 *) x4;
    } else {
        x[0] = ggml_cuda_cast<T>(v[0]);
    }
}

// one block per (query, token): the dot products of the B stack rows and of cur with the query, the softmax over the
// B + 1 rows and the weighted sum; the norm of cur is a scale of its dot product
// a thread takes VEC adjacent elements per access, VEC = 4 needs n % 4 == 0 and rows aligned to 4 elements
// T_in: the type of the stack and of cur, T_out: the type of dst (float or nv_bfloat16), the math is F32
template <int block_size, int VEC, typename T_in, typename T_out>
static __global__ void depth_mix(
        const T_in * stack, const T_in * cur, const float * query, T_out * dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = block_size/WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * qv = query + q*query_s1;
    const T_in  * st = stack + t*stack_s2;
    const T_in  * xc = cur   + t*cur_s1;

    // [0, B): the stack rows, MAX: cur, MAX + 1: the sum of squares of cur
    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float qi[VEC];
        depth_mix_load(qi, qv + i);
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    acc[r] += si[j]*qi[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            acc[MAX]     += xi[j]*qi[j];
            acc[MAX + 1] += xi[j]*xi[j];
        }
    }

    __shared__ float s_acc[NW][MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                acc[r] += s_acc[w][r];
            }
        }
    }

    const float sc = norm_cur ? rsqrtf(acc[MAX + 1]/n + eps) : 1.0f;

    float mx = scale*(sc*acc[MAX]);
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale*(sc*acc[MAX]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;

    const float inv = 1.0f/sum;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float o[VEC] = {0.0f};
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    o[j] += acc[r]*si[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            o[j] += p_cur*xi[j];
        }

        // dst is [n, Q, T]
        depth_mix_store(dst + ((int64_t) t*Q + q)*n + i, o);
    }
}

// depth_mix_f32 with each lane's loads issued up front: a lane reads its (at most iters) elements of every row before it
// adds them, so the few blocks of a decode step wait for memory once instead of once per element.  Same lanes, same
// sums in the same order: bit-identical to the scalar (VEC = 1) depth_mix_f32.  dst must not overlap the inputs (the fusion checks that).
template <int block_size, int iters>
static __global__ void depth_mix_pre_f32(
        const float * __restrict__ stack, const float * __restrict__ cur, const float * __restrict__ query,
        float * __restrict__ dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = block_size/WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * qv = query + q*query_s1;
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    float qr[iters];
    float xr[iters];
#pragma unroll
    for (int k = 0; k < iters; ++k) {
        const int i = tid + k*block_size;
        qr[k] = i < n ? qv[i] : 0.0f;
        xr[k] = i < n ? xc[i] : 0.0f;
    }

#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            float v[iters];
#pragma unroll
            for (int k = 0; k < iters; ++k) {
                const int i = tid + k*block_size;
                v[k] = i < n ? st[r*stack_s1 + i] : 0.0f;
            }
#pragma unroll
            for (int k = 0; k < iters; ++k) {
                if (tid + k*block_size < n) {
                    acc[r] += v[k]*qr[k];
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < iters; ++k) {
        if (tid + k*block_size < n) {
            acc[MAX]     += xr[k]*qr[k];
            acc[MAX + 1] += xr[k]*xr[k];
        }
    }

    __shared__ float s_acc[NW][MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                acc[r] += s_acc[w][r];
            }
        }
    }

    const float sc = norm_cur ? rsqrtf(acc[MAX + 1]/n + eps) : 1.0f;

    float mx = scale*(sc*acc[MAX]);
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale*(sc*acc[MAX]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;

    const float inv = 1.0f/sum;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    float o[iters];
#pragma unroll
    for (int k = 0; k < iters; ++k) {
        o[k] = 0.0f;
    }
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            float v[iters];
#pragma unroll
            for (int k = 0; k < iters; ++k) {
                const int i = tid + k*block_size;
                v[k] = i < n ? st[r*stack_s1 + i] : 0.0f;
            }
#pragma unroll
            for (int k = 0; k < iters; ++k) {
                o[k] += acc[r]*v[k];
            }
        }
    }
#pragma unroll
    for (int k = 0; k < iters; ++k) {
        const int i = tid + k*block_size;
        if (i < n) {
            dst[((int64_t) t*Q + q)*n + i] = o[k] + p_cur*xr[k];
        }
    }
}

// GGML_CUDA_DEPTH_MIX_PRE unset: RDNA3_0, RDNA3_5 and RDNA4; =1: every arch; =0: off
static int ggml_cuda_depth_mix_pre_mode() {
    const char * e = getenv("GGML_CUDA_DEPTH_MIX_PRE");
    return e == nullptr ? -1 : atoi(e);
}

// GGML_CUDA_FUSE_TRACE=1 (presence-only): one line per process per (n, B, Q, T) that takes the preloading depth mix.  The
// kernel is bit-identical to the scalar (VEC = 1) depth_mix_f32, so the census is what tells an arm that took it from one that did not.
static void depth_mix_pre_trace(int64_t n, int64_t B, int64_t Q, int64_t T) {
    static const bool on = getenv("GGML_CUDA_FUSE_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::map<std::string, int> seen;
    const std::string k = std::to_string((long long) n) + "/" + std::to_string((long long) B) + "/" +
                          std::to_string((long long) Q) + "/" + std::to_string((long long) T);
    if (seen.emplace(k, 1).second) {
        GGML_LOG_WARN("FUSE_TRACE DEPTH_MIX_PRE n=%lld B=%lld Q=%lld T=%lld (preloading depth mix)\n",
                (long long) n, (long long) B, (long long) Q, (long long) T);
    }
}

template <typename T_in, typename T_out>
static void depth_mix_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    const int  block_size = 192;
    const dim3 grid(Q, T, 1);

    // vector accesses of 4 elements: n, the row strides and the base addresses must be multiples of 4 elements
    const bool use_vec4 = n % 4 == 0 && (stack->nb[1] | stack->nb[2] | cur->nb[2]) % (4*sizeof(T_in)) == 0 && query->nb[1] % 16 == 0 &&
        ((uintptr_t) stack->data | (uintptr_t) cur->data) % (4*sizeof(T_in)) == 0 && (uintptr_t) query->data % 16 == 0 &&
        (uintptr_t) dst->data % (4*sizeof(T_out)) == 0;
    auto kernel = use_vec4 ? depth_mix<block_size, 4, T_in, T_out> : depth_mix<block_size, 1, T_in, T_out>;

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(kernel, params,
            (const T_in *) stack->data, (const T_in *) cur->data, (const float *) query->data, (T_out *) dst->data,
            (int) n, (int) B, (int) Q,
            (int64_t) (stack->nb[1]/sizeof(T_in)), (int64_t) (stack->nb[2]/sizeof(T_in)),
            (int64_t) (cur->nb[2]/sizeof(T_in)), (int64_t) (query->nb[1]/sizeof(float)),
            norm_cur, eps, scale);
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT((stack->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) ||
                (stack->type == GGML_TYPE_BF16 && (dst->type == GGML_TYPE_BF16 || dst->type == GGML_TYPE_F32)));
    GGML_ASSERT(cur->type == stack->type && query->type == GGML_TYPE_F32);
    GGML_ASSERT(stack->nb[0] == ggml_type_size(stack->type) && cur->nb[0] == ggml_type_size(cur->type) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == n && dst->ne[1] == Q && dst->ne[2] == T);
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    if (stack->type == GGML_TYPE_F32) {
        // the delivery's preloading depth mix (decode/verify widths) was measured at 256 threads and covers
        // n <= 12*pre_block_size; keeping it separate leaves the preloading band bit-for-bit as it was
        const int  pre_block_size = 256;
        const dim3 grid(Q, T, 1);

        // decode and verify widths (few blocks, so each waits on memory alone): the preloading kernel
        static const int pre_mode = ggml_cuda_depth_mix_pre_mode();
        const int  pre_cc   = ggml_cuda_info().devices[ctx.device].cc;
        // the arch default is the three RDNA arches the kernel was bit-compared on (gfx1201 +11.2 %, gfx1100 and gfx1151
        // both measured); RDNA2/CDNA and the non-AMD backends keep stock behaviour, where a contraction difference is a
        // last-bit answer change nobody has compared (=1 is the escape hatch)
        const bool pre_rdna = GGML_CUDA_CC_IS_RDNA3_0(pre_cc) || GGML_CUDA_CC_IS_RDNA3_5(pre_cc) || GGML_CUDA_CC_IS_RDNA4(pre_cc);
        const bool pre_arch = pre_mode == 1 || (pre_mode == -1 && pre_rdna);
        const bool pre_band = T <= 8 && n <= 12*pre_block_size;

        if (pre_arch && pre_band) {
            const bool small = n <= 8*pre_block_size;
            auto pre_kernel = small ? depth_mix_pre_f32<pre_block_size, 8> : depth_mix_pre_f32<pre_block_size, 12>;
            depth_mix_pre_trace(n, B, Q, T);
            const ggml_cuda_kernel_launch_params pre_params(grid, dim3(pre_block_size, 1, 1), 0, ctx.stream());
            ggml_cuda_kernel_launch(pre_kernel, pre_params,
                    (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                    (int) n, (int) B, (int) Q,
                    (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
                    (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
                    norm_cur, eps, scale);
            return;
        }
        if (pre_band && pre_rdna) {
            // The preloading kernel's per-lane order is the scalar (VEC = 1) loop at pre_block_size.  On the RDNA
            // arches that default to preloading, the --pre=0 arm must stay bit-identical to that kernel: upstream's
            // 192-thread vectorised kernel accumulates in a different per-thread order, so keep the band on the
            // matching scalar kernel instead (bit-identical to depth_mix_pre_f32, and independent of pointer alignment).
            const ggml_cuda_kernel_launch_params pre_params(grid, dim3(pre_block_size, 1, 1), 0, ctx.stream());
            ggml_cuda_kernel_launch(depth_mix<pre_block_size, 1, float, float>, pre_params,
                    (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
                    (int) n, (int) B, (int) Q,
                    (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
                    (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
                    norm_cur, eps, scale);
            return;
        }
        // the stock F32 vectorised path (upstream's depth_mix<block_size, VEC, float, float>, 192 threads)
        depth_mix_launch<float, float>(ctx, stack, cur, norm_cur, eps, query, scale, dst);
    } else if (dst->type == GGML_TYPE_BF16) {
        depth_mix_launch<nv_bfloat16, nv_bfloat16>(ctx, stack, cur, norm_cur, eps, query, scale, dst);
    } else {
        depth_mix_launch<nv_bfloat16, float>(ctx, stack, cur, norm_cur, eps, query, scale, dst);
    }
}

// one block per (rank row, token): the sums of squares of cur and msg and their dot products with the two halves of the row
template <int block_size>
static __global__ void loop_ctrl_down_f32(
        const float * cur, const float * msg, const float * w, float * gate, const int n, const int64_t cur_s0, const int64_t cur_s1,
        const int64_t msg_s0, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * xc = cur + t*cur_s1;
    const float * xm = msg + t*msg_s1;
    const float * wr = w   + r*w_s1;

    // the token 0 block prefetches the constant row into L2 while the previous kernel runs, one prefetch per 32 byte sector
    if (t == 0) {
        for (int k = tid*8; k < 2*n; k += block_size*8) {
            ggml_cuda_prefetch_l2(wr + k);
        }
    }

    ggml_cuda_pdl_sync();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    for (int i = tid; i < n; i += block_size) {
        const float c = xc[i*cur_s0];
        const float m = xm[i*msg_s0];
        ss.x += c*c;
        ss.y += m*m;
        dd.x += wr[i]*c;
        dd.y += wr[n + i]*m;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        gate[t*gate_s1 + r] = rsqrtf(ss.x/n + eps)*dd.x + rsqrtf(ss.y/n + eps)*dd.y;
    }
}

// one warp per (output channel, token): the gain and forget dot products over the rank and the combine
static __global__ void loop_ctrl_up_f32(
        const float * cur, const float * msg, const float * gate, const float * wg, const float * wf, float * dst,
        const int n, const int rank, const int64_t cur_s0, const int64_t cur_s1, const int64_t msg_s0, const int64_t msg_s1,
        const int64_t gate_s1, const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    const int i    = blockIdx.x*blockDim.y + threadIdx.y;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    // the token 0 warps prefetch the constant weight rows into L2 while the down kernel runs, one prefetch per 32 byte sector
    if (t == 0 && i < n) {
        for (int k = lane*8; k < rank; k += WARP_SIZE*8) {
            ggml_cuda_prefetch_l2(wg + i*wg_s1 + k);
            ggml_cuda_prefetch_l2(wf + i*wf_s1 + k);
        }
    }

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    const float * gt = gate + t*gate_s1;
    const float   c  = cur[t*cur_s1 + i*cur_s0];
    const float   m  = msg[t*msg_s1 + i*msg_s0];

    float g = 0.0f;
    float f = 0.0f;
    for (int k = lane; k < rank; k += WARP_SIZE) {
        const float x = gt[k];
        g += wg[i*wg_s1 + k]*x;
        f += wf[i*wf_s1 + k]*x;
    }
    g = warp_reduce_sum(g);
    f = warp_reduce_sum(f);

    if (lane == 0) {
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[t*dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

// the strides in elements between the channels and the tokens of x, which is [n, T] or [1, n, T]
static void loop_ctrl_strides(const ggml_tensor * x, const int64_t n, const int64_t T, int64_t & s0, int64_t & s1) {
    const int d = x->ne[0] == n && x->ne[1] == T ? 0 : 1;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[d] == n && x->ne[d + 1] == T && ggml_nelements(x) == n*T);
    GGML_ASSERT(x->nb[d] % sizeof(float) == 0 && x->nb[d + 1] % sizeof(float) == 0);
    s0 = x->nb[d]/sizeof(float);
    s1 = x->nb[d + 1]/sizeof(float);
}

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int64_t n    = dst->ne[0];
    const int64_t T    = dst->ne[1];
    const int64_t rank = w_down->ne[1];

    GGML_ASSERT(gate->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS);

    int64_t cur_s0, cur_s1, msg_s0, msg_s1;
    loop_ctrl_strides(cur, n, T, cur_s0, cur_s1);
    loop_ctrl_strides(msg, n, T, msg_s0, msg_s1);

    cudaStream_t stream = ctx.stream();

    {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_down_f32<block_size>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data, (int) n,
                cur_s0, cur_s1, msg_s0, msg_s1, (int64_t) (w_down->nb[1]/sizeof(float)), (int64_t) (gate->nb[1]/sizeof(float)), eps);
    }
    {
        const int rows_per_block = 8;
        const ggml_cuda_kernel_launch_params params(dim3((n + rows_per_block - 1)/rows_per_block, T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_f32, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data, (int) n, (int) rank,
                cur_s0, cur_s1, msg_s0, msg_s1, (int64_t) (gate->nb[1]/sizeof(float)),
                (int64_t) (w_gain->nb[1]/sizeof(float)), (int64_t) (w_forget->nb[1]/sizeof(float)), (int64_t) (dst->nb[1]/sizeof(float)));
    }
}

// FILL and the independent PAD after it in one launch: the constant as fill_kernel writes it, the copy and the zeros as
// pad_f32 writes them.  The matcher (ggml-cuda-try-fuse.cu) has checked the shape: a right pad of the first two dims with
// no wrap, an F32 contiguous output, and nothing shared between the two nodes.  No PDL: the kernel writes two buffers, so
// an early start would have to grid-dependency-sync before its first store, and the fusion already removes a launch.
static __global__ void fill_pad_f32(float * __restrict__ fdst, const int64_t nf, const float c,
        const float * __restrict__ src, const int64_t s01, float * __restrict__ pdst, const int ne0, const int ne1,
        const int ne00, const int ne01) {
    const int64_t idx = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (idx < nf) {
        fdst[idx] = c;
    }
    if (idx < (int64_t) ne0*ne1) {
        const int i0 = (int) (idx % ne0);
        const int i1 = (int) (idx / ne0);
        pdst[idx] = i0 < ne00 && i1 < ne01 ? src[i1*s01 + i0] : 0.0f;
    }
}

void ggml_cuda_op_fill_pad(ggml_backend_cuda_context & ctx, const ggml_tensor * fill, const ggml_tensor * pad) {
    const ggml_tensor * src = pad->src[0];
    const int64_t nf = ggml_nelements(fill);
    const int64_t np = ggml_nelements(pad);
    const int64_t nt = std::max(nf, np);
    const int     bs = 256;
    fill_pad_f32<<<(unsigned) ((nt + bs - 1)/bs), bs, 0, ctx.stream()>>>(
            (float *) fill->data, nf, ggml_get_op_params_f32(fill, 0),
            (const float *) src->data, (int64_t) (src->nb[1]/sizeof(float)), (float *) pad->data,
            (int) pad->ne[0], (int) pad->ne[1], (int) src->ne[0], (int) src->ne[1]);
    CUDA_CHECK(cudaGetLastError());
}


// one thread per bias row j, keeping its K <= GGML_CUDA_REL_BIAS_MAX_K weights in registers; a block takes the columns in tiles of REL_BIAS_COLS
// the dot product is full FP32 in k order, while the unfused MUL_MAT may use TF32 in cuBLAS, so the result is not bit-identical
static constexpr int REL_BIAS_COLS = 8;

static __global__ void rel_bias_f32(const float * w, const float * r, const float * s, float * dst,
        const int K, const int nrows_w, const int nrows, const int64_t ncols) {
    __shared__ float r_tile[REL_BIAS_COLS][GGML_CUDA_REL_BIAS_MAX_K];
    __shared__ float s_tile[REL_BIAS_COLS];

    ggml_cuda_pdl_lc();
    const int j = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    float wj[GGML_CUDA_REL_BIAS_MAX_K];
#pragma unroll
    for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
        wj[k] = k < K && j < nrows_w ? w[(int64_t) j*K + k] : 0.0f;
    }

    for (int64_t c0 = (int64_t) blockIdx.y*REL_BIAS_COLS; c0 < ncols; c0 += (int64_t) gridDim.y*REL_BIAS_COLS) {
        const int nc = (int) min((int64_t) REL_BIAS_COLS, ncols - c0);

        __syncthreads();
        for (int t = threadIdx.x; t < nc*K; t += blockDim.x) {
            r_tile[t/K][t%K] = r[c0*K + t];
        }
        for (int t = threadIdx.x; t < nc; t += blockDim.x) {
            s_tile[t] = s[c0 + t];
        }
        __syncthreads();

        if (j >= nrows) {
            continue;
        }
        for (int c = 0; c < nc; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
                if (k < K) {
                    acc += wj[k]*r_tile[c][k];
                }
            }
            dst[(c0 + c)*nrows + j] = acc - s_tile[c];
        }
    }
}

void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r, const ggml_tensor * s,
        ggml_tensor * dst) {
    GGML_ASSERT(w->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 && s->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(r) && ggml_is_contiguous(s) && ggml_is_contiguous(dst));

    const int     K     = (int) w->ne[0];
    const int     nrows = (int) dst->ne[0];
    const int64_t ncols = ggml_nrows(dst);
    GGML_ASSERT(K <= GGML_CUDA_REL_BIAS_MAX_K && r->ne[0] == K && w->ne[1] <= nrows && ggml_nelements(s) == ncols);

    const int  block_size = 64;
    // grid.y at most the SM count, so with more column tiles than SMs a block reuses the weights in its registers across tiles
    const int  nsm        = ggml_cuda_info().devices[ctx.device].nsm;
    const dim3 grid((nrows + block_size - 1)/block_size, (unsigned) std::min<int64_t>((ncols + REL_BIAS_COLS - 1)/REL_BIAS_COLS, nsm), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(rel_bias_f32, params,
            (const float *) w->data, (const float *) r->data, (const float *) s->data, (float *) dst->data, K, (int) w->ne[1], nrows, ncols);
}
int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

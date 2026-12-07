#include "common-launch.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "lightning-indexer.cuh"
#include "ggml-ext.h"
#include "mma.cuh"
#include "fattn-vec-quant.cuh"
#include "convert.cuh"
#include "mma.cuh"

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv]);
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + __half2float(m_base[i_kv]);
        }
    }
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

static void ggml_cuda_lightning_indexer_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // qwen4exp's QSA indexer scorer shape.  The RDNA3_5 WMMA kernel (supports_indexer4) is the
        // fast path; this vec fallback keeps the op legal on every other backend/arch.
        {
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else {
        GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_lightning_indexer_generic_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}

// AMD (gfx1151, RDNA3_5) fused lightning-indexer kernel for the 4-head / 128-dim case.  The generic
// path above only instantiates n_head 32/64, but qwen4exp's QSA indexer scores with 4 heads, so the
// prefill score chain would otherwise run as mul_mat + relu + head-sum.  This kernel computes
// sum_h relu(q_h . k) * w_h + mask in one WMMA pass (weights all-ones / mask zero reproduces the
// chain), which is the fused op the QSA prefill scorer wants.
struct indexer_layout {
    size_t q1, q2, q3, k2, k3, w1, w3, m1, m3, d1, d3;
    int nq, nk, nm;
};

template <typename K>
__global__ __launch_bounds__(128) void qsa_indexer_wmma16_keyreg(
        const char * q, const char * k, const char * w, const char * mask,
        const int * cell_pos, const int * tok_lo, const int * tok_hi,
        char * dst, indexer_layout s) {
#if defined(AMD_WMMA_AVAILABLE) && (defined(RDNA3) || defined(RDNA4))
    using namespace ggml_cuda_mma;
#if defined(RDNA3)
    using AB=tile<16,8,half2,DATA_LAYOUT_I_MAJOR_MIRRORED>;
#else
    // RDNA4 (gfx12): A/B use the plain I_MAJOR layout ("two runs of four" per lane); the
    // MIRRORED layout is a gfx11 builtin only and has no RDNA4 device code.
    using AB=tile<16,8,half2,DATA_LAYOUT_I_MAJOR>;
#endif
    using C=tile<16,16,float,DATA_LAYOUT_J_MAJOR>;
    const int warp=threadIdx.y,lane=threadIdx.x,tid=warp*32+lane;
    const int qfirst=int(blockIdx.y)*16,kfirst=int(blockIdx.x)*64,stream=blockIdx.z;
    __shared__ half2 query_tile[16][260];
#pragma unroll 1
    for(int i=tid;i<16*128;i+=128) {
        const int row=i/128,col=4*(i%128),token=qfirst+row;
        float4 value=make_float4(0,0,0,0);
        if(token<s.nq) {
            const float * src=(const float *)(q+size_t(stream)*s.q3+size_t(token)*s.q2+size_t(col/128)*s.q1);
            const int d=col%128;
            value=make_float4(src[d],src[d+1],src[d+2],src[d+3]);
        }
        query_tile[row][col/2]=__float22half2_rn(make_float2(value.x,value.y));
        query_tile[row][col/2+1]=__float22half2_rn(make_float2(value.z,value.w));
    }
    AB keys[8];
#pragma unroll
    for(int part=0;part<8;++part) {
#pragma unroll
        for(int l=0;l<AB::ne;++l) {
            const int key=kfirst+warp*16+AB::get_i(l),d=part*16+2*AB::get_j(l);
            float2 value=make_float2(0,0);
            if(key<s.nk) {
                const char * row=k+size_t(stream)*s.k3+size_t(key)*s.k2;
                if constexpr(std::is_same_v<K,block_q8_0>) {
                    // d is even, so the pair is one aligned 16-bit load
                    const block_q8_0 & b=((const block_q8_0 *)row)[d/QK8_0];
                    const int v=*(const int16_t *)(b.qs+d%QK8_0);
                    const float scale=float(*(const half *)&b.d);
                    value=make_float2(float(int8_t(v))*scale,float(v>>8)*scale);
                } else {
                    const K * src=(const K *)row;
                    value=make_float2(float(src[d]),float(src[d+1]));
                }
            }
            keys[part].x[l]=__float22half2_rn(value);
        }
    }
    __syncthreads();
    C acc[4];
#pragma unroll
    for(int head=0;head<4;++head) {
#pragma unroll
        for(int l=0;l<C::ne;++l) acc[head].x[l]=0.0f;
    }
#pragma unroll
    for(int part=0;part<8;++part) {
#pragma unroll
        for(int head=0;head<4;++head) {
            AB query;
#pragma unroll
            for(int l=0;l<AB::ne;++l) query.x[l]=query_tile[AB::get_i(l)][head*64+part*8+AB::get_j(l)];
            mma(acc[head],query,keys[part]);
        }
    }
#pragma unroll
    for(int l=0;l<C::ne;++l) {
        const int token=qfirst+C::get_i(l),key=kfirst+warp*16+C::get_j(l);
        if(token<s.nq && key<s.nk) {
            const float * wr=(const float *)(w+size_t(stream)*s.w3+size_t(token)*s.w1);
            float value=0.0f;
#pragma unroll
            for(int head=0;head<4;++head) value+=fmaxf(acc[head].x[l],0.0f)*wr[head];
            if(cell_pos) {
                const int p=cell_pos[key];
                if(p < tok_lo[token] || p > tok_hi[token]) value=-INFINITY;
            } else {
                const half * mr=(const half *)(mask+size_t(stream%s.nm)*s.m3+size_t(token)*s.m1);
                value+=float(mr[key]);
            }
            float * out=(float *)(dst+size_t(stream)*s.d3+size_t(token)*s.d1);
            out[key]=value;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// RDNA4 arms of the kernel above, bit-identical to it: every score is the same chain of WMMAs (parts 0..7 of one
// head), relu, head sum and mask add, only the tile a (token, head) row lands in and the memory accesses differ.
//   qsa_indexer_gfx12_batch: a warp keeps KT tiles of 16 keys in registers and walks TT tiles of 16 tokens
//   qsa_indexer_gfx12_pack:  at most 16 tokens, a WMMA tile holds 4 tokens x 4 heads, no shared memory
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
using qsa_ab=ggml_cuda_mma::tile<16,8,half2,ggml_cuda_mma::DATA_LAYOUT_I_MAJOR>;
using qsa_c =ggml_cuda_mma::tile<16,16,float,ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;

// one lane's share of a 16 key tile: the 8 dims part*16+8*(lane/16).. of key lane%16 for the 8 parts, kept as loaded
template <typename K> struct qsa_key_raw {
    uint4 x[8*sizeof(K)/2];
    __device__ __forceinline__ void load(const char * row,int seg) {
#pragma unroll
        for(int i=0;i<8;++i) {
#pragma unroll
            for(int j=0;j<int(sizeof(K)/2);++j) x[i*(sizeof(K)/2)+j]=*(const uint4 *)(row+(i*16+seg*8)*sizeof(K)+j*16);
        }
    }
    __device__ __forceinline__ void get(int part,qsa_ab & t) const {
        if constexpr(std::is_same_v<K,half>) {
            reinterpret_cast<uint4 &>(t.x[0])=x[part];
        } else {
            const float4 a=reinterpret_cast<const float4 &>(x[2*part]),b=reinterpret_cast<const float4 &>(x[2*part+1]);
            t.x[0]=__float22half2_rn(make_float2(a.x,a.y));
            t.x[1]=__float22half2_rn(make_float2(a.z,a.w));
            t.x[2]=__float22half2_rn(make_float2(b.x,b.y));
            t.x[3]=__float22half2_rn(make_float2(b.z,b.w));
        }
    }
};
template <> struct qsa_key_raw<block_q8_0> {
    uint2 x[8];
    half d[4];
    __device__ __forceinline__ void load(const char * row,int seg) {
#pragma unroll
        for(int b=0;b<4;++b) {
            const char * p=row+b*sizeof(block_q8_0);
            d[b]=*(const half *)p;
            x[2*b  ]=*(const uint2 *)(p+2+seg*8);
            x[2*b+1]=*(const uint2 *)(p+2+seg*8+16);
        }
    }
    __device__ __forceinline__ void get(int part,qsa_ab & t) const {
        const float scale=float(d[part/2]);
        const int v[2]={int(x[part].x),int(x[part].y)};
#pragma unroll
        for(int i=0;i<4;++i) {
            const int s=v[i/2]>>(16*(i%2));
            t.x[i]=__float22half2_rn(make_float2(float(int8_t(s))*scale,float(int8_t(s>>8))*scale));
        }
    }
};

// 8 mask values (read once, so loaded with the non-temporal hint) or 4 scores
using qsa_u4=unsigned __attribute__((ext_vector_type(4)));

// stores a lane's 8 scores of 4 key tiles (64 bytes apart) back to back, as regular data for the near caches and
// non-temporal for the far one: the kernel never reads them again. A cache hint only, 2.40 instead of 2.46 ms for 1024
// tokens x 221184 keys. In assembly as no builtin emits it: __builtin_nontemporal_store is TH_STORE_NT, 3.28 ms
static __device__ __forceinline__ void qsa_store_scores(char * out,const qsa_u4 (&r)[4][2]) {
    __asm__ volatile(
        "s_clause 0x7\n\t"
        "global_store_b128 %0, %1, off offset:0 th:TH_STORE_RT_NT\n\t"
        "global_store_b128 %0, %2, off offset:16 th:TH_STORE_RT_NT\n\t"
        "global_store_b128 %0, %3, off offset:64 th:TH_STORE_RT_NT\n\t"
        "global_store_b128 %0, %4, off offset:80 th:TH_STORE_RT_NT\n\t"
        "global_store_b128 %0, %5, off offset:128 th:TH_STORE_RT_NT\n\t"
        "global_store_b128 %0, %6, off offset:144 th:TH_STORE_RT_NT\n\t"
        "global_store_b128 %0, %7, off offset:192 th:TH_STORE_RT_NT\n\t"
        "global_store_b128 %0, %8, off offset:208 th:TH_STORE_RT_NT"
        ::"v"(out),"v"(r[0][0]),"v"(r[0][1]),"v"(r[1][0]),"v"(r[1][1]),"v"(r[2][0]),"v"(r[2][1]),"v"(r[3][0]),"v"(r[3][1]):"memory");
}

// orders shared memory only, global loads and stores stay in flight
static __device__ __forceinline__ void qsa_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup","local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup","local");
}
#endif

// DERIVED: no mask, a key is visible to a token when tok_lo <= cell_pos <= tok_hi (one stream)
template <typename K,int W,int KT,int TT,bool DERIVED>
__global__ __launch_bounds__(W*32) void qsa_indexer_gfx12_batch(
        const char * q, const char * k, const char * w, const char * mask,
        const int * cell_pos, const int * tok_lo, const int * tok_hi,
        char * dst, indexer_layout s) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    static_assert(W>=4 && 32%W==0); // a warp stages query parts of one head
    static_assert(KT==4);           // qsa_store_scores
    constexpr int HPW=32/W;
    // the warp index is the same for the whole wave: in a scalar register all tile addresses are scalar too
    const int warp=__builtin_amdgcn_readfirstlane(threadIdx.y),lane=threadIdx.x,row=lane%16,seg=lane/16;
    const int kfirst=(int(blockIdx.y)*W+warp)*KT*16,stream=blockIdx.z;
    const int tfirst=int(blockIdx.x)*TT*16,tlast=min(tfirst+TT*16,s.nq);
    const bool kfull=kfirst+KT*16<=s.nk;
    q+=size_t(stream)*s.q3; k+=size_t(stream)*s.k3; w+=size_t(stream)*s.w3;
    if constexpr(!DERIVED) mask+=size_t(stream%s.nm)*s.m3+size_t(kfirst)*sizeof(half);
    dst+=size_t(stream)*s.d3+size_t(kfirst)*sizeof(float);

    // [head*8+part][lane]: a lane's query fragment is one aligned 16 byte load
    __shared__ uint4 query_tile[32][32];

    // rows past the last key or token repeat it, their scores are never stored
    qsa_ab keys[KT][8];
    {
        qsa_key_raw<K> raw[KT];
#pragma unroll
        for(int t=0;t<KT;++t) raw[t].load(k+size_t(min(kfirst+t*16+row,s.nk-1))*s.k2,seg);
#pragma unroll
        for(int t=0;t<KT;++t) {
#pragma unroll
            for(int part=0;part<8;++part) raw[t].get(part,keys[t][part]);
        }
    }

    // A = keys, B = queries of one head: a lane holds the scores of keys 8*seg.. (8 in a row) for token row
    for(int t0=tfirst;t0<tlast;t0+=16) {
        const int rowc=t0+16<=s.nq?row:min(row,s.nq-1-t0);
        const char * msrc=DERIVED?nullptr:mask+size_t(t0)*s.m1+(size_t(rowc)*s.m1+size_t(seg*16));
        const int lo=DERIVED?tok_lo[t0+rowc]:0,hi=DERIVED?tok_hi[t0+rowc]:0;
        const char * qsrc=q+size_t(t0)*s.q2+size_t(warp*HPW/8)*s.q1+size_t(warp*HPW%8*64)+(size_t(rowc)*s.q2+size_t(seg*32));
        float4 qraw[HPW][2];
#pragma unroll
        for(int i=0;i<HPW;++i) {
            qraw[i][0]=*(const float4 *)(qsrc+i*64);
            qraw[i][1]=*(const float4 *)(qsrc+i*64+16);
        }
        const auto visible=[&](const int pos) { return pos>=lo && pos<=hi ? 0.0f : -INFINITY; };
        const float4 wv=*(const float4 *)(w+size_t(t0)*s.w1+size_t(rowc)*s.w1);

        // every warp is done with the previous query tile
        if(t0>tfirst) qsa_lds_barrier();
#pragma unroll
        for(int i=0;i<HPW;++i) {
            const float4 a=qraw[i][0],b=qraw[i][1];
            const half2 h[4]={__float22half2_rn(make_float2(a.x,a.y)),__float22half2_rn(make_float2(a.z,a.w)),
                              __float22half2_rn(make_float2(b.x,b.y)),__float22half2_rn(make_float2(b.z,b.w))};
            query_tile[warp*HPW+i][lane]=reinterpret_cast<const uint4 &>(h[0]);
        }
        qsa_lds_barrier();

        uint4 mraw[KT];
        int4 praw[KT][2];
        float value[KT][8];
#pragma unroll
        for(int t=0;t<KT;++t) {
#pragma unroll
            for(int l=0;l<8;++l) value[t][l]=0.0f;
        }
#pragma unroll
        for(int head=0;head<4;++head) {
            // only needed after the last head: loaded here they overlap the products (measured best of 10 positions)
            if(head==1 && kfull) {
#pragma unroll
                for(int t=0;t<KT;++t) {
                    if constexpr(DERIVED) {
                        praw[t][0]=*(const int4 *)(cell_pos+kfirst+t*16+seg*8);
                        praw[t][1]=*(const int4 *)(cell_pos+kfirst+t*16+seg*8+4);
                        continue;
                    }
                    const qsa_u4 z=__builtin_nontemporal_load((const qsa_u4 *)(msrc+t*32));
                    mraw[t]=make_uint4(z.x,z.y,z.z,z.w);
                }
            }
            qsa_c acc[KT];
#pragma unroll
            for(int t=0;t<KT;++t) {
#pragma unroll
                for(int l=0;l<8;++l) acc[t].x[l]=0.0f;
            }
#pragma unroll
            for(int part=0;part<8;++part) {
                qsa_ab query;
                reinterpret_cast<uint4 &>(query.x[0])=query_tile[head*8+part][lane];
#pragma unroll
                for(int t=0;t<KT;++t) ggml_cuda_mma::mma(acc[t],keys[t][part],query);
            }
            const float hw=head==0?wv.x:head==1?wv.y:head==2?wv.z:wv.w;
#pragma unroll
            for(int t=0;t<KT;++t) {
#pragma unroll
                for(int l=0;l<8;++l) {
                    value[t][l]+=fmaxf(acc[t].x[l],0.0f)*hw;
                    // ends the live range of the accumulator here: the compiler would keep all four heads
                    __asm__ volatile("":"+v"(value[t][l]));
                }
            }
        }
        if(t0+row<s.nq) {
            char * out=dst+size_t(t0)*s.d1+(size_t(row)*s.d1+size_t(seg*32));
            if(kfull) {
                qsa_u4 r[KT][2];
#pragma unroll
                for(int t=0;t<KT;++t) {
#pragma unroll
                    for(int l=0;l<8;++l) reinterpret_cast<float *>(&r[t][0])[l]=value[t][l]+(DERIVED?visible(((const int *)&praw[t][0])[l]):float(((const half *)&mraw[t])[l]));
                }
                qsa_store_scores(out,r);
            } else {
#pragma unroll
                for(int t=0;t<KT;++t) {
#pragma unroll
                    for(int l=0;l<8;++l) {
                        const int key=kfirst+t*16+seg*8+l;
                        if(key<s.nk) ((float *)(out+t*64))[l]=value[t][l]+(DERIVED?visible(cell_pos[key]):float(((const half *)(msrc+t*32))[l]));
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(q,k,w,mask,cell_pos,tok_lo,tok_hi,dst,s);
    NO_DEVICE_CODE;
#endif
}

template <typename K,int W,int KT>
__global__ __launch_bounds__(W*32) void qsa_indexer_gfx12_pack(
        const char * q, const char * k, const char * w, const char * mask,
        char * dst, indexer_layout s) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
    const int warp=threadIdx.y,lane=threadIdx.x,row=lane%16,seg=lane/16;
    const bool one=s.nq<=4; // the grid has the keys in x, otherwise the token packs, see the launch
    const int kfirst=(int(one?blockIdx.x:blockIdx.y)*W+warp)*KT*16,tfirst=one?0:int(blockIdx.x)*4,stream=blockIdx.z;
    if(kfirst>=s.nk) return;
    q+=size_t(stream)*s.q3; k+=size_t(stream)*s.k3; w+=size_t(stream)*s.w3;
    mask+=size_t(stream%s.nm)*s.m3; dst+=size_t(stream)*s.d3;

    // WMMA row 4*token+head; rows past the last key or token repeat it, their scores are never stored
    float4 qraw[8][2],wr[2];
    qsa_key_raw<K> raw[KT];
    half mraw[KT][2];
#pragma unroll
    for(int t=0;t<KT;++t) raw[t].load(k+size_t(min(kfirst+t*16+row,s.nk-1))*s.k2,seg);
    const char * qrow=q+size_t(min(tfirst+row/4,s.nq-1))*s.q2+size_t(row%4)*s.q1+size_t(seg*32);
#pragma unroll
    for(int part=0;part<8;++part) {
        qraw[part][0]=*(const float4 *)(qrow+part*64);
        qraw[part][1]=*(const float4 *)(qrow+part*64+16);
    }
#pragma unroll
    for(int i=0;i<2;++i) {
        const int token=min(tfirst+seg*2+i,s.nq-1);
        wr[i]=*(const float4 *)(w+size_t(token)*s.w1);
#pragma unroll
        for(int t=0;t<KT;++t) mraw[t][i]=((const half *)(mask+size_t(token)*s.m1))[min(kfirst+t*16+row,s.nk-1)];
    }

    qsa_c acc[KT];
#pragma unroll
    for(int t=0;t<KT;++t) {
#pragma unroll
        for(int l=0;l<8;++l) acc[t].x[l]=0.0f;
    }
#pragma unroll
    for(int part=0;part<8;++part) {
        const float4 a=qraw[part][0],b=qraw[part][1];
        qsa_ab query;
        query.x[0]=__float22half2_rn(make_float2(a.x,a.y));
        query.x[1]=__float22half2_rn(make_float2(a.z,a.w));
        query.x[2]=__float22half2_rn(make_float2(b.x,b.y));
        query.x[3]=__float22half2_rn(make_float2(b.z,b.w));
#pragma unroll
        for(int t=0;t<KT;++t) {
            qsa_ab key;
            raw[t].get(part,key);
            ggml_cuda_mma::mma(acc[t],query,key);
        }
    }
#pragma unroll
    for(int t=0;t<KT;++t) {
        const int key=kfirst+t*16+row;
#pragma unroll
        for(int i=0;i<2;++i) {
            const int token=tfirst+seg*2+i;
            const float hw[4]={wr[i].x,wr[i].y,wr[i].z,wr[i].w};
            float value=0.0f;
#pragma unroll
            for(int head=0;head<4;++head) value+=fmaxf(acc[t].x[4*i+head],0.0f)*hw[head];
            if(token<s.nq && key<s.nk) ((float *)(dst+size_t(token)*s.d1))[key]=value+float(mraw[t][i]);
        }
    }
#else
    GGML_UNUSED_VARS(q,k,w,mask,dst,s);
    NO_DEVICE_CODE;
#endif
}

template <typename K>
static void qsa_indexer_gfx12_launch(ggml_backend_cuda_context & ctx,const ggml_tensor * dst,const indexer_layout & s) {
    const char * q=(const char *)dst->src[0]->data, * k=(const char *)dst->src[1]->data;
    const ggml_tensor * mask=dst->src[3];
    const char * w=(const char *)dst->src[2]->data, * m=mask?(const char *)mask->data:nullptr;
    const int ns=int(dst->src[0]->ne[3]);
    // the token index runs first in both grids: blocks that share their keys run together and find them in the cache
    if(mask && s.nq<=16) {
        constexpr int W=1,KT=2;
        const int nkb=(s.nk+W*KT*16-1)/(W*KT*16);
        const dim3 grid(s.nq<=4?nkb:(s.nq+3)/4,s.nq<=4?1:nkb,ns),block(32,W);
        // 10.5 KB of shared memory per block, not used: it caps a WGP at 12 waves. The registers allow four
        // times as many, but these spread the DRAM accesses and are slower
        ggml_cuda_kernel_launch_params launch(grid,block,10752,ctx.stream());
        ggml_cuda_kernel_launch(qsa_indexer_gfx12_pack<K,W,KT>,launch,q,k,w,m,(char *)dst->data,s);
    } else {
        constexpr int W=8,KT=4,TT=32;
        const dim3 grid((s.nq+TT*16-1)/(TT*16),(s.nk+W*KT*16-1)/(W*KT*16),ns),block(32,W);
        ggml_cuda_kernel_launch_params launch(grid,block,0,ctx.stream());
        if(mask) {
            ggml_cuda_kernel_launch(qsa_indexer_gfx12_batch<K,W,KT,TT,false>,launch,q,k,w,m,
                (const int *)nullptr,(const int *)nullptr,(const int *)nullptr,(char *)dst->data,s);
        } else {
            ggml_cuda_kernel_launch(qsa_indexer_gfx12_batch<K,W,KT,TT,true>,launch,q,k,w,m,
                (const int *)dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_CELL_POS]->data,
                (const int *)dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_LO]->data,
                (const int *)dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_HI]->data,(char *)dst->data,s);
        }
    }
}

// The 4-head WMMA kernel is default ON for RDNA3_5 (gfx1151), RDNA3_0 (gfx1100) and RDNA4
// (gfx1201).  RDNA3_0 shares the gfx11 WMMA builtin and its gfx11 WMMA4 keyreg arm gained the
// derived-mask visibility branch and Q8_0 keys; GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=0 restores
// the pre-flip gfx1100 fallback (kill switch).
// RDNA4 uses the same ggml_cuda_mma tile abstraction but the gfx12 fragment layout
// (DATA_LAYOUT_I_MAJOR A/B instead of the gfx11 MIRRORED one) -- ported 2026-09-23, default ON;
// GGML_CUDA_LIGHTNING_INDEXER4_GFX1201=0 forces the generic vec fallback for an A/B.
static bool indexer4_arch_enabled(int cc) {
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) { return true; }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        static const int v = getenv("GGML_CUDA_LIGHTNING_INDEXER4_GFX1100")
            ? atoi(getenv("GGML_CUDA_LIGHTNING_INDEXER4_GFX1100")) : 1;
        return v != 0;
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        static const int v = getenv("GGML_CUDA_LIGHTNING_INDEXER4_GFX1201")
            ? atoi(getenv("GGML_CUDA_LIGHTNING_INDEXER4_GFX1201")) : 1;
        return v != 0;
    }
    return false;
}

static bool supports_indexer4(int device, const ggml_tensor * dst) {
    const auto * q=dst->src[0], * k=dst->src[1], * w=dst->src[2], * m=dst->src[3];
    if (!q || !k || !w || !indexer4_arch_enabled(ggml_cuda_info().devices[device].cc)) { return false; }
    if (!m) {
        // the mask as cell positions and visible ranges: RDNA4 gfx12 kernels and the gfx11 WMMA4 kernel, one stream
        const auto * cp=dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_CELL_POS];
        const auto * lo=dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_LO], * hi=dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_HI];
        if (!cp || !lo || !hi || (!GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc) && !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc)) || q->ne[3] != 1 ||
                cp->type != GGML_TYPE_I32 || lo->type != GGML_TYPE_I32 || hi->type != GGML_TYPE_I32 ||
                !ggml_is_contiguous(cp) || !ggml_is_contiguous(lo) || !ggml_is_contiguous(hi) ||
                ggml_nelements(cp) != k->ne[2] || ggml_nelements(lo) != q->ne[2] || ggml_nelements(hi) != q->ne[2]) { return false; }
    }
    // Q8_0 keys: RDNA4 (measured on gfx1201) and RDNA3 (gfx11 WMMA4 keyreg block_q8_0 arm);
    // GGML_CUDA_LIGHTNING_INDEXER4_Q8=0: the generic kernel
    static const bool q8_keys = [] { const char * e = getenv("GGML_CUDA_LIGHTNING_INDEXER4_Q8"); return e == nullptr || atoi(e) != 0; }();
    const bool k_q8 = q8_keys && k->type == GGML_TYPE_Q8_0 &&
            (GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc) || GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc));
    if (q->type != GGML_TYPE_F32 || (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16 && !k_q8) ||
            w->type != GGML_TYPE_F32 || (m && m->type != GGML_TYPE_F16) || dst->type != GGML_TYPE_F32 ||
            q->ne[0] != 128 || q->ne[1] != 4 || k->ne[0] != 128 || k->ne[1] != 1 ||
            q->ne[2] < 1 || q->ne[2] > 262140 || q->ne[3] > 65535 || k->ne[2] > INT_MAX ||
            q->ne[3] != k->ne[3] || w->ne[0] != 4 || w->ne[1] != q->ne[2] ||
            w->ne[2] != 1 || w->ne[3] != q->ne[3] || (m && (m->ne[0] != k->ne[2] ||
            m->ne[1] != q->ne[2] || m->ne[2] != 1 || m->ne[3] < 1 || q->ne[3] % m->ne[3] != 0))) { return false; }
    for (const auto * t : {q, k, w, m, dst}) {
        if (!t) { continue; }
        const size_t ts=ggml_type_size(t->type);
        if (t->nb[0] != ts) { return false; }
        for (int j=1;j<4;++j) { if (t->nb[j]%ts != 0) { return false; } }
    }
    return dst->ne[0]==k->ne[2] && dst->ne[1]==q->ne[2] && dst->ne[2]==1 && dst->ne[3]==q->ne[3];
}

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!supports_indexer4(ctx.device, dst)) {
        ggml_cuda_lightning_indexer_generic(ctx, dst);
        return;
    }
    const auto * q=dst->src[0], * k=dst->src[1], * w=dst->src[2], * m=dst->src[3];
    indexer_layout s{q->nb[1],q->nb[2],q->nb[3],k->nb[2],k->nb[3],w->nb[1],w->nb[3],
        m?m->nb[1]:0,m?m->nb[3]:0,dst->nb[1],dst->nb[3],int(q->ne[2]),int(k->ne[2]),m?int(m->ne[3]):1};
    if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
        if (k->type==GGML_TYPE_F32) {
            qsa_indexer_gfx12_launch<float>(ctx,dst,s);
        } else if (k->type==GGML_TYPE_Q8_0) {
            qsa_indexer_gfx12_launch<block_q8_0>(ctx,dst,s);
        } else {
            qsa_indexer_gfx12_launch<half>(ctx,dst,s);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid((s.nk+63)/64,(s.nq+15)/16,q->ne[3]), block(32,4);
    ggml_cuda_kernel_launch_params launch(grid,block,0,ctx.stream());
    const int * dcp = m ? nullptr : (const int *)dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_CELL_POS]->data;
    const int * dlo = m ? nullptr : (const int *)dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_LO]->data;
    const int * dhi = m ? nullptr : (const int *)dst->src[GGML_IDX_TOPK_SRC_KQ_DERIVED_TOK_HI]->data;
    const char * mdata = m ? (const char*)m->data : nullptr;
    if (k->type==GGML_TYPE_F32) {
        ggml_cuda_kernel_launch(qsa_indexer_wmma16_keyreg<float>,launch,(const char*)q->data,(const char*)k->data,(const char*)w->data,mdata,dcp,dlo,dhi,(char*)dst->data,s);
    } else if (k->type==GGML_TYPE_Q8_0) {
        ggml_cuda_kernel_launch(qsa_indexer_wmma16_keyreg<block_q8_0>,launch,(const char*)q->data,(const char*)k->data,(const char*)w->data,mdata,dcp,dlo,dhi,(char*)dst->data,s);
    } else {
        ggml_cuda_kernel_launch(qsa_indexer_wmma16_keyreg<half>,launch,(const char*)q->data,(const char*)k->data,(const char*)w->data,mdata,dcp,dlo,dhi,(char*)dst->data,s);
    }
    CUDA_CHECK(cudaGetLastError());
}
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    // The op always has a generic per-backend fallback, so support is the WMMA4 arm where it is
    // enabled or the generic predicate everywhere else.  The *policy* of whether the model should
    // prefer this fused op over the unfused mul_mat+relu+head_sum chain (issue #59/#60) lives in
    // the model's use_wmma, not here: the WMMA4 arm is default ON on RDNA3_0/RDNA3_5/RDNA4
    // (indexer4_arch_enabled, with GGML_CUDA_LIGHTNING_INDEXER4_GFX1100/GFX1201=0 kill switches); the
    // model decides by geometry whether the fused op beats the unfused chain on a deep prefill.
    // Only the WMMA4 arm knows the form without a packed mask.
    return supports_indexer4(device, dst) || (dst->src[3] && ggml_cuda_lightning_indexer_generic_supported(device, dst));
}

#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
// Fused indexer block-pool -> rms-norm -> rope -> score for the qwen4exp QSA
// sparse-attention decode path (ONE kernel replaces ~12 per-op kernels/layer).
//
// Replaces the per-op chain, replicating its F32 arithmetic EXACTLY so the output
// (the per-block score vector consumed by ggml_indexer_top_k) is byte-identical:
//   members  = get_rows(K, blk_cells)                       (half->f32 upcast gather)
//   pooled   = (sum over r block members in order) * (1/r)
//   normed   = rms_norm(pooled, W, eps)                     (256-thread block reduce)
//   rot      = rope_multi(normed, blk_pos, ...)             (IMROPE half-pair rotate)
//   dot[b][h] = sum_d rot[d][b]*q[d][h]                     (mmvf F32 vec kernel order)
//   score[b]  = bias[b] + sum_h relu(dot[b][h])             (head sum in h order)
//
// src0 = K    raw indexer cache [idx_dim, n_kv, n_stream] F32/BF16/F16 (view of the cache)
// src1 = BLK  block->cell map [r*n_blocks, n_stream] I32 (blk_cells)
// src2 = POS  mrope positions [4*n_blocks*n_stream] I32 (blk_pos, [k][row] stride)
// src3 = Q    rotated/normed indexer query [idx_dim, n_idx_h*n_tps, n_stream] F32
// src4 = W    rms-norm weights [idx_dim] F32 (index_k_norm)
// src5 = B    per-block bias [n_blocks, n_tps, n_stream] F32 (applied when blk_bias)
// op_params : 0=r(i32) 1=n_dims(i32) 2=mode(i32) 3=n_ctx_orig(i32)
//             4=freq_base(f32) 5=freq_scale(f32) 6=ext_factor(f32) 7=attn_factor(f32)
//             8=beta_fast(f32) 9=beta_slow(f32) 10..13=sections(i32 x4) 14=eps(f32)
// dst      : [n_blocks, n_tps, n_stream] F32 (per-op path's post-bias score)
//            row r0 = b + s*n_blocks.

#include "indexer-score.cuh"
#include "common.cuh"
#include "dequantize.cuh"
#include <algorithm>

// --- rope math copied verbatim from ggml-cuda/rope.cu (rope_yarn) so the cos/sin
// --- values are bit-identical to the per-op ggml rope kernel ---------------------
static __device__ float indexer_score_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

static __device__ void indexer_score_rope_yarn(
        const float theta_extrap, const float freq_scale, const float corr_v0, const float corr_v1,
        const int64_t i0, const float ext_factor, float mscale,
        float & cos_theta, float & sin_theta) {
#if defined(__clang__)
    // Match ggml-cuda/rope.cu (#pragma clang fp contract(off), issue #67): keep FMA contraction
    // off in the YaRN interpolation and rotation so fused rope matches ggml_rope_multi bit-for-bit.
#pragma clang fp contract(off)
#endif
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = indexer_score_rope_yarn_ramp(corr_v0, corr_v1, i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
}

// --- pool + norm device helpers -----------------------------------------------
// cache element ktype: 0 = F32, 1 = BF16 (ggml bits<<16 upcast), 2 = F16 (exact half->f32),
// 3 = Q8_0, 4 = Q4_0, 5 = Q4_1, 6 = Q5_0, 7 = Q5_1, 8 = IQ4_NL (dequantized by ggml's own helper, i.e. the
// same value the per-op chain's get_rows produces -- that is what keeps the paths byte-identical).
//
// A quantized row is addressed in 32-element blocks whose byte size is what ggml stores in nb[0], and the two
// nibble families pack a byte's low nibble at channel `b` and its high nibble at channel `b + 16` (the q8_0
// layout instead holds one element per byte), so the loader takes the ROW base plus the channel.
static __device__ __forceinline__ float indexer_score_ld_chan(
        const char * row, const int c, const int64_t nb0K, const int ktype) {
    if (ktype == 0) {
        return *(const float *) (row + (int64_t) c * 4);
    }
    if (ktype == 1) {
        return __uint_as_float(((uint32_t) *(const uint16_t *) (row + (int64_t) c * 2)) << 16);
    }
    if (ktype == 2) {
        // f16 -> f32 is exact (bijection); matches get_rows' native half upcast
        return __half2float(*(const __half *) (row + (int64_t) c * 2));
    }

    // quantized: QK8_0-element blocks, `nb0K` bytes each (all supported types share QK == 32)
    static_assert(QK8_0 == 32, "the packed layouts below assume a 32-element block");
    const int     iq  = c & (QK8_0 - 1);
    const char  * blk = row + (int64_t) (c / QK8_0) * nb0K;
    float2 v;
    if (ktype == 3) {
        // q8_0: one element per byte
        dequantize_q8_0(blk, 0, iq & ~1, v);
        return (iq & 1) ? v.y : v.x;
    }
    // 4/5-bit: byte iq&15 carries channel (iq&15) in its low nibble and channel (iq&15) + 16 in its high one
    const int b = iq & 15;
    switch (ktype) {
        case 4:  dequantize_q4_0(blk, 0, b, v); break;
        case 5:  dequantize_q4_1(blk, 0, b, v); break;
        case 6:  dequantize_q5_0(blk, 0, b, v); break;
        case 7:  dequantize_q5_1(blk, 0, b, v); break;
        default: dequantize_q4_nl(blk, 0, b, v); break;
    }
    return (iq < 16) ? v.x : v.y;
}

static __device__ __forceinline__ float indexer_score_norm_col(
        const char * Ks, const int * blk_row, const int c,
        const int r, const float rinv, const int64_t nb0K, const int64_t nb1K, const int ktype) {
    float acc = 0.0f;
    for (int i = 0; i < r; ++i) {
        // identical address and value to the pre-quantized form for F32/BF16/F16 (nb0K == 4/2/2)
        acc += indexer_score_ld_chan(Ks + (int64_t) blk_row[i] * nb1K, c, nb0K, ktype);
    }
    return acc * rinv;
}

static constexpr int IDX_SCORE_BLOCK = 256;   // rms_norm geometry for ncols < 1024
static constexpr int IDX_SCORE_WARP  = 32;    // wave32 (RDNA): mmvf's F32 vec reduce width

static __global__ void indexer_score_kernel(
        const char   * __restrict__ K,       // raw cache [idx_dim, n_kv, n_stream]
        const int    * __restrict__ BLK,     // blk_cells [r*n_blocks, n_stream]
        const int32_t* __restrict__ POS,     // blk_pos [4*nrows]
        const float  * __restrict__ Q,       // q_rot [idx_dim, n_idx_h*n_tps, n_stream]
        const float  * __restrict__ W,       // norm weights [idx_dim]
        const float  * __restrict__ B,       // per-block bias [n_blocks, n_tps, n_stream] (nullable: derived bias)
        float        * __restrict__ dst,     // [n_blocks, n_tps, n_stream]
        const int    n_tps,                  // query tokens per stream (decode/verify band, <= 8)
        const int    idx_dim,                // 128
        const int    r,
        const float  rinv,
        const int    n_blocks,               // blocks per stream
        const int    n_stream,
        const int    nrows,                  // n_blocks*n_stream
        const int    n_idx_h,                // query heads (<= 8)
        const int    n_dims,                 // rope n_dims (n_rot)
        const int    is_imrope,              // mode == GGML_ROPE_TYPE_IMROPE
        const int    sect_v0, const int sect_v1, const int sect_v2, const int sect_v3,
        const int64_t nb0K, const int64_t nb1K, const int64_t nb2K, const int64_t nb1B,
        const char  * __restrict__ P,      // derived pool [idx_dim, n_blocks, n_stream] (nullable)
        const int   * __restrict__ LIM,    // derived limit leaf [2*n_stream] (nullable)
        const int64_t nb0P, const int64_t nb1P, const int64_t nb2P,
        const int    ktype,
        const float  eps,
        const float  freq_scale, const float ext_factor, const float attn_factor,
        const float  theta_scale, const float corr_v0, const float corr_v1,
        const int    tail_only) {
    // tail_only (derived cache present): grid (n, n_stream) walks only this stream's raw rows [lim, n_blocks)
    // from the end; the derived rows are scored by indexer_score_derived_kernel.  Otherwise one block per row.
    const int s_t   = tail_only ? (int) blockIdx.y : 0;
    const int b_end = tail_only ? LIM[n_stream + s_t] : 0;
    for (int b_t = tail_only ? n_blocks - 1 - (int) blockIdx.x : (int) blockIdx.x;
         tail_only ? b_t >= b_end : b_t == (int) blockIdx.x;
         b_t = tail_only ? b_t - (int) gridDim.x : -1) {
    const int r0    = tail_only ? b_t + s_t * n_blocks : b_t;   // merged (block, stream) row
    const int s     = r0 / n_blocks;
    const int b     = r0 - s * n_blocks;
    const int tid   = threadIdx.x;

    const char  * Ks = K + (int64_t) s * nb2K;
    const int   * blk_row = (const int *) ((const char *) BLK + (int64_t) s * nb1B) + (int64_t) r * b;
    const int32_t p0 = POS[r0];
    const int32_t p1 = POS[r0 + nrows];
    const int32_t p2 = POS[r0 + 2 * nrows];
    const int32_t p3 = POS[r0 + 3 * nrows];

    extern __shared__ float smem[];
    float * vec = smem;                            // pooled then normed/rotated [idx_dim]
    float * s_vals = smem + idx_dim;               // block_reduce warp leaders
    float * w1     = smem + idx_dim + 32;          // dot warp-1 totals bridge [n_idx_h]

    // --- derived rows: rows below the per-stream limit read the precomputed pool vector
    // --- (already pooled + normed + rotated by the fill op); rows at/above it run the
    // --- raw pool -> norm -> rope passes (dead/spare + not-yet-filled rows, as before) --
    const bool derived_row = P != nullptr && b < LIM[n_stream + s];
    if (derived_row) {
        // idx_dim (128) < BLOCK (256): threads [0, idx_dim) load one element each
        if (tid < idx_dim) {
            vec[tid] = *(const float *) (P + (int64_t) s * nb2P + (int64_t) b * nb1P + (int64_t) tid * nb0P);
        }
    } else {
        // --- pass 1: pool columns (increment-1 arithmetic, strided like rms_norm_f32) ---
        float tmp = 0.0f;
        for (int c = tid; c < idx_dim; c += IDX_SCORE_BLOCK) {
            const float pv = indexer_score_norm_col(Ks, blk_row, c, r, rinv, nb0K, nb1K, ktype);
            vec[c] = pv;
            tmp += pv * pv;
        }
        __syncthreads();

        const float mean  = block_reduce<block_reduce_method::SUM, IDX_SCORE_BLOCK>(tmp, s_vals) / (float) idx_dim;
        const float scale = rsqrtf(mean + eps);

        // --- pass 2: normed[c] = scale * pooled[c] * W[c] (rms_norm_f32 mul order) -----
        for (int c = tid; c < idx_dim; c += IDX_SCORE_BLOCK) {
            vec[c] = scale * vec[c] * W[c];
        }
        __syncthreads();

        // --- pass 3: rope the first n_dims channels (half-pair (j, j+n_dims/2)) --------
        const int n_pairs = n_dims / 2;
        if (tid < n_pairs) {
            const int sect_dims = sect_v0 + sect_v1 + sect_v2 + sect_v3;
            const int sector    = tid % sect_dims;    // iw/2 = j = tid (n_offs = 0)
            const int iw        = 2 * tid;

            float theta_base;
            if (is_imrope) {
                if (sector % 3 == 1 && sector < 3 * sect_v1) {                       // h
                    theta_base = (float) p1 * powf(theta_scale, iw / 2.0f);
                } else if (sector % 3 == 2 && sector < 3 * sect_v2) {                // w
                    theta_base = (float) p2 * powf(theta_scale, iw / 2.0f);
                } else if (sector % 3 == 0 && sector < 3 * sect_v0) {                // t
                    theta_base = (float) p0 * powf(theta_scale, iw / 2.0f);
                } else {
                    theta_base = (float) p3 * powf(theta_scale, iw / 2.0f);
                }
            } else {
                if (sector < sect_v0) {
                    theta_base = (float) p0 * powf(theta_scale, iw / 2.0f);
                } else if (sector < sect_v0 + sect_v1) {
                    theta_base = (float) p1 * powf(theta_scale, iw / 2.0f);
                } else if (sector < sect_v0 + sect_v1 + sect_v2) {
                    theta_base = (float) p2 * powf(theta_scale, iw / 2.0f);
                } else {
                    theta_base = (float) p3 * powf(theta_scale, iw / 2.0f);
                }
            }

            float cos_theta;
            float sin_theta;
            indexer_score_rope_yarn(theta_base, freq_scale, corr_v0, corr_v1, iw, ext_factor, attn_factor,
                                    cos_theta, sin_theta);

            const float x0 = vec[tid];
            const float x1 = vec[tid + n_pairs];
            {
#if defined(__clang__)
                // Match ggml-cuda/rope.cu (#pragma clang fp contract(off), issue #67): without this,
                // clang contracts x0*cos - x1*sin / x0*sin + x1*cos into FMA, shifting rotated channels
                // by 1 ULP vs ggml_rope_multi and flipping borderline QSA top-k blocks (TODO #459).
#pragma clang fp contract(off)
#endif
                vec[tid]                = x0 * cos_theta - x1 * sin_theta;
                vec[tid + n_pairs]      = x0 * sin_theta + x1 * cos_theta;
            }
        }
        __syncthreads();
    }
    // the derived row fill is visible to every thread of the block before the dot pass
    __syncthreads();

    // the block vector is pooled/normed/rotated once and scored against every query token of the band;
    // token t's heads are columns [t*n_idx_h, (t+1)*n_idx_h) of the query (the per-op chain's q3 layout)
    for (int t = 0; t < n_tps; ++t) {
    const float * Qt = Q + ((int64_t) s * n_tps + t) * n_idx_h * idx_dim;
    const int64_t o  = (int64_t) b + (int64_t) n_blocks * (t + (int64_t) n_tps * s);

    // --- pass 4: per-block dot vs each query head (mmvf F32 vec kernel order) -------
    // mmvf for ne00 == 128 on wave32: block of 64 threads, lane t owns float2 (2t,2t+1)
    // of the src0 row, accumulating `acc += v*u` twice; then per-warp xor-tree reduce
    // and the two 32-lane warp totals added.  Replicate exactly (idx_dim == 128).
    float psum[8] = {0.0f};
    if (tid < 64) {
        // scalar loads (values identical to mmvf's float2 path; no alignment constraint)
        const float xa = vec[2 * tid];
        const float xb = vec[2 * tid + 1];
        for (int h = 0; h < n_idx_h; ++h) {
            const int64_t qo = (int64_t) h * idx_dim + 2 * tid;
            float acc = 0.0f;
            acc += xa * Qt[qo];
            acc += xb * Qt[qo + 1];
            psum[h] = acc;
        }
    }
    __syncthreads();

    // per-warp xor-tree reduce over the 32 lanes holding partials (warps 0 and 1)
    if (tid < 64) {
        const int wid = tid / IDX_SCORE_WARP;
        for (int h = 0; h < n_idx_h; ++h) {
            float v = psum[h];
#pragma unroll
            for (int off = IDX_SCORE_WARP / 2; off > 0; off >>= 1) {
                v += ggml_cuda_shfl_xor(v, off, IDX_SCORE_WARP);
            }
            if (tid % IDX_SCORE_WARP == 0) {
                if (wid == 1) {
                    w1[h] = v;                 // warp-1 total -> smem bridge
                } else {
                    psum[h] = v;               // warp-0 total stays in lane 0
                }
            }
        }
    }
    __syncthreads();

    // --- epilogue on thread 0: total = w0 + w1, relu, head sum in h order, + bias ---
    if (tid == 0) {
        float acc = 0.0f;
        for (int h = 0; h < n_idx_h; ++h) {
            const float dot = psum[h] + w1[h];
            const float rv  = fmaxf(dot, 0.0f);
            acc = (h == 0) ? rv : acc + rv;
        }
        if (B != nullptr) {
            acc += B[o];
        }
        dst[o] = acc;
    }
    // w1 / the warp totals are reused by the next token
    __syncthreads();
    }
    // smem (vec) is rewritten by the next row
    __syncthreads();
    }
}

// Derived rows (b < lim): the pool row is already pooled + normed + rotated, so all that is left is the dot
// against each token's heads.  One WARP per row (8 rows per block) instead of a 256-thread block: lane l owns
// float pairs l and l+32 -- exactly the pairs mmvf's warp 0 and warp 1 own -- so each partial, each xor-tree
// reduce and the final w0 + w1 are the same operations in the same order as indexer_score_kernel's (byte-
// identical).  The queries of the band are staged in shared memory once per block.
static constexpr int IDX_DERIVED_ROWS = 8;   // warps (rows) per block

static __global__ void indexer_score_derived_kernel(
        const float  * __restrict__ Q,       // [idx_dim(128), n_idx_h*n_tps, n_stream]
        const float  * __restrict__ B,       // [n_blocks, n_tps, n_stream] (nullable)
        float        * __restrict__ dst,     // [n_blocks, n_tps, n_stream]
        const char   * __restrict__ P,       // derived pool [128, n_blocks, n_stream]
        const int    * __restrict__ LIM,     // [2*n_stream]
        const int64_t nb0P, const int64_t nb1P, const int64_t nb2P,
        const int    n_blocks, const int n_stream, const int n_tps, const int n_idx_h) {
    extern __shared__ float qs[];             // [128 * n_idx_h * n_tps] of this stream
    const int s    = blockIdx.y;
    const int nq   = 128 * n_idx_h * n_tps;
    const float * Qs = Q + (int64_t) s * nq;
    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        qs[i] = Qs[i];
    }
    __syncthreads();

    const int lane = threadIdx.x % IDX_SCORE_WARP;
    const int b    = blockIdx.x * IDX_DERIVED_ROWS + threadIdx.x / IDX_SCORE_WARP;
    if (b >= LIM[n_stream + s]) {
        return;                               // raw row (or past the end): indexer_score_kernel's tail pass
    }
    const char * row = P + (int64_t) s * nb2P + (int64_t) b * nb1P;
    const float xa0 = *(const float *) (row + (int64_t) (2 * lane)      * nb0P);
    const float xb0 = *(const float *) (row + (int64_t) (2 * lane + 1)  * nb0P);
    const float xa1 = *(const float *) (row + (int64_t) (64 + 2 * lane)     * nb0P);
    const float xb1 = *(const float *) (row + (int64_t) (64 + 2 * lane + 1) * nb0P);

    for (int t = 0; t < n_tps; ++t) {
        const float * Qt = qs + t * n_idx_h * 128;
        float acc_out = 0.0f;
        for (int h = 0; h < n_idx_h; ++h) {
            const float * q = Qt + h * 128;
            float a0 = 0.0f;
            a0 += xa0 * q[2 * lane];
            a0 += xb0 * q[2 * lane + 1];
            float a1 = 0.0f;
            a1 += xa1 * q[64 + 2 * lane];
            a1 += xb1 * q[64 + 2 * lane + 1];
#pragma unroll
            for (int off = IDX_SCORE_WARP / 2; off > 0; off >>= 1) {
                a0 += ggml_cuda_shfl_xor(a0, off, IDX_SCORE_WARP);
                a1 += ggml_cuda_shfl_xor(a1, off, IDX_SCORE_WARP);
            }
            const float rv = fmaxf(a0 + a1, 0.0f);
            acc_out = (h == 0) ? rv : acc_out + rv;
        }
        if (lane == 0) {
            const int64_t o = (int64_t) b + (int64_t) n_blocks * (t + (int64_t) n_tps * s);
            float acc = acc_out;
            if (B != nullptr) {
                acc += B[o];
            }
            dst[o] = acc;
        }
    }
}

// host: cache key type -> the kernel's ktype code (-1 = not supported by the fused path)
static int indexer_score_ktype(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:   return 0;
        case GGML_TYPE_BF16:  return 1;
        case GGML_TYPE_F16:   return 2;
        case GGML_TYPE_Q8_0:  return 3;
        case GGML_TYPE_Q4_0:  return 4;
        case GGML_TYPE_Q4_1:  return 5;
        case GGML_TYPE_Q5_0:  return 6;
        case GGML_TYPE_Q5_1:  return 7;
        case GGML_TYPE_IQ4_NL: return 8;
        default:              return -1;
    }
}

// [QSA_SCORE_LOG] reachability census for the two fused indexer ops (TODO #297).  The sparse QSA
// decode arm is env-forced (`LLAMA_QSA_DENSE_DECODE_UNTIL=0`) and both of these ops are device-only,
// so a re-derivation that stops building the node -- or builds it at a shape the backend declines --
// is SILENT: a text comparison of the arm against itself cannot see an op that never launches.  One
// stderr line per op class for the first few launches answers "did it run, and in which variant"
// without a profiler.  Default OFF (`GGML_CUDA_QSA_SCORE_LOG=1` enables it); it goes to stderr rather
// than the log stream so it lands in every arm's log and can never perturb the generated text.
static void qsa_score_log(int id, const char * what, const ggml_tensor * dst, int ktype, const char * variant) {
    static const int lv = [] { const char * e = getenv("GGML_CUDA_QSA_SCORE_LOG"); return e ? atoi(e) : 0; }();
    if (lv < 1) {
        return;
    }
    static unsigned n[2] = { 0u, 0u };
    if (n[id]++ < 4) {
        fprintf(stderr, "indexer-score: %s launched name=%s dst=[%lld,%lld,%lld] ktype=%d %s\n",
                what, dst->name, (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2],
                ktype, variant);
        fflush(stderr);
    }
}

static void ggml_cuda_indexer_score_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K   = dst->src[0];
    const ggml_tensor * BLK = dst->src[1];
    const ggml_tensor * POS = dst->src[2];
    const ggml_tensor * Q   = dst->src[3];
    const ggml_tensor * W   = dst->src[4];
    const ggml_tensor * B   = dst->src[5];

    const int   r     = ggml_get_op_params_i32(dst, 0);
    const int   n_dims  = ggml_get_op_params_i32(dst, 1);
    const int   mode    = ggml_get_op_params_i32(dst, 2);
    const int   n_ctx_orig = ggml_get_op_params_i32(dst, 3);
    float freq_base;   memcpy(&freq_base,   (int32_t *) dst->op_params +  4, sizeof(float));
    float freq_scale;  memcpy(&freq_scale,  (int32_t *) dst->op_params +  5, sizeof(float));
    float ext_factor;  memcpy(&ext_factor,  (int32_t *) dst->op_params +  6, sizeof(float));
    float attn_factor; memcpy(&attn_factor, (int32_t *) dst->op_params +  7, sizeof(float));
    float beta_fast;   memcpy(&beta_fast,   (int32_t *) dst->op_params +  8, sizeof(float));
    float beta_slow;   memcpy(&beta_slow,   (int32_t *) dst->op_params +  9, sizeof(float));
    const int sect_v[4] = {
        ggml_get_op_params_i32(dst, 10),
        ggml_get_op_params_i32(dst, 11),
        ggml_get_op_params_i32(dst, 12),
        ggml_get_op_params_i32(dst, 13),
    };
    const float eps = ggml_get_op_params_f32(dst, 14);

    const int idx_dim  = (int) K->ne[0];
    const int n_kv     = (int) K->ne[1];
    const int n_stream = (int) K->ne[2];
    const int n_tps    = std::max(1, ggml_get_op_params_i32(dst, 15));
    const int n_idx_h  = (int) Q->ne[1] / n_tps;

    GGML_ASSERT(idx_dim == 128);                       // dot geometry assumes 64 float2 pairs
    GGML_ASSERT(idx_dim < 1024);                       // 256-thread norm block
    GGML_ASSERT(r > 0);
    GGML_ASSERT(n_dims <= idx_dim && n_dims % 2 == 0);
    GGML_ASSERT(B == nullptr || (B->ne[0] == dst->ne[0] && B->ne[1] == n_tps));
    GGML_ASSERT(Q->ne[1] == (int64_t) n_idx_h * n_tps && dst->ne[1] == n_tps);
    GGML_ASSERT(mode == GGML_ROPE_TYPE_IMROPE);        // fused path targets the IMROPE model
    GGML_ASSERT(n_idx_h <= 8);                         // the mmvf F32 oracle's bound

    const int64_t n_cells = BLK->ne[0];
    GGML_ASSERT(n_cells % r == 0);
    const int n_blocks = (int) (n_cells / r);
    GGML_ASSERT(n_blocks == dst->ne[0]);
    const int nrows = n_blocks * n_stream;

    const int ktype = indexer_score_ktype(K->type);
    GGML_ASSERT(ktype >= 0 && BLK->type == GGML_TYPE_I32 &&
                POS->type == GGML_TYPE_I32 && Q->type == GGML_TYPE_F32 && W->type == GGML_TYPE_F32);
    GGML_ASSERT(ktype < 3 || idx_dim % QK8_0 == 0);      // quantized rows: whole 32-element blocks

    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    float corr_v[2];
    // This node is GGML_OP_INDEXER_SCORE, not a ROPE node, so ggml_rope_get_truncate(dst) does not
    // apply (it asserts on the op).  The rope this kernel fuses is the graph's `ggml_rope_multi`
    // indexer-key node, whose truncate default is TRUE (`ggml_rope_impl` initialises `no_trunc` 0 and
    // nothing calls ggml_rope_set_truncate on it) -- and the pre-#30206 5-argument helper this code
    // used floor/ceil'd unconditionally, i.e. the same.  Hard-code it.
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, /*truncate*/ true, corr_v);

    // optional derived-cache path: src6 = pool view, src7 = per-stream limit leaf
    const ggml_tensor * P = dst->src[6];
    const ggml_tensor * LIM = dst->src[7];
    if (P != nullptr) {
        GGML_ASSERT(LIM != nullptr && LIM->type == GGML_TYPE_I32);
        GGML_ASSERT(P->type == GGML_TYPE_F32);
        GGML_ASSERT(P->ne[0] == idx_dim && P->ne[1] == n_blocks && P->ne[2] == n_stream);
        GGML_ASSERT(LIM->ne[0] == 2 * n_stream);
    }

    cudaStream_t stream = ctx.stream();
    // GGML_CUDA_QSA_SCORE_WARP=0: the derived rows go through the 256-thread kernel too (A/B; byte-identical)
    static const bool warp_rows = [] { const char * e = getenv("GGML_CUDA_QSA_SCORE_WARP"); return e == nullptr || atoi(e) != 0; }();
    const bool split = P != nullptr && warp_rows;
    qsa_score_log(0, "fused-score", dst, ktype, P == nullptr ? "full-read" : split ? "derived-cache warp-rows" : "derived-cache");
    if (split) {
        const dim3 dgrid((n_blocks + IDX_DERIVED_ROWS - 1) / IDX_DERIVED_ROWS, n_stream);
        const size_t dsmem = (size_t) idx_dim * n_idx_h * n_tps * sizeof(float);
        const ggml_cuda_kernel_launch_params dparams = {dgrid, dim3(IDX_DERIVED_ROWS * IDX_SCORE_WARP, 1, 1), dsmem, stream};
        ggml_cuda_kernel_launch(indexer_score_derived_kernel, dparams,
            (const float *) Q->data, B != nullptr ? (const float *) B->data : nullptr, (float *) dst->data,
            (const char *) P->data, (const int *) LIM->data, P->nb[0], P->nb[1], P->nb[2],
            n_blocks, n_stream, n_tps, n_idx_h);
    }
    // tail pass: a handful of raw rows per stream (the partial/spare block), walked from the end
    const dim3 blocks_num = split ? dim3(std::min(n_blocks, 32), n_stream) : dim3(nrows);
    const size_t smem = (idx_dim + 32 + 32) * sizeof(float);
    const ggml_cuda_kernel_launch_params launch_params = {blocks_num, dim3(IDX_SCORE_BLOCK, 1, 1), smem, stream};
    ggml_cuda_kernel_launch(indexer_score_kernel, launch_params,
        (const char *) K->data, (const int *) BLK->data, (const int32_t *) POS->data,
        (const float *) Q->data, (const float *) W->data, B != nullptr ? (const float *) B->data : nullptr,
        (float *) dst->data, n_tps,
        idx_dim, r, 1.0f / (float) r, n_blocks, n_stream, nrows, n_idx_h, n_dims,
        mode == GGML_ROPE_TYPE_IMROPE ? 1 : 0,
        sect_v[0], sect_v[1], sect_v[2], sect_v[3],
        K->nb[0], K->nb[1], K->nb[2], BLK->nb[1],
        P != nullptr ? (const char *) P->data : nullptr,
        P != nullptr ? (const int *) LIM->data : nullptr,
        P != nullptr ? P->nb[0] : 4, P != nullptr ? P->nb[1] : (int64_t) idx_dim * 4,
        P != nullptr ? P->nb[2] : 0,
        ktype, eps, freq_scale, ext_factor, attn_factor, theta_scale, corr_v[0], corr_v[1], split ? 1 : 0);
}

void ggml_cuda_indexer_score(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_indexer_score_impl(ctx, dst);
}

bool ggml_cuda_indexer_score_supported(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_INDEXER_SCORE);
    GGML_UNUSED(device);
    const ggml_tensor * K = dst->src[0];
    const ggml_tensor * BLK = dst->src[1];
    const ggml_tensor * POS = dst->src[2];
    const ggml_tensor * Q = dst->src[3];
    const ggml_tensor * W = dst->src[4];
    const ggml_tensor * B = dst->src[5];
    if (indexer_score_ktype(K->type) < 0 || BLK->type != GGML_TYPE_I32 ||
           POS->type != GGML_TYPE_I32 || Q->type != GGML_TYPE_F32 || W->type != GGML_TYPE_F32 ||
           (B != nullptr && B->type != GGML_TYPE_F32) || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        const ggml_tensor * P = dst->src[6];
        const ggml_tensor * LIM = dst->src[7];
        if (LIM == nullptr || LIM->type != GGML_TYPE_I32 || P->type != GGML_TYPE_F32) {
            return false;
        }
    }
    return true;
}

// --------------------------------------------------------------------------------
// Derived-cache fill: pool + norm + rope ONE kernel over the per-step range of full
// blocks [from_s, lim_s) and write the normed+rotated vectors into the pool rows.
// The arithmetic replicates the score kernel's raw pass 1-3 byte-exactly, so a pool
// row equals what the score would compute from the raw cache (the toggle contract).
// --------------------------------------------------------------------------------

static __global__ void indexer_fill_kernel(
        const char   * __restrict__ K,       // raw cache [idx_dim, n_kv, n_stream]
        const int    * __restrict__ BLK,     // blk_cells [r*n_blocks, n_stream]
        const int32_t* __restrict__ POS,     // blk_pos [4*nrows]
        const float  * __restrict__ W,       // norm weights [idx_dim]
        const int    * __restrict__ RNG,     // range leaf [2*n_stream]: from in [0,ns), lim in [ns,2ns)
        float        * __restrict__ dst,     // pool view [idx_dim, n_blocks, n_stream]
        const int    idx_dim,
        const int    r,
        const float  rinv,
        const float  eps,
        const int    n_blocks,
        const int    n_stream,
        const int    nrows,
        const int    n_dims,
        const int    is_imrope,
        const int    sect_v0, const int sect_v1, const int sect_v2, const int sect_v3,
        const int64_t nb0K, const int64_t nb1K, const int64_t nb2K, const int64_t nb1B,
        const int64_t nb0D, const int64_t nb1D, const int64_t nb2D,
        const int    ktype,
        const float  freq_scale, const float ext_factor, const float attn_factor,
        const float  theta_scale, const float corr_v0, const float corr_v1) {
    const int tid = threadIdx.x;

    // grid-stride over the active (block, stream) rows: for the common single-stream case jump
    // straight into [from, lim) so incremental prefill/decode touches only newly completed blocks.
    const int r0_begin = (n_stream == 1) ? max(0, RNG[0]) : 0;
    const int r0_end   = (n_stream == 1) ? min(n_blocks, RNG[1]) : nrows;
    for (int r0 = r0_begin + blockIdx.x; r0 < r0_end; r0 += gridDim.x) {
        const int s   = (n_stream == 1) ? 0 : (r0 / n_blocks);
        const int b   = (n_stream == 1) ? r0 : (r0 - s * n_blocks);

        if (n_stream != 1) {
            const int from = RNG[s];
            const int lim  = RNG[n_stream + s];
            if (b < from || b >= lim) {
                continue;                        // not part of this step's completed range
            }
        }

    const char  * Ks = K + (int64_t) s * nb2K;
    const int   * blk_row = (const int *) ((const char *) BLK + (int64_t) s * nb1B) + (int64_t) r * b;
    const int32_t p0 = POS[r0];
    const int32_t p1 = POS[r0 + nrows];
    const int32_t p2 = POS[r0 + 2 * nrows];
    const int32_t p3 = POS[r0 + 3 * nrows];

    extern __shared__ float smem[];
    float * vec = smem;                            // pooled then normed/rotated [idx_dim]
    float * s_vals = smem + idx_dim;               // block_reduce warp leaders

    // pass 1: pool columns (score kernel's raw pass, same strided walk + reduction)
    float tmp = 0.0f;
    for (int c = tid; c < idx_dim; c += IDX_SCORE_BLOCK) {
        const float pv = indexer_score_norm_col(Ks, blk_row, c, r, rinv, nb0K, nb1K, ktype);
        vec[c] = pv;
        tmp += pv * pv;
    }
    __syncthreads();

    const float mean  = block_reduce<block_reduce_method::SUM, IDX_SCORE_BLOCK>(tmp, s_vals) / (float) idx_dim;
    const float scale = rsqrtf(mean + eps);

    // pass 2: normed[c] = scale * pooled[c] * W[c]
    for (int c = tid; c < idx_dim; c += IDX_SCORE_BLOCK) {
        vec[c] = scale * vec[c] * W[c];
    }
    __syncthreads();

    // pass 3: rope the first n_dims channels (score kernel's pass 3, verbatim)
    const int n_pairs = n_dims / 2;
    if (tid < n_pairs) {
        const int sect_dims = sect_v0 + sect_v1 + sect_v2 + sect_v3;
        const int sector    = tid % sect_dims;
        const int iw        = 2 * tid;

        float theta_base;
        if (is_imrope) {
            if (sector % 3 == 1 && sector < 3 * sect_v1) {                       // h
                theta_base = (float) p1 * powf(theta_scale, iw / 2.0f);
            } else if (sector % 3 == 2 && sector < 3 * sect_v2) {                // w
                theta_base = (float) p2 * powf(theta_scale, iw / 2.0f);
            } else if (sector % 3 == 0 && sector < 3 * sect_v0) {                // t
                theta_base = (float) p0 * powf(theta_scale, iw / 2.0f);
            } else {
                theta_base = (float) p3 * powf(theta_scale, iw / 2.0f);
            }
        } else {
            if (sector < sect_v0) {
                theta_base = (float) p0 * powf(theta_scale, iw / 2.0f);
            } else if (sector < sect_v0 + sect_v1) {
                theta_base = (float) p1 * powf(theta_scale, iw / 2.0f);
            } else if (sector < sect_v0 + sect_v1 + sect_v2) {
                theta_base = (float) p2 * powf(theta_scale, iw / 2.0f);
            } else {
                theta_base = (float) p3 * powf(theta_scale, iw / 2.0f);
            }
        }

        float cos_theta;
        float sin_theta;
        indexer_score_rope_yarn(theta_base, freq_scale, corr_v0, corr_v1, iw, ext_factor, attn_factor,
                                cos_theta, sin_theta);

        const float x0 = vec[tid];
        const float x1 = vec[tid + n_pairs];
        {
#if defined(__clang__)
            // Match ggml-cuda/rope.cu (#pragma clang fp contract(off), issue #67) so the derived
            // pool rows are bit-identical to the per-op chain's ggml_rope_multi output (TODO #459).
#pragma clang fp contract(off)
#endif
            vec[tid]                = x0 * cos_theta - x1 * sin_theta;
            vec[tid + n_pairs]      = x0 * sin_theta + x1 * cos_theta;
        }
    }
    __syncthreads();

    // write the normed+rotated row into the pool buffer (view strides from the caller)
    float * prow = (float *) ((char *) dst + (int64_t) s * nb2D + (int64_t) b * nb1D);
    for (int c = tid; c < idx_dim; c += IDX_SCORE_BLOCK) {
        *(float *) ((char *) prow + (int64_t) c * nb0D) = vec[c];
    }
    // the next grid-stride iteration reuses the shared vec: make the writes visible first
    __syncthreads();
    }   // end grid-stride loop
}

static void ggml_cuda_indexer_fill_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K   = dst->src[0];
    const ggml_tensor * BLK = dst->src[1];
    const ggml_tensor * POS = dst->src[2];
    const ggml_tensor * W   = dst->src[3];
    const ggml_tensor * RNG = dst->src[4];

    const int   r     = ggml_get_op_params_i32(dst, 0);
    const int   n_dims  = ggml_get_op_params_i32(dst, 1);
    const int   mode    = ggml_get_op_params_i32(dst, 2);
    const int   n_ctx_orig = ggml_get_op_params_i32(dst, 3);
    float freq_base;   memcpy(&freq_base,   (int32_t *) dst->op_params +  4, sizeof(float));
    float freq_scale;  memcpy(&freq_scale,  (int32_t *) dst->op_params +  5, sizeof(float));
    float ext_factor;  memcpy(&ext_factor,  (int32_t *) dst->op_params +  6, sizeof(float));
    float attn_factor; memcpy(&attn_factor, (int32_t *) dst->op_params +  7, sizeof(float));
    float beta_fast;   memcpy(&beta_fast,   (int32_t *) dst->op_params +  8, sizeof(float));
    float beta_slow;   memcpy(&beta_slow,   (int32_t *) dst->op_params +  9, sizeof(float));
    const int sect_v[4] = {
        ggml_get_op_params_i32(dst, 10),
        ggml_get_op_params_i32(dst, 11),
        ggml_get_op_params_i32(dst, 12),
        ggml_get_op_params_i32(dst, 13),
    };
    const float eps = ggml_get_op_params_f32(dst, 14);

    const int idx_dim  = (int) K->ne[0];
    const int n_stream = (int) K->ne[2];

    GGML_ASSERT(idx_dim < 1024);                       // 256-thread norm block
    GGML_ASSERT(r > 0);
    GGML_ASSERT(n_dims <= idx_dim && n_dims % 2 == 0);
    GGML_ASSERT(mode == GGML_ROPE_TYPE_IMROPE);        // fused rope path targets the IMROPE model
    GGML_ASSERT(RNG->type == GGML_TYPE_I32 && RNG->ne[0] == 2 * n_stream);

    const int64_t n_cells = BLK->ne[0];
    GGML_ASSERT(n_cells % r == 0);
    const int n_blocks = (int) (n_cells / r);
    GGML_ASSERT(n_blocks == dst->ne[1]);
    const int nrows = n_blocks * n_stream;

    const int ktype = indexer_score_ktype(K->type);
    GGML_ASSERT(ktype >= 0 && BLK->type == GGML_TYPE_I32 &&
                POS->type == GGML_TYPE_I32 && W->type == GGML_TYPE_F32);
    GGML_ASSERT(ktype < 3 || idx_dim % QK8_0 == 0);      // quantized rows: whole 32-element blocks

    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    float corr_v[2];
    // This node is GGML_OP_INDEXER_SCORE, not a ROPE node, so ggml_rope_get_truncate(dst) does not
    // apply (it asserts on the op).  The rope this kernel fuses is the graph's `ggml_rope_multi`
    // indexer-key node, whose truncate default is TRUE (`ggml_rope_impl` initialises `no_trunc` 0 and
    // nothing calls ggml_rope_set_truncate on it) -- and the pre-#30206 5-argument helper this code
    // used floor/ceil'd unconditionally, i.e. the same.  Hard-code it.
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, /*truncate*/ true, corr_v);

    cudaStream_t stream = ctx.stream();
    qsa_score_log(1, "derived-fill", dst, ktype, "incremental");
    // cap the fill grid: steady decode completes <=1 block per step, so the launch must be cheap;
    // a post-prefill backfill strides through the whole range with the same capped grid
    const int grid = std::min(nrows, 512);
    const dim3 blocks_num(grid);
    const size_t smem = (idx_dim + 32) * sizeof(float);
    const ggml_cuda_kernel_launch_params launch_params = {blocks_num, dim3(IDX_SCORE_BLOCK, 1, 1), smem, stream};
    ggml_cuda_kernel_launch(indexer_fill_kernel, launch_params,
        (const char *) K->data, (const int *) BLK->data, (const int32_t *) POS->data,
        (const float *) W->data, (const int *) RNG->data, (float *) dst->data,
        idx_dim, r, 1.0f / (float) r, eps, n_blocks, n_stream, nrows, n_dims,
        mode == GGML_ROPE_TYPE_IMROPE ? 1 : 0,
        sect_v[0], sect_v[1], sect_v[2], sect_v[3],
        K->nb[0], K->nb[1], K->nb[2], BLK->nb[1],
        dst->nb[0], dst->nb[1], dst->nb[2],
        ktype, freq_scale, ext_factor, attn_factor, theta_scale, corr_v[0], corr_v[1]);
}

void ggml_cuda_indexer_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_indexer_fill_impl(ctx, dst);
}

bool ggml_cuda_indexer_fill_supported(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_INDEXER_FILL);
    GGML_UNUSED(device);
    const ggml_tensor * K   = dst->src[0];
    const ggml_tensor * BLK = dst->src[1];
    const ggml_tensor * POS = dst->src[2];
    const ggml_tensor * W   = dst->src[3];
    const ggml_tensor * RNG = dst->src[4];
    return indexer_score_ktype(K->type) >= 0 && BLK->type == GGML_TYPE_I32 &&
           POS->type == GGML_TYPE_I32 && W->type == GGML_TYPE_F32 && RNG->type == GGML_TYPE_I32 &&
           dst->type == GGML_TYPE_F32;
}

// -------------------------------------------------------------------------------------------------
// Prefill indexer head reduction: relu each head's block score, then sum the heads in graph order.
// Replaces the RELU (+ optional RESHAPE in our L2a layout) -> CONT -> ADD chain, reading the scores
// once instead of H times.  `src` is the physical [n_blocks, H, nt, ns] F32 block score (the relu's
// input, so the relu is recomputed here); `dst` is [n_blocks, nt*ns] contiguous.
//
// ggml_reshape_4d() reinterprets the [n_blocks, H*nt, ns] mul_mat output as [n_blocks, H, nt, ns]
// with the head dimension fastest, so the physical head stride is n_blocks and the token stride is
// H*n_blocks -- exactly the indexing below.  fmaxf() is the relu and the add order is graph order, so
// the result is bitwise identical to the elementwise chain.
static __global__ void idx_relu_sum_f32(const float * __restrict__ src, float * __restrict__ dst,
                                        const int n_blocks, const int heads) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const int64_t tt = blockIdx.y;                        // token*stream, streams stacked
    const float * p  = src + tt * (int64_t) heads * n_blocks + b;
    float acc = fmaxf(p[0], 0.0f);
    for (int h = 1; h < heads; ++h) {
        acc = acc + fmaxf(p[(int64_t) h * n_blocks], 0.0f);
    }
    dst[tt * (int64_t) n_blocks + b] = acc;
}

int ggml_cuda_match_idx_relu_sum(const ggml_cgraph * g, int i, ggml_cuda_idx_relu_sum_args & a) {
    if (!ggml_cuda_idx_relu_sum_enabled() || i + 4 >= g->n_nodes) {
        return 0;
    }
    const ggml_tensor * relu = g->nodes[i];
    if (relu->op != GGML_OP_UNARY || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU) {
        return 0;
    }
    if (relu->type != GGML_TYPE_F32 || !ggml_is_contiguous(relu)) {
        return 0;
    }
    const ggml_tensor * src = relu->src[0];
    if (!src || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src)) {
        return 0;
    }
    // our L2a form: RELU([nb, H*nt, ns]) -> RESHAPE_4D([nb, H, nt, ns]) -> head views.  ggml
    // collapses a view-of-a-view, so the head views' view_src is the RELU root while their strides
    // come from the reshape (`sc`).  When L2a uses ggml_relu_inplace the RELU is itself a view of
    // the mul_mat result, so the collapsed root is relu->view_src; the plain chain (relu not
    // in-place, after the reshape) has relu->view_src == nullptr and the root is relu itself.
    const ggml_tensor * relu_root = relu->view_src != nullptr ? relu->view_src : relu;
    const ggml_tensor * sc = relu;
    int j = i + 1;
    if (g->nodes[j]->op == GGML_OP_RESHAPE && g->nodes[j]->src[0] == relu &&
            g->nodes[j]->view_src == relu_root && g->nodes[j]->type == GGML_TYPE_F32 && ggml_is_contiguous(g->nodes[j])) {
        sc = g->nodes[j];
        ++j;
    }
    const int64_t nb = sc->ne[0], H = sc->ne[1], nt = sc->ne[2], ns = sc->ne[3];
    if (H < 2 || H > 32 || nb < 64 || nt * ns < 64 || j + 1 >= g->n_nodes) {
        return 0;
    }
    auto is_slice = [&](const ggml_tensor * v, int64_t h) {
        return v->op == GGML_OP_VIEW && v->view_src == relu_root && v->type == GGML_TYPE_F32 &&
               v->ne[0] == nb && v->ne[1] == nt && v->ne[2] == ns && v->ne[3] == 1 &&
               v->nb[0] == sizeof(float) && v->nb[1] == sc->nb[2] && v->nb[2] == sc->nb[3] &&
               v->view_offs == (size_t) h * sc->nb[1];
    };
    const ggml_tensor * cont = g->nodes[j + 1];
    if (!is_slice(g->nodes[j], 0) || cont->op != GGML_OP_CONT || cont->src[0] != g->nodes[j]) {
        return 0;
    }
    const ggml_tensor * prev = cont;
    int k = j + 2;
    for (int64_t h = 1; h < H; ++h) {
        if (k + 1 >= g->n_nodes) {
            return 0;
        }
        const ggml_tensor * v = g->nodes[k];
        const ggml_tensor * add = g->nodes[k + 1];
        if (!is_slice(v, h) || add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32) {
            return 0;
        }
        if (add->src[0] != prev || add->src[1] != v || !ggml_are_same_shape(add, cont) || !ggml_is_contiguous(add)) {
            return 0;
        }
        prev = add;
        k += 2;
    }
    const int count = k - i;
    if (count > 32) {
        return 0;
    }
    int indices[32];
    enum ggml_op ops[32];
    for (int q = 0; q < count; ++q) {
        indices[q] = i + q;
        ops[q] = g->nodes[i + q]->op;
    }
    const int output = i + count - 1;
    if (!ggml_can_fuse_subgraph_ext(g, indices, count, ops, &output, 1)) {
        return 0;
    }
    if (src->data && prev->data) {
        const uintptr_t av = (uintptr_t) src->data, bv = (uintptr_t) prev->data;
        const bool overlap = av <= bv ? bv - av < ggml_nbytes(src) : av - bv < ggml_nbytes(prev);
        if (overlap) {
            return 0;
        }
    }
    a.score = src;
    a.dst   = (ggml_tensor *) prev;
    a.heads = (int) H;
    a.rows  = nt * ns;
    return count;
}

// Prefill indexer head reduction (relu + head-sum) for the qwen4exp sparse-attention graph.
// RDNA3_5 only (source of record).  The 2026-12-30 I2 A/B on RDNA3_0 (forced-chain arm) measured the
// fusion flat at pp4096 and ~0.7-1 % behind the plain chain at pp512/2048; its default prefill now
// takes the fused WMMA4 indexer instead (qwen4exp auto threshold 0), so RDNA3_0 keeps the plain
// chain when `LLAMA_QSA_SCORE_WMMA=0` is forced.  The kernel is a plain F32 fmaxf+add reduction,
// bit-identical to the elementwise chain (same graph order).
int ggml_cuda_indexer_relu_sum_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc)) {
        return 0;
    }
    ggml_cuda_idx_relu_sum_args args;
    const int count = ggml_cuda_match_idx_relu_sum(cgraph, i, args);
    if (count <= 0) {
        return 0;
    }
    ggml_cuda_op_idx_relu_sum(ctx, args);
    return count - 1;
}

bool ggml_cuda_idx_relu_sum_enabled() {
    static const bool v = getenv("GGML_CUDA_DISABLE_IDX_RELU_SUM") == nullptr ||
                          atoi(getenv("GGML_CUDA_DISABLE_IDX_RELU_SUM")) == 0;
    return v;
}

void ggml_cuda_op_idx_relu_sum(ggml_backend_cuda_context & ctx, const ggml_cuda_idx_relu_sum_args & args) {
    const ggml_tensor * s = args.score;
    GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
    GGML_ASSERT(args.dst->type == GGML_TYPE_F32 && ggml_is_contiguous(args.dst));
    GGML_ASSERT(args.heads >= 2 && args.rows >= 1);
    { static const int lg = [] { const char * e = getenv("GGML_CUDA_IDX_RELU_SUM_LOG"); return e ? atoi(e) : 0; }(); static unsigned cnt = 0;
      if (lg && cnt++ < 4) fprintf(stderr, "IDX_RELU_SUM score=%s nb=%lld heads=%d rows=%lld\n", s->name, (long long) s->ne[0], args.heads, (long long) args.rows); }
    const int n_blocks = (int) s->ne[0];
    constexpr int threads = 256;
    const dim3 grid((n_blocks + threads - 1) / threads, (unsigned) args.rows, 1);
    const ggml_cuda_kernel_launch_params lp(grid, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(idx_relu_sum_f32, lp, (const float *) s->data, (float *) args.dst->data, n_blocks, args.heads);
}

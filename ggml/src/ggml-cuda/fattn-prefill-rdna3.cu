// Attention for head size 128, GQA 16, on RDNA3_0 WMMA (gfx1100), over q8_0 or (opt-in
// GGML_CUDA_ATTN_RDNA3_IQ4NL=1, lossy) iq4_nl K and V: prefill, decode and verify batches.
//
// Same idea as fattn-prefill-rdna4.cu (the score product is transposed, S^T = K Q^T, so that the softmax result is
// already laid out for O^T += V^T P^T), with the gfx11 operand layout and a simpler row grouping:
//   * A wave is ONE query token: its 16 WMMA rows are the 16 query heads of one KV head. A block of NW waves covers
//     NW query tokens and shares every staged K/V tile. The mask of a tile is one 32-bit word per wave (a lane per
//     key), and no vote or rescale couples two tokens.
//   * gfx11 WMMA operands hold all 16 elements of the inner dimension in a lane (lanes l and l + 16 hold the same row);
//     lane l of an f32 result holds column l % 16, rows 2 e + l / 16. So S comes out as head l % 16, keys 2 e + l / 16,
//     and P needs one exchange between the half-waves to become an operand.
//   * O is accumulated in f32: on gfx11 it takes the registers an f16 result would take without op_sel packing, and a
//     prefill needs no split of the keys into parts.
//   * Masked keys never reach the result: their scores are replaced (not offset) by -inf, and in a partially masked
//     tile their V operands are zeroed, so neither stale cells nor signed zeros of theirs enter O.
// K is staged as [key][dim], V transposed as [dim][key], both padded so that a 16-byte LDS read is conflict-free.
// Fragments are read in groups of P3_PF ahead of their WMMAs with a scheduling barrier between groups, otherwise the
// compiler hoists all reads next to Q (64 VGPRs) and O (64) and spills.
// The next tile's quants are loaded into registers before the current tile's math, so the loads overlap it.
// The mask is the derived form (cell positions and per-token visible ranges, src[GGML_FA_EXT_SRC_KQ_DERIVED_*]) or the packed
// f16 one, of which only -inf or not is read.
//
// Decode, verify and short-read batches (1..48 tokens) take the same kernel with 4 tokens per block and the keys split
// into parts, one block per part, KV head and 4 tokens; flash_attn_combine_results adds the parts up.

#include "fattn-prefill-rdna3.cuh"
#include "common-reduce.cuh"
#include "common-launch.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdint>

// fattn.cu
template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst,
    int parallel_blocks, block_q8_1 * q8, float * had_dst);

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
#define P3_RDNA3 1
#else
#define P3_RDNA3 0
#endif

static constexpr int P3_D    = 128;
static constexpr int P3_GQA  = 16;
static constexpr int P3_TILE = 32;          // keys per staged tile: a lane per key for the mask
static constexpr int P3_KSTR = P3_D + 8;    // sK row stride (halves)
static constexpr int P3_VSTR = P3_TILE + 8; // sV row stride (halves)
static constexpr int P3_PF   = 2;           // fragments read ahead of their WMMAs
static constexpr int P3_ND   = P3_D / 16;   // WMMA steps over the head dimension
static constexpr int P3_MAXQ_DEC = 48;      // widest batch with the keys in parts (about even with the generic kernel at ~64, behind it above)
static constexpr int P3_MAX_PARTS = 96;     // fixed decode key-part count: a tile is always part t % P3_MAX_PARTS, so the
                                            // split does not move with the padded KV extent or the query width
static constexpr int P3_MINQ = 192;         // from here on the keys in one part; the generic kernel takes the batches in between

#if P3_RDNA3
typedef _Float16 p3_half2  __attribute__((ext_vector_type(2)));
typedef _Float16 p3_half16 __attribute__((ext_vector_type(16)));
typedef float    p3_float8 __attribute__((ext_vector_type(8)));
typedef uint32_t p3_uint8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ void p3_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// 8 VGPRs from two 16-byte LDS reads
static __device__ __forceinline__ p3_uint8 p3_lds_frag(const _Float16 * p) {
    const uint4 a = *(const uint4 *) p;
    const uint4 b = *(const uint4 *) (p + 8);
    return p3_uint8{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
}

static __device__ __forceinline__ p3_float8 p3_wmma(p3_uint8 a, const p3_uint8 b, const p3_float8 c) {
    // hides the 32-bit origin of a: otherwise a fragment that went through a branch is taken apart into halves again
    asm("" : "+v"(a));
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(p3_half16, a), __builtin_bit_cast(p3_half16, b), c);
}

typedef uint64_t p3_u64_a2 __attribute__((aligned(2)));
typedef uint16_t p3_u16_a2 __attribute__((aligned(2)));

// q8_0 blocks are 2-byte aligned (34 bytes)
static __device__ __forceinline__ uint2 p3_ld8(const char * p) {
    const uint64_t v = *(const p3_u64_a2 *) p;
    return make_uint2((uint32_t) v, (uint32_t) (v >> 32));
}

// two f16 of 1024 + byte 0/1 (sel 0x0c010c00) or 2/3 (0x0c030c02) of w
static __device__ __forceinline__ p3_half2 p3_h2(const uint32_t w, const uint32_t sel) {
    return __builtin_bit_cast(p3_half2, __builtin_amdgcn_perm(w, w, sel) | 0x64006400u);
}

// 8 q8_0 quants times the scale d, as f16 pairs: q + 128 as a byte is the f16 1024 + q + 128, minus 1152 exactly, times
// d rounded once (as q * d in f32 to f16)
static __device__ __forceinline__ void p3_q8(const uint2 q, const uint16_t d, uint32_t out[4]) {
    const p3_half2 d2  = __builtin_bit_cast(p3_half2, (uint32_t) d * 0x10001u);
    const p3_half2 off = {(_Float16) 1152.0f, (_Float16) 1152.0f};
    const uint32_t u0 = q.x ^ 0x80808080u, u1 = q.y ^ 0x80808080u;
    out[0] = __builtin_bit_cast(uint32_t, (p3_h2(u0, 0x0c010c00u) - off) * d2);
    out[1] = __builtin_bit_cast(uint32_t, (p3_h2(u0, 0x0c030c02u) - off) * d2);
    out[2] = __builtin_bit_cast(uint32_t, (p3_h2(u1, 0x0c010c00u) - off) * d2);
    out[3] = __builtin_bit_cast(uint32_t, (p3_h2(u1, 0x0c030c02u) - off) * d2);
}

// How a K or V row is read. A unit is what one load brings in: ND dims, in groups of 8 that go to different places of the row.
template <ggml_type T> struct p3_src;

template <> struct p3_src<GGML_TYPE_Q8_0> {
    typedef uint2 raw;
    static constexpr int ND = 8;
    static __device__ __forceinline__ int group(const int u, const int) { return u; }
    static __device__ __forceinline__ raw load(const char * row, const int u) { return p3_ld8(row + (34 * (u / 4) + 2 + 8 * (u % 4))); }
    static __device__ __forceinline__ void expand(const raw q, const char * row, const int u, uint32_t out[1][4]) {
        p3_q8(q, *(const p3_u16_a2 *) (row + 34 * (u / 4)), out[0]);
    }
};

// 8 bytes hold 8 values of the first half of a block (low nibbles) and 8 of the second half
template <> struct p3_src<GGML_TYPE_IQ4_NL> {
    typedef uint2 raw;
    static constexpr int ND = 16;
    static __device__ __forceinline__ int group(const int u, const int j) { return 4 * (u / 2) + u % 2 + 2 * j; }
    static __device__ __forceinline__ raw load(const char * row, const int u) { return p3_ld8(row + (18 * (u / 2) + 2 + 8 * (u % 2))); }
    // 4 codes to the bytes kvalues_iq4nl + 128
    static __device__ __forceinline__ uint32_t look(const uint32_t q) {
        const uint32_t q7  = q & 0x07070707u;
        const uint32_t vlo = __builtin_amdgcn_perm(0x766A5D4Fu, 0x3F2D1801u, q7);
        const uint32_t vhi = __builtin_amdgcn_perm(0xF1D9C5B5u, 0xA6998D81u, q7);
        return __builtin_amdgcn_perm(vhi, vlo, 0x03020100u | ((q & 0x08080808u) >> 1));
    }
    static __device__ __forceinline__ void expand(const raw q, const char * row, const int u, uint32_t out[2][4]) {
        const uint16_t d = *(const p3_u16_a2 *) (row + 18 * (u / 2));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            // p3_q8 takes signed quants
            p3_q8(make_uint2(look(q.x >> (4 * j)) ^ 0x80808080u, look(q.y >> (4 * j)) ^ 0x80808080u), d, out[j]);
        }
    }
};

// The units of one tile held by a thread: K units of one key, V units of a key pair.
template <int NT, ggml_type T> struct p3_raw {
    typedef p3_src<T> src;
    static constexpr int NU = P3_D / src::ND;          // units of a row
    static constexpr int NG = src::ND / 8;             // groups of 8 dims in a unit
    static constexpr int KN = P3_TILE * NU;            // K units of a tile
    static constexpr int VN = (P3_TILE / 2) * NU;      // V unit pairs of a tile
    static constexpr int KP = (KN + NT - 1) / NT;
    static constexpr int VP = (VN + NT - 1) / NT;
    typename src::raw kq[KP];
    typename src::raw vq[VP][2];
};

template <int NT, ggml_type T>
static __device__ __forceinline__ void p3_load(p3_raw<NT, T> & r, const int tid, const char * Kt, const int64_t k_nb1,
        const char * Vt, const int64_t v_nb1) {
    typedef p3_raw<NT, T> R;
#pragma unroll
    for (int j = 0; j < R::KP; ++j) {
        const int i = tid + j * NT;
        r.kq[j] = {};
        if (i < R::KN) {
            r.kq[j] = R::src::load(Kt + (i / R::NU) * (int) k_nb1, i % R::NU);
        }
    }
#pragma unroll
    for (int j = 0; j < R::VP; ++j) {
        const int i = tid + j * NT;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            r.vq[j][e] = {};
            if (i < R::VN) {
                r.vq[j][e] = R::src::load(Vt + (2 * (i % (P3_TILE / 2)) + e) * (int) v_nb1, i / (P3_TILE / 2));
            }
        }
    }
}

// The scales are read here, from cache lines the prefetch brought in.
template <int NT, ggml_type T>
static __device__ __forceinline__ void p3_store(const p3_raw<NT, T> & r, const int tid, const char * Kt, const int64_t k_nb1,
        const char * Vt, const int64_t v_nb1, _Float16 * sK, _Float16 * sV) {
    typedef p3_raw<NT, T> R;
#pragma unroll
    for (int j = 0; j < R::KP; ++j) {
        const int i = tid + j * NT;
        if (i < R::KN) {
            const int key = i / R::NU, u = i % R::NU;
            uint32_t k4[R::NG][4];
            R::src::expand(r.kq[j], Kt + key * (int) k_nb1, u, k4);
#pragma unroll
            for (int n = 0; n < R::NG; ++n) {
                *(uint4 *) (sK + key * P3_KSTR + 8 * R::src::group(u, n)) = make_uint4(k4[n][0], k4[n][1], k4[n][2], k4[n][3]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < R::VP; ++j) {
        const int i = tid + j * NT;
        if (i < R::VN) {
            const int kp = i % (P3_TILE / 2), u = i / (P3_TILE / 2);
            uint32_t pk[2][R::NG][4];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                R::src::expand(r.vq[j][e], Vt + (2 * kp + e) * (int) v_nb1, u, pk[e]);
            }
            // transposed: dim rows, a key pair per dword
#pragma unroll
            for (int n = 0; n < R::NG; ++n) {
                const int g = R::src::group(u, n);
#pragma unroll
                for (int x = 0; x < 4; ++x) {
                    *(uint32_t *) (sV + (8 * g + 2 * x    ) * P3_VSTR + 2 * kp) = __builtin_amdgcn_perm(pk[1][n][x], pk[0][n][x], 0x05040100u);
                    *(uint32_t *) (sV + (8 * g + 2 * x + 1) * P3_VSTR + 2 * kp) = __builtin_amdgcn_perm(pk[1][n][x], pk[0][n][x], 0x07060302u);
                }
            }
        }
    }
}
#endif // P3_RDNA3

// Q: f32, token t head h at Q + t * q_nb1 + h * q_nb2 (bytes). K, V: T_KV rows of P3_D, key k of KV head g at
// K + k * k_nb1 + g * k_nb2 (bytes). n_kv is a multiple of P3_TILE. blockIdx.z is stream * n_parts + part.
// !SPLIT: n_parts = 1, dst f32 [n_stream][n_q][n_heads][P3_D]. Otherwise dst gets the unnormalized sums [n_stream][n_q][n_heads][part][P3_D]
// and meta their maximum logit and sum of weights, the input of flash_attn_combine_results.
template <ggml_type T_KV, int NW, int WAVES_PER_EU, bool PACKED, bool SPLIT>
__launch_bounds__(NW * 32, WAVES_PER_EU)
static __global__ void p3_attn(
        const char * __restrict__ Q, const int64_t q_nb1, const int64_t q_nb2, const int64_t q_nb3,
        const char * __restrict__ K, const int64_t k_nb1, const int64_t k_nb2, const int64_t k_nb3,
        const char * __restrict__ V, const int64_t v_nb1, const int64_t v_nb2, const int64_t v_nb3,
        const int * __restrict__ cell_pos, const int * __restrict__ tok_lo, const int * __restrict__ tok_hi,
        const char * __restrict__ mask, const int64_t m_nb1, const int64_t m_nb3,
        float * __restrict__ dst, float2 * __restrict__ meta, const int n_parts_split,
        const int n_q, const int n_kv, const int n_heads, const float scale) {
#if P3_RDNA3
    constexpr int NT = NW * 32;
    __shared__ __align__(16) _Float16 sK[P3_TILE * P3_KSTR];
    __shared__ __align__(16) _Float16 sV[P3_D * P3_VSTR];

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int c    = lane % 16;
    const int h    = lane / 16;
    const int kvh  = blockIdx.y;

    const int  qtok  = blockIdx.x * NW + tid / 32;
    const int  qhead = kvh * P3_GQA + c;
    const bool live  = qtok < n_q; // wave-uniform

    const int n_parts = SPLIT ? n_parts_split : 1;
    const int part    = SPLIT ? blockIdx.z % n_parts : 0;
    const int stream  = PACKED ? blockIdx.z / n_parts : 0; // the derived mask describes one stream
    // tiles are dealt out in a fixed stride, so the part of a key (and with it the rounding) does not change when the
    // padded KV extent or the query width changes (GREEDY-PURITY width purity)
    const int kv_beg  = part * P3_TILE;
    const int kv_step = (SPLIT ? P3_MAX_PARTS : 1) * P3_TILE;

    const char * Kh = K + (int64_t) stream * k_nb3 + (int64_t) kvh * k_nb2;
    const char * Vh = V + (int64_t) stream * v_nb3 + (int64_t) kvh * v_nb2;
    int lo = 1, hi = -1;
    if constexpr (!PACKED) {
        if (live) {
            lo = tok_lo[qtok];
            hi = tok_hi[qtok];
        }
    }
    const uint16_t * mrow = PACKED ? (const uint16_t *) (mask + (int64_t) stream * m_nb3 + (int64_t) (live ? qtok : 0) * m_nb1) : nullptr;

    p3_raw<NT, T_KV> raw;
    p3_load<NT, T_KV>(raw, tid, Kh + (int64_t) kv_beg * k_nb1, k_nb1, Vh + (int64_t) kv_beg * v_nb1, v_nb1);

    // Q fragments: dims 16 * g + 0..15 of head c, in base-2 logit units
    p3_uint8 qf[P3_ND];
    {
        const float   mul = scale * 1.4426950408889634f;
        const float * q   = (const float *) (Q + (int64_t) stream * q_nb3 + (int64_t) (live ? qtok : 0) * q_nb1 + (int64_t) qhead * q_nb2);
#pragma unroll
        for (int g = 0; g < P3_ND; ++g) {
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const float4 f = *(const float4 *) (q + 16 * g + 4 * x);
                qf[g][2 * x + 0] = __builtin_bit_cast(uint32_t, p3_half2{(_Float16) (f.x * mul), (_Float16) (f.y * mul)});
                qf[g][2 * x + 1] = __builtin_bit_cast(uint32_t, p3_half2{(_Float16) (f.z * mul), (_Float16) (f.w * mul)});
            }
        }
    }

    p3_float8 acc[P3_ND];
#pragma unroll
    for (int g = 0; g < P3_ND; ++g) {
        acc[g] = p3_float8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    float m_run = -INFINITY; // the reference maximum of this lane's head (both half-waves agree)
    float l_run = 0.0f;      // the sum of p over this lane's keys

const int kv_end = n_kv / P3_TILE * P3_TILE; // = n_kv; spelled out, the register allocation stays clear of spills
    for (int kv0 = kv_beg; kv0 < kv_end; kv0 += kv_step) {
        const char * Kt = Kh + (int64_t) kv0 * k_nb1;
        const char * Vt = Vh + (int64_t) kv0 * v_nb1;
        p3_store<NT, T_KV>(raw, tid, Kt, k_nb1, Vt, v_nb1, sK, sV);
        // the keys of the tile this wave's token sees, and the additive mask bias of each key (log-2 units)
        bool  see;
        float m_bias;
        if constexpr (PACKED) {
            const uint16_t mv = live ? mrow[kv0 + lane] : 0xFC00u; // -inf
            see    = live && mv != 0xFC00u;
            m_bias = see ? (float) __builtin_bit_cast(_Float16, mv) : -INFINITY;
        } else {
            const int pos = cell_pos[kv0 + lane];
            see    = pos >= lo && pos <= hi;
            m_bias = see ? 0.0f : -INFINITY;
        }
        const uint32_t vis = (uint32_t) ggml_cuda_ballot(see);
        p3_lds_barrier();
        // the next tile's loads are in flight during this tile's math
        if (kv0 + kv_step < n_kv) {
            p3_load<NT, T_KV>(raw, tid, Kt + (int64_t) kv_step * k_nb1, k_nb1, Vt + (int64_t) kv_step * v_nb1, v_nb1);
        }

#pragma unroll
        for (int mt = 0; mt < P3_TILE / 16; ++mt) {
            const uint32_t sub = (vis >> (16 * mt)) & 0xFFFFu; // wave-uniform
            if (sub == 0) {
                continue;
            }
            // S^T: keys mt * 16 + 2 * e + h of head c
            p3_float8 s = {0, 0, 0, 0, 0, 0, 0, 0};
            const _Float16 * kr = sK + (mt * 16 + c) * P3_KSTR;
#pragma unroll
            for (int g = 0; g < P3_ND; g += P3_PF) {
                p3_uint8 kf[P3_PF];
#pragma unroll
                for (int j = 0; j < P3_PF; ++j) {
                    kf[j] = p3_lds_frag(kr + 16 * (g + j));
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int j = 0; j < P3_PF; ++j) {
                    s = p3_wmma(kf[j], qf[g + j], s);
                }
            }
            float mx = -INFINITY;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int bit = 2 * e + h;
                const float bias = __shfl(m_bias, mt * 16 + bit, 32);
                s[e] = (sub >> bit) & 1u ? s[e] + 1.4426950408889634f * bias : -INFINITY;
                mx   = fmaxf(mx, s[e]);
            }
            mx = fmaxf(mx, __shfl_xor(mx, 16, 32));

            // rescale only when some head's maximum grows
            if (__any(mx > m_run)) {
                const float m_new = fmaxf(m_run, mx);
                const float alpha = m_new == -INFINITY ? 1.0f : __builtin_amdgcn_exp2f(m_run - m_new);
#pragma unroll
                for (int g = 0; g < P3_ND; ++g) {
                    acc[g] *= alpha;
                }
                l_run *= alpha;
                m_run  = m_new;
            }

            // P of this lane's keys, summed as rounded; then all 16 keys in order in both half-waves
            uint32_t own[4];
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                p3_half2 p2;
#pragma unroll
                for (int y = 0; y < 2; ++y) {
                    const float sv = s[2 * x + y];
                    p2[y]  = (_Float16) (sv == -INFINITY ? 0.0f : __builtin_amdgcn_exp2f(sv - m_run));
                    l_run += (float) p2[y];
                }
                own[x] = __builtin_bit_cast(uint32_t, p2);
            }
            p3_uint8 pw;
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const uint32_t oth = __shfl_xor(own[x], 16, 32);
                const uint32_t ev  = h == 0 ? own[x] : oth; // keys 4 x + 0, 4 x + 2
                const uint32_t od  = h == 0 ? oth : own[x]; // keys 4 x + 1, 4 x + 3
                pw[2 * x]     = __builtin_amdgcn_perm(od, ev, 0x05040100u);
                pw[2 * x + 1] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
            }
            // nothing to add when every p of the wave rounds to zero
            if (!__any((own[0] | own[1] | own[2] | own[3]) != 0)) {
                continue;
            }
            // O^T += V^T P^T: dims 16 * g + 2 * e + h of head c
            const _Float16 * vr = sV + c * P3_VSTR + mt * 16;
#pragma unroll
            for (int g = 0; g < P3_ND; g += P3_PF) {
                p3_uint8 vf[P3_PF];
#pragma unroll
                for (int j = 0; j < P3_PF; ++j) {
                    vf[j] = p3_lds_frag(vr + 16 * (g + j) * P3_VSTR);
                }
                if (sub != 0xFFFFu) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const uint32_t two = (sub >> (2 * e)) & 3u;
                        const uint32_t msk = (two & 1u ? 0x0000FFFFu : 0u) | (two & 2u ? 0xFFFF0000u : 0u);
#pragma unroll
                        for (int j = 0; j < P3_PF; ++j) {
                            vf[j][e] &= msk;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int j = 0; j < P3_PF; ++j) {
                    acc[g + j] = p3_wmma(vf[j], pw, acc[g + j]);
                }
            }
        }
        p3_lds_barrier();
    }
    if (!live) {
        return;
    }
    const float l    = l_run + __shfl_xor(l_run, 16, 32);
    // a token that sees no key gets zeros
    const float   linv = SPLIT ? 1.0f : l > 0.0f ? 1.0f / l : 0.0f;
    const int64_t row  = (((int64_t) stream * n_q + qtok) * n_heads + qhead) * n_parts + part;
    if (SPLIT && h == 0) {
        // the combine kernel takes natural logits, and subtracts them: a part without a visible key must stay finite
        meta[row] = make_float2(m_run == -INFINITY ? -1e30f : m_run * 0.6931471805599453f, l);
    }
    float * o = dst + row * P3_D + h;
#pragma unroll
    for (int g = 0; g < P3_ND; ++g) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            o[16 * g + 2 * e] = acc[g][e] * linv;
        }
    }
#else
    GGML_UNUSED_VARS(Q, q_nb1, q_nb2, q_nb3, K, k_nb1, k_nb2, k_nb3, V, v_nb1, v_nb2, v_nb3, cell_pos, tok_lo, tok_hi, mask, m_nb1,
        m_nb3, dst, meta, n_parts_split, n_q, n_kv, n_heads, scale);
    NO_DEVICE_CODE;
#endif // P3_RDNA3
}

bool ggml_cuda_flash_attn_ext_prefill_rdna3_applies(const int device, const ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_PP_ATTN_RDNA3");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled || !GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[device].cc)) {
        return false;
    }

    const ggml_tensor * Q        = dst->src[0];
    const ggml_tensor * K        = dst->src[1];
    const ggml_tensor * V        = dst->src[2];
    const ggml_tensor * mask     = dst->src[3];
    const ggml_tensor * cell_pos = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS];
    const ggml_tensor * tok_lo   = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO];
    const ggml_tensor * tok_hi   = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI];
    const bool          derived  = cell_pos != nullptr;
    const int64_t       n_stream = Q->ne[3];
    if (derived) {
        if (tok_lo == nullptr || tok_hi == nullptr || n_stream != 1 || cell_pos->ne[0] < K->ne[1] ||
            tok_lo->ne[0] != Q->ne[1] || tok_hi->ne[0] != Q->ne[1]) {
            return false;
        }
    } else if (mask == nullptr || mask->type != GGML_TYPE_F16 || mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] ||
            mask->ne[2] != 1 || mask->ne[3] != n_stream || mask->nb[0] != sizeof(uint16_t)) {
        return false;
    }
    // no sinks, kv rows, bias or other extra inputs
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr && dst->src[i] != cell_pos && dst->src[i] != tok_lo && dst->src[i] != tok_hi) {
            return false;
        }
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    static const bool iq4nl = [] {
        const char * e = getenv("GGML_CUDA_ATTN_RDNA3_IQ4NL");
        return e != nullptr && atoi(e) != 0;
    }();
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || K->type != V->type ||
        (K->type != GGML_TYPE_Q8_0 && !(iq4nl && K->type == GGML_TYPE_IQ4_NL))) {
        return false;
    }
    if (Q->ne[0] != P3_D || K->ne[0] != P3_D || V->ne[0] != P3_D || K->ne[2] == 0 || Q->ne[2] != P3_GQA * K->ne[2] ||
        V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1] || K->ne[3] != n_stream || V->ne[3] != n_stream) {
        return false;
    }
    static const bool decode = [] {
        const char * e = getenv("GGML_CUDA_DEC_ATTN_RDNA3");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!(Q->ne[1] >= P3_MINQ || (decode && Q->ne[1] <= P3_MAXQ_DEC && K->ne[1] >= 2 * P3_TILE))) {
        return false;
    }
    if (K->ne[1] == 0 || K->ne[1] % P3_TILE != 0 || K->ne[1] > INT32_MAX / 2 || Q->ne[1] > INT32_MAX / 2) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || dst->ne[0] != P3_D || dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1] || dst->ne[3] != n_stream) {
        return false;
    }
    // every block reads the whole K and V: with cells in host memory that would be once per block over PCIe
    if (ggml_cuda_kv_is_windowed(K->data) || ggml_cuda_kv_is_windowed(V->data)) {
        return false;
    }
    // float4 loads of Q; 2-byte aligned loads of the K and V rows
    return (uintptr_t) Q->data % 16 == 0 && Q->nb[1] % 16 == 0 && Q->nb[2] % 16 == 0 && Q->nb[3] % 16 == 0 &&
        (uintptr_t) K->data % 2 == 0 && K->nb[1] % 2 == 0 && K->nb[2] % 2 == 0 &&
        (uintptr_t) V->data % 2 == 0 && V->nb[1] % 2 == 0 && V->nb[2] % 2 == 0 &&
        K->nb[1] * P3_TILE <= INT32_MAX && V->nb[1] * P3_TILE <= INT32_MAX;
}

template <ggml_type T_KV, int NW, int WAVES_PER_EU, bool SPLIT>
static void p3_launch_t(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * out, float2 * meta, const int n_parts) {
    const ggml_tensor * Q        = dst->src[0];
    const ggml_tensor * K        = dst->src[1];
    const ggml_tensor * V        = dst->src[2];
    const ggml_tensor * mask     = dst->src[3];
    const ggml_tensor * cell_pos = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS];
    const ggml_tensor * tok_lo   = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO];
    const ggml_tensor * tok_hi   = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int  n_q = (int) Q->ne[1];
    const dim3 grid((unsigned) ((n_q + NW - 1) / NW), (unsigned) K->ne[2], (unsigned) (n_parts * Q->ne[3]));
    const auto launch = [&](const auto kernel) {
        kernel<<<grid, NW * 32, 0, ctx.stream()>>>(
            (const char *) Q->data, Q->nb[1], Q->nb[2], Q->nb[3], (const char *) K->data, K->nb[1], K->nb[2], K->nb[3],
            (const char *) V->data, V->nb[1], V->nb[2], V->nb[3],
            cell_pos ? (const int *) cell_pos->data : nullptr, cell_pos ? (const int *) tok_lo->data : nullptr,
            cell_pos ? (const int *) tok_hi->data : nullptr,
            cell_pos ? nullptr : (const char *) mask->data, cell_pos ? 0 : mask->nb[1], cell_pos ? 0 : mask->nb[3],
            out, meta, n_parts, n_q, (int) K->ne[1], (int) Q->ne[2], scale);
        CUDA_CHECK(cudaGetLastError());
    };
    if (cell_pos) {
        launch(p3_attn<T_KV, NW, WAVES_PER_EU, false, SPLIT>);
    } else {
        launch(p3_attn<T_KV, NW, WAVES_PER_EU, true, SPLIT>);
    }
}

template <int NW, int WAVES_PER_EU, bool SPLIT>
static void p3_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * out, float2 * meta, const int n_parts) {
    switch (dst->src[1]->type) {
        case GGML_TYPE_Q8_0:   p3_launch_t<GGML_TYPE_Q8_0,   NW, WAVES_PER_EU, SPLIT>(ctx, dst, out, meta, n_parts); break;
        case GGML_TYPE_IQ4_NL: p3_launch_t<GGML_TYPE_IQ4_NL, NW, WAVES_PER_EU, SPLIT>(ctx, dst, out, meta, n_parts); break;
        default: GGML_ABORT("fatal error");
    }
}

// Decode, verify and short-read batches: the keys in parts, added up by the generic path's combine kernel, which also publishes
// the Q8_1 copy of the output for the projection that follows (as launch_fattn does).
static void p3_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n_tiles = (int) (dst->src[1]->ne[1] / P3_TILE);
    // the partition stride is the fixed P3_MAX_PARTS; only the active prefix of parts is launched and combined
    const int n_parts = std::min(P3_MAX_PARTS, n_tiles);

    ggml_cuda_pool_alloc<float>  parts(ctx.pool(), (size_t) n_parts * ggml_nelements(dst));
    ggml_cuda_pool_alloc<float2> meta (ctx.pool(), (size_t) n_parts * ggml_nrows(dst));
    p3_launch<4, 6, true>(ctx, dst, parts.ptr, meta.ptr, n_parts);

    static const bool combine_q8 = [] { const char * e = getenv("GGML_CUDA_FA_COMBINE_Q8"); return e == nullptr || atoi(e) != 0; }();
    block_q8_1 *  q8   = nullptr;
    const int64_t ne10 = dst->ne[0] * dst->ne[1];
    if (combine_q8 && ne10 % MATRIX_ROW_PADDING == 0) {
        const int64_t rows  = dst->ne[2] * dst->ne[3];
        bool          found = false;
        void * p = ctx.q8_1_cache_get(dst, ctx.curr_stream_no, rows * ne10 / QK8_1 * sizeof(block_q8_1),
                                      ne10, dst->ne[2], dst->ne[3], 1, ne10, ne10 * dst->ne[2], rows * ne10, found);
        q8 = found ? nullptr : (block_q8_1 *) p;
    }
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(
        dim3(dst->ne[2], dst->ne[1], dst->ne[3]), dim3(P3_D, 1, 1), n_parts * sizeof(float2), ctx.stream());
    launch_fattn_combine_results<P3_D>(params, parts.ptr, meta.ptr, (float *) dst->data, n_parts, q8, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_flash_attn_ext_prefill_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[0]->ne[1] <= P3_MAXQ_DEC) {
        p3_decode(ctx, dst);
        return;
    }
    // Six waves fit a SIMD, so a WGP holds two blocks of 12 or three of 8: 12 shares a tile among more tokens, 8 fills the
    // last round better once there are several.
    if (dst->src[0]->ne[1] <= 1152) {
        p3_launch<12, 6, false>(ctx, dst, (float *) dst->data, nullptr, 1);
    } else {
        p3_launch<8, 6, false>(ctx, dst, (float *) dst->data, nullptr, 1);
    }
}

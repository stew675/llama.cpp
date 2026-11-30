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
// The next tile's quants are loaded into registers during the current tile's math, so the loads overlap it.
// A prefill block is 24 waves, one block per WGP, and stages 3 tiles between two barriers: each tile is dequantized once for 24
// tokens. A barrier stops the whole WGP there, so the scales and cell positions are loaded ahead too: no wave waits for memory
// between the barriers. The grid is whole rounds of one block of 24 tokens per WGP; the blocks of the rest hold fewer tokens
// (their other waves only stage), so that the rest spreads over all WGPs.
// The mask is the derived form (cell positions and per-token visible ranges, src[GGML_FA_EXT_SRC_KQ_DERIVED_*]) or the packed
// f16 one (-inf, or a bias that is added to the logit).
//
// Decode, verify and short-read batches (1..48 tokens) take the same kernel with the keys split into parts: one block per
// part, KV head and 4 tokens (up to 4 tokens, and always on gfx1102 and gfx1103) or 8 tokens (more). flash_attn_combine_results adds up the parts of the blocks of
// 4 tokens. Those of 8 tokens store their sums part by part and only where a token sees a key; p3_combine adds them up in the same order.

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
static constexpr int P3_WGP  = 48;          // round of 48 blocks (WGPs of a 7900 XTX/W7900); smaller cards schedule more rounds
static constexpr int P3_STAGE = 3;          // tiles a prefill block stages between two barriers
static constexpr int P3_PRE  = 4;           // decode parts of up to this many tiles look at the mask first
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

// q8_0 blocks are 2-byte aligned (34 bytes). The offset is unsigned 32-bit: a load with a scalar base needs no 64-bit add per lane.
static __device__ __forceinline__ uint2 p3_ld8(const char * base, const uint32_t off) {
    const uint64_t v = *(const p3_u64_a2 *) (base + off);
    return make_uint2((uint32_t) v, (uint32_t) (v >> 32));
}

// two f16 of 1024 + byte 0/1 (sel 0x04010400) or 2/3 (0x04030402) of w
static __device__ __forceinline__ p3_half2 p3_h2(const uint32_t w, const uint32_t sel) {
    return __builtin_bit_cast(p3_half2, __builtin_amdgcn_perm(0x64646464u, w, sel));
}

// 8 q8_0 quants times the scale d, as f16 pairs: q + 128 as a byte is the f16 1024 + q + 128, minus 1152 exactly, times
// d rounded once (as q * d in f32 to f16)
// both halves of a times the low half of d
static __device__ __forceinline__ uint32_t p3_mul_lo(const p3_half2 a, const uint32_t d) {
    const uint32_t a32 = __builtin_bit_cast(uint32_t, a);
    uint32_t r;
    asm("v_pk_mul_f16 %0, %1, %2 op_sel_hi:[1,0]" : "=v"(r) : "v"(a32), "v"(d));
    return r;
}

static __device__ __forceinline__ void p3_q8(const uint2 q, const uint32_t d32, uint32_t out[4]) {
    const p3_half2 off = {(_Float16) 1152.0f, (_Float16) 1152.0f};
    const uint32_t u0 = q.x ^ 0x80808080u, u1 = q.y ^ 0x80808080u;
    out[0] = p3_mul_lo(p3_h2(u0, 0x04010400u) - off, d32);
    out[1] = p3_mul_lo(p3_h2(u0, 0x04030402u) - off, d32);
    out[2] = p3_mul_lo(p3_h2(u1, 0x04010400u) - off, d32);
    out[3] = p3_mul_lo(p3_h2(u1, 0x04030402u) - off, d32);
}

// Hides a per-lane offset from the loop optimizer: its zero extension stays next to the load, which then takes the scalar base
// and this register, without a 64-bit add per lane.
static __device__ __forceinline__ uint32_t p3_opaque(uint32_t & x) {
    asm("" : "+v"(x));
    return x;
}

// How a K or V row is read. A unit is what one load brings in: ND dims, in groups of 8 that go to different places of the row.
template <ggml_type T> struct p3_src;

template <> struct p3_src<GGML_TYPE_Q8_0> {
    typedef uint2 raw;
    static constexpr int ND = 8;
    static __device__ __forceinline__ int group(const int u, const int) { return u; }
    // byte offsets in a row of the quants of unit u and of their scale
    static __device__ __forceinline__ uint32_t qoff(const uint32_t u) { return 34 * (u / 4) + 2 + 8 * (u % 4); }
    static __device__ __forceinline__ uint32_t doff(const uint32_t u) { return 34 * (u / 4); }
    static __device__ __forceinline__ void expand(const raw q, const uint32_t d, uint32_t out[1][4]) {
        p3_q8(q, d, out[0]);
    }
    // the same unit of two keys with the scales d0 and d1 (16 bits each), as key pairs per dim: the bytes of the two keys are
    // put side by side first, so the values come out in place
    static __device__ __forceinline__ void expand2(const raw q0, const raw q1, const uint32_t d0, const uint32_t d1, uint32_t out[1][8]) {
        const p3_half2 off = {(_Float16) 1152.0f, (_Float16) 1152.0f};
        const uint32_t d  = d0 | (d1 << 16);
        const uint32_t a[2] = {q0.x ^ 0x80808080u, q0.y ^ 0x80808080u};
        const uint32_t b[2] = {q1.x ^ 0x80808080u, q1.y ^ 0x80808080u};
#pragma unroll
        for (int w = 0; w < 2; ++w) {
#pragma unroll
            for (int y = 0; y < 2; ++y) {
                // dims 4 w + 2 y and the next one, of both keys
                const uint32_t t = __builtin_amdgcn_perm(b[w], a[w], y == 0 ? 0x05010400u : 0x07030602u);
                out[0][4 * w + 2 * y]     = __builtin_bit_cast(uint32_t, (p3_h2(t, 0x04010400u) - off) * __builtin_bit_cast(p3_half2, d));
                out[0][4 * w + 2 * y + 1] = __builtin_bit_cast(uint32_t, (p3_h2(t, 0x04030402u) - off) * __builtin_bit_cast(p3_half2, d));
            }
        }
    }
};

// 8 bytes hold 8 values of the first half of a block (low nibbles) and 8 of the second half
template <> struct p3_src<GGML_TYPE_IQ4_NL> {
    typedef uint2 raw;
    static constexpr int ND = 16;
    static __device__ __forceinline__ int group(const int u, const int j) { return 4 * (u / 2) + u % 2 + 2 * j; }
    static __device__ __forceinline__ uint32_t qoff(const uint32_t u) { return 18 * (u / 2) + 2 + 8 * (u % 2); }
    static __device__ __forceinline__ uint32_t doff(const uint32_t u) { return 18 * (u / 2); }
    // 4 codes to the bytes kvalues_iq4nl + 128
    static __device__ __forceinline__ uint32_t look(const uint32_t q) {
        const uint32_t q7  = q & 0x07070707u;
        const uint32_t vlo = __builtin_amdgcn_perm(0x766A5D4Fu, 0x3F2D1801u, q7);
        const uint32_t vhi = __builtin_amdgcn_perm(0xF1D9C5B5u, 0xA6998D81u, q7);
        return __builtin_amdgcn_perm(vhi, vlo, 0x03020100u | ((q & 0x08080808u) >> 1));
    }
    static __device__ __forceinline__ void expand(const raw q, const uint32_t d, uint32_t out[2][4]) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            // p3_q8 takes signed quants
            p3_q8(make_uint2(look(q.x >> (4 * j)) ^ 0x80808080u, look(q.y >> (4 * j)) ^ 0x80808080u), d, out[j]);
        }
    }
    static __device__ __forceinline__ void expand2(const raw q0, const raw q1, const uint32_t d0, const uint32_t d1, uint32_t out[2][8]) {
        uint32_t pk[2][2][4];
        expand(q0, d0, pk[0]);
        expand(q1, d1, pk[1]);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                out[n][2 * x]     = __builtin_amdgcn_perm(pk[1][n][x], pk[0][n][x], 0x05040100u);
                out[n][2 * x + 1] = __builtin_amdgcn_perm(pk[1][n][x], pk[0][n][x], 0x07060302u);
            }
        }
    }
};

// The units of one tile held by a thread: K units of one key, V units of a key pair.
template <int NT, ggml_type T, bool AH> struct p3_raw {
    typedef p3_src<T> src;
    static constexpr int NU = P3_D / src::ND;          // units of a row
    static constexpr int NG = src::ND / 8;             // groups of 8 dims in a unit
    static constexpr int KN = P3_TILE * NU;            // K units of a tile
    static constexpr int VN = (P3_TILE / 2) * NU;      // V unit pairs of a tile
    static constexpr int KP = (KN + NT - 1) / NT;
    static constexpr int VP = (VN + NT - 1) / NT;
    typename src::raw kq[KP];
    typename src::raw vq[VP][2];
    // byte offsets in the tile of the quants and of the scales
    uint32_t kqo[KP], kdo[KP], vqo[VP][2], vdo[VP][2];
    // the scales come with the quants, ahead of their use
    static constexpr bool AHEAD = AH;
    uint32_t kd[KP], vd[VP][2];
    // K unit of slot j, or -1. A slot that is not full goes to the last threads, the one of V to the first: an even load per wave.
    static __device__ __forceinline__ int kidx(const int tid, const int j) {
        if ((j + 1) * NT <= KN) {
            return tid + j * NT;
        }
        const int i = tid + KN - NT;
        return i >= j * NT ? i : -1;
    }
    // every thread has a unit in slot j
    static constexpr bool kfull(const int j) { return (j + 1) * NT <= KN; }
    static constexpr bool vfull(const int j) { return (j + 1) * NT <= VN; }
};

template <int NT, ggml_type T, bool AH>
static __device__ __forceinline__ void p3_offsets(p3_raw<NT, T, AH> & r, const int tid, const int key0, const int64_t k_nb1, const int64_t v_nb1) {
    typedef p3_raw<NT, T, AH> R;
#pragma unroll
    for (int j = 0; j < R::KP; ++j) {
        const uint32_t i   = (uint32_t) R::kidx(tid, j);
        const uint32_t row = (i / R::NU + (uint32_t) key0) * (uint32_t) k_nb1;
        r.kqo[j] = row + R::src::qoff(i % R::NU);
        r.kdo[j] = row + R::src::doff(i % R::NU);
    }
#pragma unroll
    for (int j = 0; j < R::VP; ++j) {
        const uint32_t i = (uint32_t) (tid + j * NT);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint32_t row = (2 * (i % (P3_TILE / 2)) + e + (uint32_t) key0) * (uint32_t) v_nb1;
            r.vqo[j][e] = row + R::src::qoff(i / (P3_TILE / 2));
            r.vdo[j][e] = row + R::src::doff(i / (P3_TILE / 2));
        }
    }
}

template <int NT, ggml_type T, bool AH>
static __device__ __forceinline__ void p3_load(p3_raw<NT, T, AH> & r, const int tid, const char * Kt, const char * Vt) {
    typedef p3_raw<NT, T, AH> R;
#pragma unroll
    for (int j = 0; j < R::KP; ++j) {
        if (R::kfull(j) || R::kidx(tid, j) >= 0) {
            r.kq[j] = p3_ld8(Kt, p3_opaque(r.kqo[j]));
            if constexpr (R::AHEAD) {
                r.kd[j] = *(const p3_u16_a2 *) (Kt + p3_opaque(r.kdo[j]));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < R::VP; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (R::vfull(j) || tid + j * NT < R::VN) {
                r.vq[j][e] = p3_ld8(Vt, p3_opaque(r.vqo[j][e]));
                if constexpr (R::AHEAD) {
                    r.vd[j][e] = *(const p3_u16_a2 *) (Vt + p3_opaque(r.vdo[j][e]));
                }
            }
        }
    }
}

// Without AHEAD the scales are read here, from cache lines the prefetch brought in.
template <int NT, ggml_type T, bool AH>
static __device__ __forceinline__ void p3_store(p3_raw<NT, T, AH> & r, const int tid, const char * Kt, const char * Vt, _Float16 * sK, _Float16 * sV) {
    typedef p3_raw<NT, T, AH> R;
#pragma unroll
    for (int j = 0; j < R::KP; ++j) {
        const int i = R::kidx(tid, j);
        if (R::kfull(j) || i >= 0) {
            const uint32_t key = (uint32_t) i / R::NU, u = (uint32_t) i % R::NU;
            uint32_t k4[R::NG][4];
            uint32_t d;
            if constexpr (R::AHEAD) {
                d = r.kd[j];
            } else {
                d = *(const p3_u16_a2 *) (Kt + p3_opaque(r.kdo[j]));
            }
            R::src::expand(r.kq[j], d, k4);
#pragma unroll
            for (int n = 0; n < R::NG; ++n) {
                *(uint4 *) (sK + key * P3_KSTR + 8 * R::src::group(u, n)) = make_uint4(k4[n][0], k4[n][1], k4[n][2], k4[n][3]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < R::VP; ++j) {
        const int i = tid + j * NT;
        if (R::vfull(j) || i < R::VN) {
            const uint32_t kp = (uint32_t) i % (P3_TILE / 2), u = (uint32_t) i / (P3_TILE / 2);
            uint32_t d[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                if constexpr (R::AHEAD) {
                    d[e] = r.vd[j][e];
                } else {
                    d[e] = *(const p3_u16_a2 *) (Vt + p3_opaque(r.vdo[j][e]));
                }
            }
            uint32_t pk[R::NG][8];
            R::src::expand2(r.vq[j][0], r.vq[j][1], d[0], d[1], pk);
            // transposed: dim rows, a key pair per dword
#pragma unroll
            for (int n = 0; n < R::NG; ++n) {
                const int g = R::src::group(u, n);
#pragma unroll
                for (int x = 0; x < 8; ++x) {
                    *(uint32_t *) (sV + (8 * g + x) * P3_VSTR + 2 * kp) = pk[n][x];
                }
            }
        }
    }
}
#endif // P3_RDNA3

// Q: f32, token t head h at Q + t * q_nb1 + h * q_nb2 (bytes). K, V: T_KV rows of P3_D, key k of KV head g at
// K + k * k_nb1 + g * k_nb2 (bytes). n_kv is a multiple of P3_TILE. blockIdx.z is stream * n_parts + part.
// !SPLIT: n_parts = 1, n_parts_split is 4 * full blocks + the code of the tokens per block after them (M > 1), dst f32 [n_stream][n_q][n_heads][P3_D]. Otherwise dst gets the unnormalized sums [n_stream][n_q][n_heads][part][P3_D]
// and meta their maximum logit and sum of weights, the input of flash_attn_combine_results. NW >= 8: dst is [part][n_stream][n_q][n_heads][P3_D]
// with the dims of a row in the order of its stores (see there), and a meta sum of -0 marks a row that is not stored.
// A block stages M tiles between two barriers, tile m by its waves m * NW / M and up.
template <ggml_type T_KV, int NW, int WAVES_PER_EU, bool PACKED, bool SPLIT, int M>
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
    constexpr int NT = NW * 32 / M; // threads that stage one tile
    __shared__ __align__(16) _Float16 sK[M * P3_TILE * P3_KSTR];
    __shared__ __align__(16) _Float16 sV[M * P3_D * P3_VSTR];

    const int tid  = threadIdx.x % NT;
    // wave-uniform, and known as such: the tests on it take no vector instructions
    const int grp  = M > 1 ? (int) __builtin_amdgcn_readfirstlane(threadIdx.x / NT) : 0;
    const int lane = tid % 32;
    const int c    = lane % 16;
    const int h    = lane / 16;
    const int kvh  = blockIdx.y;

    int qtok = blockIdx.x * NW + threadIdx.x / 32;
    if constexpr (!SPLIT && M > 1) {
        // The blocks after the full ones hold 8, 12, 16 or 24 tokens, in waves that are spread evenly over the SIMDs.
        // The other waves only stage.
        static_assert(NW == 24, "wave patterns are for 24 waves");
        const int full = n_parts_split >> 2, code = n_parts_split & 3;
        if ((int) blockIdx.x >= full) {
            const int  wv  = threadIdx.x / 32;
            const int  per = code == 0 ? 8 : code == 1 ? 12 : code == 2 ? 16 : 24;
            const int  idx = code == 0 ? wv / 3 : code == 1 ? wv / 8 * 4 + wv % 8 : code == 2 ? wv - wv / 3 : wv;
            const bool sel = code == 0 ? wv % 3 == 0 : code == 1 ? wv % 8 < 4 : code == 2 ? wv % 3 != 2 : true;
            qtok = sel ? full * NW + ((int) blockIdx.x - full) * per + idx : n_q;
        }
    }
    if constexpr (SPLIT) {
        qtok = __builtin_amdgcn_readfirstlane(qtok); // wave-uniform, and known as such
    }
    const int  qhead = kvh * P3_GQA + c;
    const bool live  = qtok < n_q; // wave-uniform

    const int n_parts = SPLIT ? n_parts_split : 1;
    const int part    = SPLIT ? blockIdx.z % n_parts : 0;
    const int stream  = PACKED ? blockIdx.z / n_parts : 0; // the derived mask describes one stream
    // tiles are dealt out in a fixed stride, so the part of a key (and with it the rounding) does not change when the
    // padded KV extent or the query width changes (GREEDY-PURITY width purity)
    const int kv_beg  = part * P3_TILE;
    const int kv_step = (SPLIT ? P3_MAX_PARTS : M) * P3_TILE;
    const int kv_grp  = grp * P3_TILE; // of this thread's tile in the staged ones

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

    // A short part: the tiles that some token of the block sees (bit j: tile kv_beg + j * kv_step). The others are not
    // loaded, and a block that sees nothing ends here: in a window layer most blocks or tiles go this way.
    constexpr bool PRE = SPLIT && PACKED && M == 1;
    // the rows of a part in which the token sees no key are not stored: p3_combine does not read them
    constexpr bool SKIP = SPLIT && NW >= 8;
    // LEAN: the block must fit 192 registers (see p3_decode). What only a tile with hidden or biased keys needs is made
    // there, not kept in registers over the loop.
    constexpr bool LEAN = SPLIT && NW >= 8;
    const bool pre     = PRE && n_kv <= P3_PRE * P3_MAX_PARTS * P3_TILE; // block-uniform
    uint32_t   tiles   = 1;
    if constexpr (PRE) {
        if (pre) {
            __shared__ __align__(16) uint32_t s_vis[(NW + 3) / 4 * 4];
            uint16_t mv[P3_PRE];
#pragma unroll
            for (int j = 0; j < P3_PRE; ++j) {
                mv[j] = 0xFC00u;
                if (live && kv_beg + j * kv_step < n_kv) {
                    mv[j] = mrow[kv_beg + j * kv_step + lane];
                }
            }
            uint32_t mine = 0;
#pragma unroll
            for (int j = 0; j < P3_PRE; ++j) {
                mine |= __any(mv[j] != 0xFC00u) ? 1u << j : 0u;
            }
            s_vis[threadIdx.x / 32] = mine;
            p3_lds_barrier();
            uint32_t all = 0;
#pragma unroll
            for (int w = 0; w < NW; w += 4) {
                const uint4 v = *(const uint4 *) (s_vis + w);
                all |= v.x | v.y | v.z | v.w;
            }
            tiles = __builtin_amdgcn_readfirstlane(all);
            if (tiles == 0) {
                // the result of a part without a visible key
                if (live) {
                    const int64_t row = (((int64_t) stream * n_q + qtok) * n_heads + qhead) * n_parts + part;
                    if (h == 0) {
                        meta[row] = make_float2(-1e30f, SKIP ? -0.0f : 0.0f);
                    }
                    if constexpr (!SKIP) {
                        float * o = dst + row * P3_D + h;
#pragma unroll
                        for (int i = 0; i < P3_D / 2; ++i) {
                            o[2 * i] = 0.0f;
                        }
                    }
                }
                return;
            }
        }
    }
    int       tj     = pre ? __builtin_ctz(tiles) : 0; // the tile of the part that is staged
    const int kv_fst = kv_beg + tj * kv_step;

    // scales and cell positions are loaded with the quants. Not with 4 waves: no registers left there.
    constexpr bool AH = !SPLIT || NW >= 8;
    p3_raw<NT, T_KV, AH> raw;
    p3_offsets<NT, T_KV, AH>(raw, tid, kv_grp, k_nb1, v_nb1);
    if (M == 1 || kv_fst + kv_grp < n_kv) {
        p3_load<NT, T_KV, AH>(raw, tid, Kh + (int64_t) kv_fst * k_nb1, Vh + (int64_t) kv_fst * v_nb1);
    }
    // SPLIT: the mask word of this lane's key in the next tile, loaded with the quants
    uint32_t m_off = (uint32_t) lane * sizeof(uint16_t);
    uint32_t mw_nx = 0xFC00u;
    if constexpr (SPLIT && PACKED) {
        mw_nx = *(const uint16_t *) ((const char *) (mrow + kv_fst) + p3_opaque(m_off));
    }
    _Float16 * sKg = sK + grp * (P3_TILE * P3_KSTR);
    _Float16 * sVg = sV + grp * (P3_D * P3_VSTR);
    uint32_t cp_off = (uint32_t) lane * sizeof(int); // of this lane's key in the cell positions of a tile
    int pos_m[M]; // AH: the cell positions of this lane's keys in the next tiles
    if constexpr (AH && !PACKED) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            pos_m[m] = 0;
            if (kv_beg + m * P3_TILE < n_kv) {
                pos_m[m] = *(const int *) ((const char *) (cell_pos + kv_beg + m * P3_TILE) + p3_opaque(cp_off));
            }
        }
    }

    // Q fragments: dims 16 * g + 0..15 of head c, in base-2 logit units
    p3_uint8 qf[P3_ND];
    {
        const float   mul = scale * 1.4426950408889634f;
        const float * q   = (const float *) (Q + (int64_t) stream * q_nb3 + (int64_t) (live ? qtok : 0) * q_nb1 + (int64_t) qhead * q_nb2);
        if constexpr (SPLIT) {
            // all loads first: a decode block is short, and this way it waits for Q once
            float4 f[P3_ND][4];
#pragma unroll
            for (int g = 0; g < P3_ND; ++g) {
#pragma unroll
                for (int x = 0; x < 4; ++x) {
                    f[g][x] = *(const float4 *) (q + 16 * g + 4 * x);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int g = 0; g < P3_ND; ++g) {
#pragma unroll
                for (int x = 0; x < 4; ++x) {
                    qf[g][2 * x + 0] = __builtin_bit_cast(uint32_t, p3_half2{(_Float16) (f[g][x].x * mul), (_Float16) (f[g][x].y * mul)});
                    qf[g][2 * x + 1] = __builtin_bit_cast(uint32_t, p3_half2{(_Float16) (f[g][x].z * mul), (_Float16) (f[g][x].w * mul)});
                }
            }
        } else {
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
    }

    p3_float8 acc[P3_ND];
#pragma unroll
    for (int g = 0; g < P3_ND; ++g) {
        acc[g] = p3_float8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    float m_run = -INFINITY; // the reference maximum of this lane's head (both half-waves agree)
    // a copy in a second register: two subtractions from different registers pair into one dual instruction
    float m_two = -INFINITY;
    if constexpr (!SPLIT) {
        asm("" : "+v"(m_two));
    }
    float m_thr = -INFINITY; // !SPLIT: m_run - 20 (log-2 units)
    // P exchange: this half-wave's keys go to the even or to the odd halves
    uint32_t x_lo = h == 0 ? 0x05040100u : 0x01000504u;
    uint32_t x_hi = h == 0 ? 0x07060302u : 0x03020706u;
    asm("" : "+v"(x_lo));
    asm("" : "+v"(x_hi));
    // the same lane of the other half-wave, as a ds_bpermute index
    int x_idx = (lane ^ 16) << 2;
    asm("" : "+v"(x_idx));
    // the start of S, kept in registers
    p3_float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    asm("" : "+v"(zero8));
    float l_run = 0.0f;      // the sum of p over this lane's keys
    bool  no_max = true;     // some head of the wave has no maximum yet (wave-uniform)
    uint32_t seen = 0;       // SKIP: not 0 when the token sees a key of this part (wave-uniform)

    // SPLIT: the staged tile and the bytes to the next one of the part, kept as running values (no multiply per tile)
    const int64_t k_stp = (int64_t) kv_step * k_nb1, v_stp = (int64_t) kv_step * v_nb1;
    const char * Kr = Kh + (int64_t) kv_fst * k_nb1;
    const char * Vr = Vh + (int64_t) kv_fst * v_nb1;

const int kv_end = n_kv / P3_TILE * P3_TILE; // = n_kv; spelled out, the register allocation stays clear of spills
    for (int kv0 = kv_fst, kv_nx; kv0 < kv_end; kv0 = kv_nx) {
        const char * Kt = SPLIT ? Kr : Kh + (int64_t) kv0 * k_nb1;
        const char * Vt = SPLIT ? Vr : Vh + (int64_t) kv0 * v_nb1;
        kv_nx = kv0 + kv_step;
        int64_t k_adv = k_stp, v_adv = v_stp;
        if constexpr (PRE) {
            if (pre) {
                const uint32_t rest = tiles >> tj >> 1;
                const int      d    = rest ? __builtin_ctz(rest) + 1 : P3_PRE;
                kv_nx = kv0 + d * kv_step;
                k_adv = d * k_stp;
                v_adv = d * v_stp;
                tj   += d;
            }
        }
        if (M == 1 || kv0 + kv_grp < n_kv) {
            p3_store<NT, T_KV, AH>(raw, tid, Kt, Vt, sKg, sVg);
        }
        // the keys of each tile this wave's token sees, and the additive mask bias of each key (log-2 units)
        uint32_t vis_m[M];
        float    m_bias_m[M];
        // no key that the token sees has a bias other than 0 (wave-uniform). Adding 0 would leave s as it is: s is a sum that
        // starts at +0, so it is never -0.
        bool     nob_m[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            vis_m[m]    = 0;
            m_bias_m[m] = 0.0f; // the derived mask has no bias
            nob_m[m]    = true;
            if (M > 1 && kv0 + m * P3_TILE >= n_kv) {
                continue;
            }
            if constexpr (PACKED && SPLIT) {
                const uint32_t mw = mw_nx;
                vis_m[m]    = live ? (uint32_t) __builtin_amdgcn_uicmp(mw, 0xFC00u, 33) : 0u; // 33: !=
                nob_m[m]    = ((uint32_t) __builtin_amdgcn_uicmp(mw & 0x7FFFu, 0u, 33) & vis_m[m]) == 0;
                m_bias_m[m] = (vis_m[m] >> lane) & 1u ? (float) __builtin_bit_cast(_Float16, (uint16_t) mw) : -INFINITY;
            } else if constexpr (PACKED) {
                const uint16_t mv  = live ? mrow[kv0 + m * P3_TILE + lane] : 0xFC00u; // -inf
                const bool     see = live && mv != 0xFC00u;
                m_bias_m[m] = see ? (float) __builtin_bit_cast(_Float16, mv) : -INFINITY;
                vis_m[m]    = (uint32_t) ggml_cuda_ballot(see);
                nob_m[m]    = !__any(see && (mv & 0x7FFFu) != 0);
            } else {
                int pos;
                if constexpr (AH) {
                    pos = pos_m[m];
                } else {
                    pos = *(const int *) ((const char *) (cell_pos + kv0 + m * P3_TILE) + p3_opaque(cp_off));
                }
                // 39, 41: signed >=, <=
                vis_m[m] = (uint32_t) __builtin_amdgcn_sicmp(pos, lo, 39) & (uint32_t) __builtin_amdgcn_sicmp(pos, hi, 41);
            }
        }
        if constexpr (SKIP) {
            seen |= vis_m[0];
        }
        p3_lds_barrier();
        // the next tiles' loads are in flight during this math. !SPLIT: they start after the first sub-tile, when the waves
        // of the block are no longer in step: issued by all waves at once after the barrier, they hold up the first products.
        const auto load_next = [&]() __attribute__((always_inline)) {
            if (kv_nx + kv_grp < n_kv) {
                if constexpr (SPLIT) {
                    p3_load<NT, T_KV, AH>(raw, tid, Kt + k_adv, Vt + v_adv);
                    if constexpr (PACKED) {
                        mw_nx = *(const uint16_t *) ((const char *) (mrow + kv_nx) + p3_opaque(m_off));
                    }
                } else {
                    p3_load<NT, T_KV, AH>(raw, tid, Kt + (int64_t) (kv_nx - kv0) * k_nb1, Vt + (int64_t) (kv_nx - kv0) * v_nb1);
                }
            }
            if constexpr (AH && !PACKED) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (kv0 + kv_step + m * P3_TILE < n_kv) {
                        pos_m[m] = *(const int *) ((const char *) (cell_pos + kv0 + kv_step + m * P3_TILE) + p3_opaque(cp_off));
                    }
                }
            }
        };
        if constexpr (SPLIT) {
            load_next();
        }

#pragma unroll
        for (int mm = 0; mm < M * (P3_TILE / 16); ++mm) {
            const int      m      = mm / (P3_TILE / 16), mt = mm % (P3_TILE / 16);
            if constexpr (!SPLIT) {
                if (mm == 1) {
                    load_next();
                }
            }
            const uint32_t vis    = vis_m[m];
            const float    m_bias = m_bias_m[m];
            const uint32_t sub = (vis >> (16 * mt)) & 0xFFFFu; // wave-uniform
            if (sub == 0) {
                continue;
            }
            // S^T: keys mt * 16 + 2 * e + h of head c
            p3_float8 s = zero8;
            if constexpr (LEAN) {
                float z = 0.0f;
                asm("" : "+v"(z)); // the zeros are made here, not kept in eight registers over the loop
                s = p3_float8{z, z, z, z, z, z, z, z};
            }
            const _Float16 * kr = sK + m * (P3_TILE * P3_KSTR) + (mt * 16 + c) * P3_KSTR;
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
            if (PACKED && !nob_m[m]) {
                uint32_t hv = (uint32_t) h;
                if constexpr (LEAN) {
                    asm("" : "+v"(hv)); // the lane constants of this branch stay in it
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t bit = 2 * e + hv;
                    const float bias = __shfl(m_bias, (int) (mt * 16 + bit), 32);
                    s[e] = (sub >> bit) & 1u ? s[e] + 1.4426950408889634f * bias : -INFINITY;
                }
            } else if (sub != 0xFFFFu) {
                uint32_t hv = (uint32_t) h;
                if constexpr (LEAN) {
                    asm("" : "+v"(hv));
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s[e] = (sub >> (2 * e + hv)) & 1u ? s[e] : -INFINITY;
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                mx = fmaxf(mx, s[e]);
            }

            // rescale only when some head's maximum grows: it does when it grows in one of the two lanes of the head
            if (__any(mx > m_run)) {
                mx = fmaxf(mx, __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(x_idx, __builtin_bit_cast(int, mx))));
                const float m_new = fmaxf(m_run, mx);
                const float alpha = m_new == -INFINITY ? 1.0f : __builtin_amdgcn_exp2f(m_run - m_new);
                if constexpr (SPLIT && NW < 8) {
#pragma unroll
                    for (int g = 0; g < P3_ND; ++g) {
                        acc[g] *= alpha;
                    }
                } else {
                    // as for m_two: the products pair into dual instructions
                    float alpha_two = alpha;
                    asm("" : "+v"(alpha_two));
#pragma unroll
                    for (int g = 0; g < P3_ND; ++g) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc[g][e] *= e % 2 ? alpha_two : alpha;
                        }
                    }
                }
                l_run *= alpha;
                m_run  = m_new;
                if constexpr (!SPLIT) {
                    m_two = m_new;
                    asm("" : "+v"(m_two));
                    m_thr = m_new - 20.0f;
                }
                no_max = __any(m_run == -INFINITY);
            }

            // P of this lane's keys, summed as rounded; then all 16 keys in order in both half-waves
            float p[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                p[e] = __builtin_amdgcn_exp2f(s[e] - (!SPLIT && e % 2 ? m_two : m_run));
            }
            // exp2(-inf - m_run) is 0, but not for a head that has no maximum yet
            if (no_max) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    p[e] = s[e] == -INFINITY ? 0.0f : p[e];
                }
            }
            uint32_t own[4];
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const p3_half2 p2 = {(_Float16) p[2 * x], (_Float16) p[2 * x + 1]};
                own[x] = __builtin_bit_cast(uint32_t, p2);
                l_run += (float) p2[0];
                // l_run += (float) p2[1], read from the high half in place
                asm("v_fma_mix_f32 %0, %1, 1.0, %0 op_sel:[1,0,0] op_sel_hi:[1,1,0]" : "+v"(l_run) : "v"(own[x]));
            }
            p3_uint8 pw;
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const uint32_t oth = (uint32_t) __builtin_amdgcn_ds_bpermute(x_idx, (int) own[x]);
                pw[2 * x]     = __builtin_amdgcn_perm(oth, own[x], x_lo); // keys 4 x + 0, 4 x + 1
                pw[2 * x + 1] = __builtin_amdgcn_perm(oth, own[x], x_hi); // keys 4 x + 2, 4 x + 3
            }
            // nothing to add when every p of the wave rounds to zero. A score above m_thr has a p that does not.
            if (SPLIT || !__any(mx > m_thr)) {
                if (!__any((own[0] | own[1] | own[2] | own[3]) != 0)) {
                    continue;
                }
            }
            // O^T += V^T P^T: dims 16 * g + 2 * e + h of head c
            const _Float16 * vr = sV + m * (P3_D * P3_VSTR) + c * P3_VSTR + mt * 16;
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
        if constexpr (SPLIT) {
            Kr += k_adv;
            Vr += v_adv;
            if (kv_nx >= kv_end) {
                break; // nothing is staged after the last tile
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
        // the combine kernel takes natural logits, and subtracts them: a part without a visible key must stay finite.
        // SKIP: a sum of -0 marks rows that are not stored (they are all zeros).
        meta[row] = make_float2(m_run == -INFINITY ? -1e30f : m_run * 0.6931471805599453f, SKIP && seen == 0 ? -0.0f : l);
    }
    if constexpr (SKIP) {
        if (seen == 0) {
            return;
        }
    }
    if constexpr (SKIP) {
        // Part by part, row by row. Dim 8 k + 2 x + h of a row is its float 8 k + 4 h + x: the two lanes of a head write
        // half a cache line per store, side by side, and two stores in a row fill the line.
        const int64_t n_rows = (int64_t) (gridDim.z / n_parts) * n_q * n_heads;
        float4 * o4 = (float4 *) (dst + ((int64_t) part * n_rows + row / n_parts) * P3_D + h * 4);
#pragma unroll
        for (int g = 0; g < P3_ND; ++g) {
            o4[4 * g]     = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
            o4[4 * g + 2] = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
        }
        return;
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

// flash_attn_combine_results for the parts of p3_attn with NW >= 8: the same sums in the same order. One wave per output row: it
// computes the scales of all parts once and keeps them in an LDS table, reads the parts 16 bytes per lane in groups that are in
// flight together, and does not read a part that p3_attn did not store. Grid: tokens x heads x streams, as the generic kernel.

typedef float4 p3_f4_a4 __attribute__((aligned(4)));

__launch_bounds__(32)
static __global__ void p3_combine(
        const float * __restrict__ parts, const float2 * __restrict__ gmeta, float * __restrict__ dst, const int n_parts,
        block_q8_1 * __restrict__ q8) {
#if P3_RDNA3
    constexpr int NL = (P3_MAX_PARTS + 31) / 32;
    static_assert(NL == 3, "three words of parts");
    static_assert(QK8_1 == 32 && P3_D == 128, "the lanes of a Q8_1 block");
    __shared__ __align__(16) float2 tab[NL * 32];

    const int64_t row  = ((int64_t) blockIdx.z * gridDim.x + blockIdx.x) * gridDim.y + blockIdx.y;
    const int     lane = threadIdx.x;
    const int64_t n_rows = (int64_t) gridDim.x * gridDim.y * gridDim.z;
    parts += row * P3_D;
    gmeta += row * n_parts;

    float2   mt[NL];
    uint32_t st[NL]; // the parts that are stored, a lane per part
    float    kqmax = -INFINITY;
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        mt[k] = make_float2(-INFINITY, 0.0f);
        if (32 * k + lane < n_parts) {
            mt[k] = gmeta[32 * k + lane];
        }
    }
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        st[k] = (uint32_t) ggml_cuda_ballot(32 * k + lane < n_parts && __builtin_bit_cast(uint32_t, mt[k].y) != 0x80000000u);
        kqmax = max(kqmax, mt[k].x);
    }
    kqmax = warp_reduce_max<32>(kqmax);
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        // a part that is not stored: scale 0, so that what is read in its place adds nothing
        const bool on = (st[k] >> lane) & 1u;
        tab[32 * k + lane] = make_float2(on ? expf(mt[k].x - kqmax) : 0.0f, mt[k].y);
    }

    // the order of p3_attn in a row: a lane holds the dims 8 * (lane / 2) + lane % 2 + 2 * (0..3)
    uint32_t toff = (uint32_t) lane * sizeof(float4);
    asm("" : "+v"(toff));
    float num[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float den = 0.0f;
    // a real loop: unrolled, all loads are issued first and their registers spill
#pragma clang loop unroll(disable)
    for (int k = 0; k < NL; ++k) {
        const uint32_t stk = k == 0 ? st[0] : k == 1 ? st[1] : st[2];
        float4 pv[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int  l  = 32 * k + j;
            const bool on = (stk >> j) & 1u; // wave-uniform
            // not stored: values of this row's meta instead (finite, unless the row is NaN anyway), times the scale 0
            const char *   base = on ? (const char *) (parts + (int64_t) l * n_rows * P3_D) : (const char *) (gmeta + min(l, n_parts - 2));
            const uint32_t off  = toff & (on ? 0xFFFFFFFFu : 0u);
            pv[j] = *(const p3_f4_a4 *) (base + off);
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float2 m = tab[32 * k + j];
            num[0] += m.x * pv[j].x;
            num[1] += m.x * pv[j].y;
            num[2] += m.x * pv[j].z;
            num[3] += m.x * pv[j].w;
            den    += m.x * m.y;
        }
    }

    const int d0 = 8 * (lane / 2) + lane % 2;
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = num[k] == 0.0f && den == 0.0f ? 0.0f : num[k] / den;
        dst[row * P3_D + d0 + 2 * k] = v[k];
    }

    if (q8 != nullptr) {
        // as flash_attn_combine_results: the Q8_1 input of the MUL_MAT that follows. A block is the 4 dims of 8 lanes in a row.
        block_q8_1 * y = q8 + row * (P3_D / QK8_1) + lane / 8;
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        const float d = amax / 127.0f;
        int8_t q[4];
        int    sum = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            q[k] = amax == 0.0f ? 0 : roundf(v[k] / d);
            sum += (int) q[k];
        }
        sum += __shfl_xor(sum, 1, 32);
        sum += __shfl_xor(sum, 2, 32);
        sum += __shfl_xor(sum, 4, 32);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            y->qs[d0 % QK8_1 + 2 * k] = q[k];
        }
        if (lane % 8 == 0) {
            y->ds = make_half2(d, d * sum);
        }
    }
#else
    GGML_UNUSED_VARS(parts, gmeta, dst, n_parts, q8);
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
        K->nb[1] * P3_STAGE * P3_TILE <= INT32_MAX && V->nb[1] * P3_STAGE * P3_TILE <= INT32_MAX;
}

template <ggml_type T_KV, int NW, int WAVES_PER_EU, bool SPLIT, int M>
static void p3_launch_t(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * out, float2 * meta, const int n_parts, const int arg, const int nx) {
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
    const dim3 grid((unsigned) nx, (unsigned) K->ne[2], (unsigned) (n_parts * Q->ne[3]));
    const auto launch = [&](const auto kernel) {
        kernel<<<grid, NW * 32, 0, ctx.stream()>>>(
            (const char *) Q->data, Q->nb[1], Q->nb[2], Q->nb[3], (const char *) K->data, K->nb[1], K->nb[2], K->nb[3],
            (const char *) V->data, V->nb[1], V->nb[2], V->nb[3],
            cell_pos ? (const int *) cell_pos->data : nullptr, cell_pos ? (const int *) tok_lo->data : nullptr,
            cell_pos ? (const int *) tok_hi->data : nullptr,
            cell_pos ? nullptr : (const char *) mask->data, cell_pos ? 0 : mask->nb[1], cell_pos ? 0 : mask->nb[3],
            out, meta, arg, n_q, (int) K->ne[1], (int) Q->ne[2], scale);
        CUDA_CHECK(cudaGetLastError());
    };
    if (cell_pos) {
        launch(p3_attn<T_KV, NW, WAVES_PER_EU, false, SPLIT, M>);
    } else {
        launch(p3_attn<T_KV, NW, WAVES_PER_EU, true, SPLIT, M>);
    }
}

// arg: the kernel's n_parts_split, nx: blocks per KV head and stream
template <int NW, int WAVES_PER_EU, bool SPLIT, int M = 1>
static void p3_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * out, float2 * meta, const int n_parts, const int arg, const int nx) {
    switch (dst->src[1]->type) {
        case GGML_TYPE_Q8_0:   p3_launch_t<GGML_TYPE_Q8_0,   NW, WAVES_PER_EU, SPLIT, M>(ctx, dst, out, meta, n_parts, arg, nx); break;
        case GGML_TYPE_IQ4_NL: p3_launch_t<GGML_TYPE_IQ4_NL, NW, WAVES_PER_EU, SPLIT, M>(ctx, dst, out, meta, n_parts, arg, nx); break;
        default: GGML_ABORT("fatal error");
    }
}

// Decode, verify and short-read batches: the keys in parts, added up by the generic path's combine kernel or by p3_combine, which also publish
// the Q8_1 copy of the output for the projection that follows (as launch_fattn does).
static void p3_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n_tiles = (int) (dst->src[1]->ne[1] / P3_TILE);
    // the partition stride is the fixed P3_MAX_PARTS; only the active prefix of parts is launched and combined
    const int n_parts = std::min(P3_MAX_PARTS, n_tiles);

    ggml_cuda_pool_alloc<float>  parts(ctx.pool(), (size_t) n_parts * ggml_nelements(dst));
    ggml_cuda_pool_alloc<float2> meta (ctx.pool(), (size_t) n_parts * ggml_nrows(dst));
    const int  n_q  = (int) dst->src[0]->ne[1];
    // gfx1102 and gfx1103 have 128 registers per wave with 8 waves per SIMD, not the 192 the wide blocks need
    const bool regs = ggml_cuda_info().devices[ctx.device].cc <= GGML_CUDA_CC_RDNA3 + 1;
    const bool wide = n_q > 4 && regs && n_parts > 1; // p3_combine reads two meta entries in place of a part that is not stored
    if (wide) {
        // 8 tokens share a staged tile. 8 waves per SIMD: 4 blocks fit a WGP, so with
        // 48 WGPs the 192 blocks of 96 parts and 2 KV heads run at once. With 3 per WGP the last 48 run alone and wait for
        // memory on every tile.
        p3_launch<8, 8, true>(ctx, dst, parts.ptr, meta.ptr, n_parts, n_parts, (n_q + 7) / 8);
    } else {
        p3_launch<4, 6, true>(ctx, dst, parts.ptr, meta.ptr, n_parts, n_parts, (n_q + 3) / 4);
    }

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
    if (wide) {
        p3_combine<<<dim3(dst->ne[2], dst->ne[1], dst->ne[3]), 32, 0, ctx.stream()>>>(parts.ptr, meta.ptr, (float *) dst->data, n_parts, q8);
    } else {
        const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(
            dim3(dst->ne[2], dst->ne[1], dst->ne[3]), dim3(P3_D, 1, 1), n_parts * sizeof(float2), ctx.stream());
        launch_fattn_combine_results<P3_D>(params, parts.ptr, meta.ptr, (float *) dst->data, n_parts, q8, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_flash_attn_ext_prefill_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[0]->ne[1] <= P3_MAXQ_DEC) {
        p3_decode(ctx, dst);
        return;
    }
    const int n_q   = (int) dst->src[0]->ne[1];
    float *   out   = (float *) dst->data;
    const int per_x = (int) (dst->src[1]->ne[2] * dst->src[0]->ne[3]); // blocks per token group
    if (P3_WGP % per_x != 0) {
        if (n_q <= 1152) {
            p3_launch<12, 6, false>(ctx, dst, out, nullptr, 1, 0, (n_q + 11) / 12);
        } else {
            p3_launch<8, 6, false>(ctx, dst, out, nullptr, 1, 0, (n_q + 7) / 8);
        }
        return;
    }
    // Six waves fit a SIMD, 24 a WGP. Whole rounds of one block of 24 tokens per WGP, which stages a tile once for all of them.
    // The rest also gets one block per WGP, with as few tokens as that allows: the SIMDs hold fewer waves that do math.
    const int x_max = P3_WGP / per_x;
    const int full  = n_q / (x_max * 24) * x_max;
    const int rest  = n_q - full * 24;
    int code = 3, per = 24;
    if ((rest + 7) / 8 <= x_max) {
        code = 0;
        per  = 8;
    } else if ((rest + 11) / 12 <= x_max) {
        code = 1;
        per  = 12;
    } else if ((rest + 15) / 16 <= x_max) {
        code = 2;
        per  = 16;
    }
    p3_launch<24, 6, false, P3_STAGE>(ctx, dst, out, nullptr, 1, 4 * full + code, full + (rest + per - 1) / per);
}

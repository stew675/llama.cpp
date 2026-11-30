// Host oracle unit test for RDNA4 exact INT8-WMMA Q5_0 / Q8_0 routed-expert unpacking and math.
// Verifies 22-byte block_q5_0 and 34-byte block_q8_0 unaligned block loads (including odd block indices),
// bit-exact Q5_0 nibble + qh unpacking across all 32 values [-16, +15] and qh bits 0..31,
// bit-exact Q8_0 signed int8 loading across [-128, +127], per-32 Q8_1 (D4) dot-product equivalence,
// and fused gate+up+SwiGLU equivalence. Supports --falsify (RC=1) by injecting a Q5_0 qh shift bug.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct block_q5_0_host {
    uint16_t d;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
static_assert(sizeof(block_q5_0_host) == 22, "block_q5_0 must be 22 bytes");
static_assert(offsetof(block_q5_0_host, d) == 0, "block_q5_0::d offset must be 0");
static_assert(offsetof(block_q5_0_host, qh) == 2, "block_q5_0::qh offset must be 2");
static_assert(offsetof(block_q5_0_host, qs) == 6, "block_q5_0::qs offset must be 6");

struct block_q8_0_host {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(block_q8_0_host) == 34, "block_q8_0 must be 34 bytes");
static_assert(offsetof(block_q8_0_host, d) == 0, "block_q8_0::d offset must be 0");
static_assert(offsetof(block_q8_0_host, qs) == 2, "block_q8_0::qs offset must be 2");

// Exact IEEE-754 binary16 -> binary32 conversion (normal, subnormal, zero, inf/nan).
static float fp16_to_fp32(const uint16_t h) {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp  = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t(h) & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static uint16_t fp32_to_fp16(const float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = (uint16_t) ((bits >> 16) & 0x8000u);
    const int32_t  exp  = (int32_t) ((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        return sign;
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7C00u);
    }
    return (uint16_t) (sign | (uint16_t(exp) << 10) | uint16_t(mant >> 13));
}

// Exact model of __builtin_amdgcn_perm(s0, s1, sel): bytes 0..3 from s1, bytes 4..7 from s0.
static uint32_t amdgcn_perm(const uint32_t s0, const uint32_t s1, const uint32_t sel) {
    const uint64_t combined = (uint64_t(s0) << 32) | uint64_t(s1);
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (8 * i)) & 0xFFu;
        uint8_t b = 0u;
        if (s < 8u) {
            b = (uint8_t) ((combined >> (8u * s)) & 0xFFu);
        } else if (s == 12u) {
            b = 0x00u;
        } else {
            b = 0xFFu;
        }
        out |= uint32_t(b) << (8 * i);
    }
    return out;
}

// Exact copy of mkqi_q50_i4 from ggml/src/ggml-cuda/mmq-moe-kq-f16.cu.
static int32_t mkqi_q50_i4(const uint32_t q4, const bool hi_nib, const uint32_t hb4) {
    const uint32_t nib = (hi_nib ? (q4 >> 4) : q4) & 0x0F0F0F0Fu;
    const uint32_t b   = ((hb4 & 1u) << 4) | ((hb4 & 2u) << 11) | ((hb4 & 4u) << 18) | ((hb4 & 8u) << 25);
    return (int32_t) (nib | (((~b) & 0x10101010u) * 0xFu));
}

struct mkqi_q50_blk_host {
    uint16_t d_raw[4];
    uint16_t qh16[4];
    uint32_t q[8];
};

struct mkqi_q80_blk_host {
    uint16_t d_raw[4];
    int32_t  q[16];
};

static void mkqi_load_q50(const uint8_t * xrow, const int kb128, const int h, mkqi_q50_blk_host & dst) {
    const uint32_t psel = h ? 0x04040301u : 0x04040200u;
    for (int ib = 0; ib < 4; ++ib) {
        const uint8_t * b = xrow + size_t(4 * kb128 + ib) * sizeof(block_q5_0_host);
        std::memcpy(&dst.d_raw[ib], b, 2);
        uint32_t qh = 0u;
        std::memcpy(&qh, b + 2, 4);
        dst.qh16[ib] = (uint16_t) amdgcn_perm(0u, qh, psel);
        std::memcpy(&dst.q[2 * ib], b + 6 + 8 * h, 8);
    }
}

static void mkqi_dequant_q50_lane(
        const mkqi_q50_blk_host & blk, const int ib, const int k2, const bool falsify, int8_t out[8]) {
    const int shift = falsify ? (7 * k2) : (8 * k2);
    const uint32_t qh_k = uint32_t(blk.qh16[ib]) >> shift;
    const int32_t w0 = mkqi_q50_i4(blk.q[2 * ib + 0], k2 != 0, qh_k);
    const int32_t w1 = mkqi_q50_i4(blk.q[2 * ib + 1], k2 != 0, qh_k >> 4);
    std::memcpy(out + 0, &w0, 4);
    std::memcpy(out + 4, &w1, 4);
}

static void mkqi_load_q80(const uint8_t * xrow, const int kb128, const int h, mkqi_q80_blk_host & dst) {
    for (int ib = 0; ib < 4; ++ib) {
        const uint8_t * b = xrow + size_t(4 * kb128 + ib) * sizeof(block_q8_0_host);
        std::memcpy(&dst.d_raw[ib], b, 2);
        std::memcpy(&dst.q[4 * ib + 0], b + 2  + 8 * h, 8);
        std::memcpy(&dst.q[4 * ib + 2], b + 18 + 8 * h, 8);
    }
}

static void mkqi_dequant_q80_lane(const mkqi_q80_blk_host & blk, const int ib, const int k2, int8_t out[8]) {
    std::memcpy(out + 0, &blk.q[4 * ib + 2 * k2 + 0], 4);
    std::memcpy(out + 4, &blk.q[4 * ib + 2 * k2 + 1], 4);
}

// Canonical ggml Q5_0 integer code extraction (ggml-quants.c / vecdotq.cuh).
static void canonical_q50_codes(const block_q5_0_host & blk, int8_t out[32]) {
    uint32_t qh = 0u;
    std::memcpy(&qh, blk.qh, 4);
    for (int l = 0; l < 16; ++l) {
        const int xh_0 = (int) (((qh >> l) & 1u) << 4);
        const int xh_1 = (int) (((qh >> (l + 16)) & 1u) << 4);
        const int x0   = ((int) (blk.qs[l] & 0x0Fu) | xh_0) - 16;
        const int x1   = ((int) (blk.qs[l] >> 4)    | xh_1) - 16;
        out[l]      = (int8_t) x0;
        out[l + 16] = (int8_t) x1;
    }
}

static block_q5_0_host pack_q50_block(const uint16_t d_raw, const int8_t vals[32]) {
    block_q5_0_host blk = {};
    blk.d = d_raw;
    uint32_t qh = 0u;
    for (int l = 0; l < 16; ++l) {
        const uint32_t u0 = (uint32_t) (int(vals[l]) + 16);
        const uint32_t u1 = (uint32_t) (int(vals[l + 16]) + 16);
        blk.qs[l] = (uint8_t) ((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
        if (u0 & 0x10u) {
            qh |= (1u << l);
        }
        if (u1 & 0x10u) {
            qh |= (1u << (l + 16));
        }
    }
    std::memcpy(blk.qh, &qh, 4);
    return blk;
}

// Exact per-32 Q8_1 (D4 layout) quantizer matching mkqi_quantize_q8_1_kernel.
static void quantize_q8_1_d4(const std::vector<float> & x, std::vector<int8_t> & yq, std::vector<float> & yd) {
    const size_t n32 = x.size() / 32;
    yq.resize(x.size());
    yd.resize(n32);
    for (size_t ib = 0; ib < n32; ++ib) {
        float amax = 0.0f;
        for (size_t j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(x[ib * 32 + j]));
        }
        const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const float d     = amax > 0.0f ? (1.0f / d_inv)  : 0.0f;
        yd[ib] = d;
        for (size_t j = 0; j < 32; ++j) {
            yq[ib * 32 + j] = (int8_t) std::roundf(x[ib * 32 + j] * d_inv);
        }
    }
}

static uint32_t lcg_next(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

static bool test_q50_unpack_exhaustive(const bool falsify) {
    // 8 blocks = 256 elements (exercises even and odd block indices 0..7 at byte offsets 0, 22, 44, 66, ...).
    constexpr int N_BLK = 8;
    std::vector<uint8_t> raw(N_BLK * sizeof(block_q5_0_host));
    std::vector<block_q5_0_host> blocks(N_BLK);

    uint32_t rng = 0x50501234u;
    for (int b = 0; b < N_BLK; ++b) {
        int8_t vals[32];
        for (int j = 0; j < 32; ++j) {
            if (b == 0) {
                // Exact sweep of all 32 values -16..+15 in order.
                vals[j] = (int8_t) (j - 16);
            } else if (b == 1) {
                // Odd block index: reverse sweep +15..-16 so every qh bit flips.
                vals[j] = (int8_t) (15 - j);
            } else if (b == 3) {
                // Odd block index: alternating sign boundary (-16, +15, -1, 0).
                const int8_t pat[4] = {-16, 15, -1, 0};
                vals[j] = pat[j & 3];
            } else {
                vals[j] = (int8_t) (int(lcg_next(rng) % 32u) - 16);
            }
        }
        const uint16_t d_raw = fp32_to_fp16(0.125f * float(b + 1));
        blocks[b] = pack_q50_block(d_raw, vals);
        std::memcpy(raw.data() + size_t(b) * sizeof(block_q5_0_host), &blocks[b], sizeof(block_q5_0_host));
    }

    for (int kb128 = 0; kb128 < N_BLK / 4; ++kb128) {
        mkqi_q50_blk_host lane_blk[2] = {};
        mkqi_load_q50(raw.data(), kb128, 0, lane_blk[0]);
        mkqi_load_q50(raw.data(), kb128, 1, lane_blk[1]);

        for (int ib = 0; ib < 4; ++ib) {
            const int b = 4 * kb128 + ib;
            int8_t ref[32];
            canonical_q50_codes(blocks[b], ref);

            if (lane_blk[0].d_raw[ib] != blocks[b].d || lane_blk[1].d_raw[ib] != blocks[b].d) {
                std::fprintf(stderr, "FAIL Q5_0 scale mismatch at block %d\n", b);
                return false;
            }
            for (int k2 = 0; k2 < 2; ++k2) {
                for (int h = 0; h < 2; ++h) {
                    int8_t got[8];
                    mkqi_dequant_q50_lane(lane_blk[h], ib, k2, falsify, got);
                    const int base = 16 * k2 + 8 * h;
                    for (int j = 0; j < 8; ++j) {
                        if (got[j] != ref[base + j]) {
                            std::fprintf(stderr,
                                "FAIL Q5_0 unpack mismatch: blk=%d k2=%d h=%d idx=%d got=%d ref=%d\n",
                                b, k2, h, base + j, int(got[j]), int(ref[base + j]));
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

static bool test_q80_unpack_exhaustive() {
    // 8 blocks = 256 elements (covers all 256 int8 values -128..+127 and odd block offsets 34, 102, 170, 238).
    constexpr int N_BLK = 8;
    std::vector<uint8_t> raw(N_BLK * sizeof(block_q8_0_host));
    std::vector<block_q8_0_host> blocks(N_BLK);

    for (int b = 0; b < N_BLK; ++b) {
        blocks[b].d = fp32_to_fp16(0.0625f * float(b + 1));
        for (int j = 0; j < 32; ++j) {
            blocks[b].qs[j] = (int8_t) ((b * 32 + j) - 128);
        }
        std::memcpy(raw.data() + size_t(b) * sizeof(block_q8_0_host), &blocks[b], sizeof(block_q8_0_host));
    }

    for (int kb128 = 0; kb128 < N_BLK / 4; ++kb128) {
        mkqi_q80_blk_host lane_blk[2] = {};
        mkqi_load_q80(raw.data(), kb128, 0, lane_blk[0]);
        mkqi_load_q80(raw.data(), kb128, 1, lane_blk[1]);

        for (int ib = 0; ib < 4; ++ib) {
            const int b = 4 * kb128 + ib;
            if (lane_blk[0].d_raw[ib] != blocks[b].d || lane_blk[1].d_raw[ib] != blocks[b].d) {
                std::fprintf(stderr, "FAIL Q8_0 scale mismatch at block %d\n", b);
                return false;
            }
            for (int k2 = 0; k2 < 2; ++k2) {
                for (int h = 0; h < 2; ++h) {
                    int8_t got[8];
                    mkqi_dequant_q80_lane(lane_blk[h], ib, k2, got);
                    const int base = 16 * k2 + 8 * h;
                    for (int j = 0; j < 8; ++j) {
                        if (got[j] != blocks[b].qs[base + j]) {
                            std::fprintf(stderr,
                                "FAIL Q8_0 load mismatch: blk=%d k2=%d h=%d idx=%d got=%d ref=%d\n",
                                b, k2, h, base + j, int(got[j]), int(blocks[b].qs[base + j]));
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

static float dot_q50_kernel_model(
        const std::vector<uint8_t> & raw, const std::vector<int8_t> & yq, const std::vector<float> & yd,
        const int K, const bool falsify) {
    const int nkb = K / 128;
    float acc = 0.0f;
    for (int kb = 0; kb < nkb; ++kb) {
        mkqi_q50_blk_host lane_blk[2] = {};
        mkqi_load_q50(raw.data(), kb, 0, lane_blk[0]);
        mkqi_load_q50(raw.data(), kb, 1, lane_blk[1]);
        for (int ib = 0; ib < 4; ++ib) {
            int32_t iacc = 0;
            for (int k2 = 0; k2 < 2; ++k2) {
                for (int h = 0; h < 2; ++h) {
                    int8_t w8[8];
                    mkqi_dequant_q50_lane(lane_blk[h], ib, k2, falsify, w8);
                    const int koff = kb * 128 + 32 * ib + 16 * k2 + 8 * h;
                    for (int j = 0; j < 8; ++j) {
                        iacc += int32_t(w8[j]) * int32_t(yq[koff + j]);
                    }
                }
            }
            const float ws = fp16_to_fp32(lane_blk[0].d_raw[ib]);
            acc += ((float) iacc * ws) * yd[kb * 4 + ib];
        }
    }
    return acc;
}

static float dot_q50_canonical(
        const std::vector<block_q5_0_host> & blocks, const std::vector<int8_t> & yq, const std::vector<float> & yd) {
    float acc = 0.0f;
    for (size_t b = 0; b < blocks.size(); ++b) {
        int8_t w32[32];
        canonical_q50_codes(blocks[b], w32);
        int32_t iacc = 0;
        for (int j = 0; j < 32; ++j) {
            iacc += int32_t(w32[j]) * int32_t(yq[b * 32 + j]);
        }
        acc += ((float) iacc * fp16_to_fp32(blocks[b].d)) * yd[b];
    }
    return acc;
}

static float dot_q80_kernel_model(
        const std::vector<uint8_t> & raw, const std::vector<int8_t> & yq, const std::vector<float> & yd, const int K) {
    const int nkb = K / 128;
    float acc = 0.0f;
    for (int kb = 0; kb < nkb; ++kb) {
        mkqi_q80_blk_host lane_blk[2] = {};
        mkqi_load_q80(raw.data(), kb, 0, lane_blk[0]);
        mkqi_load_q80(raw.data(), kb, 1, lane_blk[1]);
        for (int ib = 0; ib < 4; ++ib) {
            int32_t iacc = 0;
            for (int k2 = 0; k2 < 2; ++k2) {
                for (int h = 0; h < 2; ++h) {
                    int8_t w8[8];
                    mkqi_dequant_q80_lane(lane_blk[h], ib, k2, w8);
                    const int koff = kb * 128 + 32 * ib + 16 * k2 + 8 * h;
                    for (int j = 0; j < 8; ++j) {
                        iacc += int32_t(w8[j]) * int32_t(yq[koff + j]);
                    }
                }
            }
            const float ws = fp16_to_fp32(lane_blk[0].d_raw[ib]);
            acc += ((float) iacc * ws) * yd[kb * 4 + ib];
        }
    }
    return acc;
}

static float dot_q80_canonical(
        const std::vector<block_q8_0_host> & blocks, const std::vector<int8_t> & yq, const std::vector<float> & yd) {
    float acc = 0.0f;
    for (size_t b = 0; b < blocks.size(); ++b) {
        int32_t iacc = 0;
        for (int j = 0; j < 32; ++j) {
            iacc += int32_t(blocks[b].qs[j]) * int32_t(yq[b * 32 + j]);
        }
        acc += ((float) iacc * fp16_to_fp32(blocks[b].d)) * yd[b];
    }
    return acc;
}

static bool test_dot_and_swiglu_equivalence(const bool falsify) {
    const int ks[3] = {128, 256, 640};
    uint32_t rng = 0x8050CAFEu;

    for (int K : ks) {
        const int n32 = K / 32;
        std::vector<float> act(K);
        for (int i = 0; i < K; ++i) {
            const float u = float(int(lcg_next(rng) % 2001u) - 1000) / 500.0f;
            act[i] = u;
        }
        std::vector<int8_t> yq;
        std::vector<float> yd;
        quantize_q8_1_d4(act, yq, yd);

        // Q5_0 gate & up
        std::vector<block_q5_0_host> q5_gate(n32), q5_up(n32);
        std::vector<uint8_t> q5_gate_raw(size_t(n32) * sizeof(block_q5_0_host));
        std::vector<uint8_t> q5_up_raw(size_t(n32) * sizeof(block_q5_0_host));
        for (int b = 0; b < n32; ++b) {
            int8_t vg[32], vu[32];
            for (int j = 0; j < 32; ++j) {
                vg[j] = (int8_t) (int(lcg_next(rng) % 32u) - 16);
                vu[j] = (int8_t) (int(lcg_next(rng) % 32u) - 16);
            }
            const float dg = (b == 1) ? -0.375f : (0.05f * float((b % 7) + 1));
            const float du = (b == 2) ? -0.375f : (0.04f * float((b % 5) + 1));
            q5_gate[b] = pack_q50_block(fp32_to_fp16(dg), vg);
            q5_up[b]   = pack_q50_block(fp32_to_fp16(du), vu);
            std::memcpy(q5_gate_raw.data() + size_t(b) * sizeof(block_q5_0_host), &q5_gate[b], sizeof(block_q5_0_host));
            std::memcpy(q5_up_raw.data()   + size_t(b) * sizeof(block_q5_0_host), &q5_up[b],   sizeof(block_q5_0_host));
        }

        const float g5_got = dot_q50_kernel_model(q5_gate_raw, yq, yd, K, falsify);
        const float u5_got = dot_q50_kernel_model(q5_up_raw,   yq, yd, K, falsify);
        const float g5_ref = dot_q50_canonical(q5_gate, yq, yd);
        const float u5_ref = dot_q50_canonical(q5_up,   yq, yd);
        if (g5_got != g5_ref || u5_got != u5_ref) {
            std::fprintf(stderr, "FAIL Q5_0 dot mismatch at K=%d: gate=(%.8f vs %.8f) up=(%.8f vs %.8f)\n",
                K, g5_got, g5_ref, u5_got, u5_ref);
            return false;
        }
        const float glu5_got = (g5_got / (1.0f + std::expf(-g5_got))) * u5_got;
        const float glu5_ref = (g5_ref / (1.0f + std::expf(-g5_ref))) * u5_ref;
        if (glu5_got != glu5_ref) {
            std::fprintf(stderr, "FAIL Q5_0 SwiGLU mismatch at K=%d: %.8f vs %.8f\n", K, glu5_got, glu5_ref);
            return false;
        }

        // Q8_0 gate & up (explicitly include -128 and +127 extremes)
        std::vector<block_q8_0_host> q8_gate(n32), q8_up(n32);
        std::vector<uint8_t> q8_gate_raw(size_t(n32) * sizeof(block_q8_0_host));
        std::vector<uint8_t> q8_up_raw(size_t(n32) * sizeof(block_q8_0_host));
        for (int b = 0; b < n32; ++b) {
            q8_gate[b].d = fp32_to_fp16(0.02f * float((b % 7) + 1));
            q8_up[b].d   = fp32_to_fp16(0.03f * float((b % 5) + 1));
            for (int j = 0; j < 32; ++j) {
                q8_gate[b].qs[j] = (j == 0) ? int8_t(-128) : (j == 1) ? int8_t(127) : (int8_t) (int(lcg_next(rng) & 0xFFu) - 128);
                q8_up[b].qs[j]   = (j == 31) ? int8_t(-128) : (int8_t) (int(lcg_next(rng) & 0xFFu) - 128);
            }
            std::memcpy(q8_gate_raw.data() + size_t(b) * sizeof(block_q8_0_host), &q8_gate[b], sizeof(block_q8_0_host));
            std::memcpy(q8_up_raw.data()   + size_t(b) * sizeof(block_q8_0_host), &q8_up[b],   sizeof(block_q8_0_host));
        }

        const float g8_got = dot_q80_kernel_model(q8_gate_raw, yq, yd, K);
        const float u8_got = dot_q80_kernel_model(q8_up_raw,   yq, yd, K);
        const float g8_ref = dot_q80_canonical(q8_gate, yq, yd);
        const float u8_ref = dot_q80_canonical(q8_up,   yq, yd);
        if (g8_got != g8_ref || u8_got != u8_ref) {
            std::fprintf(stderr, "FAIL Q8_0 dot mismatch at K=%d: gate=(%.8f vs %.8f) up=(%.8f vs %.8f)\n",
                K, g8_got, g8_ref, u8_got, u8_ref);
            return false;
        }
        const float glu8_got = (g8_got / (1.0f + std::expf(-g8_got))) * u8_got;
        const float glu8_ref = (g8_ref / (1.0f + std::expf(-g8_ref))) * u8_ref;
        if (glu8_got != glu8_ref) {
            std::fprintf(stderr, "FAIL Q8_0 SwiGLU mismatch at K=%d: %.8f vs %.8f\n", K, glu8_got, glu8_ref);
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    bool falsify = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--falsify") {
            falsify = true;
        }
    }

    if (!test_q50_unpack_exhaustive(falsify)) {
        return 1;
    }
    if (!test_q80_unpack_exhaustive()) {
        return 1;
    }
    if (!test_dot_and_swiglu_equivalence(falsify)) {
        return 1;
    }

    std::printf("PASS: test-moe-kq-i8-q50-q80 (Q5_0 22B + Q8_0 34B unpack, Q8_1 D4 dot, SwiGLU)\n");
    return 0;
}

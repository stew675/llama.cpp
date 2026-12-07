// Deterministic CPU-only host unit test for multi-stream QSA query stripping
// (OPT-NP2-QSA: qwen4exp_query_strip policy, non-contiguous view byte strides,
// sliced scoring + indexer top-k oracle equivalence, and balanced strip concat).
//
// Zero GPU or external library dependencies. Supports --falsify (returns exit
// code 1 by corrupting non-contiguous stream stride to contiguous s * n_query).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-qsa.h"

namespace {

int64_t eval_query_strip(int64_t n_tokens, int64_t n_stream, int64_t env_strip, bool env_multistream) {
    if (env_strip <= 0) {
        return n_tokens;
    }
    if (n_stream > 1 && !env_multistream) {
        return n_tokens;
    }
    return std::min<int64_t>(n_tokens, env_strip);
}

struct StridedView2D {
    const int32_t * data;
    int64_t ne0;
    int64_t ne1;
    size_t  nb0;
    size_t  nb1;

    int32_t at(int64_t i0, int64_t i1, bool falsify_contig) const {
        if (falsify_contig) {
            return data[i0 + i1 * ne0];
        }
        const size_t s1 = nb1 / sizeof(int32_t);
        return data[static_cast<size_t>(i0) + static_cast<size_t>(i1) * s1];
    }
};

struct StridedViewAdd {
    const float * data;
    int64_t ne0;
    int64_t ne1;
    int64_t ne2;
    int64_t ne3;
    size_t  nb0;
    size_t  nb1;
    size_t  nb2;
    size_t  nb3;

    float at(int64_t c, int64_t t, int64_t s, int64_t n_stream, bool falsify_contig) const {
        if (falsify_contig) {
            return data[static_cast<size_t>(c) + static_cast<size_t>(t + s * ne1) * static_cast<size_t>(ne0)];
        }
        const size_t s1 = nb1 / sizeof(float);
        const size_t ss = (ne2 == 1 && ne3 == n_stream ? nb3 : nb2) / sizeof(float);
        return data[static_cast<size_t>(c) + static_cast<size_t>(t) * s1 + static_cast<size_t>(s) * ss];
    }
};

struct StridedViewQ4D {
    const float * data;
    int64_t ne0;
    int64_t ne1;
    int64_t ne2;
    int64_t ne3;
    size_t  nb0;
    size_t  nb1;
    size_t  nb2;
    size_t  nb3;

    float at(int64_t d, int64_t h, int64_t t, int64_t s, bool falsify_contig) const {
        if (falsify_contig) {
            const size_t s1 = static_cast<size_t>(ne0);
            const size_t s2 = s1 * static_cast<size_t>(ne1);
            const size_t s3 = s2 * static_cast<size_t>(ne2);
            return data[static_cast<size_t>(d) + static_cast<size_t>(h) * s1 +
                        static_cast<size_t>(t) * s2 + static_cast<size_t>(s) * s3];
        }
        const char * base = reinterpret_cast<const char *>(data) +
                            static_cast<size_t>(s) * nb3 +
                            static_cast<size_t>(t) * nb2 +
                            static_cast<size_t>(h) * nb1;
        return reinterpret_cast<const float *>(base)[d];
    }
};

struct StridedViewQ3D {
    const float * data;
    int64_t ne0;
    int64_t ne1;
    int64_t ne2;
    size_t  nb0;
    size_t  nb1;
    size_t  nb2;

    float at(int64_t d, int64_t ht, int64_t s, bool falsify_contig) const {
        if (falsify_contig) {
            const size_t s1 = static_cast<size_t>(ne0);
            const size_t s2 = s1 * static_cast<size_t>(ne1);
            return data[static_cast<size_t>(d) + static_cast<size_t>(ht) * s1 + static_cast<size_t>(s) * s2];
        }
        const char * base = reinterpret_cast<const char *>(data) +
                            static_cast<size_t>(s) * nb2 +
                            static_cast<size_t>(ht) * nb1;
        return reinterpret_cast<const float *>(base)[d];
    }
};

struct TopkStrip {
    int64_t width;
    int64_t n_query;
    int64_t n_stream;
    std::vector<int32_t> data; // [width, n_query, 1, n_stream]
};

TopkStrip concat_dim1(const TopkStrip & left, const TopkStrip & right) {
    TopkStrip out;
    out.width    = left.width;
    out.n_query  = left.n_query + right.n_query;
    out.n_stream = left.n_stream;
    out.data.resize(static_cast<size_t>(out.width * out.n_query * out.n_stream));
    for (int64_t s = 0; s < out.n_stream; ++s) {
        const size_t l_off = static_cast<size_t>(s * left.n_query * left.width);
        const size_t r_off = static_cast<size_t>(s * right.n_query * right.width);
        const size_t o_off = static_cast<size_t>(s * out.n_query * out.width);
        const size_t l_cnt = static_cast<size_t>(left.n_query * left.width);
        const size_t r_cnt = static_cast<size_t>(right.n_query * right.width);
        std::memcpy(out.data.data() + o_off, left.data.data() + l_off, l_cnt * sizeof(int32_t));
        std::memcpy(out.data.data() + o_off + l_cnt, right.data.data() + r_off, r_cnt * sizeof(int32_t));
    }
    return out;
}

// Mirrors qwen4exp.cpp balanced-tail strip concatenation along dim 1.
TopkStrip concat_strips_qwen4exp(std::vector<TopkStrip> strips) {
    while (strips.size() > 1) {
        TopkStrip right = std::move(strips.back());
        strips.pop_back();
        TopkStrip left = std::move(strips.back());
        strips.pop_back();
        strips.push_back(concat_dim1(left, right));
    }
    return std::move(strips.front());
}

uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

float det_float(uint32_t seed) {
    const uint32_t h = hash_u32(seed);
    return (static_cast<float>(h & 0xFFFFU) / 32768.0f) - 1.0f;
}

bool check_policy() {
    const int64_t streams[]    = { 1, 2, 3, 4 };
    const int64_t env_strips[] = { -1, 0, 256, 1024 };
    const int64_t tokens[]     = { 1, 2, 4, 8, 9, 127, 128, 255, 256, 257, 1023, 1024, 1025, 2050, 3072, 6144 };

    for (int64_t ns : streams) {
        for (int64_t es : env_strips) {
            for (int ms_int = 0; ms_int <= 1; ++ms_int) {
                const bool ms = ms_int != 0;
                for (int64_t nt : tokens) {
                    const int64_t got = eval_query_strip(nt, ns, es, ms);
                    int64_t expected = nt;
                    if (es > 0 && (ns == 1 || ms)) {
                        expected = std::min<int64_t>(nt, es);
                    }
                    if (got != expected) {
                        std::fprintf(stderr, "FAIL policy: nt=%lld ns=%lld es=%lld ms=%d got=%lld expected=%lld\n",
                                (long long) nt, (long long) ns, (long long) es, ms_int,
                                (long long) got, (long long) expected);
                        return false;
                    }
                    // Decode/verify band (n_tps <= 8) must remain a single strip under default 1024.
                    if (nt <= 8 && es == 1024 && got != nt) {
                        std::fprintf(stderr, "FAIL decode band: nt=%lld ns=%lld got=%lld\n",
                                (long long) nt, (long long) ns, (long long) got);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

// Verify exact byte-offset / view-stride / balanced-concat ordering at real-silicon
// divisible (3072 / 1024 = 3) and non-divisible (2050 / 1024 = 3, tail 2) dimensions.
bool check_real_shapes_stride_and_concat(int64_t n_tps, int64_t strip, int64_t n_stream, bool falsify) {
    const int64_t idx_dim = 4; // compact dim for fast full-range stride check
    const int64_t n_idx_h = 4;
    const int64_t width   = 3;

    std::vector<int32_t> q_vis(static_cast<size_t>(n_tps * n_stream));
    std::vector<int32_t> q_col(static_cast<size_t>(n_tps * n_stream));
    std::vector<int32_t> blk_tail(static_cast<size_t>(n_tps * n_stream));
    std::vector<float>   q(static_cast<size_t>(idx_dim * n_idx_h * n_tps * n_stream));

    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t t = 0; t < n_tps; ++t) {
            const int32_t tag = static_cast<int32_t>((s + 1) * 100000 + t);
            q_vis[static_cast<size_t>(t + s * n_tps)]    = tag;
            q_col[static_cast<size_t>(t + s * n_tps)]    = static_cast<int32_t>((s + t) % 3);
            blk_tail[static_cast<size_t>(t + s * n_tps)] = tag ^ 0x55AA;
            for (int64_t h = 0; h < n_idx_h; ++h) {
                for (int64_t d = 0; d < idx_dim; ++d) {
                    const size_t idx = static_cast<size_t>(((s * n_tps + t) * n_idx_h + h) * idx_dim + d);
                    q[idx] = static_cast<float>(tag) + static_cast<float>(h * 16 + d) * 0.01f;
                }
            }
        }
    }

    const size_t q_nb0 = sizeof(float);
    const size_t q_nb1 = static_cast<size_t>(idx_dim) * q_nb0;
    const size_t q_nb2 = static_cast<size_t>(n_idx_h) * q_nb1;

    std::vector<TopkStrip> strips;
    for (int64_t first = 0; first < n_tps; first += strip) {
        const int64_t n_query = std::min<int64_t>(strip, n_tps - first);

        const StridedView2D qpos_s {
            q_vis.data() + first, n_query, n_stream, sizeof(int32_t), static_cast<size_t>(n_tps) * sizeof(int32_t)
        };
        const StridedView2D qcol_s {
            q_col.data() + first, n_query, n_stream, sizeof(int32_t), static_cast<size_t>(n_tps) * sizeof(int32_t)
        };
        const StridedView2D tail_s {
            blk_tail.data() + first, n_query, n_stream, sizeof(int32_t), static_cast<size_t>(n_tps) * sizeof(int32_t)
        };
        const StridedViewQ4D query_4d {
            q.data() + static_cast<size_t>(first * n_idx_h * idx_dim),
            idx_dim, n_idx_h, n_query, n_stream,
            q_nb0, q_nb1, q_nb2, q_nb2 * static_cast<size_t>(n_tps)
        };
        const StridedViewQ3D query_3d {
            q.data() + static_cast<size_t>(first * n_idx_h * idx_dim),
            idx_dim, n_idx_h * n_query, n_stream,
            q_nb0, q_nb1, q_nb2 * static_cast<size_t>(n_tps)
        };

        TopkStrip tk;
        tk.width    = width;
        tk.n_query  = n_query;
        tk.n_stream = n_stream;
        tk.data.resize(static_cast<size_t>(width * n_query * n_stream));

        for (int64_t s = 0; s < n_stream; ++s) {
            for (int64_t t = 0; t < n_query; ++t) {
                const int64_t full_t = first + t;
                const int32_t exp_vis  = q_vis[static_cast<size_t>(full_t + s * n_tps)];
                const int32_t exp_col  = q_col[static_cast<size_t>(full_t + s * n_tps)];
                const int32_t exp_tail = blk_tail[static_cast<size_t>(full_t + s * n_tps)];

                const int32_t got_vis  = qpos_s.at(t, s, falsify);
                const int32_t got_col  = qcol_s.at(t, s, falsify);
                const int32_t got_tail = tail_s.at(t, s, falsify);
                if (got_vis != exp_vis || got_col != exp_col || got_tail != exp_tail) {
                    std::fprintf(stderr,
                            "FAIL stride check (n_tps=%lld strip=%lld ns=%lld first=%lld s=%lld t=%lld): "
                            "vis %d!=%d col %d!=%d tail %d!=%d\n",
                            (long long) n_tps, (long long) strip, (long long) n_stream,
                            (long long) first, (long long) s, (long long) t,
                            got_vis, exp_vis, got_col, exp_col, got_tail, exp_tail);
                    return false;
                }

                // Check both 4D WMMA and 3D non-WMMA query views match the full tensor.
                const float exp_q0 = q[static_cast<size_t>(((s * n_tps + full_t) * n_idx_h + 2) * idx_dim + 3)];
                const float got_q4 = query_4d.at(3, 2, t, s, falsify);
                const float got_q3 = query_3d.at(3, t * n_idx_h + 2, s, falsify);
                if (std::memcmp(&got_q4, &exp_q0, sizeof(float)) != 0 ||
                    std::memcmp(&got_q3, &exp_q0, sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL query view stride mismatch at s=%lld t=%lld\n",
                            (long long) s, (long long) full_t);
                    return false;
                }

                const size_t base = static_cast<size_t>((s * n_query + t) * width);
                tk.data[base + 0] = got_vis;
                tk.data[base + 1] = got_col;
                tk.data[base + 2] = got_tail;
            }
        }
        strips.push_back(std::move(tk));
    }

    const TopkStrip merged = concat_strips_qwen4exp(std::move(strips));
    if (merged.n_query != n_tps || merged.n_stream != n_stream || merged.width != width) {
        std::fprintf(stderr, "FAIL concat shape mismatch\n");
        return false;
    }
    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t t = 0; t < n_tps; ++t) {
            const size_t base = static_cast<size_t>((s * n_tps + t) * width);
            if (merged.data[base + 0] != q_vis[static_cast<size_t>(t + s * n_tps)] ||
                merged.data[base + 1] != q_col[static_cast<size_t>(t + s * n_tps)] ||
                merged.data[base + 2] != blk_tail[static_cast<size_t>(t + s * n_tps)]) {
                std::fprintf(stderr, "FAIL concat order mismatch at s=%lld t=%lld\n", (long long) s, (long long) t);
                return false;
            }
        }
    }
    return true;
}

// Full end-to-end 0-ULP scoring + top-k oracle comparison between whole-batch
// and striped multi-stream execution across derived-vis and uploaded-additive paths.
bool check_end_to_end_oracle(
        int64_t n_tps, int64_t strip, int64_t n_stream, int64_t n_blocks, int64_t r,
        int64_t k, bool use_derived_vis, bool add_4d, bool falsify) {
    const int64_t idx_dim = 16;
    const int64_t n_idx_h = 4;
    const int64_t n_kv    = n_blocks * r;
    const int64_t n_col   = 2;

    std::vector<float>   q(static_cast<size_t>(idx_dim * n_idx_h * n_tps * n_stream));
    std::vector<float>   pooled(static_cast<size_t>(idx_dim * n_blocks * n_stream));
    std::vector<int32_t> cell_blk(static_cast<size_t>(n_kv * n_stream));
    std::vector<int32_t> cell_vis(static_cast<size_t>(n_kv * n_col * n_stream));
    std::vector<int32_t> q_vis(static_cast<size_t>(n_tps * n_stream));
    std::vector<int32_t> q_col(static_cast<size_t>(n_tps * n_stream));
    std::vector<int32_t> blk_idx(static_cast<size_t>(n_blocks * n_stream));
    std::vector<int32_t> blk_tail(static_cast<size_t>(n_tps * n_stream));
    std::vector<float>   additive(static_cast<size_t>(n_kv * n_tps * n_stream));
    std::vector<float>   bias(static_cast<size_t>(n_blocks * n_tps * n_stream));

    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = det_float(static_cast<uint32_t>(i + 17));
    }
    for (size_t i = 0; i < pooled.size(); ++i) {
        pooled[i] = det_float(static_cast<uint32_t>(i + 100003));
    }
    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t c = 0; c < n_kv; ++c) {
            cell_blk[static_cast<size_t>(c + s * n_kv)] = static_cast<int32_t>(((c / r) + s * 3) % n_blocks);
            for (int64_t col = 0; col < n_col; ++col) {
                const int32_t v = ((c + col + s) % 5 == 0) ? -1 : static_cast<int32_t>((c + s * 7) % n_kv);
                cell_vis[static_cast<size_t>(c + col * n_kv + s * n_kv * n_col)] = v;
            }
        }
        for (int64_t b = 0; b < n_blocks; ++b) {
            blk_idx[static_cast<size_t>(b + s * n_blocks)] = (b % 7 == 0) ? -1 : static_cast<int32_t>(b * r);
        }
        for (int64_t t = 0; t < n_tps; ++t) {
            // Make streams strictly distinct so contiguous s*n_query corruption always diverges.
            q_vis[static_cast<size_t>(t + s * n_tps)]    = static_cast<int32_t>(((t * 5 + s * 19) % n_kv));
            q_col[static_cast<size_t>(t + s * n_tps)]    = static_cast<int32_t>((t + s) % n_col);
            blk_tail[static_cast<size_t>(t + s * n_tps)] = static_cast<int32_t>(((t + s * 3) % n_blocks) * r);
            for (int64_t c = 0; c < n_kv; ++c) {
                const bool vis = ((c + t + s * 11) % 3) != 0;
                additive[static_cast<size_t>(c + (t + s * n_tps) * n_kv)] = vis ? 0.0f : -std::numeric_limits<float>::infinity();
            }
            for (int64_t b = 0; b < n_blocks; ++b) {
                bias[static_cast<size_t>(b + (t + s * n_tps) * n_blocks)] =
                        ((b + t + s) % 11 == 0) ? 1e9f : 0.0f;
            }
        }
    }

    auto run_graph = [&](int64_t use_strip, bool apply_falsify) -> std::pair<std::vector<float>, TopkStrip> {
        const size_t q_nb0 = sizeof(float);
        const size_t q_nb1 = static_cast<size_t>(idx_dim) * q_nb0;
        const size_t q_nb2 = static_cast<size_t>(n_idx_h) * q_nb1;

        std::vector<float> full_scores(static_cast<size_t>(n_blocks * n_tps * n_stream), 0.0f);
        std::vector<TopkStrip> strips;

        for (int64_t first = 0; first < n_tps; first += use_strip) {
            const int64_t n_query = std::min<int64_t>(use_strip, n_tps - first);
            const StridedViewQ4D query_v {
                q.data() + static_cast<size_t>(first * n_idx_h * idx_dim),
                idx_dim, n_idx_h, n_query, n_stream,
                q_nb0, q_nb1, q_nb2, q_nb2 * static_cast<size_t>(n_tps)
            };
            const StridedViewQ3D q3_v {
                q.data() + static_cast<size_t>(first * n_idx_h * idx_dim),
                idx_dim, n_idx_h * n_query, n_stream,
                q_nb0, q_nb1, q_nb2 * static_cast<size_t>(n_tps)
            };

            std::vector<float> sc(static_cast<size_t>(n_blocks * n_query * n_stream), 0.0f);
            for (int64_t s = 0; s < n_stream; ++s) {
                for (int64_t t = 0; t < n_query; ++t) {
                    for (int64_t b = 0; b < n_blocks; ++b) {
                        float sum_4d = 0.0f;
                        float sum_3d = 0.0f;
                        for (int64_t h = 0; h < n_idx_h; ++h) {
                            float dot4 = 0.0f;
                            float dot3 = 0.0f;
                            for (int64_t d = 0; d < idx_dim; ++d) {
                                const float kv = pooled[static_cast<size_t>((s * n_blocks + b) * idx_dim + d)];
                                dot4 += query_v.at(d, h, t, s, apply_falsify) * kv;
                                dot3 += q3_v.at(d, t * n_idx_h + h, s, apply_falsify) * kv;
                            }
                            sum_4d += (dot4 > 0.0f ? dot4 : 0.0f);
                            sum_3d += (dot3 > 0.0f ? dot3 : 0.0f);
                        }
                        if (!apply_falsify && std::memcmp(&sum_4d, &sum_3d, sizeof(float)) != 0) {
                            std::fprintf(stderr, "FAIL 4D vs 3D query score mismatch\n");
                            std::exit(1);
                        }
                        if (!use_derived_vis) {
                            sum_4d += bias[static_cast<size_t>(b + (first + t + s * n_tps) * n_blocks)];
                        }
                        sc[static_cast<size_t>(b + (t + s * n_query) * n_blocks)] = sum_4d;
                        full_scores[static_cast<size_t>(b + (first + t + s * n_tps) * n_blocks)] = sum_4d;
                    }
                }
            }

            const StridedView2D qpos_s {
                q_vis.data() + first, n_query, n_stream, sizeof(int32_t), static_cast<size_t>(n_tps) * sizeof(int32_t)
            };
            const StridedView2D qcol_s {
                q_col.data() + first, n_query, n_stream, sizeof(int32_t), static_cast<size_t>(n_tps) * sizeof(int32_t)
            };
            const StridedView2D tail_s {
                blk_tail.data() + first, n_query, n_stream, sizeof(int32_t), static_cast<size_t>(n_tps) * sizeof(int32_t)
            };
            const StridedViewAdd add_s {
                additive.data() + static_cast<size_t>(first * n_kv),
                n_kv, n_query,
                add_4d ? 1 : n_stream,
                add_4d ? n_stream : 1,
                sizeof(float),
                static_cast<size_t>(n_kv) * sizeof(float),
                static_cast<size_t>(n_kv * n_tps) * sizeof(float),
                static_cast<size_t>(n_kv * n_tps) * sizeof(float)
            };

            TopkStrip tk;
            tk.width    = k;
            tk.n_query  = n_query;
            tk.n_stream = n_stream;
            tk.data.resize(static_cast<size_t>(k * n_query * n_stream));

            std::vector<float> vals(static_cast<size_t>(n_kv));
            for (int64_t s = 0; s < n_stream; ++s) {
                for (int64_t t = 0; t < n_query; ++t) {
                    auto cell_val = [&](int64_t c) -> float {
                        const int32_t b = cell_blk[static_cast<size_t>(c + s * n_kv)];
                        float v = sc[static_cast<size_t>(b + (t + s * n_query) * n_blocks)];
                        if (use_derived_vis) {
                            const int32_t bi   = blk_idx[static_cast<size_t>(b + s * n_blocks)];
                            const int32_t tail = tail_s.at(t, s, apply_falsify);
                            v += bi < 0 ? -std::numeric_limits<float>::infinity() : (bi >= tail ? 1e9f : 0.0f);
                            const int32_t col = qcol_s.at(t, s, apply_falsify);
                            const int32_t cp  = cell_vis[static_cast<size_t>(c + col * n_kv + s * n_kv * n_col)];
                            const int32_t qp  = qpos_s.at(t, s, apply_falsify);
                            return v + (cp >= 0 && cp <= qp ? 0.0f : -std::numeric_limits<float>::infinity());
                        }
                        return v + add_s.at(c, t, s, n_stream, apply_falsify);
                    };

                    for (int64_t c = 0; c < n_kv; ++c) {
                        vals[static_cast<size_t>(c)] = cell_val(c);
                    }
                    std::nth_element(vals.begin(), vals.begin() + (k - 1), vals.end(),
                            [](float a, float b) { return a > b; });
                    const float thr = vals[static_cast<size_t>(k - 1)];

                    int32_t * row_dst = tk.data.data() + static_cast<size_t>((s * n_query + t) * k);
                    int64_t pos = 0;
                    for (int64_t c = 0; c < n_kv && pos < k; ++c) {
                        if (cell_val(c) > thr) {
                            row_dst[pos++] = static_cast<int32_t>(c);
                        }
                    }
                    for (int64_t c = 0; c < n_kv && pos < k; ++c) {
                        if (cell_val(c) == thr) {
                            row_dst[pos++] = static_cast<int32_t>(c);
                        }
                    }
                }
            }
            strips.push_back(std::move(tk));
        }

        return { std::move(full_scores), concat_strips_qwen4exp(std::move(strips)) };
    };

    const auto oracle  = run_graph(n_tps, false);
    const auto striped = run_graph(strip, falsify);

    if (oracle.first.size() != striped.first.size() ||
        std::memcmp(oracle.first.data(), striped.first.data(), oracle.first.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL score bit-equivalence (n_tps=%lld strip=%lld ns=%lld derived=%d)\n",
                (long long) n_tps, (long long) strip, (long long) n_stream, (int) use_derived_vis);
        return false;
    }
    if (oracle.second.data != striped.second.data) {
        std::fprintf(stderr, "FAIL top-k bit-equivalence (n_tps=%lld strip=%lld ns=%lld derived=%d add4d=%d)\n",
                (long long) n_tps, (long long) strip, (long long) n_stream, (int) use_derived_vis, (int) add_4d);
        return false;
    }
    return true;
}


// Production oracle: run the real CPU INDEXER_TOPK op on the non-contiguous views the
// qwen4exp strip graph builds (q_pos/q_col/blk_tail/blk_idx slice views and the 4D/3D
// additive views) and compare it against the same op on contiguous copies of the same
// logical inputs.  A stride regression in ggml-cpu/ops.cpp or in the graph views moves
// the strided result and fails here.
bool check_cpu_op_strided(int additive_mode) {
    const int64_t n_blocks = 32, n_kv = 128, n_tps = 5, n_stream = 2, n_col = 2;
    const int     r = 4, k = 24;
    const int64_t pad_t = 2, pad_b = 1;

    // deterministic logical inputs ------------------------------------------------------------
    std::vector<float>   score((size_t) n_blocks * n_tps * n_stream);
    std::vector<int32_t> cell_blk((size_t) n_kv * n_stream);
    std::vector<int32_t> cell_pos((size_t) n_kv * n_col * n_stream);
    std::vector<int32_t> q_pos((size_t) n_tps * n_stream);
    std::vector<int32_t> q_col((size_t) n_tps * n_stream);
    std::vector<int32_t> blk_idx((size_t) n_blocks * n_stream);
    std::vector<int32_t> blk_tail((size_t) n_tps * n_stream);
    std::vector<int32_t> blk_cells((size_t) r * n_blocks * n_stream);
    std::vector<float>   additive_f32((size_t) n_kv * n_tps * n_stream);

    for (int64_t b = 0; b < n_blocks; ++b)
        for (int64_t t = 0; t < n_tps; ++t)
            for (int64_t s = 0; s < n_stream; ++s)
                score[b + t*n_blocks + s*n_blocks*n_tps] =
                        (float) (((b*37 + t*13 + s*29) % 1009) / 1009.0f);

    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t c = 0; c < n_kv; ++c) {
            cell_blk[c + s*n_kv] = (int32_t) (((c / r) + s*3) % n_blocks);
            for (int64_t col = 0; col < n_col; ++col) {
                const bool own = ((c / 2) % n_col) == col;
                cell_pos[c + col*n_kv + s*n_kv*n_col] = own ? (int32_t) (c % n_kv) : -1;
            }
        }
        for (int64_t t = 0; t < n_tps; ++t) {
            q_pos[t + s*n_tps]    = (int32_t) ((n_kv/2 + (t*7 + s*13) % (n_kv/2)) % (n_kv + 1));
            q_col[t + s*n_tps]    = (int32_t) ((t*3 + s) % n_col);
            blk_tail[t + s*n_tps] = (int32_t) (((t*3 + s*5) % n_blocks) * r);
            for (int64_t c = 0; c < n_kv; ++c) {
                const bool inf = ((c*3 + t*5 + s*7) % 17) == 0;
                additive_f32[c + t*n_kv + s*n_kv*n_tps] = inf ? -INFINITY
                        : (float) (((c % 9) - 4)*0.125 + (t % 5)*0.25 + s*0.5);
            }
        }
        for (int64_t b = 0; b < n_blocks; ++b) {
            blk_idx[b + s*n_blocks] = (b % 7 == 0) ? -1 : (int32_t) (b * r);
        }
        for (int64_t i = 0; i < r*n_blocks; ++i) {
            blk_cells[i + s*r*n_blocks] = (int32_t) (i % r);
        }
    }

    auto run = [&](bool strided, std::vector<int32_t> & out) -> bool {
        ggml_init_params ip = { 16u*1024u*1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) return false;

        auto new_i32 = [&](int64_t ne0, int64_t ne1, int64_t ne2) {
            return ne2 < 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ne0, ne1)
                           : ggml_new_tensor_3d(ctx, GGML_TYPE_I32, ne0, ne1, ne2);
        };

        ggml_tensor * score_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_blocks, n_tps, n_stream);
        ggml_tensor * cell_blk_t = new_i32(n_kv, n_stream, -1);
        ggml_tensor * cell_pos_t = additive_mode == 0 ? new_i32(n_kv, n_col, n_stream) : nullptr;
        ggml_tensor * blk_cells_t = new_i32(r*n_blocks, n_stream, -1);

        ggml_tensor * q_pos_root = nullptr, * q_pos_t = nullptr;
        ggml_tensor * q_col_root = nullptr, * q_col_t = nullptr;
        ggml_tensor * blk_idx_root = nullptr, * blk_idx_t = nullptr;
        ggml_tensor * blk_tail_root = nullptr, * blk_tail_t = nullptr;
        ggml_tensor * additive_root = nullptr, * additive_t = nullptr;

        if (strided) {
            int64_t rows = n_tps + pad_t;
            q_pos_root = new_i32(rows, n_stream, -1);
            q_pos_t = ggml_view_2d(ctx, q_pos_root, n_tps, n_stream, q_pos_root->nb[1], pad_t*sizeof(int32_t));
            if (additive_mode == 0) {
                q_col_root = new_i32(rows, n_stream, -1);
                q_col_t = ggml_view_2d(ctx, q_col_root, n_tps, n_stream, q_col_root->nb[1], pad_t*sizeof(int32_t));
            }
            blk_idx_root = new_i32(n_blocks + pad_b, n_stream, -1);
            blk_idx_t = ggml_view_2d(ctx, blk_idx_root, n_blocks, n_stream, blk_idx_root->nb[1], pad_b*sizeof(int32_t));
            blk_tail_root = new_i32(rows, n_stream, -1);
            blk_tail_t = ggml_view_2d(ctx, blk_tail_root, n_tps, n_stream, blk_tail_root->nb[1], pad_t*sizeof(int32_t));
            if (additive_mode == 1) {
                additive_root = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, rows, 1, n_stream);
                additive_t = ggml_view_4d(ctx, additive_root, n_kv, n_tps, 1, n_stream,
                        additive_root->nb[1], additive_root->nb[2], additive_root->nb[3], pad_t*additive_root->nb[1]);
            } else if (additive_mode == 2) {
                additive_root = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_kv, rows, n_stream);
                additive_t = ggml_view_3d(ctx, additive_root, n_kv, n_tps, n_stream,
                        additive_root->nb[1], additive_root->nb[2], pad_t*additive_root->nb[1]);
            }
        } else {
            q_pos_t = new_i32(n_tps, n_stream, -1);
            if (additive_mode == 0) q_col_t = new_i32(n_tps, n_stream, -1);
            blk_idx_t = new_i32(n_blocks, n_stream, -1);
            blk_tail_t = new_i32(n_tps, n_stream, -1);
            if (additive_mode == 1) {
                additive_root = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tps, 1, n_stream);
                additive_t = additive_root;
            }
            if (additive_mode == 2) {
                additive_root = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_kv, n_tps, n_stream);
                additive_t = additive_root;
            }
        }

        ggml_tensor * cell_pos_arg = additive_mode == 0 ? cell_pos_t : nullptr;
        ggml_tensor * q_pos_arg    = additive_mode == 0 ? q_pos_t    : nullptr;
        ggml_tensor * blk_idx_arg  = additive_mode == 2 ? nullptr    : blk_idx_t;
        ggml_tensor * blk_tail_arg = additive_mode == 2 ? nullptr    : blk_tail_t;
        ggml_tensor * out_t = ggml_indexer_top_k(ctx, score_t, cell_blk_t, additive_t,
                cell_pos_arg, q_pos_arg, blk_idx_arg, blk_tail_arg, blk_cells_t, k);
        if (additive_mode == 0 && q_col_t != nullptr) {
            ggml_indexer_top_k_set_vis_col(out_t, q_col_t);
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out_t);

        ggml_backend_t cpu = ggml_backend_cpu_init();
        if (!cpu) { ggml_free(ctx); return false; }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        if (!buf) { ggml_backend_free(cpu); ggml_free(ctx); return false; }

        auto set_f32 = [&](ggml_tensor * t, const std::vector<float> & v) {
            ggml_backend_tensor_set(t, v.data(), 0, v.size()*sizeof(float));
        };
        auto set_i32 = [&](ggml_tensor * t, const std::vector<int32_t> & v) {
            ggml_backend_tensor_set(t, v.data(), 0, v.size()*sizeof(int32_t));
        };
        set_f32(score_t, score);
        set_i32(cell_blk_t, cell_blk);
        if (cell_pos_t) set_i32(cell_pos_t, cell_pos);
        set_i32(blk_cells_t, blk_cells);

        auto fill_tokens = [&](ggml_tensor * root, const std::vector<int32_t> & logical) {
            std::vector<int32_t> d(ggml_nelements(root), (int32_t) -1);
            const int64_t rows = root->ne[0];
            for (int64_t s = 0; s < n_stream; ++s)
                for (int64_t t = 0; t < rows; ++t) {
                    const int64_t src = t - pad_t;
                    d[t + s*rows] = (src >= 0 && src < n_tps) ? logical[src + s*n_tps] : (int32_t) -1;
                }
            set_i32(root, d);
        };
        auto fill_blocks = [&](ggml_tensor * root, const std::vector<int32_t> & logical) {
            std::vector<int32_t> d(ggml_nelements(root), (int32_t) -1);
            const int64_t rows = root->ne[0];
            for (int64_t s = 0; s < n_stream; ++s)
                for (int64_t b = 0; b < rows; ++b) {
                    const int64_t src = b - pad_b;
                    d[b + s*rows] = (src >= 0 && src < n_blocks) ? logical[src + s*n_blocks] : (int32_t) -1;
                }
            set_i32(root, d);
        };
        if (strided) {
            fill_tokens(q_pos_root, q_pos);
            if (q_col_root) fill_tokens(q_col_root, q_col);
            fill_blocks(blk_idx_root, blk_idx);
            fill_tokens(blk_tail_root, blk_tail);
        } else {
            set_i32(q_pos_t, q_pos);
            if (q_col_t) set_i32(q_col_t, q_col);
            set_i32(blk_idx_t, blk_idx);
            set_i32(blk_tail_t, blk_tail);
        }
        if (additive_mode == 1) {
            std::vector<ggml_fp16_t> d(ggml_nelements(additive_root));
            const int64_t rows = n_tps + (strided ? pad_t : 0);
            for (int64_t s = 0; s < n_stream; ++s)
                for (int64_t t = 0; t < rows; ++t)
                    for (int64_t c = 0; c < n_kv; ++c) {
                        const int64_t src = strided ? t - pad_t : t;
                        const bool inf = src < 0 || src >= n_tps || ((c*3 + src*5 + s*7) % 17) == 0;
                        d[c + t*n_kv + s*n_kv*rows] = ggml_fp32_to_fp16(inf ? -INFINITY : additive_f32[c + src*n_kv + s*n_kv*n_tps]);
                    }
            ggml_backend_tensor_set(additive_root, d.data(), 0, d.size()*sizeof(ggml_fp16_t));
        } else if (additive_mode == 2) {
            std::vector<float> d(ggml_nelements(additive_root));
            const int64_t rows = n_tps + (strided ? pad_t : 0);
            for (int64_t s = 0; s < n_stream; ++s)
                for (int64_t t = 0; t < rows; ++t)
                    for (int64_t c = 0; c < n_kv; ++c) {
                        const int64_t src = strided ? t - pad_t : t;
                        d[c + t*n_kv + s*n_kv*rows] = (src < 0 || src >= n_tps) ? -INFINITY : additive_f32[c + src*n_kv + s*n_kv*n_tps];
                    }
            set_f32(additive_root, d);
        }

        const ggml_status st = ggml_backend_graph_compute(cpu, gf);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            ggml_backend_free(cpu);
            ggml_free(ctx);
            return false;
        }
        out.resize((size_t) ggml_nelements(out_t));
        ggml_backend_tensor_get(out_t, out.data(), 0, out.size()*sizeof(int32_t));

        ggml_backend_buffer_free(buf);
        ggml_backend_free(cpu);
        ggml_free(ctx);
        return true;
    };

    std::vector<int32_t> ref, strided;
    if (!run(false, ref) || !run(true, strided)) {
        std::fprintf(stderr, "FAIL: CPU INDEXER_TOPK graph run failed (additive_mode=%d)\n", additive_mode);
        return false;
    }
    if (ref != strided) {
        std::fprintf(stderr, "FAIL: strided-view CPU INDEXER_TOPK differs from contiguous logical input (additive_mode=%d)\n", additive_mode);
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    bool falsify = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--falsify") == 0) {
            falsify = true;
        }
    }

    if (!check_policy()) {
        return 1;
    }

    // Real-silicon divisible (3072 / 1024 = 3) and non-divisible (2050 / 1024 = 3, tail 2) shapes.
    if (!check_real_shapes_stride_and_concat(3072, 1024, 2, falsify)) {
        return 1;
    }
    if (!check_real_shapes_stride_and_concat(2050, 1024, 2, falsify)) {
        return 1;
    }
    if (!check_real_shapes_stride_and_concat(2050, 1024, 3, falsify)) {
        return 1;
    }

    // End-to-end 0-ULP scoring + top-k oracle across derived-vis, 4D additive, and 3D additive paths.
    const bool paths[][2] = { { true, false }, { false, true }, { false, false } };
    for (const auto & p : paths) {
        // Divisible (24 / 8 = 3 strips, n_stream = 2)
        if (!check_end_to_end_oracle(24, 8, 2, 16, 4, 12, p[0], p[1], falsify)) {
            return 1;
        }
        // Non-divisible tail strip (18 / 8 = 3 strips, tail 2, n_stream = 2 and 3)
        if (!check_end_to_end_oracle(18, 8, 2, 16, 4, 12, p[0], p[1], falsify)) {
            return 1;
        }
        if (!check_end_to_end_oracle(18, 8, 3, 16, 4, 12, p[0], p[1], falsify)) {
            return 1;
        }
        // Single-strip decode/verify band (n_tps = 4 <= strip)
        if (!check_end_to_end_oracle(4, 1024, 2, 16, 4, 12, p[0], p[1], false)) {
            return 1;
        }
    }

    for (int additive_mode = 0; additive_mode <= 2; ++additive_mode) {
        if (!check_cpu_op_strided(additive_mode)) {
            return 1;
        }
    }

    if (falsify) {
        std::fprintf(stderr, "FAIL: --falsify did not trigger a mismatch\n");
        return 1;
    }

    std::printf("test-qsa-multistream-strip: PASS\n");
    return 0;
}

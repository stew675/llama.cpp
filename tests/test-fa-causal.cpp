// FLASH_ATTN_EXT causal-mask row-causality regression test.
//
// The gfx11 (RDNA3/RDNA3_5) f16-accumulator WMMA VKQ multiply leaks the sign of a masked
// V element into the previous even query row when a key pair is half-live/half-masked
// (the causal diagonal).  The perturbation is sub-ULP and test-backend-ops' NMSE limit
// does not see it, so this test compares LATER-TOKEN independence directly: two runs
// with identical prefixes and a different LAST token must produce bit-identical output
// rows for every earlier query row.
//
// Shapes cover the head-256 WMMA prefill row (the 27B attention head) and head 128 (where
// the same partial-mask leak is latent), with GQA 6.  Model-free: the test builds the op
// from deterministic data and skips when no GPU backend is available (CPU-only builds).

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static uint32_t lcg_next(uint32_t & state) {
    state = state*1664525u + 1013904223u;
    return state;
}

static float rand_range(uint32_t & state, const float lo, const float hi) {
    const uint32_t u = lcg_next(state) >> 8;
    return lo + (hi - lo)*(u/16777216.0f);
}

struct fa_case {
    int head;
    int n_head;
    int n_head_kv;
    int n_tokens;
    int kv_cells;
    size_t q_elems() const { return (size_t) head*n_head*n_tokens; }
    size_t kv_elems() const { return (size_t) head*n_head_kv*kv_cells; }
    size_t m_elems() const { return (size_t) kv_cells*n_tokens; }
};

static bool compute_fa(
        ggml_backend_t backend, const fa_case & c,
        const std::vector<float> & q_data,
        const std::vector<ggml_fp16_t> & k_data,
        const std::vector<ggml_fp16_t> & v_data,
        const std::vector<ggml_fp16_t> & mask_data,
        std::vector<float> & out,
        bool & supported,
        const int n_kv_max = 0) {
    ggml_init_params params = { 128u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "FAIL: ggml_init failed\n");
        return false;
    }

    ggml_tensor * q0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.head, c.n_head, c.n_tokens, 1);
    ggml_tensor * k0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.head, c.n_head_kv, c.kv_cells, 1);
    ggml_tensor * v0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.head, c.n_head_kv, c.kv_cells, 1);
    ggml_tensor * m  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.kv_cells, c.n_tokens);

    ggml_tensor * q = ggml_permute(ctx, q0, 0, 2, 1, 3);
    ggml_tensor * k = ggml_permute(ctx, k0, 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(ctx, v0, 0, 2, 1, 3);

    ggml_tensor * dst = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/std::sqrt((float) c.head), 0.0f, 0.0f);
    if (n_kv_max > 0) {
        ggml_flash_attn_ext_set_n_kv_max(dst, (int32_t) n_kv_max);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    supported = ggml_backend_supports_op(backend, dst);
    if (!supported) {
        ggml_free(ctx);
        return true;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "FAIL: backend allocation failed\n");
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(q0, q_data.data(), 0, q_data.size()*sizeof(float));
    ggml_backend_tensor_set(k0, k_data.data(), 0, k_data.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(v0, v_data.data(), 0, v_data.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(m,  mask_data.data(), 0, mask_data.size()*sizeof(ggml_fp16_t));

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: FLASH_ATTN_EXT graph compute status %d\n", (int) st);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    out.resize(ggml_nelements(dst));
    ggml_backend_tensor_get(dst, out.data(), 0, out.size()*sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

static int run_case(ggml_backend_t backend, const fa_case & c, bool & supported) {
    // Deterministic data with negative V values (the signed-zero leak depends on the sign
    // of the masked V element).
    uint32_t seed = 0x9e3779b9u ^ (uint32_t) (c.head*131 + c.n_tokens*17);
    std::vector<float> q(c.q_elems());
    std::vector<ggml_fp16_t> k(c.kv_elems());
    std::vector<ggml_fp16_t> v(c.kv_elems());

    for (float & x : q) {
        x = rand_range(seed, -1.5f, 1.5f);
    }
    // K/V cell-major layout: ne0=head, ne1=n_head_kv, ne2=cell.
    const size_t per_cell = (size_t) c.head*c.n_head_kv;
    for (int cell = 0; cell < c.kv_cells; ++cell) {
        for (size_t e = 0; e < per_cell; ++e) {
            const float kf = rand_range(seed, -1.2f, 1.2f);
            float vf = rand_range(seed, -1.2f, 1.2f);
            // make signs alternate and guarantee both signs in every token cell
            vf = ((e + cell) & 1) ? -std::fabs(vf) - 0.05f : std::fabs(vf) + 0.05f;
            k[(size_t) cell*per_cell + e] = ggml_fp32_to_fp16(kf);
            v[(size_t) cell*per_cell + e] = ggml_fp32_to_fp16(vf);
        }
    }

    // Causal mask: query row j sees key cells i <= j.
    std::vector<ggml_fp16_t> mask(c.m_elems());
    for (int j = 0; j < c.n_tokens; ++j) {
        for (int i = 0; i < c.kv_cells; ++i) {
            mask[(size_t) j*c.kv_cells + i] = ggml_fp32_to_fp16(i <= j ? 0.0f : -INFINITY);
        }
    }

    // Run A: prefix + last token A.  Run B: identical prefix, different last token.
    std::vector<float> q_b = q;
    std::vector<ggml_fp16_t> k_b = k;
    std::vector<ggml_fp16_t> v_b = v;
    const int last = c.n_tokens - 1;
    const size_t q_token_stride = (size_t) c.head*c.n_head;
    for (size_t i = 0; i < q_token_stride; ++i) {
        q_b[(size_t) last*q_token_stride + i] = -q_b[(size_t) last*q_token_stride + i] + 0.125f;
    }
    const size_t kv_cell_base = (size_t) last*per_cell;
    for (size_t e = 0; e < per_cell; ++e) {
        k_b[kv_cell_base + e] = ggml_fp32_to_fp16(rand_range(seed, -1.2f, 1.2f));
        const float vf = ggml_fp16_to_fp32(v_b[kv_cell_base + e]);
        v_b[kv_cell_base + e] = ggml_fp32_to_fp16(-vf);
    }

    std::vector<float> out_a, out_a2, out_b;
    if (!compute_fa(backend, c, q, k, v, mask, out_a, supported)) {
        return 1;
    }
    if (!supported) {
        printf("SKIP: FLASH_ATTN_EXT unsupported on this backend (head=%d n_tokens=%d)\n", c.head, c.n_tokens);
        return 0;
    }
    if (!compute_fa(backend, c, q, k, v, mask, out_a2, supported) ||
        !compute_fa(backend, c, q_b, k_b, v_b, mask, out_b, supported)) {
        return 1;
    }

    const size_t n_row = (size_t) c.head*c.n_head;
    const size_t n_rows = (size_t) c.n_tokens;
    if (out_a.size() != n_row*n_rows || out_b.size() != out_a.size()) {
        fprintf(stderr, "FAIL: unexpected output size %zu/%zu (expected %zu)\n",
                out_a.size(), out_b.size(), n_row*n_rows);
        return 1;
    }

    // Determinism control: the same run must be bit-identical.
    if (std::memcmp(out_a.data(), out_a2.data(), out_a.size()*sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: FLASH_ATTN_EXT repeat is not bit-identical (head=%d n_tokens=%d)\n",
                c.head, c.n_tokens);
        return 1;
    }

    int fail = 0;
    for (size_t row = 0; row + 1 < n_rows; ++row) {
        const size_t off = row*n_row;
        int row_bad = 0;
        uint32_t max_diff_bits = 0;
        for (size_t e = 0; e < n_row; ++e) {
            uint32_t ba, bb;
            std::memcpy(&ba, &out_a[off + e], sizeof(ba));
            std::memcpy(&bb, &out_b[off + e], sizeof(bb));
            if (ba != bb) {
                row_bad = 1;
                uint32_t d = ba > bb ? ba - bb : bb - ba;
                if (d > max_diff_bits) max_diff_bits = d;
            }
        }
        if (row_bad) {
            fprintf(stderr, "FAIL: head=%d n_tokens=%d row=%zu changed when only the last token changed"
                    " (bit delta %u, first bad head/elem)\n",
                    c.head, c.n_tokens, row, max_diff_bits);
            fail = 1;
        }
    }
    if (!fail) {
        printf("OK: head=%d n_tokens=%d: earlier rows 0..%d bit-identical\n",
               c.head, c.n_tokens, c.n_tokens - 2);
    }
    return fail;
}


// A query row whose softmax weight underflows to half zero on one key of a pair must not
// change the arithmetic path of the other query rows in the same warp tile (8 tokens for
// GQA 6 / ncols2 2).  gfx11's scalar diagonal path is selected from the MASK, never from
// the probability values: a probability-based test made the whole warp switch between
// the scalar and WMMA VKQ paths when only the last token's Q changed.
static int run_underflow_case(ggml_backend_t backend, int head, bool & supported) {
    const int n_head = 24, n_head_kv = 4, gqa = n_head/n_head_kv;
    const int n_tokens = 32, kv_cells = 256;
    const fa_case c = { head, n_head, n_head_kv, n_tokens, kv_cells };
    uint32_t seed = 0x1234567u ^ (uint32_t) (head*97);
    std::vector<float> q(c.q_elems());
    std::vector<ggml_fp16_t> k(c.kv_elems());
    std::vector<ggml_fp16_t> v(c.kv_elems());
    for (float & x : q) {
        x = rand_range(seed, -1.5f, 1.5f);
    }
    const size_t per_cell = (size_t) head*n_head_kv;
    for (int cell = 0; cell < kv_cells; ++cell) {
        for (size_t e = 0; e < per_cell; ++e) {
            const float kf = rand_range(seed, -1.2f, 1.2f);
            float vf = rand_range(seed, -1.2f, 1.2f);
            vf = ((e + cell) & 1) ? -std::fabs(vf) - 0.05f : std::fabs(vf) + 0.05f;
            k[(size_t) cell*per_cell + e] = ggml_fp32_to_fp16(kf);
            v[(size_t) cell*per_cell + e] = ggml_fp32_to_fp16(vf);
        }
    }
    std::vector<ggml_fp16_t> mask(c.m_elems());
    for (int j = 0; j < n_tokens; ++j) {
        for (int i = 0; i < kv_cells; ++i) {
            mask[(size_t) j*kv_cells + i] = ggml_fp32_to_fp16(i <= j ? 0.0f : -INFINITY);
        }
    }
    const size_t q_row = (size_t) head*n_head;
    // Rows 24..30 share the last token's 8-token warp tile and get uniform attention weights.
    for (int tok = 24; tok <= 30; ++tok) {
        std::fill(q.begin() + (size_t) tok*q_row, q.begin() + (size_t) (tok + 1)*q_row, 0.0f);
    }
    std::vector<float> q_a = q, q_b = q;
    const int last = n_tokens - 1;
    std::fill(q_a.begin() + (size_t) last*q_row, q_a.begin() + (size_t) (last + 1)*q_row, 0.0f);
    // Run B aligns the last token with K cell 0 of its K/V head; the other keys' half
    // probabilities underflow to 0, leaving key pair (0,1) with one zero half.
    for (int h = 0; h < n_head; ++h) {
        const int h_kv = h / gqa;
        for (int d = 0; d < head; ++d) {
            const float kf = ggml_fp16_to_fp32(k[(size_t) h_kv*head + d]);
            q_b[(size_t) last*q_row + (size_t) h*head + d] = 6.0f*kf;
        }
    }
    std::vector<float> out_a, out_a2, out_b;
    if (!compute_fa(backend, c, q_a, k, v, mask, out_a, supported)) {
        return 1;
    }
    if (!supported) {
        printf("SKIP: FLASH_ATTN_EXT unsupported on this backend (underflow head=%d)\n", head);
        return 0;
    }
    if (!compute_fa(backend, c, q_a, k, v, mask, out_a2, supported) ||
        !compute_fa(backend, c, q_b, k, v, mask, out_b, supported)) {
        return 1;
    }
    if (std::memcmp(out_a.data(), out_a2.data(), out_a.size()*sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: underflow repeat is not bit-identical (head=%d)\n", head);
        return 1;
    }
    int fail = 0;
    for (size_t row = 0; row + 1 < (size_t) n_tokens; ++row) {
        const size_t off = row*q_row;
        int row_bad = 0;
        uint32_t max_diff_bits = 0;
        for (size_t e = 0; e < q_row; ++e) {
            uint32_t ba, bb;
            std::memcpy(&ba, &out_a[off + e], sizeof(ba));
            std::memcpy(&bb, &out_b[off + e], sizeof(bb));
            if (ba != bb) {
                row_bad = 1;
                uint32_t d = ba > bb ? ba - bb : bb - ba;
                if (d > max_diff_bits) max_diff_bits = d;
            }
        }
        if (row_bad) {
            fprintf(stderr, "FAIL: underflow head=%d row=%zu changed when only the last row's Q changed"
                    " (bit delta %u)\n", head, row, max_diff_bits);
            fail = 1;
        }
    }
    if (!fail) {
        printf("OK: underflow head=%d: earlier rows 0..%d bit-identical\n", head, n_tokens - 2);
    }
    return fail;
}


// Sparse prefill (RDNA3/RDNA3_5/RDNA4 head-256 sparse MMA): a cell that is visible to one query
// token in an 8-token tile but masked to another must not influence the masked token's row, even
// when its V sign flips.  This is the mixed key pair case of r588, reached through the sparse union
// list rather than the dense causal diagonal; it must stay on the f32-accumulating WMMA path.
static int run_sparse_case(ggml_backend_t backend, bool & supported) {
    const int head = 256, n_head = 16, n_head_kv = 1;
    const int n_tokens = 32, kv_cells = 4096, n_kv_max = 512;
    const fa_case c = { head, n_head, n_head_kv, n_tokens, kv_cells };

    uint32_t seed = 0x51a7e5u ^ (uint32_t) (head*131 + n_tokens*17);
    std::vector<float> q(c.q_elems());
    std::vector<ggml_fp16_t> k(c.kv_elems());
    std::vector<ggml_fp16_t> v(c.kv_elems());
    for (float & x : q) {
        x = rand_range(seed, -1.5f, 1.5f);
    }
    const size_t per_cell = (size_t) head*n_head_kv;
    for (int cell = 0; cell < kv_cells; ++cell) {
        for (size_t e = 0; e < per_cell; ++e) {
            const float kf = rand_range(seed, -1.2f, 1.2f);
            float vf = rand_range(seed, -1.2f, 1.2f);
            vf = ((e + cell) & 1) ? -std::fabs(vf) - 0.05f : std::fabs(vf) + 0.05f;
            k[(size_t) cell*per_cell + e] = ggml_fp32_to_fp16(kf);
            v[(size_t) cell*per_cell + e] = ggml_fp32_to_fp16(vf);
        }
    }

    // Deterministic sparse mask: each token selects n_kv_max of the kv_cells (same shape the sparse
    // MMA compaction path consumes), stored as visible=0 / masked=-inf.
    std::vector<ggml_fp16_t> mask(c.m_elems());
    std::vector<uint8_t> visible((size_t) n_tokens * kv_cells, 0);
    std::vector<int32_t> order(kv_cells);
    for (int i = 0; i < kv_cells; ++i) {
        order[i] = i;
    }
    std::mt19937 gen(0x5A17u ^ (uint32_t) head);
    for (int j = 0; j < n_tokens; ++j) {
        std::shuffle(order.begin(), order.end(), gen);
        for (int i = 0; i < n_kv_max; ++i) {
            visible[(size_t) j*kv_cells + order[i]] = 1;
        }
    }
    for (int j = 0; j < n_tokens; ++j) {
        for (int i = 0; i < kv_cells; ++i) {
            mask[(size_t) j*kv_cells + i] = visible[(size_t) j*kv_cells + i] ? ggml_fp32_to_fp16(0.0f)
                                                                              : ggml_fp32_to_fp16(-INFINITY);
        }
    }

    // Find a cell visible to a later token of a tile but masked to an earlier token of the same
    // 8-token tile, where that earlier token sees the cell's pair partner (so the key pair is mixed).
    int leak_cell = -1, masked_row = -1;
    const int last = n_tokens - 1;
    for (int r = last - 7; r < last && leak_cell < 0; ++r) {
        for (int cell = 0; cell < kv_cells; ++cell) {
            const int other = cell ^ 1;
            if (visible[(size_t) last*kv_cells + cell] &&
                !visible[(size_t) r*kv_cells + cell] &&
                visible[(size_t) r*kv_cells + other]) {
                leak_cell = cell;
                masked_row = r;
                break;
            }
        }
    }
    if (leak_cell < 0) {
        fprintf(stderr, "FAIL: sparse case could not construct a mixed key pair\n");
        return 1;
    }

    // Flip only the sign of V at leak_cell (positive vs negative magnitude); the value is masked to
    // masked_row, so that row must be bit-identical across the two runs.
    std::vector<ggml_fp16_t> v_a = v, v_b = v;
    for (size_t e = 0; e < per_cell; ++e) {
        const float mag = std::fabs(ggml_fp16_to_fp32(v[(size_t) leak_cell*per_cell + e])) + 0.01f;
        v_a[(size_t) leak_cell*per_cell + e] = ggml_fp32_to_fp16(mag);
        v_b[(size_t) leak_cell*per_cell + e] = ggml_fp32_to_fp16(-mag);
    }

    std::vector<float> out_a, out_a2, out_b;
    if (!compute_fa(backend, c, q, k, v_a, mask, out_a, supported, n_kv_max)) {
        return 1;
    }
    if (!supported) {
        printf("SKIP: sparse FLASH_ATTN_EXT unsupported on this backend (head=%d n_tokens=%d)\n", head, n_tokens);
        return 0;
    }
    if (!compute_fa(backend, c, q, k, v_a, mask, out_a2, supported, n_kv_max) ||
        !compute_fa(backend, c, q, k, v_b, mask, out_b, supported, n_kv_max)) {
        return 1;
    }
    if (std::memcmp(out_a.data(), out_a2.data(), out_a.size()*sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: sparse FLASH_ATTN_EXT repeat is not bit-identical\n");
        return 1;
    }

    const size_t n_row = (size_t) head*n_head;
    const size_t off = (size_t) masked_row*n_row;
    int fail = 0;
    uint32_t max_diff_bits = 0;
    for (size_t e = 0; e < n_row; ++e) {
        uint32_t ba, bb;
        std::memcpy(&ba, &out_a[off + e], sizeof(ba));
        std::memcpy(&bb, &out_b[off + e], sizeof(bb));
        if (ba != bb) {
            fail = 1;
            const uint32_t d = ba > bb ? ba - bb : bb - ba;
            if (d > max_diff_bits) max_diff_bits = d;
        }
    }
    if (fail) {
        fprintf(stderr, "FAIL: sparse head=%d row=%d changed when only a masked cell's V sign flipped"
                " (leak_cell=%d, bit delta %u)\n", head, masked_row, leak_cell, max_diff_bits);
        return 1;
    }
    printf("OK: sparse head=%d row=%d bit-identical when masked cell V sign flipped (cell=%d)\n",
           head, masked_row, leak_cell);
    return 0;
}

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            dev = d;
            break;
        }
    }
    if (dev == nullptr) {
        printf("SKIP: no GPU/IGPU backend available\n");
        return 0;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        fprintf(stderr, "FAIL: could not init backend %s\n", ggml_backend_dev_name(dev));
        return 1;
    }
    printf("backend: %s\n", ggml_backend_dev_name(dev));

    const int heads[] = { 256, 128 };
    const int widths[] = { 10, 16, 32 };
    int fail = 0;
    bool any_supported = false;
    for (int h : heads) {
        for (int nt : widths) {
            const fa_case c = { h, 24, 4, nt, 256 };
            bool supported = false;
            const int r = run_case(backend, c, supported);
            if (supported) any_supported = true;
            if (r != 0) fail = 1;
        }
    }
    for (int h : heads) {
        bool supported = false;
        const int r = run_underflow_case(backend, h, supported);
        if (supported) any_supported = true;
        if (r != 0) fail = 1;
    }
    {
        bool supported = false;
        const int r = run_sparse_case(backend, supported);
        if (supported) any_supported = true;
        if (r != 0) fail = 1;
    }
    ggml_backend_free(backend);
    if (!any_supported) {
        printf("SKIP: FLASH_ATTN_EXT unsupported for every tested shape\n");
        return 0;
    }
    if (fail) {
        fprintf(stderr, "FAIL: FLASH_ATTN_EXT causal row independence failed\n");
        return 1;
    }
    printf("PASS: FLASH_ATTN_EXT causal row independence\n");
    return 0;
}

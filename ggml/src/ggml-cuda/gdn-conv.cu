#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "gdn-conv.cuh"
#include "unary.cuh"
#include "mmvq.cuh"
#include "ggml-cuda-gdn-arms.cuh"   // ggml_cuda_ssm_prescan_match_at (the pre-scan owns the node we step aside for)
#include <cstdlib>
#include <algorithm>
#include <mutex>
#include <set>
#include <utility>
#include "common-rdna-host.cuh"
#include "graph.cuh"               // ggml_cuda_stream_context (concurrent_events)

// The direct kernel is bit-identical to the CONCAT+SSM_CONV+SILU reference: same 4-tap reduction
// order, same silu, and `gdn_concat_tail` still materializes the snapshot tail.
//
// The conv state may be a VIEW of the recurrent cache row that the snapshot CPY writes back (upstream #28841's in-place
// read, llama_memory_recurrent_context::get_rs_in_place): then the folded kernel is the only correct reader, because it
// reads this channel's three taps before it writes them -- see gdn_conv_snap_safe / gdn_conv_check.
//
// It was gated to single-device graphs from 2026-09-23 (r13) because under a multi-device tensor split
// it produced a different greedy continuation on 3x R9700 (27B/35B), while the raw ops and the
// upstream SSM_CONV+SILU fusion agreed byte for byte.  That divergence was never root-caused and
// **no longer reproduces** on the r186 tree: the post-prefill logits are bit-identical with the
// fusion on and off at P=4096 on 1/2/3 devices, `-sm tensor` and `-sm layer`, dense (27B) and MoE
// (35B-A3B, including the `-ncmoe` server shape), and so is greedy text; the prefill-logit gate
// reads KLD 0.000000 / same-top-p 99.990 % for the fused arm against the unfused one on 3 GPU
// `-sm tensor`.  The likely fix is the r183 rework of exactly the suspect area (the snapshot write
// moved into the conv kernel and the conv-state gather was deferred into it), but that is unproven.
// Relative throughput of the fused arm on 3 GPU `-sm tensor`: 27B IQ3_S tg128 +5.7 % / pp2048
// +1.1 %, 35B-A3B Q4_K_M tg128 +3.0 % (prefill flat).
//
// So the device gate is gone and the fusion runs on every split.  GGML_CUDA_DISABLE_CONV_FUSION=1 is
// the off switch and the A/B arm; the old GGML_CUDA_CONV_FUSION_MULTI force-on knob is retired (it
// only ever countermanded the gate, and forcing it on is now the default).
static bool gdn_conv_enabled() {
    // Cache the switch: this runs once per conv launch, and getenv() is expensive on Windows.
    static const bool disabled = getenv("GGML_CUDA_DISABLE_CONV_FUSION") != nullptr;
    return !disabled;
}

// tail-only materialization of the concat: columns [tail_from, T+3) of every channel row
    const int ncols = T + 3 - tail_from;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) C * ncols) return;
    const int c = (int) (idx / ncols), j = tail_from + (int) (idx % ncols);
    float * dst[ggml_cuda_gdn_conv_match::SNAP_MAX];
    int     col[ggml_cuda_gdn_conv_match::SNAP_MAX];
    int     n;
    // the rs_replay tail store (ggml_cuda_gdn_conv_match::tail_*), window form only
struct gdn_conv_norm_args {
    float * dst0 = nullptr;   // q: [128, nk, T] contiguous
    float * dst1 = nullptr;   // k
    int     nk = 0;
    float   eps = 0.0f;
    float   scale_out = 0.0f;
};

// state_t: the state is read as the [C, 3] window it is the transpose of (element (c, j) at j*C + c), not as [3, C]
// from_row: the window is read from the cache row itself (the replay-row form): element (c, j) at row_cols[j]*row_cs + c of the
// row state_ids[0], the same float the history gather and the window gather would have copied there
        const float * __restrict__ w, float * __restrict__ y, const int C, const int T, const gdn_conv_snap_args snap,
template <int TT>
static __global__ void __launch_bounds__(256) gdn_conv_norm_wave_kernel(const float * state, const float * __restrict__ x,
        const float * __restrict__ w, float * __restrict__ y, float * __restrict__ dq, float * __restrict__ dk, const int C,
        const int T, const gdn_conv_snap_args snap, const int nk, const int ncols, const float eps, const float scale_out,
        const int64_t xs) {
    static_assert(WARP_SIZE == 32, "the wave form maps a 128-channel group onto one 32-lane wave");
    const int lane = threadIdx.x % WARP_SIZE;
    const int grp  = blockIdx.x * (256 / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    if (grp * 128 >= C) return;   // a whole wave
    const int  t0 = blockIdx.y * TT;
    const int  cb = grp * 128 + lane;
    const bool qk = grp < 2 * nk;   // wave-uniform
    float * const dst = grp < nk ? dq : dk;
    const int     h   = grp < nk ? grp : grp - nk;
    float sr[4][3];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int j = 0; j < 3; ++j) sr[g][j] = t0 < 3 ? state[(cb + 32*g) * 3 + j] : 0.0f;
    }
    if (blockIdx.y == 0) {
        for (int s = 0; s < snap.n; ++s) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int c = cb + 32*g;
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int jp = snap.col[s] + j;
                    snap.dst[s][c * 3 + j] = (jp < 3) ? sr[g][jp] : x[(size_t) (jp - 3) * xs + c];
                }
            }
        }
    }
    float wr[4][4], xw[4][4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int c = cb + 32*g;
#pragma unroll
        for (int j = 0; j < 4; ++j) wr[g][j] = w[c * 4 + j];
#pragma unroll
        for (int k = 0; k < 4; ++k) { const int jp = t0 + k; xw[g][k] = (jp < 3) ? sr[g][jp] : x[(size_t) (jp - 3) * xs + c]; }
    }
    const float b = 0.0f;
    const int tend = min(T, t0 + TT);
    for (int t = t0; t < tend; ++t) {
        float yv[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float sumf = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) sumf += xw[g][j] * wr[g][j];
            sumf += b;
            yv[g] = ggml_cuda_op_silu_single(sumf);
        }
        if (qk) {
#pragma clang fp contract(off)
            float s[8];
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                float tmp = 0.0f;
                if (g < 4) {
                    tmp += yv[g] * yv[g];
                    tmp = warp_reduce_sum(tmp);
                }
                s[g] = tmp;
            }
            const float sum   = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
            const float mean  = sum / ncols;
            const float scale = rsqrtf(mean + eps);
#pragma unroll
            for (int g = 0; g < 4; ++g) dst[((size_t) t * nk + h) * 128 + lane + 32*g] = scale_out * (scale * yv[g]);
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) y[(size_t) t * C + cb + 32*g] = yv[g];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int c = cb + 32*g;
            xw[g][0] = xw[g][1]; xw[g][1] = xw[g][2]; xw[g][2] = xw[g][3];
            const int jp = t + 4; xw[g][3] = (jp < 3) ? sr[g][jp] : ((jp - 3) < T ? x[(size_t) (jp - 3) * xs + c] : 0.0f);
        }
    }
}

// whether ggml_cuda_gdn_conv_direct takes the wave form for a conv with the norm pair folded in: prefill (T > 16), whole
// 128-channel groups, x read with its row stride, RDNA (wave32).  GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0: off (the direct
// kernel; the A/B and bisect arm).
static bool gdn_conv_norm_wave_ok(const ggml_cuda_gdn_conv_match & m) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE"); return e == nullptr || atoi(e) != 0; }();
    return on && m.T > 16 && m.C % 128 == 0 && m.xs >= m.C &&
           GGML_CUDA_CC_IS_RDNA(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

// GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE_CENSUS=1: one INFO line (so `-lv 4`) per shape the wave form takes -- C, T and whether
// x was read as a row view -- because a decision this shape-dependent needs an oracle; nothing is printed without it.
static void gdn_conv_wave_census(const ggml_cuda_gdn_conv_match & m) {
    static const bool census = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE_CENSUS"); return e != nullptr && atoi(e) != 0; }();
    if (!census) {
        return;
    }
    static std::mutex mu;
    static std::set<std::pair<std::pair<int64_t, int64_t>, bool>> seen;
    std::lock_guard<std::mutex> lock(mu);
    if (seen.insert({ { m.C, m.T }, m.xs != m.C }).second) {
        GGML_LOG_INFO("GDN_CONV_NORM_WAVE taken C=%lld T=%lld x=%s\n", (long long) m.C, (long long) m.T,
                      m.xs != m.C ? "row view" : "contiguous");
    }
}

static void gdn_conv_norm_wave(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_match & m, const gdn_conv_norm_args & na) {
    constexpr int TT = 64;
    gdn_conv_snap_args snap{};
    if (m.snap) {
        snap.n = m.n_snap;
        for (int a = 0; a < m.n_snap; ++a) { snap.dst[a] = (float *) m.snap_dst[a]->data; snap.col[a] = m.snap_col[a]; }
    }
    const int groups = (int) (m.C / 128);
    const dim3 grid((unsigned) ((groups + 7) / 8), (unsigned) ((m.T + TT - 1) / TT));
    gdn_conv_norm_wave_kernel<TT><<<grid, 256, 0, ctx.stream()>>>((const float *) m.state->data, (const float *) m.x->data,
        (const float *) m.w->data, (float *) m.conv_out->data, na.dst0, na.dst1, (int) m.C, (int) m.T, snap, na.nk, 128, na.eps,
        na.scale_out, m.xs);
    CUDA_CHECK(cudaGetLastError());
    gdn_conv_wave_census(m);
}

// byte span of a (possibly strided) tensor
static void gdn_conv_span(const ggml_tensor * t, uintptr_t & lo, uintptr_t & hi) {
    lo = (uintptr_t) t->data;
    hi = lo + last + ggml_type_size(t->type);
}

static bool gdn_conv_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) return false;
    uintptr_t alo, ahi, blo, bhi;
    gdn_conv_span(a, alo, ahi); gdn_conv_span(b, blo, bhi);
    return alo < bhi && blo < ahi;
}

static bool gdn_conv_noop(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_NONE;
}

// A destination that IS the state row is the ONE overlap the fold must take, not refuse: that is the in-place
// recurrent-state read (upstream #28841, llama_memory_recurrent_context::get_rs_in_place), where the conv state is a view
// of the cache row the store writes back.  The kernel reads this channel's three taps into registers BEFORE it writes
// them (`sr[3]` at the top of gdn_conv_direct_kernel, and the `may be the write-back to that row` comment above it), so
// the read is ordered ahead of the write inside one thread -- the same order the CPY it replaces would give.  Refusing
// here is what does NOT work: it leaves the CONCAT fold in place with the snapshot CPY still in the graph, so the store
// lands between the read and the conv and the conv then reads the state the store has ALREADY replaced.
// The extent is compared too, so a destination that merely starts at the state row (a shorter or longer window) is still
// refused.
//
// `live` (see gdn_conv_check): a tensor's `data` is only meaningful once the allocator has assigned it, and before that
// every tensor of a Meta (tensor-split) buffer carries ONE shared sentinel pointer, so a pointer comparison there says
// "every pair overlaps".  The pre-allocation pass must therefore not use any pointer-based rule.
static bool gdn_conv_dst_is_state(const ggml_tensor * dst, const ggml_tensor * state) {
    return dst != nullptr && state != nullptr && dst->data == state->data &&
           ggml_nbytes(dst) == ggml_nbytes(state) && ggml_is_contiguous(dst) && ggml_is_contiguous(state);
}

// The fold moves the snapshot writes from the CPY nodes to the SSM_CONV node and reads state / x there.  It is taken only
// when nothing in between can see the difference: no other node writes over state / x or touches a snapshot destination,
// and the destinations do not overlap state / x or each other (the one exception is gdn_conv_dst_is_state).
// GGML_CUDA_DISABLE_GDN_CONV_SNAP=1: off.
//
// `live` = the data pointers are the allocator's (compute time).  Without them the overlap rules below are not merely
// inconclusive, they are WRONG (see gdn_conv_dst_is_state): under -sm tensor every tensor of the Meta buffer shares one
// sentinel pointer, so `overlap(dst, x)` reads true and this returned false for every graph -- and the graph_optimize
// pass then took the `!m.snap` rule at the end of gdn_conv_check and declined the whole match, which is why the fold had
// no alloc deps and could overwrite the input it was still reading (issue #407).
static bool gdn_conv_snap_safe(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m, bool live) {
    static const bool disabled = [] { const char * e = getenv("GGML_CUDA_DISABLE_GDN_CONV_SNAP"); return e != nullptr && atoi(e) != 0; }();
    if (disabled) return false;
    for (int a = 0; a < m.n_snap; ++a) {
        // a skipped CPY also consumes the node after it (try_fuse returns the count of EXTRA nodes): that one must be a no-op
        const int nx = m.snap_idx[a] + 1;
        if (nx >= m.conv_idx || !gdn_conv_noop(cgraph->nodes[nx])) return false;
        if (live) {
            if ((!gdn_conv_dst_is_state(m.snap_dst[a], m.state) && gdn_conv_overlap(m.snap_dst[a], m.state)) ||
                    gdn_conv_overlap(m.snap_dst[a], m.x)) return false;
            for (int b = a + 1; b < m.n_snap; ++b) if (gdn_conv_overlap(m.snap_dst[a], m.snap_dst[b])) return false;
        }
    }
    for (int n = m.concat_idx + 1; n < m.conv_idx; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        bool mine = false;
        for (int a = 0; a < m.n_snap; ++a) if (m.snap_idx[a] == n) mine = true;
        if (mine || gdn_conv_noop(t)) continue;
        if (!live) continue;
        if (gdn_conv_overlap(t, m.state) || gdn_conv_overlap(t, m.x)) return false;
        for (int a = 0; a < m.n_snap; ++a) {
            if (gdn_conv_overlap(t, m.snap_dst[a])) return false;
            for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) if (gdn_conv_overlap(t->src[s], m.snap_dst[a])) return false;
        }
    }
    return true;
}

// `live` = the graph's data pointers are real (compute time), not the allocator's next job: only then may a pointer
// comparison decide anything (gdn_conv_dst_is_state, gdn_conv_snap_safe).  The graph_optimize pass calls this with
// live=false, and the matcher must then be a SUPERSET of the compute-time ones -- its alloc deps have to cover every case
// they take, or a fusion runs on memory the allocator was free to reuse (issue #407).
static bool gdn_conv_check(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_match & m, bool live) {
    if (!gdn_conv_enabled() || i < 0 || i + 2 >= cgraph->n_nodes) return false;
    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || cc->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cc, 0) != 0) return false;
    const ggml_tensor * st = cc->src[0]; const ggml_tensor * tr = cc->src[1];
    if (!st || !tr || st->type != GGML_TYPE_F32 || tr->type != GGML_TYPE_F32) return false;
    if (tr->op != GGML_OP_TRANSPOSE || !tr->view_src) return false;
    // x is the transposed tensor: a whole [C, T] tensor, or a row view at offset 0 of a wider projection (a merged
    // qkv + z GEMV, whose rows are qkv then z: Qwen4-35B-A3B).  The kernels read x with its row stride.
    const int64_t C = x->ne[0], T = x->ne[1];
    if (st->ne[0] != 3 || st->ne[1] != C || st->ne[2] != 1 || st->ne[3] != 1 || !ggml_is_contiguous(st)) return false;
    if (tr->ne[0] != T || tr->ne[1] != C || tr->view_offs != 0) return false;
    if (cc->ne[0] != T + 3 || cc->ne[1] != C || cc->ne[2] != 1 || cc->ne[3] != 1 || !ggml_is_contiguous(cc)) return false;
    int n_snap = 0; bool snap_ok = true;
    // On RDNA4 and RDNA3_0 the 1..255-token batches (decode and the speculative verify step) take the fused path too; otherwise
    // their CONCAT is a generic non-contiguous copy per layer (decode: the ssm_conv_in epilogue, which steps aside for this path).
    // Same kernels, bit-identical.  GGML_CUDA_FUSE_GDN_CONV_VERIFY=0 turns it off.
    static const bool conv_verify = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_CONV_VERIFY"); return e == nullptr || atoi(e) != 0; }();
    const int  cc_verify = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool verify_ok = conv_verify && T >= 1 && (GGML_CUDA_CC_IS_RDNA4(cc_verify) || GGML_CUDA_CC_IS_RDNA3_0(cc_verify));
    if ((T < 256 && !verify_ok) || C % 256 != 0) return false;
    // The node after the CONCAT is its tail VIEW (the snapshot and plain forms), or the SSM_CONV itself: the rs_replay form
    // (build_conv_state_replay) builds the window as CONT(TRANSPOSE(GET_ROWS(history, rep_cols))), a contiguous [3, C] state,
    // and stores its committed columns from the window and x directly, so nothing else reads the CONCAT.
    // GGML_CUDA_GDN_CONV_REPLAY=0: the replay form keeps the unfused chain.
    int64_t tail_from = T + 3; int conv = -1;
    for (int n = i + 1; n < cgraph->n_nodes && n < i + 64; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        if (t->op == GGML_OP_SSM_CONV && t->src[0] == cc) { conv = n; break; }
        bool reads = false;
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) if (t->src[s] == cc || t->src[s]->view_src == cc) reads = true;
        if (!reads) continue;
        if (t->op == GGML_OP_VIEW) {
            // the rollback store of build_conv_state_store (upstream #31660): one 4-D view of Kw overlapping 3-column windows
            // of the concat, one element apart, read by a SET_ROWS below -- its columns join the materialized tail
            if (t->ne[0] == 3 && t->ne[2] == C && t->ne[3] == 1 && t->nb[1] == sizeof(float) && t->nb[2] == cc->nb[1] &&
                    t->view_offs % sizeof(float) == 0) {
                const int64_t col = (int64_t) (t->view_offs / sizeof(float));
                if (col < 0 || col + t->ne[1] + 2 > T + 3) return false;
                tail_from = std::min(tail_from, col); continue;
            }
            if (t->ne[0] != 3 || t->ne[1] != C || t->nb[1] != cc->nb[1] || t->view_offs % sizeof(float)) return false;
            const int64_t col = (int64_t) (t->view_offs / sizeof(float)); if (col < 0 || col + 3 > T + 3) return false;
            tail_from = std::min(tail_from, col); continue;
        }
        if (t->op == GGML_OP_CONT && t->src[0]->op == GGML_OP_VIEW && t->src[0]->view_src == cc) { snap_ok = false; continue; }
        // the SET_ROWS of that store (src[0] the window view above, src[1] the slot order, src[2] the cache slots) reads the
        // materialized tail; the direct kernel does not take its writes (no snapshot fold, so no deferred state gather either)
        if (t->op == GGML_OP_SET_ROWS && t->src[0]->op == GGML_OP_VIEW && t->src[0]->view_src == cc &&
                t->src[1] && t->src[1]->view_src != cc && t->src[1] != cc && t->src[2] && t->src[2] != cc && t->src[2]->view_src != cc) {
            snap_ok = false; continue;
        }
        // the shared build_conv_state (qwen35moe/qwen35/qwen3next) writes the snapshot with a raw
        // view of the concat, while qwen4exp wraps it in a cont.  Accept the snapshot cpy when its
        // source is a 3-column view of the concat (already accounted for by tail_from above); reject
        // any other cpy that reads cc.
        if (t->op == GGML_OP_CPY) {
            const ggml_tensor * s0 = t->src[0];
            if (s0 == nullptr || s0->op != GGML_OP_VIEW || s0->view_src != cc ||
                    s0->ne[0] != 3 || s0->ne[1] != C || s0->ne[2] != 1) return false;
            const ggml_tensor * d = t->src[1];
            if (n_snap < ggml_cuda_gdn_conv_match::SNAP_MAX && d && d->type == GGML_TYPE_F32 && ggml_is_contiguous(d) &&
                    ggml_nelements(d) == 3 * C && s0->nb[1] == cc->nb[1] && s0->view_offs % sizeof(float) == 0) {
                m.snap_idx[n_snap] = n; m.snap_col[n_snap] = (int) (s0->view_offs / sizeof(float)); m.snap_dst[n_snap] = t->src[1]; ++n_snap;
            } else {
                snap_ok = false;
            }
            continue;
        }
        return false;
    }
    if (conv < 0) return false;
    const ggml_tensor * cv = cgraph->nodes[conv];
    const ggml_tensor * w = cv->src[1];
    if (cv->type != GGML_TYPE_F32 || !w || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != C || !ggml_is_contiguous(w)) return false;
    if (cv->ne[0] != C || cv->ne[1] != T || cv->ne[2] != 1 || !ggml_is_contiguous(cv)) return false;
    if (conv + 1 >= cgraph->n_nodes) return false;
    const ggml_tensor * su = cgraph->nodes[conv + 1];
    if (su->op != GGML_OP_UNARY || ggml_get_unary_op(su) != GGML_UNARY_OP_SILU || su->src[0] != cv || su->type != GGML_TYPE_F32 || !ggml_is_contiguous(su)) return false;
    for (int n = conv + 2; n < cgraph->n_nodes; ++n) { const ggml_tensor * t = cgraph->nodes[n];
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) if (t->src[s] == cv || t->src[s]->view_src == cv) return false; }
    m.C = C; m.T = T; m.tail_from = tail_from; m.silu = true;
    m.n_snap = n_snap;
    m.snap = snap_ok && n_snap > 0 && gdn_conv_snap_safe(cgraph, m, live);
    // The kernel tiles the tokens TT at a time and a tile reads the last three x columns of the tile before it, so its
    // output must not share memory with x (or the state): the alloc deps keep them apart (ggml-cuda.cu registers x and
    // state until this SILU node), and this is the compute-time check that they really did.  It is free when they did,
    // and when they did not the fold declines and the plain CONCAT / CPY / SSM_CONV / SILU chain runs -- the same
    // numbers, one launch more (issue #407).
        static const bool dbg = getenv("GGML_CUDA_CONV_DEBUG") != nullptr;
        if (dbg) GGML_LOG_INFO("GDN_CONV_DECLINE %s overlaps its input (conv_out %p x %p state %p)\n", m.conv_out->name,
                m.conv_out->data, x->data, st->data);
        return false;
    // the CONCAT fold reads state / x at the SSM_CONV node instead of materializing the state columns, so a state the
    // store writes back to that row is only readable from inside the folded kernel: with the fold off (the diagnostic
    // arm, or a destination the fold refuses) the store would run first and the conv would read the row it has already
    // replaced.  Decline the whole match there -- the chain materializes the CONCAT before the store, which is the order
    // upstream's build_rs contract asks for (`expand every reader of the returned tensor before the store into s`).
    if (!m.snap && live) {
        for (int a = 0; a < n_snap; ++a) {
            if (gdn_conv_dst_is_state(m.snap_dst[a], m.state)) return false;
        }
    }
    return true;
}

static bool gdn_conv_decode_ok(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m);

bool ggml_cuda_gdn_conv_match_at_concat(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_match & m) {
    return gdn_conv_check(cgraph, i, m, true) && gdn_conv_decode_ok(cgraph, m);
}

// The structural match alone (graph_optimize, before allocation: no data pointers yet).  A superset of match_at_concat, so
// its alloc deps cover every case the compute-time matchers take.
bool ggml_cuda_gdn_conv_pattern_at_concat(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_match & m) { return gdn_conv_check(cgraph, i, m, false); }

bool ggml_cuda_gdn_conv_match_at_conv(const ggml_cgraph * cgraph, int j, ggml_cuda_gdn_conv_match & m) {
    if (!gdn_conv_enabled() || j < 1 || cgraph->nodes[j]->op != GGML_OP_SSM_CONV) return false;
    const ggml_tensor * cc = cgraph->nodes[j]->src[0];
    for (int i = j - 1; i >= 0 && i >= j - 64; --i) if (cgraph->nodes[i] == cc) return gdn_conv_check(cgraph, i, m, true) && m.conv_idx == j && gdn_conv_decode_ok(cgraph, m);
    return false;
}

void ggml_cuda_gdn_conv_write_tail(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_match & m) {
    {
        const ggml_tensor * root = m.state;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        GGML_ASSERT(std::find(ctx.gdn_deferred_gathers.begin(), ctx.gdn_deferred_gathers.end(), root) == ctx.gdn_deferred_gathers.end() &&
                    "a deferred conv-state gather must take the snapshot-fold path");
    }
    const int ncols = (int) (m.T + 3 - m.tail_from);
    if (ncols <= 0) return;
    const int64_t n = m.C * ncols;
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_gdn_conv_direct(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_match & m, const gdn_conv_norm_args * norm) {
    // the wave form of the fused conv + norm pair (prefill): every caller hands the matcher's args over here, so the form is
    // taken in this one place, whichever graph shape matched
    if (norm != nullptr && gdn_conv_norm_wave_ok(m)) {
        // A deferred conv-state gather (ggml_cuda_gdn_conv_gather_deferrable) leaves m.state holding a dead GET_ROWS output
        // and the cache row to be read through the gather's row id, at T <= 16 only -- which is what gdn_conv_norm_wave_ok's
        // T > 16 keeps off this path.  Assert that invariant rather than rely on it: the direct path below asserts the same
        // one the other way round.
        const ggml_tensor * root = m.state;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        GGML_ASSERT(std::find(ctx.gdn_deferred_gathers.begin(), ctx.gdn_deferred_gathers.end(), root) == ctx.gdn_deferred_gathers.end() &&
                    "a deferred conv-state gather must not take the prefill wave form");
        gdn_conv_norm_wave(ctx, m, *norm);
        return;
    }
    static bool dbg = getenv("GGML_CUDA_CONV_DEBUG") != nullptr;
    if (dbg) { fprintf(stderr, "GDN_CONV_DIRECT C=%lld T=%lld tail_from=%lld silu=%d snap=%d n_snap=%d\n", (long long) m.C, (long long) m.T, (long long) m.tail_from, (int) m.silu, (int) m.snap, m.n_snap); dbg = false; }
    constexpr int TT = 128;
    dim3 grid((unsigned) (m.C / 256), (unsigned) ((m.T + TT - 1) / TT));
    gdn_conv_snap_args snap{};
    if (m.snap) {
        snap.n = m.n_snap;
        for (int a = 0; a < m.n_snap; ++a) { snap.dst[a] = (float *) m.snap_dst[a]->data; snap.col[a] = m.snap_col[a]; }
    }
    // the state's GET_ROWS was deferred by the graph loop (ggml_cuda_gdn_conv_gather_deferrable): read the cache row
    const int32_t * state_ids = nullptr;
    int64_t         state_row = 0;
        const ggml_tensor * root = m.state;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        if (std::find(ctx.gdn_deferred_gathers.begin(), ctx.gdn_deferred_gathers.end(), root) != ctx.gdn_deferred_gathers.end()) {
            GGML_ASSERT(m.snap && m.T <= 16 && m.state->data == root->data);
            state     = (const float *) root->src[0]->data;
            state_ids = (const int32_t *) root->src[1]->data;
            state_row = root->src[0]->nb[1] / sizeof(float);
        }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================================
// WIP NemoChonk prefill campaign (STEP 6 bit 12 = LLAMA_NEMOCHONK_STEP6 & 4096): fuse the NemoChonk
// GDN prefill conv (+silu) with the front chain that follows it in the graph
//   RMS_NORM(part q) -> SCALE -> PAD, RMS_NORM(part k) -> SCALE, PAD(value), PAD(gate)
// into ONE launch per kernel (q+k rows, v rows) that reads x (q|k|v) once, l2-norms the q/k 128-wide
// head rows and gate-pads, writing q/k/v/g outputs directly, and never materialises or re-reads the
// 67.6 KB/token F32 conv+silu output `mixed`.  The conv arithmetic is the direct conv's (same taps,
// order, silu; same state snapshot writes), and the front's is nc_gdn_front_kernel's (same per-warp
// butterfly, same 4-warp sum order (s0+s2)+(s1+s3), same mean / rsqrtf / scale expressions, same
// zero pads).  Default off.
// ============================================================================================
static bool nmx_step6_conv_front_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_GDN_CONV_FRONT_FUSE");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}
static bool nmx_step6_conv_front_census() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_STEP6_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    return on;
}

struct nc_gdn_conv_front_match {
    int idx[7];
    int last_idx;
    const ggml_tensor * q;
    const ggml_tensor * k;
    const ggml_tensor * v;
    const ggml_tensor * g;
    const ggml_tensor * g_root;
    ggml_tensor * q_out;
    ggml_tensor * k_out;
    ggml_tensor * v_out;
    ggml_tensor * g_out;
    float eps_q, sq, eps_k, sk;
    int64_t d, nh, r, nv, nt;
};

// Structure only (no data pointers): the conv match's SILU output is consumed solely by the NemoChonk front
// chain that follows it (only view/noop nodes between), and that chain has the exact part/pad geometry.
static bool nc_gdn_conv_front_struct(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & gm, nc_gdn_conv_front_match & f) {
    if (!gm.silu || !gm.snap || gm.n_snap < 1 || gm.from_win || gm.row_cache != nullptr || gm.tail_n != 0) return false;
    if (gm.T <= 16 || gm.T > 65535 || gm.C % 256 != 0) return false;
    const int conv_idx = gm.conv_idx;
    if (conv_idx < 0 || conv_idx + 1 >= cgraph->n_nodes || cgraph->nodes[conv_idx + 1] != gm.conv_out) return false;
    const ggml_op want[7] = { GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_PAD, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_PAD, GGML_OP_PAD };
    int idx[7];
    int n = 0;
    for (int j = conv_idx + 2; j < cgraph->n_nodes && n < 7; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) continue;
        if (t->op != want[n]) return false;
        idx[n++] = j;
    }
    if (n < 7) return false;
    const ggml_tensor * rq = cgraph->nodes[idx[0]];
    const ggml_tensor * sq = cgraph->nodes[idx[1]];
    ggml_tensor *       pq = cgraph->nodes[idx[2]];
    const ggml_tensor * rk = cgraph->nodes[idx[3]];
    ggml_tensor *       sk = cgraph->nodes[idx[4]];
    ggml_tensor *       pv = cgraph->nodes[idx[5]];
    ggml_tensor *       pg = cgraph->nodes[idx[6]];
    const ggml_tensor * q = rq->src[0];
    const ggml_tensor * k = rk->src[0];
    const ggml_tensor * v = pv->src[0];
    const ggml_tensor * g = pg->src[0];
    const auto f32c = [](const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); };
    const auto pads = [](const ggml_tensor * p, int lp0, int rp0, int lp1, int rp1, int lp2, int rp2) {
        const int32_t * o = (const int32_t *) p->op_params;
        return o[0] == lp0 && o[1] == rp0 && o[2] == lp1 && o[3] == rp1 && o[4] == lp2 && o[5] == rp2 && o[6] == 0 && o[7] == 0 && o[8] == 0;
    };
    const auto is_conv_view = [&](const ggml_tensor * t) {
        return t != nullptr && t->op == GGML_OP_VIEW && t->view_src == gm.conv_out && t->type == GGML_TYPE_F32 &&
               t->nb[0] == sizeof(float) && t->nb[3] == (size_t) gm.C * sizeof(float);
    };
    if (!is_conv_view(q) || !is_conv_view(k) || !is_conv_view(v)) return false;
    if (g == nullptr || g->type != GGML_TYPE_F32 || !ggml_is_contiguous(g)) return false;
    const int64_t d  = q->ne[0];
    const int64_t nh = q->ne[1];
    const int64_t r  = k->ne[2];
    const int64_t nt = q->ne[3];
    const int64_t nv = v->ne[0];
    if (d != 128 || nh < 1 || r < 1 || nt != gm.T || nv != 64) return false;
    if (q->ne[2] != 1 || k->ne[0] != d || k->ne[1] != nh || k->ne[3] != nt ||
            v->ne[1] != nh || v->ne[2] != r || v->ne[3] != nt) return false;
    if (q->view_offs != 0 || q->nb[1] != (size_t) d * sizeof(float) || q->nb[2] != (size_t) d * nh * sizeof(float)) return false;
    if (k->view_offs != (size_t) nh * d * sizeof(float) || k->nb[1] != (size_t) d * sizeof(float) ||
            k->nb[2] != (size_t) d * nh * sizeof(float)) return false;
    if (v->view_offs != (size_t) nh * d * (1 + r) * sizeof(float) || v->nb[1] != (size_t) nv * sizeof(float) ||
            v->nb[2] != (size_t) nv * nh * sizeof(float)) return false;
    if (gm.C != nh * d + r * nh * d + r * nh * nv) return false;
    if (!f32c(rq) || !f32c(rk) || !f32c(sq) || rq->src[0] != q || rk->src[0] != k) return false;
    if (sq->src[0] != rq || sk->src[0] != rk) return false;
    if (ggml_get_op_params_f32(sq, 1) != 0.0f || ggml_get_op_params_f32(sk, 1) != 0.0f) return false;
    if (!f32c(pq) || pq->src[0] != sq || pq->ne[0] != d || pq->ne[1] != nh || pq->ne[2] != r || pq->ne[3] != nt ||
            !pads(pq, 0, 0, 0, 0, (int) r - 1, 0)) return false;
    if (!f32c(sk) || sk->ne[0] != d || sk->ne[1] != nh || sk->ne[2] != r || sk->ne[3] != nt) return false;
    if (!f32c(pv) || pv->src[0] != v || pv->ne[0] != d || pv->ne[1] != nh || pv->ne[2] != r || pv->ne[3] != nt ||
            !pads(pv, 0, (int) (d - nv), 0, 0, 0, 0)) return false;
    if (!f32c(pg) || pg->src[0] != g || pg->ne[0] != nh || pg->ne[1] != r || pg->ne[2] != nt || ggml_nelements(pg) != nh * r * nt ||
            !pads(pg, 0, 0, 0, (int) r - 1, 0, 0)) return false;
    if (g->ne[0] != nh || g->ne[1] != 1 || g->ne[2] != nt || ggml_nelements(g) != nh * nt) return false;
    const int outs[4] = { idx[2], idx[4], idx[5], idx[6] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 7, want, outs, 4)) return false;
    // the conv + silu output must have no consumer outside the consumed range
    const int last = idx[6];
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        if (j >= conv_idx && j <= last) continue;
        const ggml_tensor * t = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
            const ggml_tensor * rt = t->src[s];
            while (rt->view_src != nullptr) rt = rt->view_src;
            if (rt == gm.conv_out) return false;
        }
    }
    // the gate input is ready at the conv: its root is produced before the conv node
    const ggml_tensor * gr = g;
    while (gr->view_src != nullptr) gr = gr->view_src;
    bool g_ready = false;
    for (int j = 0; j < conv_idx; ++j) if (cgraph->nodes[j] == gr) { g_ready = true; break; }
    if (!g_ready) return false;
    f.idx[0] = idx[0]; f.idx[1] = idx[1]; f.idx[2] = idx[2]; f.idx[3] = idx[3]; f.idx[4] = idx[4]; f.idx[5] = idx[5]; f.idx[6] = idx[6];
    f.last_idx = last;
    f.q = q; f.k = k; f.v = v; f.g = g; f.g_root = gr;
    f.q_out = pq; f.k_out = sk; f.v_out = pv; f.g_out = pg;
    memcpy(&f.eps_q, rq->op_params, sizeof(float));
    memcpy(&f.eps_k, rk->op_params, sizeof(float));
    f.sq = ggml_get_op_params_f32(sq, 0);
    f.sk = ggml_get_op_params_f32(sk, 0);
    f.d = d; f.nh = nh; f.r = r; f.nv = nv; f.nt = nt;
    return true;
}

// q / k rows: one warp per 128-channel head row (lane l holds channels l, l+32, l+64, l+96)
static __global__ void __launch_bounds__(256) nc_gdn_conv_front_qk_kernel(
        const float * state, const float * __restrict__ x, const float * __restrict__ w, const int C, const int T,
        const gdn_conv_snap_args snap, const int nh, const int r, const int64_t xs,
        const float * __restrict__ gate, const int64_t g_s2,
        const float eps_q, const float sq, const float eps_k, const float sk,
        float * __restrict__ q_out, float * __restrict__ k_out, float * __restrict__ g_out) {
    constexpr int NG = 4;
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row  = blockIdx.x * (256 / WARP_SIZE) + warp;
    const int nq = nh, nk = nh * r;
    if (row >= nq + nk) return;
    const bool is_q = row < nq;
    const int j = is_q ? row : row - nq;
    const int h = is_q ? j : (j % nh);
    const int s = is_q ? 0 : (j / nh);
    const int64_t c0 = is_q ? (int64_t) h * 128
                            : (int64_t) nh * 128 + (int64_t) s * nh * 128 + (int64_t) h * 128;
    const int t0 = blockIdx.y * 128;
    float wr[NG][4], xw[NG][4], sr[NG][3];
    int64_t c[NG];
#pragma unroll
    for (int gi = 0; gi < NG; ++gi) {
        c[gi] = c0 + lane + 32 * gi;
#pragma unroll
        for (int k = 0; k < 4; ++k) wr[gi][k] = w[c[gi] * 4 + k];
#pragma unroll
        for (int k = 0; k < 3; ++k) sr[gi][k] = 0.0f;
        if (t0 < 3) {
#pragma unroll
            for (int k = 0; k < 3; ++k) sr[gi][k] = state[c[gi] * 3 + k];
        }
    }
    if (blockIdx.y == 0 && snap.n > 0) {
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
            for (int a = 0; a < snap.n; ++a) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const int jp = snap.col[a] + k;
                    snap.dst[a][c[gi] * 3 + k] = (jp < 3) ? sr[gi][jp] : x[(size_t) (jp - 3) * xs + c[gi]];
                }
            }
        }
    }
#pragma unroll
    for (int gi = 0; gi < NG; ++gi) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int jp = t0 + k;
            xw[gi][k] = (jp < 3) ? sr[gi][jp] : x[(size_t) (jp - 3) * xs + c[gi]];
        }
    }
    const int tend = min(T, t0 + 128);
    for (int t = t0; t < tend; ++t) {
        float yv[NG];
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
            float sumf = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) sumf += xw[gi][k] * wr[gi][k];
            const float b = 0.0f;
            sumf += b;
            yv[gi] = ggml_cuda_op_silu_single(sumf);
        }
        float ss[NG];
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
            float tmp = 0.0f;
            tmp += yv[gi] * yv[gi];
            // keep the square rounded before the warp butterfly: the front kernel's norm takes the
            // rounded square into block_reduce (the compiler contracted it into the first add here)
            asm volatile("" : "+v"(tmp));
            ss[gi] = warp_reduce_sum(tmp);
        }
        const float red   = ((ss[0] + ss[2]) + (ss[1] + ss[3]));
        const float mean  = red / 128.0f;
        const float scale = rsqrtf(mean + (is_q ? eps_q : eps_k));
        const int64_t tok = (int64_t) t * r * nh * 128;
        if (is_q) {
#pragma unroll
            for (int gi = 0; gi < NG; ++gi) {
                const int i = lane + 32 * gi;
                const float o = sq * (scale * yv[gi]);
                for (int st = 0; st < r - 1; ++st) {
                    q_out[tok + (int64_t) st * nh * 128 + (int64_t) h * 128 + i] = 0.0f;
                }
                q_out[tok + (int64_t) (r - 1) * nh * 128 + (int64_t) h * 128 + i] = o;
            }
            if (row == 0) {
                for (int i = lane; i < nh * r; i += 32) {
                    const int gh = i % nh;
                    const int gs = i / nh;
                    g_out[(int64_t) t * nh * r + i] = gs == 0 ? gate[(int64_t) t * g_s2 + gh] : 0.0f;
                }
            }
        } else {
#pragma unroll
            for (int gi = 0; gi < NG; ++gi) {
                const int i = lane + 32 * gi;
                k_out[tok + (int64_t) s * nh * 128 + (int64_t) h * 128 + i] = sk * (scale * yv[gi]);
            }
        }
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
            xw[gi][0] = xw[gi][1]; xw[gi][1] = xw[gi][2]; xw[gi][2] = xw[gi][3];
            const int jp = t + 4;
            xw[gi][3] = (jp < 3) ? sr[gi][jp] : ((jp - 3) < T ? x[(size_t) (jp - 3) * xs + c[gi]] : 0.0f);
        }
    }
}

// v rows: one warp per 64-channel value row (lane l holds channels l and l+32); the padded 64..127 columns are zero
static __global__ void __launch_bounds__(256) nc_gdn_conv_front_v_kernel(
        const float * state, const float * __restrict__ x, const float * __restrict__ w, const int C, const int T,
        const gdn_conv_snap_args snap, const int nh, const int r, const int nv, const int64_t xs,
        float * __restrict__ v_out) {
    constexpr int NG = 2;
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row  = blockIdx.x * (256 / WARP_SIZE) + warp;
    if (row >= nh * r) return;
    const int h = row % nh;
    const int s = row / nh;
    const int64_t c0 = (int64_t) nh * 128 * (1 + r) + (int64_t) s * nh * nv + (int64_t) h * nv;
    const int t0 = blockIdx.y * 128;
    float wr[NG][4], xw[NG][4], sr[NG][3];
    int64_t c[NG];
#pragma unroll
    for (int gi = 0; gi < NG; ++gi) {
        c[gi] = c0 + lane + 32 * gi;
#pragma unroll
        for (int k = 0; k < 4; ++k) wr[gi][k] = w[c[gi] * 4 + k];
#pragma unroll
        for (int k = 0; k < 3; ++k) sr[gi][k] = 0.0f;
        if (t0 < 3) {
#pragma unroll
            for (int k = 0; k < 3; ++k) sr[gi][k] = state[c[gi] * 3 + k];
        }
    }
    if (blockIdx.y == 0 && snap.n > 0) {
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
            for (int a = 0; a < snap.n; ++a) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const int jp = snap.col[a] + k;
                    snap.dst[a][c[gi] * 3 + k] = (jp < 3) ? sr[gi][jp] : x[(size_t) (jp - 3) * xs + c[gi]];
                }
            }
        }
    }
#pragma unroll
    for (int gi = 0; gi < NG; ++gi) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int jp = t0 + k;
            xw[gi][k] = (jp < 3) ? sr[gi][jp] : x[(size_t) (jp - 3) * xs + c[gi]];
        }
    }
    const int tend = min(T, t0 + 128);
    for (int t = t0; t < tend; ++t) {
        float yv[NG];
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
            float sumf = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) sumf += xw[gi][k] * wr[gi][k];
            const float b = 0.0f;
            sumf += b;
            yv[gi] = ggml_cuda_op_silu_single(sumf);
        }
        const int64_t tok = (int64_t) t * r * nh * 128;
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
            const int i = lane + 32 * gi;
            v_out[tok + (int64_t) s * nh * 128 + (int64_t) h * 128 + i] = yv[gi];
            v_out[tok + (int64_t) s * nh * 128 + (int64_t) h * 128 + nv + i] = 0.0f;
        }
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
            xw[gi][0] = xw[gi][1]; xw[gi][1] = xw[gi][2]; xw[gi][2] = xw[gi][3];
            const int jp = t + 4;
            xw[gi][3] = (jp < 3) ? sr[gi][jp] : ((jp - 3) < T ? x[(size_t) (jp - 3) * xs + c[gi]] : 0.0f);
        }
    }
}

static void nc_gdn_conv_front_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_match & m, const nc_gdn_conv_front_match & f) {
    gdn_conv_snap_args snap{};
    snap.n = m.n_snap;
    for (int a = 0; a < m.n_snap; ++a) { snap.dst[a] = (float *) m.snap_dst[a]->data; snap.col[a] = m.snap_col[a]; }
    const int nh = (int) f.nh, r = (int) f.r, nv = (int) f.nv, T = (int) m.T;
    const unsigned gy = (unsigned) ((T + 127) / 128);
    const dim3 grid_qk((unsigned) ((nh + nh * r + 7) / 8), gy);
    const dim3 grid_v((unsigned) ((nh * r + 7) / 8), gy);
    nc_gdn_conv_front_qk_kernel<<<grid_qk, 256, 0, ctx.stream()>>>(
        (const float *) m.state->data, (const float *) m.x->data, (const float *) m.w->data, (int) m.C, T, snap,
        nh, r, m.xs, (const float *) f.g->data, (int64_t) (f.g->nb[2] / sizeof(float)),
        f.eps_q, f.sq, f.eps_k, f.sk,
        (float *) f.q_out->data, (float *) f.k_out->data, (float *) f.g_out->data);
    nc_gdn_conv_front_v_kernel<<<grid_v, 256, 0, ctx.stream()>>>(
        (const float *) m.state->data, (const float *) m.x->data, (const float *) m.w->data, (int) m.C, T, snap,
        nh, r, nv, m.xs, (float *) f.v_out->data);
    CUDA_CHECK(cudaGetLastError());
    if (nmx_step6_conv_front_census()) {
        static int logged = 0;
        if (__atomic_fetch_add(&logged, 1, __ATOMIC_RELAXED) == 0) {
            GGML_LOG_INFO("NEMOCHONK_STEP6 conv_front_fused C=%lld T=%lld nh=%lld r=%lld nv=%lld qk_blocks=%lld v_blocks=%lld snaps=%d\n",
                (long long) m.C, (long long) m.T, (long long) nh, (long long) r, (long long) nv,
                (long long) grid_qk.x, (long long) grid_v.x, m.n_snap);
        }
    }
}

static int ggml_cuda_nc_gdn_conv_front_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_cuda_gdn_conv_match & gm) {
    static const bool dbg = [] { const char * e = getenv("LLAMA_NEMOCHONK_CONV_FRONT_DEBUG"); return e != nullptr && atoi(e) != 0; }();
    static int declined = 0;
    if (!nmx_step6_conv_front_on() || gm.conv_idx != i) return 0;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) || ggml_cuda_info().devices[ctx.device].warp_size != 32 ||
            ggml_cuda_rms_norm_vec() || !ctx.stream_context().concurrent_events.empty()) {
        if (dbg && declined++ == 0) GGML_LOG_INFO("NEMOCHONK_STEP6 conv_front decline: device/stream\n");
        return 0;
    }
    nc_gdn_conv_front_match f;
    if (!nc_gdn_conv_front_struct(cgraph, gm, f)) {
        if (dbg && declined++ == 0) GGML_LOG_INFO("NEMOCHONK_STEP6 conv_front decline: struct T=%lld snap=%d n_snap=%d conv_idx=%d\n",
            (long long) gm.T, (int) gm.snap, gm.n_snap, gm.conv_idx);
        return 0;
    }
    {
        const ggml_tensor * root = gm.state;
        while (root->view_src != nullptr) root = root->view_src;
        if (std::find(ctx.gdn_deferred_gathers.begin(), ctx.gdn_deferred_gathers.end(), root) != ctx.gdn_deferred_gathers.end()) {
            if (dbg && declined++ == 0) GGML_LOG_INFO("NEMOCHONK_STEP6 conv_front decline: deferred state gather\n");
            return 0;
        }
    }
    if (f.q_out->data == nullptr || f.k_out->data == nullptr || f.v_out->data == nullptr || f.g_out->data == nullptr ||
            f.g_root->data == nullptr) {
        if (dbg && declined++ == 0) GGML_LOG_INFO("NEMOCHONK_STEP6 conv_front decline: null data\n");
        return 0;
    }
    if (!(f.q_out->flags & GGML_TENSOR_FLAG_COMPUTE) || !(f.k_out->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !(f.v_out->flags & GGML_TENSOR_FLAG_COMPUTE) || !(f.g_out->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        if (dbg && declined++ == 0) GGML_LOG_INFO("NEMOCHONK_STEP6 conv_front decline: output not COMPUTE\n");
        return 0;
    }
    const ggml_tensor * outs[4] = { f.q_out, f.k_out, f.v_out, f.g_out };
    for (int a = 0; a < 4; ++a) {
        for (int b = a + 1; b < 4; ++b) if (gdn_conv_overlap(outs[a], outs[b])) return 0;
        for (const ggml_tensor * src : { gm.x, gm.state, gm.w, f.g_root, f.g }) {
            if (src != nullptr && gdn_conv_overlap(outs[a], src)) {
                if (dbg && declined++ == 0) GGML_LOG_INFO("NEMOCHONK_STEP6 conv_front decline: output overlaps input (%s)\n", outs[a]->name);
                return 0;
            }
        }
        for (int s = 0; s < gm.n_snap; ++s) if (gdn_conv_overlap(outs[a], gm.snap_dst[s])) return 0;
    }
    nc_gdn_conv_front_launch(ctx, gm, f);
    return f.last_idx - i;
}

// Before allocation: the last front node (the gate PAD) when the fused conv+front can apply, nullptr otherwise.
// Keeping the conv's inputs and the gate input alive until it stops the allocator placing the front outputs over them.
ggml_tensor * ggml_cuda_nc_gdn_conv_front_hold_until(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m,
                                                     const ggml_tensor ** g_root) {
    if (!nmx_step6_conv_front_on()) return nullptr;
    if (!GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) return nullptr;
    nc_gdn_conv_front_match f;
    if (!nc_gdn_conv_front_struct(cgraph, m, f)) return nullptr;
    if (g_root != nullptr) *g_root = f.g_root;
    return cgraph->nodes[f.last_idx];
}

// GGML_CUDA_FUSE_GDN_CONV_GATE_BETA=0: the conv + merged gate / beta one launch off (run time and graph_optimize alike)
static bool gdn_conv_noop_op(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_NONE;
}

// RMS_NORM + SCALE (scale only) over a 128-wide head view of the conv output, the view starting at channel `ch0`
static bool gdn_conv_norm_one(const ggml_cgraph * cgraph, int j, const ggml_cuda_gdn_conv_match & m, int64_t ch0, int64_t nk,
                              float & eps, float & scale) {
    if (j + 1 >= cgraph->n_nodes) return false;
    const ggml_tensor * rn = cgraph->nodes[j];
    const ggml_tensor * sc = cgraph->nodes[j + 1];
    if (rn->op != GGML_OP_RMS_NORM || sc->op != GGML_OP_SCALE || sc->src[0] != rn || rn->type != GGML_TYPE_F32 ||
            sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc)) return false;
    const ggml_tensor * v = rn->src[0];
    if (!v || v->op != GGML_OP_VIEW || v->view_src != m.conv_out || v->type != GGML_TYPE_F32) return false;
    if (sc->ne[0] != 128 || sc->ne[1] != nk || sc->ne[2] != m.T || sc->ne[3] != 1) return false;
    float bias;
    memcpy(&eps,   rn->op_params, sizeof(float));
    memcpy(&scale, sc->op_params, sizeof(float));
    memcpy(&bias,  (const float *) sc->op_params + 1, sizeof(float));
    // only rms_norm / scale outputs that nothing else reads (the views between are no-ops)
    return bias == 0.0f && eps >= 0.0f && (rn->flags & GGML_TENSOR_FLAG_COMPUTE) && (sc->flags & GGML_TENSOR_FLAG_COMPUTE);
}

// The q / k l2 norm pair right after the conv (only no-op nodes between): the direct kernel also writes both normalized
// outputs.  Returns the index of the second SCALE, -1 when the pattern is not there.  GGML_CUDA_FUSE_GDN_CONV_NORM=0: off.
// The structural part of the match below, no data pointers (also used before allocation, see ggml_cuda_gdn_conv_norm_hold_until).
    static const bool fuse = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_CONV_NORM"); return e == nullptr || atoi(e) != 0; }();
    if (!fuse || !m.silu || m.C % 256 != 0) return -1;
    int j = m.conv_idx + 2;
    while (j < cgraph->n_nodes && gdn_conv_noop_op(cgraph->nodes[j])) ++j;
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_RMS_NORM) return -1;
    const ggml_tensor * v0 = cgraph->nodes[j]->src[0];
    if (!v0 || v0->ne[0] != 128 || v0->view_offs != 0) return -1;
    const int64_t nk = v0->ne[1];
    if (nk < 1 || 2*nk*128 > m.C) return -1;
    float eps0, sc0, eps1, sc1;
    if (!gdn_conv_norm_one(cgraph, j, m, 0, nk, eps0, sc0)) return -1;
    int j2 = j + 2;
    while (j2 < cgraph->n_nodes && gdn_conv_noop_op(cgraph->nodes[j2])) ++j2;
    if (!gdn_conv_norm_one(cgraph, j2, m, nk*128, nk, eps1, sc1) || eps0 != eps1 || sc0 != sc1) return -1;
    // nothing after the pair reads the RMS_NORM outputs (only the SCALEs are produced)
    for (int n = j2 + 2; n < cgraph->n_nodes; ++n) {
        const ggml_tensor * t = cgraph->nodes[n];
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
            if (t->src[s] == cgraph->nodes[j] || t->src[s] == cgraph->nodes[j2] ||
                    t->src[s]->view_src == cgraph->nodes[j] || t->src[s]->view_src == cgraph->nodes[j2]) return -1;
        }
    }
static int gdn_conv_norm_match(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m, gdn_conv_norm_args & na,
                               const ggml_backend_cuda_context * ctx = nullptr) {
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a), b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    // What the conv genuinely reads as the state.  A deferred conv-state gather (ggml_cuda_gdn_conv_gather_deferrable) is
    // the one case where it is NOT m.state: the direct kernel reads the cache row itself through the gather's row id
    // (state_ids), so the dead GET_ROWS output may legitimately hold the SCALE outputs, and the cache tensor is then the
    // buffer that must not be aliased.  This is the CPY-snapshot verify shape (2..16 tokens, one sequence); the rollback
    // SET_ROWS store takes its own path (gdn-conv-store.cu) and never reaches this matcher.
    // The replay-row form reads the cache row (and the row / column ids) instead of the window, whose gather never runs.
    if (ctx != nullptr && !m.from_win) {
        const ggml_tensor * root = m.state;
        while (root->view_src != nullptr) root = root->view_src;
        if (std::find(ctx->gdn_deferred_gathers.begin(), ctx->gdn_deferred_gathers.end(), root) != ctx->gdn_deferred_gathers.end()) {
            GGML_ASSERT(root->src[0] != nullptr);
            state_read = root->src[0];
        }
    }
        for (const ggml_tensor * src : { m.x, m.state, m.w, (const ggml_tensor *) m.conv_out }) {
            if (overlap(d, src == m.state ? state_read : src)) return -1;
        }
    na.dst0 = (float *) cgraph->nodes[j + 1]->data;
    na.dst1 = (float *) cgraph->nodes[j2 + 1]->data;
    return j2 + 1;
}

// Before allocation: the second SCALE of the q / k l2 norm pair the direct kernel can also write, nullptr when there is none.  Keeping
// x and state alive until that SCALE stops the allocator from placing the outputs over them, which would make
// gdn_conv_norm_match decline depending on the layout.  1..255 tokens only (decode and verify; a prefill x is large).
// GGML_CUDA_GDN_CONV_NORM_HOLD=0: off.
static bool gdn_conv_decode_ok(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m) {
    if (m.T > 1) {
        return true;
    }
    if (!gdn_conv_decode_on()) {
        return false;
    }
    gdn_conv_norm_args na;
    return gdn_conv_norm_match(cgraph, m, na) > 0 && !ggml_cuda_ssm_prescan_match_at(cgraph, m.conv_idx);
}

// Before allocation: the structural match plus the structural part of gdn_conv_decode_ok.  At one token the fold needs
// the q / k l2 norm pair; where the graph has none that matches (NemoChonk: its k view is [d, h, r, T]) the fold declines
// at every compute, and a claim built on the pattern alone only stood upstream's conv-state fusion and its node gathers
// down (the plain CONCAT / SSM_CONV / CPY chain ran).  The overlap checks need the allocated graph: where only they decline,
// the claim stays.  So GGML_CUDA_FUSE_GDN_CONV_DECODE=0 / GGML_CUDA_FUSE_GDN_CONV_NORM=0 also release the one-token claim
// (upstream's gathers and conv-state fusion run), as GGML_CUDA_DISABLE_CONV_FUSION already did.
int ggml_cuda_gdn_conv_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_conv_fusion = [] { const char * e = getenv("GGML_CUDA_DISABLE_CONV_FUSION"); return e != nullptr && std::atoi(e); }();
    if (disable_conv_fusion) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
        return 0;
    ggml_cuda_gdn_conv_match gm;
    if (node->op == GGML_OP_CONCAT && !ctx.gdn_deferred_gathers.empty() && !ggml_cuda_gdn_conv_match_at_concat(cgraph, i, gm)) {
        const ggml_tensor * root = node->src[0];
        while (root != nullptr && root->view_src != nullptr) {
            root = root->view_src;
        }
        GGML_ASSERT(std::find(ctx.gdn_deferred_gathers.begin(), ctx.gdn_deferred_gathers.end(), root) == ctx.gdn_deferred_gathers.end() &&
                    "a CONCAT over a deferred conv-state gather must be taken by the direct conv");
        return 0;
    }
    if (node->op == GGML_OP_CONCAT && ggml_cuda_gdn_conv_match_at_concat(cgraph, i, gm)) {
        // the rs_replay form: the SSM_CONV is the very next node, so the CONCAT cannot be skipped on its own (the count
        // returned here is the number of nodes skipped AFTER this one) -- the direct conv runs here, as at the SSM_CONV
        if (!gm.snap) {
            ggml_cuda_gdn_conv_write_tail(ctx, gm);
        }
        return 1;
    }
    if (node->op == GGML_OP_SSM_CONV && ggml_cuda_gdn_conv_match_at_conv(cgraph, i, gm)) {
        if (const int n_nc_cf = ggml_cuda_nc_gdn_conv_front_try(ctx, cgraph, i, gm)) {
            return n_nc_cf;
        }
        gdn_conv_norm_args na;
        const int last = gdn_conv_norm_match(cgraph, gm, na, &ctx);
        if (last > 0) {
            ggml_cuda_gdn_conv_direct(ctx, gm, &na);
            return last - i;
        }
        ggml_cuda_gdn_conv_direct(ctx, gm);
        return 1;
    }
    return 0;
}

// A snapshot CPY whose write the direct kernel already makes (gm.snap): it launches nothing.  Must run before the batched-copy
// fusion, which would otherwise take the run of snapshot CPYs.  Returns 1 (the CPY and the no-op node after it, which
// gdn_conv_snap_safe requires) when the node is skipped, 0 otherwise.
int ggml_cuda_gdn_conv_snap_try_fuse(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_CPY || !node->src[0] || node->src[0]->op != GGML_OP_VIEW) return 0;
    const ggml_tensor * cc = node->src[0]->view_src;
    if (!cc || cc->op != GGML_OP_CONCAT) return 0;
    for (int j = i - 1; j >= 0 && j >= i - 64; --j) {
        if (cgraph->nodes[j] != cc) continue;
        ggml_cuda_gdn_conv_match gm;
        if (!ggml_cuda_gdn_conv_match_at_concat(cgraph, j, gm) || !gm.snap) return 0;
        for (int a = 0; a < gm.n_snap; ++a) if (gm.snap_idx[a] == i) return 1;
        return 0;
    }
    return 0;
}

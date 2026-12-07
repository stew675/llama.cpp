#include "gdn-conv.cuh"
#include "unary.cuh"
#include "mmvq.cuh"
#include "ggml-cuda-gdn-arms.cuh"   // ggml_cuda_ssm_prescan_match_at (the pre-scan owns the node we step aside for)
#include "convert.cuh"             // ggml_cuda_cast (the gate / beta rows of gdn_conv_gate_beta_kernel, as mmvf.cu)
#include <cstdlib>
#include <algorithm>
#include <mutex>
#include <set>
#include <utility>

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
static __global__ void gdn_concat_tail(const float * __restrict__ state, const float * __restrict__ x, float * __restrict__ out,
                                       const int C, const int T, const int tail_from, const int row_stride, const int64_t xs) {
    const int ncols = T + 3 - tail_from;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) C * ncols) return;
    const int c = (int) (idx / ncols), j = tail_from + (int) (idx % ncols);
    out[(size_t) c * row_stride + j] = (j < 3) ? state[c * 3 + j] : x[(size_t) (j - 3) * xs + c];
}

struct gdn_conv_snap_args {
    float * dst[ggml_cuda_gdn_conv_match::SNAP_MAX];
    int     col[ggml_cuda_gdn_conv_match::SNAP_MAX];
    int     n;
};

// The GDN q / k l2 norms (RMS_NORM + SCALE over 128-wide heads, rms_norm_scale_pair_f32<256>) folded into the conv: channels
// [0, nk*128) are the q heads, [nk*128, 2*nk*128) the k heads, and a 256-thread block holds two whole heads (warps 0-3, 4-7).
struct gdn_conv_norm_args {
    float * dst0 = nullptr;   // q: [128, nk, T] contiguous
    float * dst1 = nullptr;   // k
    int     nk = 0;
    float   eps = 0.0f;
    float   scale_out = 0.0f;
};

template <bool apply_silu, int TT, bool fuse_norm = false>
// `state` is NOT __restrict__: a snapshot destination may be the state row itself (gdn_conv_dst_is_state), and this thread
// reads its three taps out of `state` before the snapshot writes below may land on them.  The reads are ordered ahead of
// the writes inside one thread, but __restrict__ licenses the compiler to sink the loads past the stores.
static __global__ void __launch_bounds__(256) gdn_conv_direct_kernel(const float * state, const float * __restrict__ x,
        const float * __restrict__ w, float * __restrict__ y, const int C, const int T, const gdn_conv_snap_args snap,
        const gdn_conv_norm_args norm, const int32_t * __restrict__ state_ids, const int64_t state_row, const int64_t xs) {
#define GDN_CONV_BX blockIdx.x
#define GDN_CONV_BY blockIdx.y
#include "gdn-conv-body.inc"
#undef GDN_CONV_BX
#undef GDN_CONV_BY
}

// The wave form of the fused conv + q / k l2 norm pair (GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0: off), for prefill: one wave a
// 128-channel group (lane l holds channels 32g + l, g < 4, of its group), TT tokens a block, and no block barrier.  The conv
// arithmetic is gdn_conv_direct_kernel's (the same taps in the same order, the same silu, the same expression and so the same
// contraction), and a q / k group's sums are the same butterflies and second stage as the fused norm above (the head's 4 warp
// sums, 0 in the other lanes; the run-time divisor; no contraction), so every output is bit-identical.  The outputs are the
// fused kernel's: the conv output and the two SCALE outputs (dq, dk, each [128, nk, T]), so the GATED_DELTA_NET reads q / k
// as it always does.  x is read with its row stride xs, as the direct kernel reads it: one [C, T] tensor or a row view of a
// wider projection (qwen4exp's merged qkv + z).  `state` is not __restrict__, for the reason the direct kernel gives.  One
// wave holds 32 lanes (WARP_SIZE): taken only on RDNA (wave32), see gdn_conv_norm_wave_ok.
//
// The conv output's q / k channels ARE written, as the direct kernel writes them.  Not writing them (nothing but the folded
// norm pair reads them, which a graph walk can prove) was measured at ~6 % of this kernel's own gain on gfx1201 (74.9 vs
// ~79.8 ms of an 8 K prefill, five profiles), which does not buy a rule that leaves allocated memory unwritten.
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
    size_t last = 0;
    for (int k = 0; k < 4; ++k) last += (size_t) (t->ne[k] - 1) * t->nb[k];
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
    const ggml_tensor * x = tr->src[0];
    if (!x || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 ||
            x->nb[1] < (size_t) x->ne[0]*sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1) return false;
    if (x->view_src != nullptr && (x->view_offs != 0 || x->view_src->type != GGML_TYPE_F32)) return false;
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
    static const bool conv_replay = [] { const char * e = getenv("GGML_CUDA_GDN_CONV_REPLAY"); return e == nullptr || atoi(e) != 0; }();
    if (i + 1 >= cgraph->n_nodes) return false;
    const ggml_tensor * nx = cgraph->nodes[i + 1];
    const bool tail_view = nx->op == GGML_OP_VIEW && nx->view_src == cc;
    const bool replay_conv = conv_replay && nx->op == GGML_OP_SSM_CONV && nx->src[0] == cc &&
                             ggml_node_get_use_count(cgraph, i) == 1 && !(cc->flags & GGML_TENSOR_FLAG_OUTPUT);
    if (!tail_view && !replay_conv) return false;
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
    m.concat_idx = i; m.conv_idx = conv; m.x = x; m.x_root = x->view_src ? x->view_src : x; m.xs = (int64_t) (x->nb[1] / sizeof(float)); m.state = st; m.concat = cc; m.w = w; m.conv_out = cgraph->nodes[conv + 1];
    m.C = C; m.T = T; m.tail_from = tail_from; m.silu = true;
    m.n_snap = n_snap;
    m.snap = snap_ok && n_snap > 0 && gdn_conv_snap_safe(cgraph, m, live);
    // The kernel tiles the tokens TT at a time and a tile reads the last three x columns of the tile before it, so its
    // output must not share memory with x (or the state): the alloc deps keep them apart (ggml-cuda.cu registers x and
    // state until this SILU node), and this is the compute-time check that they really did.  It is free when they did,
    // and when they did not the fold declines and the plain CONCAT / CPY / SSM_CONV / SILU chain runs -- the same
    // numbers, one launch more (issue #407).
    if (live && (gdn_conv_overlap(m.conv_out, x) || gdn_conv_overlap(m.conv_out, st))) {
        static const bool dbg = getenv("GGML_CUDA_CONV_DEBUG") != nullptr;
        if (dbg) GGML_LOG_INFO("GDN_CONV_DECLINE %s overlaps its input (conv_out %p x %p state %p)\n", m.conv_out->name,
                m.conv_out->data, x->data, st->data);
        return false;
    }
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
    gdn_concat_tail<<<(unsigned) ((n + 255) / 256), 256, 0, ctx.stream()>>>((const float *) m.state->data, (const float *) m.x->data,
        (float *) m.concat->data, (int) m.C, (int) m.T, (int) m.tail_from, (int) (m.concat->nb[1] / sizeof(float)), m.xs);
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
    const float *   state     = (const float *) m.state->data;
    const int32_t * state_ids = nullptr;
    int64_t         state_row = 0;
    {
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
    }
    if (norm) {
        gdn_conv_direct_kernel<true, TT, true><<<grid, 256, 0, ctx.stream()>>>(state, (const float *) m.x->data,
            (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, *norm, state_ids, state_row, m.xs);
    } else {
        gdn_conv_direct_kernel<true, TT><<<grid, 256, 0, ctx.stream()>>>(state, (const float *) m.x->data,
            (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, gdn_conv_norm_args{}, state_ids, state_row, m.xs);
    }
    CUDA_CHECK(cudaGetLastError());
}

// GGML_CUDA_FUSE_GDN_CONV_GATE_BETA=0: the conv + merged gate / beta one launch off (run time and graph_optimize alike)
static bool gdn_conv_gate_beta_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_CONV_GATE_BETA"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// The decode conv (with its q / k norm fold) and the merged ssm_beta_alpha gate / beta rows in ONE launch: both read
// inputs that are ready once the qkvz projection ran, neither reads the other's output, and both are 256-thread blocks.
// Blocks [0, nconv) run gdn_conv_direct_kernel<true, TT, true>'s body (the same source, gdn-conv-body.inc), blocks
// [nconv, nconv + 2H) the gate / beta rows exactly as mul_mat_vec_f<nv_bfloat16, float, 1, 256, false, false, true>
// computes them (same K loop and unroll, same mad, the same two butterflies, the same epilogues), so every output keeps
// its bits.  Blocks past nconv + 2H are grid-stall padding.
template <int TT>
static __global__ void __launch_bounds__(256) gdn_conv_gate_beta_kernel(const float * state, const float * __restrict__ x,
        const float * __restrict__ w, float * __restrict__ y, const int C, const int T, const gdn_conv_snap_args snap,
        const gdn_conv_norm_args norm, const int32_t * __restrict__ state_ids, const int64_t state_row, const int64_t xs,
        const int nconv, const ggml_cuda_gate_beta_bf16_rows gb) {
    if ((int) blockIdx.x < nconv) {
        constexpr bool apply_silu = true;
        constexpr bool fuse_norm  = true;
#define GDN_CONV_BX blockIdx.x
#define GDN_CONV_BY blockIdx.y
#include "gdn-conv-body.inc"
#undef GDN_CONV_BX
#undef GDN_CONV_BY
        return;
    }
    const int r = (int) blockIdx.x - nconv;
    if (r >= 2*gb.H) {
        return;   // grid-stall padding
    }
    constexpr int warp_size  = 32;
    constexpr int block_size = 256;
    const bool beta = r >= gb.H;
    const int  row  = beta ? r - gb.H : r;
    const int  tid  = threadIdx.x;
    __shared__ float buf_iw[warp_size];
    if (tid < warp_size) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();
    const int    * x2 = (const int *) ((const nv_bfloat16 *) (beta ? gb.x_beta : gb.x_alpha) + int64_t(row)*gb.stride_row);
    const float2 * y2 = (const float2 *) gb.y;
    float sumf = 0.0f;
#pragma unroll 4
    for (int col2 = tid; col2 < gb.ncols2; col2 += block_size) {
        const int    tmpx  = x2[col2];
        const float2 tmpy  = ggml_cuda_cast<float2>(y2[col2]);
        const float  tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
        const float  tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
        ggml_cuda_mad(sumf, tmpx0, tmpy.x);
        ggml_cuda_mad(sumf, tmpx1, tmpy.y);
    }
    sumf = warp_reduce_sum<warp_size, true>(sumf);
    if (tid % warp_size == 0) {
        buf_iw[tid/warp_size] = sumf;
    }
    __syncthreads();
    if (tid < warp_size) {
        sumf = buf_iw[tid];
        sumf = warp_reduce_sum<warp_size, true>(sumf);
    }
    __syncthreads();
    if (tid >= 1) {
        return;
    }
    float value = sumf;
    if (!beta) {
        // mul_mat_vec_f's gate_beta epilogue (add_softplus_mul_bcast_f32 on the stored value)
        const float xb = value + gb.dt[row];
        value = ((xb > 20.0f) ? xb : log1pf(expf(xb))) * gb.a[row];
        gb.dst_alpha[row] = value;
    } else {
        value = 1.0f / (1.0f + expf(-value));   // mmvf_op_sigmoid
        gb.dst_beta[row] = value;
    }
}

// The decode conv at the SSM_CONV (match m, norm fold na, fused through node `last`) together with the merged BF16
// gate / beta chain that follows it (only no-op nodes between): returns that chain's last node, or 0 (nothing launched).
// GGML_CUDA_FUSE_GDN_CONV_GATE_BETA=0: off.
static int gdn_conv_gate_beta_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
                                  const ggml_cuda_gdn_conv_match & m, const gdn_conv_norm_args & na, int last) {
    const bool on = gdn_conv_gate_beta_on();
    if (!on || m.T != 1 || m.C % 256 != 0) {
        return 0;
    }
    const int j = ggml_cuda_gdn_conv_gate_beta_next(cgraph, last);
    if (j < 0) {
        return 0;
    }
    ggml_cuda_gate_beta_bf16_rows gb;
    if (ggml_cuda_gate_beta_merged_try_fuse(ctx, cgraph, j, &gb) != 7) {
        return 0;
    }
    // the rows must not write what the conv reads or writes, nor read what it writes (the plain order ran the conv first)
    const auto ov = [](const void * a, size_t na_, const void * b, size_t nb_) {
        const uintptr_t a0 = (uintptr_t) a, b0 = (uintptr_t) b;
        return a != nullptr && b != nullptr && a0 < b0 + nb_ && b0 < a0 + na_;
    };
    // as ggml_cuda_gdn_conv_direct: a deferred state gather reads the cache row (the whole cache tensor for this check)
    const float *       state      = (const float *) m.state->data;
    const int32_t *     state_ids  = nullptr;
    int64_t             state_row  = 0;
    const ggml_tensor * state_read = m.state;
    {
        const ggml_tensor * root = m.state;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        if (std::find(ctx.gdn_deferred_gathers.begin(), ctx.gdn_deferred_gathers.end(), root) != ctx.gdn_deferred_gathers.end()) {
            GGML_ASSERT(m.snap && m.T <= 16 && m.state->data == root->data);
            state      = (const float *) root->src[0]->data;
            state_ids  = (const int32_t *) root->src[1]->data;
            state_row  = root->src[0]->nb[1] / sizeof(float);
            state_read = root->src[0];
        }
    }
    uintptr_t xlo, xhi, slo, shi;
    gdn_conv_span(m.x, xlo, xhi);
    gdn_conv_span(state_read, slo, shi);
    const size_t H = (size_t) gb.H;
    const size_t ny = (size_t) gb.ncols2 * 2 * sizeof(float);
    const void * outs[2] = { gb.dst_alpha, gb.dst_beta };
    for (const void * o : outs) {
        if (ov(o, H*sizeof(float), (const void *) xlo, xhi - xlo) || ov(o, H*sizeof(float), (const void *) slo, shi - slo) ||
                ov(o, H*sizeof(float), m.conv_out->data, ggml_nbytes(m.conv_out)) ||
                ov(o, H*sizeof(float), na.dst0, (size_t) na.nk*128*sizeof(float)) ||
                ov(o, H*sizeof(float), na.dst1, (size_t) na.nk*128*sizeof(float))) {
            return 0;
        }
        for (int a = 0; m.snap && a < m.n_snap; ++a) {
            if (ov(o, H*sizeof(float), m.snap_dst[a]->data, ggml_nbytes(m.snap_dst[a]))) {
                return 0;
            }
        }
    }
    if (ov(gb.y, ny, m.conv_out->data, ggml_nbytes(m.conv_out)) || ov(gb.y, ny, na.dst0, (size_t) na.nk*128*sizeof(float)) ||
            ov(gb.y, ny, na.dst1, (size_t) na.nk*128*sizeof(float))) {
        return 0;
    }
    for (int a = 0; m.snap && a < m.n_snap; ++a) {
        if (ov(gb.y, ny, m.snap_dst[a]->data, ggml_nbytes(m.snap_dst[a]))) {
            return 0;
        }
    }

    constexpr int TT = 128;
    gdn_conv_snap_args snap{};
    if (m.snap) {
        snap.n = m.n_snap;
        for (int a = 0; a < m.n_snap; ++a) { snap.dst[a] = (float *) m.snap_dst[a]->data; snap.col[a] = m.snap_col[a]; }
    }
    const int nconv = (int) (m.C / 256);
    dim3 grid((unsigned) (nconv + 2*gb.H), 1, 1);
    const dim3 block(256, 1, 1);
    if (ggml_cuda_grid_stall_pad(grid, block, "gdn_conv_gate_beta")) {
        grid.x++;
    }
    grid.x += ggml_cuda_rdna3_wave_stall_pad(grid, block);
    gdn_conv_gate_beta_kernel<TT><<<grid, block, 0, ctx.stream()>>>(state, (const float *) m.x->data,
        (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, na, state_ids, state_row, m.xs,
        nconv, gb);
    CUDA_CHECK(cudaGetLastError());
    {
        static const bool log = getenv("GGML_CUDA_GDN_EPI_LOG") != nullptr;
        static bool seen = false;
        if (log && !seen) {
            seen = true;
            fprintf(stderr, "gdn_epi: conv + gate_beta_merged one launch, C %d H %d K %d grid %u\n", (int) m.C, gb.H,
                    2*gb.ncols2, grid.x);
        }
    }
    return j + 7;
}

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
    if (v->ne[0] != 128 || v->ne[1] != nk || v->ne[2] != m.T || v->ne[3] != 1 || v->nb[0] != sizeof(float) ||
            v->nb[1] != 128*sizeof(float) || v->nb[2] != (size_t) m.C*sizeof(float) || v->view_offs != (size_t) ch0*sizeof(float)) return false;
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
static int gdn_conv_norm_pair(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m, int & j1, int & j2_out, int & nk_out,
                              float & eps_out, float & scale_out) {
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
    j1 = j; j2_out = j2; nk_out = (int) nk; eps_out = eps0; scale_out = sc0;
    return j2 + 1;
}

static int gdn_conv_norm_match(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m, gdn_conv_norm_args & na,
                               const ggml_backend_cuda_context * ctx = nullptr) {
    int j, j2, nk;
    float eps0, sc0;
    if (gdn_conv_norm_pair(cgraph, m, j, j2, nk, eps0, sc0) < 0) return -1;
    // the SCALE outputs are written while the conv still reads x / state / w straight from their buffers; the allocator
    // can place them over the state or x (both dead after the CONCAT in graph order), so the fold needs disjoint memory
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a), b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    // What the conv genuinely reads as the state.  A deferred conv-state gather (ggml_cuda_gdn_conv_gather_deferrable) is
    // the one case where it is NOT m.state: the direct kernel reads the cache row itself through the gather's row id
    // (state_ids), so the dead GET_ROWS output may legitimately hold the SCALE outputs, and the cache tensor is then the
    // buffer that must not be aliased.  This is the CPY-snapshot verify shape (2..16 tokens, one sequence); the rollback
    // SET_ROWS store takes its own path (gdn-conv-store.cu) and never reaches this matcher.
    const ggml_tensor * state_read = m.state;
    if (ctx != nullptr) {
        const ggml_tensor * root = m.state;
        while (root->view_src != nullptr) root = root->view_src;
        if (std::find(ctx->gdn_deferred_gathers.begin(), ctx->gdn_deferred_gathers.end(), root) != ctx->gdn_deferred_gathers.end()) {
            GGML_ASSERT(root->src[0] != nullptr);
            state_read = root->src[0];
        }
    }
    for (const ggml_tensor * d : { cgraph->nodes[j + 1], cgraph->nodes[j2 + 1] }) {
        for (const ggml_tensor * src : { m.x, m.state, m.w, (const ggml_tensor *) m.conv_out }) {
            if (overlap(d, src == m.state ? state_read : src)) return -1;
        }
    }
    na.dst0 = (float *) cgraph->nodes[j + 1]->data;
    na.dst1 = (float *) cgraph->nodes[j2 + 1]->data;
    na.nk = nk; na.eps = eps0; na.scale_out = sc0;
    return j2 + 1;
}

// Before allocation: the second SCALE of the q / k l2 norm pair the direct kernel can also write, nullptr when there is none.  Keeping
// x and state alive until that SCALE stops the allocator from placing the outputs over them, which would make
// gdn_conv_norm_match decline depending on the layout.  1..255 tokens only (decode and verify; a prefill x is large).
// GGML_CUDA_GDN_CONV_NORM_HOLD=0: off.
ggml_tensor * ggml_cuda_gdn_conv_norm_hold_until(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m) {
    static const bool hold = [] { const char * e = getenv("GGML_CUDA_GDN_CONV_NORM_HOLD"); return e == nullptr || atoi(e) != 0; }();
    if (!hold || m.T >= 256) return nullptr;
    int j, j2, nk;
    float eps, scale;
    const int last = gdn_conv_norm_pair(cgraph, m, j, j2, nk, eps, scale);
    return last > 0 ? cgraph->nodes[last] : nullptr;
}

// The conv + gate / beta one launch (gdn_conv_gate_beta_try) writes the gate / beta outputs at the conv: hold the conv's
// inputs and the CONCAT until that chain's SIGMOID, so the outputs allocated there cannot take their blocks.  Structure
// only; nullptr where the one launch cannot happen (not one token, no norm fold, no merged chain right after it).
ggml_tensor * ggml_cuda_gdn_conv_gate_beta_hold_until(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m) {
    const bool on = gdn_conv_gate_beta_on();
    if (!on || m.T != 1) return nullptr;
    int j, j2, nk;
    float eps, scale;
    const int last = gdn_conv_norm_pair(cgraph, m, j, j2, nk, eps, scale);
    if (last <= 0) return nullptr;
    const int k = ggml_cuda_gdn_conv_gate_beta_next(cgraph, last);
    return k >= 0 ? cgraph->nodes[k + 7] : nullptr;
}

// One token (decode; GGML_CUDA_FUSE_GDN_CONV_DECODE=0: off): the direct conv only where it also takes the q / k l2 norm pair (otherwise the ssm_conv_in epilogue,
// which writes the CONCAT inside the in-proj GEMV, is cheaper) and only where the decode-only ssm_prescan fusion would not
// take the conv.  Uses data pointers: compute time only.  Every compute-time caller (CONCAT, SSM_CONV, the ssm_conv_in
// stand-down, the snapshot and gather folds) goes through the two matchers above, so they all decide the same way.
static bool gdn_conv_decode_ok(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m) {
    if (m.T > 1) {
        return true;
    }
    static const bool decode = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_CONV_DECODE"); return e == nullptr || atoi(e) != 0; }();
    if (!decode) {
        return false;
    }
    gdn_conv_norm_args na;
    return gdn_conv_norm_match(cgraph, m, na) > 0 && !ggml_cuda_ssm_prescan_match_at(cgraph, m.conv_idx);
}

// The merged gate / beta chain right after the conv fold's last node (no-op nodes between): its MUL_MAT index, or -1.
// Structure only (also used before allocation, to hold the conv's inputs and outputs until that chain's last node).
int ggml_cuda_gdn_conv_gate_beta_next(const ggml_cgraph * cgraph, int last) {
    // at most 4 view-like nodes; the scheduler's GGML_OP_NONE alloc-dep nodes are stepped over without counting
    int j = last + 1;
    for (int nview = 0; j < cgraph->n_nodes && gdn_conv_noop_op(cgraph->nodes[j]); ++j) {
        if (cgraph->nodes[j]->op != GGML_OP_NONE && ++nview > 4) {
            return -1;
        }
    }
    return j < cgraph->n_nodes && ggml_cuda_gate_beta_merged_pattern(cgraph, j) ? j : -1;
}

// Depthwise causal conv1d fusion entry point (GDN).  Returns the number of graph nodes to skip
// when fused, 0 otherwise.  A/B / bisect kill switch: GGML_CUDA_DISABLE_CONV_FUSION=1.
int ggml_cuda_gdn_conv_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_conv_fusion = [] { const char * e = getenv("GGML_CUDA_DISABLE_CONV_FUSION"); return e != nullptr && std::atoi(e); }();
    if (disable_conv_fusion) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_CONCAT && node->op != GGML_OP_SSM_CONV) {
        return 0;
    }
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
        if (gm.conv_idx == i + 1) {
            gdn_conv_norm_args na;
            const int last = gdn_conv_norm_match(cgraph, gm, na, &ctx);
            if (last > 0) {
                ggml_cuda_gdn_conv_direct(ctx, gm, &na);
                return last - i;
            }
            ggml_cuda_gdn_conv_direct(ctx, gm);
            return 2; // the SSM_CONV and its SILU
        }
        if (!gm.snap) {
            ggml_cuda_gdn_conv_write_tail(ctx, gm);
        }
        return 1;
    }
    if (node->op == GGML_OP_SSM_CONV && ggml_cuda_gdn_conv_match_at_conv(cgraph, i, gm)) {
        gdn_conv_norm_args na;
        const int last = gdn_conv_norm_match(cgraph, gm, na, &ctx);
        if (last > 0) {
            if (const int ba_last = gdn_conv_gate_beta_try(ctx, cgraph, gm, na, last)) {
                return ba_last - i;
            }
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

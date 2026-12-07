#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "gdn-conv.cuh"
#include "unary.cuh"
#include "mmvq.cuh"
#include "mmvf.cuh"                // ggml_cuda_gate_beta_f32_rows (the window form's gate / beta rows)
#include "ggml-cuda-gdn-arms.cuh"   // ggml_cuda_ssm_prescan_match_at (the pre-scan owns the node we step aside for)
#include "convert.cuh"             // ggml_cuda_cast (the gate / beta rows of gdn_conv_gate_beta_kernel, as mmvf.cu)
#include "ssm-gate-beta-q8.cuh"     // ssm_gate_beta_q8_0_row (the Q8_0 merged gate / beta rows of gdn_conv_front_q8gb_kernel)
#include "ggml-cuda-try-fuse.cuh"  // ggml_cuda_gdn_gather_index (the replay-row decision)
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
    // the rs_replay tail store (ggml_cuda_gdn_conv_match::tail_*), window form only
    float * tail_dst;
    int     tail_col0;
    int     tail_n;
    // the replay-row form (ggml_cuda_gdn_conv_row_decide): the window's history column ids (win_cols, on the device) and the
    // history's column stride in floats; the row itself is `state` + state_ids[0] * state_row
    const int32_t * row_cols;
    int64_t         row_cs;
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

// state_t: the state is read as the [C, 3] window it is the transpose of (element (c, j) at j*C + c), not as [3, C]
// from_row: the window is read from the cache row itself (the replay-row form): element (c, j) at row_cols[j]*row_cs + c of the
// row state_ids[0], the same float the history gather and the window gather would have copied there
template <bool apply_silu, int TT, bool fuse_norm = false, bool state_t = false, bool from_row = false>
// `state` is NOT __restrict__: a snapshot destination may be the state row itself (gdn_conv_dst_is_state), and this thread
// reads its three taps out of `state` before the snapshot writes below may land on them.  The reads are ordered ahead of
// the writes inside one thread, but __restrict__ licenses the compiler to sink the loads past the stores.
static __global__ void __launch_bounds__(256) gdn_conv_direct_kernel(const float * state, const float * __restrict__ x,
        const float * __restrict__ w, float * __restrict__ y, const int C, const int T, const gdn_conv_snap_args snap,
        const gdn_conv_norm_args norm, const int32_t * __restrict__ state_ids, const int64_t state_row, const int64_t xs) {
#define GDN_CONV_BX blockIdx.x
#define GDN_CONV_BY blockIdx.y
#define GDN_CONV_STATE(c, j) (from_row ? state[(size_t) snap.row_cols[j] * snap.row_cs + (c)] : \
                              (state_t ? state[(size_t) (j) * C + (c)] : state[(c) * 3 + (j)]))
#include "gdn-conv-body.inc"
#undef GDN_CONV_BX
#undef GDN_CONV_BY
#undef GDN_CONV_STATE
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
    GGML_ASSERT(!m.from_win); // it reads m.state, the CONT output, which the window form leaves unwritten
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
    // On RDNA3 and RDNA4 the 1..255-token batches (decode and the speculative verify step) take the fused path too; otherwise
    // their CONCAT is a generic non-contiguous copy per layer (decode: the ssm_conv_in epilogue, which steps aside for this path).
    // Same kernels, bit-identical.  GGML_CUDA_FUSE_GDN_CONV_VERIFY=0 turns it off.
    static const bool conv_verify = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_CONV_VERIFY"); return e == nullptr || atoi(e) != 0; }();
    const int  cc_verify = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool verify_ok = conv_verify && T >= 1 && (GGML_CUDA_CC_IS_RDNA3(cc_verify) || GGML_CUDA_CC_IS_RDNA4(cc_verify));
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
    // The rs_replay state is CONT(TRANSPOSE(win)) of the GET_ROWS window, a transposing copy per layer: the direct kernel can
    // read win itself, launched from the CONT node (ggml_cuda_gdn_conv_try_fuse).  Structure only here, so the graph_optimize
    // pass registers win's alloc deps for every case the compute pass can take.  GGML_CUDA_GDN_CONV_REPLAY_WIN=0: off.
    static const bool replay_win = [] { const char * e = getenv("GGML_CUDA_GDN_CONV_REPLAY_WIN"); return e == nullptr || atoi(e) != 0; }();
    if (replay_conv && replay_win && st->op == GGML_OP_CONT && !(st->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        const ggml_tensor * tw  = st->src[0];
        const ggml_tensor * win = tw ? tw->src[0] : nullptr;
        if (tw && tw->op == GGML_OP_TRANSPOSE && win && tw->view_src == win && tw->view_offs == 0 && win->view_src == nullptr &&
                win->type == GGML_TYPE_F32 && win->ne[0] == C && win->ne[1] == 3 && win->ne[2] == 1 && win->ne[3] == 1 &&
                ggml_is_contiguous(win)) {
            for (int k = i - 1; k >= 0 && k >= i - 4; --k) {
                if (cgraph->nodes[k] == st) {
                    if (ggml_node_get_use_count(cgraph, k) == 1) { m.state_win = win; m.cont_idx = k; }
                    break;
                }
                if (!gdn_conv_noop(cgraph->nodes[k])) break;
            }
        }
    }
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
    if (live && (gdn_conv_overlap(m.conv_out, x) || gdn_conv_overlap(m.conv_out, st) ||
                 (m.state_win && gdn_conv_overlap(m.conv_out, m.state_win)))) {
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
    const float *   state     = (const float *) (m.from_win ? m.state_win->data : m.state->data);
    const int32_t * state_ids = nullptr;
    int64_t         state_row = 0;
    if (m.from_win) {
        // the window form: no snapshot, so never a deferred gather (that one needs m.snap)
        GGML_ASSERT(!m.snap && m.state_win != nullptr);
        if (m.tail_n > 0) {
            GGML_ASSERT(m.T <= TT); // one token tile: blockIdx.y == 0 covers every channel once
            snap.tail_dst = (float *) m.tail_dst->data; snap.tail_col0 = m.tail_col0; snap.tail_n = m.tail_n;
        }
        if (m.row_cache != nullptr) {
            // the replay-row form: the window straight from the cache row s_copy[0], its columns win_cols (both read on the
            // device).  Each thread loads its channel's three values before tile 0 writes that channel's tail columns, which
            // may be the same row (kv_head == s_copy[0]): channels first, so no other thread touches them.
            GGML_ASSERT(m.tail_n > 0 && m.T <= TT && m.row_ids != nullptr && m.row_cols != nullptr);
            const float *   row_state = (const float *) ((const char *) m.row_cache->data + m.row_offs);
            const int32_t * row_ids   = (const int32_t *) m.row_ids->data;
            const int64_t   row_nb1   = (int64_t) (m.row_cache->nb[1] / sizeof(float));
            snap.row_cols = (const int32_t *) m.row_cols->data; snap.row_cs = m.row_cs;
            if (norm) {
                gdn_conv_direct_kernel<true, TT, true, false, true><<<grid, 256, 0, ctx.stream()>>>(row_state, (const float *) m.x->data,
                    (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, *norm, row_ids, row_nb1, m.xs);
            } else {
                gdn_conv_direct_kernel<true, TT, false, false, true><<<grid, 256, 0, ctx.stream()>>>(row_state, (const float *) m.x->data,
                    (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, gdn_conv_norm_args{}, row_ids, row_nb1, m.xs);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (norm) {
            gdn_conv_direct_kernel<true, TT, true, true><<<grid, 256, 0, ctx.stream()>>>(state, (const float *) m.x->data,
                (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, *norm, nullptr, 0, m.xs);
        } else {
            gdn_conv_direct_kernel<true, TT, false, true><<<grid, 256, 0, ctx.stream()>>>(state, (const float *) m.x->data,
                (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, gdn_conv_norm_args{}, nullptr, 0, m.xs);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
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
    if (!(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) || ggml_cuda_info().devices[ctx.device].warp_size != 32 ||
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
    const int cc_cf = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!(GGML_CUDA_CC_IS_RDNA3(cc_cf) || GGML_CUDA_CC_IS_RDNA4(cc_cf))) return nullptr;
    nc_gdn_conv_front_match f;
    if (!nc_gdn_conv_front_struct(cgraph, m, f)) return nullptr;
    if (g_root != nullptr) *g_root = f.g_root;
    return cgraph->nodes[f.last_idx];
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
#define GDN_CONV_STATE(c, j) state[(c) * 3 + (j)]
#include "gdn-conv-body.inc"
#undef GDN_CONV_STATE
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
    // The replay-row form reads the cache row (and the row / column ids) instead of the window, whose gather never runs.
    const ggml_tensor * state_read = m.from_win ? (m.row_cache ? m.row_cache : m.state_win) : m.state;
    if (ctx != nullptr && !m.from_win) {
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
        if (m.from_win && m.row_cache && (overlap(d, m.row_ids) || overlap(d, m.row_cols))) return -1;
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

static bool gdn_conv_decode_on() {
    static const bool decode = [] { const char * e = getenv("GGML_CUDA_FUSE_GDN_CONV_DECODE"); return e == nullptr || atoi(e) != 0; }();
    return decode;
}

// One token (decode; GGML_CUDA_FUSE_GDN_CONV_DECODE=0: off): the direct conv only where it also takes the q / k l2 norm pair (otherwise the ssm_conv_in epilogue,
// which writes the CONCAT inside the in-proj GEMV, is cheaper) and only where the decode-only ssm_prescan fusion would not
// take the conv.  Uses data pointers: compute time only.  Every compute-time caller (CONCAT, SSM_CONV, the ssm_conv_in
// stand-down, the snapshot and gather folds) goes through the two matchers above, so they all decide the same way.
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
bool ggml_cuda_gdn_conv_claims_at_concat(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_match & m) {
    if (!gdn_conv_check(cgraph, i, m, false)) {
        return false;
    }
    if (m.T > 1) {
        return true;
    }
    int j, j2, nk;
    float eps, scale;
    return gdn_conv_decode_on() && gdn_conv_norm_pair(cgraph, m, j, j2, nk, eps, scale) >= 0;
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

// GGML_CUDA_GDN_FRONT_GB=0: the window-form conv + F32 gate / beta one launch off (run time and graph_optimize alike)
static bool gdn_front_gb_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_FRONT_GB"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// The F32 gate / beta chain of a GDN layer with separate ssm_alpha / ssm_beta projections, then the beta SIGMOID:
//   MUL_MAT(wa, y) -> RESHAPE -> ADD(dt) -> SOFTPLUS -> MUL(ssm_a) -> RESHAPE,   MUL_MAT(wb, y) -> RESHAPE -> SIGMOID
// at node j (the pair ggml_cuda_gate_beta_bf16_try_fuse takes, plus the SIGMOID).  Structure only (graph_optimize too).
// The beta projection and its reshape are read by the SIGMOID alone, so the one launch writes sigmoid(beta) straight into
// the SIGMOID's tensor.
static bool gdn_front_gb_pair_at(const ggml_cgraph * cgraph, int j) {
    if (j < 0 || j + 8 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * aw = cgraph->nodes[j];
    const ggml_tensor * av = cgraph->nodes[j + 1];
    const ggml_tensor * ad = cgraph->nodes[j + 2];
    const ggml_tensor * sp = cgraph->nodes[j + 3];
    const ggml_tensor * mu = cgraph->nodes[j + 4];
    const ggml_tensor * gr = cgraph->nodes[j + 5];
    const ggml_tensor * bw = cgraph->nodes[j + 6];
    const ggml_tensor * bv = cgraph->nodes[j + 7];
    const ggml_tensor * sg = cgraph->nodes[j + 8];
    return aw->op == GGML_OP_MUL_MAT && aw->src[0] && aw->src[0]->type == GGML_TYPE_F32 && aw->src[1] &&
        av->op == GGML_OP_RESHAPE && av->src[0] == aw &&
        ad->op == GGML_OP_ADD && (ad->src[0] == av || ad->src[1] == av) &&
        sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS && sp->src[0] == ad &&
        mu->op == GGML_OP_MUL && (mu->src[0] == sp || mu->src[1] == sp) &&
        gr->op == GGML_OP_RESHAPE && gr->src[0] == mu &&
        bw->op == GGML_OP_MUL_MAT && bw->src[0] && bw->src[0]->type == GGML_TYPE_F32 && bw->src[1] == aw->src[1] &&
        bv->op == GGML_OP_RESHAPE && bv->src[0] == bw &&
        sg->op == GGML_OP_UNARY && ggml_get_unary_op(sg) == GGML_UNARY_OP_SIGMOID && sg->src[0] == bv &&
        sg->type == GGML_TYPE_F32 && ggml_is_contiguous(sg) &&
        ggml_node_get_use_count(cgraph, j + 6) == 1 && ggml_node_get_use_count(cgraph, j + 7) == 1 &&
        !(bw->flags & GGML_TENSOR_FLAG_OUTPUT) && !(bv->flags & GGML_TENSOR_FLAG_OUTPUT);
}

// The chain's MUL_MAT when it follows node `last` with only no-op nodes between (at most 4 view-like ones; the scheduler's
// GGML_OP_NONE alloc-dep nodes are stepped over without counting, as ggml_cuda_gdn_conv_gate_beta_next), else -1.
static int gdn_front_gb_next(const ggml_cgraph * cgraph, int last) {
    int j = last + 1;
    for (int nview = 0; j < cgraph->n_nodes && gdn_conv_noop_op(cgraph->nodes[j]); ++j) {
        if (cgraph->nodes[j]->op != GGML_OP_NONE && ++nview > 4) {
            return -1;
        }
    }
    return gdn_front_gb_pair_at(cgraph, j) ? j : -1;
}

// The F32 gate / beta chain the window-form launch at the CONT may take, from the structure alone (graph_optimize holds the
// conv's inputs, its output, the CONCAT and the chain's input until the chain's SIGMOID, node returned + 8): after the q / k
// norm pair when there is one, else after the SILU (more than one token: decode takes the window form only with the norm
// fold).  1..4 tokens.  -1: none.
int ggml_cuda_gdn_conv_front_gb_chain(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m) {
    if (!gdn_front_gb_on() || m.state_win == nullptr || m.cont_idx < 0 || m.T < 1 || m.T > 4 || m.C % 256 != 0) {
        return -1;
    }
    int j, j2, nk;
    float eps, scale;
    const int nl = gdn_conv_norm_pair(cgraph, m, j, j2, nk, eps, scale);
    if (nl > 0) {
        return gdn_front_gb_next(cgraph, nl);
    }
    return m.T > 1 ? gdn_front_gb_next(cgraph, m.conv_idx + 1) : -1;
}

// GGML_CUDA_GDN_FRONT_Q8GB=0: the window-form conv + Q8_0 merged gate / beta one launch off (run time and graph_optimize alike)
static bool gdn_front_q8gb_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_FRONT_Q8GB"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// The Q8_0 merged gate / beta chain (qwen4exp ssm_beta_alpha) the window-form launch at the CONT may take, from the structure
// alone: right after the q / k norm pair (ggml_cuda_gdn_conv_gate_beta_next), 2..4 tokens (an MTP verify; one token takes
// gdn_conv_gate_beta_kernel or the plain launch).  graph_optimize holds the conv's inputs, its output, the CONCAT and the
// chain's input until the chain's SIGMOID (node returned + 7).  -1: none.
int ggml_cuda_gdn_conv_front_q8gb_chain(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m) {
    if (!gdn_front_q8gb_on() || m.state_win == nullptr || m.cont_idx < 0 || m.T < 2 || m.T > 4 || m.C % 256 != 0) {
        return -1;
    }
    int j, j2, nk;
    float eps, scale;
    const int nl = gdn_conv_norm_pair(cgraph, m, j, j2, nk, eps, scale);
    if (nl <= 0) {
        return -1;
    }
    const int k = ggml_cuda_gdn_conv_gate_beta_next(cgraph, nl);
    return k >= 0 && cgraph->nodes[k]->src[0] != nullptr && cgraph->nodes[k]->src[0]->type == GGML_TYPE_Q8_0 ? k : -1;
}

int ggml_cuda_gdn_conv_front_cont_after(const ggml_cgraph * cgraph, int from, int * until, bool q8) {
    for (int k = from + 1; k < cgraph->n_nodes && k <= from + 16; ++k) {
        if (cgraph->nodes[k]->op != GGML_OP_CONT) {
            continue;
        }
        int j = k + 1;
        while (j < cgraph->n_nodes && j < k + 4 && gdn_conv_noop(cgraph->nodes[j])) ++j;   // as gdn_conv_win_decide
        ggml_cuda_gdn_conv_match gm;
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_CONCAT || !ggml_cuda_gdn_conv_pattern_at_concat(cgraph, j, gm) ||
                gm.cont_idx != k || gm.conv_idx != j + 1) {
            return -1;
        }
        const int qa = q8 ? ggml_cuda_gdn_conv_front_q8gb_chain(cgraph, gm) : ggml_cuda_gdn_conv_front_gb_chain(cgraph, gm);
        if (qa < 0) {
            return -1;
        }
        *until = qa + (q8 ? 7 : 8);
        return k;
    }
    return -1;
}

// The window-form conv (gdn_conv_direct_kernel<true, TT, fuse_norm, true, from_row>'s body, the same source) and the F32
// gate / beta rows of the chain after it in ONE launch.  Blocks [0, nconv) are the conv, blocks [nconv, nconv + 2*nrows) the
// rows exactly as mul_mat_vec_f<float, float, NC, 256, false, false, true> computes them (the same K loop and unrolls, the
// same mad, the same reductions -- the batched cross-warp exchange for NC > 1, the two butterflies for NC == 1 -- and the
// same epilogues), the beta rows then op_sigmoid's expression, as the SIGMOID node applies it to the stored value.  Static
// shared memory instead of mul_mat_vec_f's dynamic buffer.  Blocks past nconv + 2*nrows are grid-stall padding.
template <int TT, bool fuse_norm, bool from_row, int NC>
static __global__ void __launch_bounds__(256) gdn_conv_front_gb_kernel(const float * state, const float * __restrict__ x,
        const float * __restrict__ w, float * __restrict__ y, const int C, const int T, const gdn_conv_snap_args snap,
        const gdn_conv_norm_args norm, const int32_t * __restrict__ state_ids, const int64_t state_row, const int64_t xs,
        const int nconv, const ggml_cuda_gate_beta_f32_rows gb, const ggml_cuda_rows_copy_args rc, const int rc_nch) {
    if ((int) blockIdx.x < nconv) {
        constexpr bool apply_silu = true;
        constexpr bool state_t    = true;
#define GDN_CONV_BX blockIdx.x
#define GDN_CONV_BY blockIdx.y
#define GDN_CONV_STATE(c, j) (from_row ? state[(size_t) snap.row_cols[j] * snap.row_cs + (c)] : \
                              (state_t ? state[(size_t) (j) * C + (c)] : state[(c) * 3 + (j)]))
#include "gdn-conv-body.inc"
#undef GDN_CONV_STATE
#undef GDN_CONV_BX
#undef GDN_CONV_BY
        return;
    }
    const int r = (int) blockIdx.x - nconv;
    if (r >= 2*gb.nrows) {
        // then the pending-input gather copies (one block per 1024-column chunk of a member row), as k_get_rows_batch_f32
        // copies them -- the Q8_0 kernel's copy blocks
        constexpr int chunk = 1024;
        const int b = r - 2*gb.nrows;
        if (b >= rc.n*(int) rc.nrows*rc_nch) {
            return;   // grid-stall padding
        }
        const int     m  = b / ((int) rc.nrows*rc_nch);
        const int     q  = b % ((int) rc.nrows*rc_nch);
        const int64_t rr = q / rc_nch;
        const int64_t c0 = (int64_t) (q % rc_nch) * chunk;
        const float * s  = (const float *) (rc.src[m] + (int64_t) rc.ids[rr] * rc.nb01[m]);
        float *       d  = (float *) (rc.dst[m] + rr * rc.nb1[m]);
        const int64_t c1 = rc.ncols[m] < c0 + chunk ? rc.ncols[m] : c0 + chunk;
        for (int64_t c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
            d[c] = s[c];
        }
        return;
    }
    constexpr int warp_size  = 32;
    constexpr int block_size = 256;
    constexpr int ncols_dst  = NC;
    const bool gb_beta = r >= gb.nrows;
    const int  row     = gb_beta ? r - gb.nrows : r;
    const int  tid     = threadIdx.x;
    const float * GGML_CUDA_RESTRICT xr  = (gb_beta ? gb.x_beta : gb.x_alpha) + int64_t(row)*gb.stride_row;
    const float * GGML_CUDA_RESTRICT yr  = gb.y;
    float       * GGML_CUDA_RESTRICT dst = gb_beta ? gb.dst_beta : gb.dst_alpha;

    __shared__ float buf_iw[warp_size];
    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    {
        const float2 * y2 = (const float2 *) yr;
        const float2 * x2 = (const float2 *) xr;
#pragma unroll 4
        for (int col2 = tid; col2 < gb.ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*gb.stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            }
        }
    }

    constexpr bool batched_reduce = ncols_dst > 1 && block_size > warp_size;
    if constexpr (batched_reduce) {
        __shared__ float buf_cols[ncols_dst][warp_size];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[j] = warp_reduce_sum<warp_size, true>(sumf[j]);
            if (tid % warp_size == 0) {
                buf_cols[j][tid/warp_size] = sumf[j];
            }
        }
        __syncthreads();
        if (tid < warp_size) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[j] = warp_reduce_sum<warp_size>(tid < block_size/warp_size ? buf_cols[j][tid] : 0.0f);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < (batched_reduce ? 0 : ncols_dst); ++j) {
        sumf[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf[j]);
        if (block_size > warp_size) {
            if (tid % warp_size == 0) {
                buf_iw[tid/warp_size] = sumf[j];
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf[j]);
            }
            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }
    float value = sumf[tid];
    if (!gb_beta) {
        // mul_mat_vec_f's gate_beta epilogue (add_softplus_mul_bcast_f32 on the stored value)
        const float xb = value + gb.dt[row];
        value = ((xb > 20.0f) ? xb : log1pf(expf(xb))) * gb.a[row];
    } else {
        value = 1.0f / (1.0f + expf(-value));   // unary.cu's op_sigmoid of the value the beta row would store
    }
    dst[tid*gb.stride_col_dst + row] = value;
}

// The window-form decision at CONT node i (a pure function of the graph and its data pointers, so the tail store's CPY
// earlier in the graph and the CONT itself decide the same way): gm matched, gm.from_win set, and `last` = the number of
// nodes to skip after i (through the q / k norm pair when it folds into na, else through the SILU).
// row != nullptr: the replay-row form (its row_* fields are taken into gm, and the norm fold is checked against what it reads).
static bool gdn_conv_win_decide(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_match & gm,
        gdn_conv_norm_args & na, int & last, bool & with_norm, const ggml_cuda_gdn_conv_match * row = nullptr) {
    with_norm = false;
    if (i < 0 || i >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_CONT) return false;
    int j = i + 1;
    while (j < cgraph->n_nodes && j < i + 4 && gdn_conv_noop(cgraph->nodes[j])) ++j; // the CONCAT within 4 nodes, as gdn_conv_check looks back
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_CONCAT || !ggml_cuda_gdn_conv_match_at_concat(cgraph, j, gm) ||
            gm.cont_idx != i || gm.conv_idx != j + 1) {
        return false;
    }
    if (row != nullptr) {
        gm.row_cache = row->row_cache; gm.row_ids = row->row_ids; gm.row_cols = row->row_cols;
        gm.row_offs  = row->row_offs;  gm.row_cs  = row->row_cs;
    }
    gm.from_win = true;
    const int nl = gdn_conv_norm_match(cgraph, gm, na, &ctx);
    if (nl > 0 && gdn_conv_norm_wave_ok(gm)) {
        return false; // the prefill wave form reads the transposed state (m.state): the CONT runs and the CONCAT takes it
    }
    if (nl > 0) {
        last = nl - i;
        with_norm = true;
        return true;
    }
    if (gm.T == 1) {
        return false; // decode takes the direct conv only with the norm fold (gdn_conv_decode_ok): leave it to the CONCAT
    }
    last = (j + 2) - i; // through the SILU
    return true;
}

// a recorded replay-row form as the row_* fields of a match (all nullptr when none is recorded)
static ggml_cuda_gdn_conv_match gdn_conv_row_of(const ggml_backend_cuda_context::gdn_conv_row_rec & r) {
    ggml_cuda_gdn_conv_match m;
    m.row_cache = r.cache; m.row_ids = r.ids; m.row_cols = r.cols; m.row_offs = r.offs; m.row_cs = r.cs;
    return m;
}

static bool gdn_conv_tail_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_CONV_REPLAY_TAIL"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// build_conv_state_replay's tail store for the window-form match gm: CPY(CONCAT(VIEW(win, last nw cols), VIEW(x, T cols), 1),
// hist_dst) somewhere before the CONT (cc_idx, cpy_idx).  Fills gm.tail_*.  Live data pointers: compute time only.  Takes only
// the form with a window part (nw > 0, a verify / decode ubatch); every node between the CPY and the CONT must leave the
// cache row, the window and x alone.
static bool gdn_conv_tail_match(const ggml_cgraph * cgraph, ggml_cuda_gdn_conv_match & gm, int & cc_idx, int & cpy_idx) {
    gm.tail_n = 0;
    if (!gm.from_win || gm.state_win == nullptr || gm.cont_idx < 0 || gm.T > 128) return false;
    const ggml_tensor * win = gm.state_win;
    const int64_t C = gm.C, T = gm.T;
    cpy_idx = -1;
    for (int k = gm.cont_idx - 1; k >= 0 && k >= gm.cont_idx - 64; --k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_CPY && t->src[0] && t->src[0]->op == GGML_OP_CONCAT && t->src[0]->src[0] &&
                t->src[0]->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0]->view_src == win) {
            cpy_idx = k;
            break;
        }
    }
    if (cpy_idx < 0) return false;
    const ggml_tensor * cpy = cgraph->nodes[cpy_idx];
    const ggml_tensor * cc  = cpy->src[0];
    const ggml_tensor * dst = cpy->src[1];
    const ggml_tensor * vw  = cc->src[0];
    const ggml_tensor * vx  = cc->src[1];
    cc_idx = -1;
    for (int k = cpy_idx - 1; k >= 0 && k >= cpy_idx - 4; --k) {
        if (cgraph->nodes[k] == cc) { cc_idx = k; break; }
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) break;
    }
    if (cc_idx < 0 || ggml_get_op_params_i32(cc, 0) != 1 || ggml_node_get_use_count(cgraph, cc_idx) != 1 ||
            (cc->flags & GGML_TENSOR_FLAG_OUTPUT) || cc->type != GGML_TYPE_F32) return false;
    for (int k = cc_idx + 1; k < cpy_idx; ++k) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) return false;
    }
    const int64_t nw = vw->ne[1];
    // window part: the last nw columns of win; x part: all T columns of x (nw > 0 means n_from_x == T)
    if (nw < 1 || nw > 3 || vw->ne[0] != C || vw->ne[2] != 1 || vw->ne[3] != 1 || vw->nb[0] != sizeof(float) ||
            vw->nb[1] != win->nb[1] || vw->view_offs != (size_t) (3 - nw) * win->nb[1]) return false;
    if (!vx || vx->type != GGML_TYPE_F32 || vx->ne[0] != C || vx->ne[1] != T || vx->ne[2] != 1 || vx->ne[3] != 1 ||
            vx->nb[0] != sizeof(float) || vx->nb[1] != gm.x->nb[1] || vx->data != gm.x->data) return false;
    const int64_t n_dst = nw + T;
    if (cc->ne[0] != C || cc->ne[1] != n_dst || cc->ne[2] != 1 || cc->ne[3] != 1) return false;
    if (!dst || dst->type != GGML_TYPE_F32 || dst->ne[0] != C || dst->ne[1] != n_dst || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] != (size_t) C*sizeof(float) || !dst->data) return false;
    // the history is a gathered copy: the window never lives in the cache
    if (gdn_conv_overlap(dst, win) || gdn_conv_overlap(dst, gm.x) || gdn_conv_overlap(dst, gm.conv_out)) return false;
    // nothing between the store and the CONT reads or writes the cache row, or writes the window or x
    for (int k = cpy_idx + 1; k < gm.cont_idx; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(t)) continue;
        if (t->op == GGML_OP_CONT) return false; // a CONT in between would meet the pending store first (the CONT branch)
        if (gdn_conv_overlap(t, dst) || gdn_conv_overlap(t, win) || gdn_conv_overlap(t, gm.x)) return false;
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
            if (gdn_conv_overlap(t->src[s], dst)) return false;
        }
    }
    gm.tail_dst = const_cast<ggml_tensor *>(dst); gm.tail_col0 = (int) (3 - nw); gm.tail_n = (int) n_dst;
    return true;
}

// At the tail store's CONCAT: when the window-form conv launch at the CONT ahead will write it, the CONCAT and the CPY (and
// the no-op nodes between) launch nothing.  Returns the number of nodes skipped after i.
int ggml_cuda_gdn_conv_tail_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_conv_fusion = [] { const char * e = getenv("GGML_CUDA_DISABLE_CONV_FUSION"); return e != nullptr && std::atoi(e); }();
    const ggml_tensor * cc = cgraph->nodes[i];
    // the store of a recorded replay-row conv (ggml_cuda_gdn_conv_row_decide): it must pend, its window was never gathered
    const bool row_rec = ctx.gdn_row_rec.g1 != nullptr && ctx.gdn_row_rec.tail_cc == cc;
    if (disable_conv_fusion || !gdn_conv_tail_on() || cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 ||
            !cc->src[0] || cc->src[0]->op != GGML_OP_VIEW || !cc->src[0]->view_src || cc->src[0]->view_src->op != GGML_OP_GET_ROWS) {
        GGML_ASSERT(!row_rec && "a replay-row conv's tail store must pend");
        return 0;
    }
    if (!ctx.gdn_deferred_gathers.empty()) {
        const ggml_tensor * root = cc->src[0]->view_src->src[0];
        while (root && root->view_src) root = root->view_src;
        if (std::find(ctx.gdn_deferred_gathers.begin(), ctx.gdn_deferred_gathers.end(), root) != ctx.gdn_deferred_gathers.end()) {
            GGML_ASSERT(!row_rec && "a replay-row conv's tail store must pend");
            return 0;
        }
    }
    const ggml_cuda_gdn_conv_match row = gdn_conv_row_of(ctx.gdn_row_rec);
    for (int k = i + 1; k < cgraph->n_nodes && k <= i + 64; ++k) {
        if (cgraph->nodes[k]->op != GGML_OP_CONT || cgraph->nodes[k]->src[0] == nullptr ||
                cgraph->nodes[k]->src[0]->view_src != cc->src[0]->view_src) continue;
        ggml_cuda_gdn_conv_match gm;
        gdn_conv_norm_args na;
        int last = 0, cc_idx = -1, cpy_idx = -1;
        bool with_norm = false;
        if (!gdn_conv_win_decide(ctx, cgraph, k, gm, na, last, with_norm, row_rec ? &row : nullptr) ||
                !gdn_conv_tail_match(cgraph, gm, cc_idx, cpy_idx) || cc_idx != i) {
            GGML_ASSERT(!row_rec && "a replay-row conv's tail store must pend");
            return 0;
        }
        if (ctx.gdn_tail_pending != nullptr) {
            GGML_ASSERT(!row_rec && "a replay-row conv's tail store must pend");
            return 0; // another store is still waiting for its conv: this one runs as is
        }
        GGML_ASSERT(!row_rec || (cgraph->nodes[k] == ctx.gdn_row_rec.cont && cgraph->nodes[cpy_idx] == ctx.gdn_row_rec.tail_cpy));
        ctx.gdn_tail_pending = cgraph->nodes[cpy_idx];
        return cpy_idx - i;
    }
    GGML_ASSERT(!row_rec && "a replay-row conv's tail store must pend");
    return 0;
}

// GGML_CUDA_GDN_CONV_REPLAY_ROW=0: the replay-row form off (the window and history gathers run, as before)
static bool gdn_conv_row_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_CONV_REPLAY_ROW"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

bool ggml_cuda_gdn_conv_row_pattern(const ggml_cuda_gdn_conv_match & gm, const ggml_tensor *& g1, const ggml_tensor *& cols,
        const ggml_tensor *& ids) {
    const ggml_tensor * g2 = gm.state_win;
    if (g2 == nullptr || g2->op != GGML_OP_GET_ROWS || g2->src[0] == nullptr || g2->src[1] == nullptr ||
            g2->src[1]->type != GGML_TYPE_I32) {
        return false;
    }
    const ggml_tensor * r = g2->src[0];
    while (r->view_src != nullptr) r = r->view_src;
    if (r->op != GGML_OP_GET_ROWS || r->src[0] == nullptr || r->src[1] == nullptr || r->src[0]->type != GGML_TYPE_F32 ||
            r->src[1]->type != GGML_TYPE_I32) {
        return false;
    }
    g1 = r; cols = g2->src[1]; ids = r->src[1];
    return true;
}

// The replay-row form of the rs_replay window form.  build_conv_state_replay gathers the history row G1 = GET_ROWS(cache,
// s_copy), then the window G2 = GET_ROWS(reshape(G1), win_cols); the window-form launch (at the CONT) reads G2 and writes the
// tail store into the cache row.  Here G1 and G2 launch nothing and that launch reads win(c, j) from the cache row s_copy[0],
// history column win_cols[j], channel c, both ids read on the device: the same floats the two copies would have produced.
// Decided ONCE, here at G1 (the first of G1, G2, the tail CONCAT and the CONT in node order), and recorded: G2 is skipped on
// the record, the tail CONCAT must pend and the CONT must launch in the row form (both assert), the launch clears it.
// Conditions: one sequence, one row id, the history is the whole row (n_blk == 1), the window form with its tail store taken
// (nw > 0, one token tile), the gather index shows G2 as G1's only reader and G2's only readers as that CONT and that CONCAT, no
// node between G1 and the CONT writes the cache except the folded tail CPY, the alloc deps of graph_optimize hold win_cols /
// s_copy (the same structure: ggml_cuda_gdn_conv_row_pattern), and nothing written up to the launch's last node overlaps them.
bool ggml_cuda_gdn_conv_row_decide(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int g1_idx,
        const ggml_cuda_gdn_gather_index & idx, ggml_backend_cuda_context::gdn_conv_row_rec * rec, int * why) {
    static const bool disable_conv_fusion = [] { const char * e = getenv("GGML_CUDA_DISABLE_CONV_FUSION"); return e != nullptr && std::atoi(e); }();
    if (why) *why = 0;
    const auto fail = [why](int c) { if (why) *why = c; return false; };
    const ggml_tensor * g1 = cgraph->nodes[g1_idx];
    const auto g = idx.gathers.find(g1);
    if (g == idx.gathers.end() || g->second.n_win != 1) {
        return false;   // not a history gather of the window form
    }
    if (!gdn_conv_row_on() || !gdn_conv_tail_on() || !gdn_conv_enabled() || disable_conv_fusion) return fail(1);
    if (ctx.gdn_row_rec.g1 != nullptr || ctx.gdn_tail_pending != nullptr) return fail(2);
    if (g->second.n_gdn != 0 || g->second.n_concat != 0 || g->second.other_nonwin || g->second.win <= g1_idx) return fail(3);
    const int g2_idx = g->second.win;
    const ggml_tensor * g2 = cgraph->nodes[g2_idx];
    const auto wi = idx.wins.find(g2);
    if (wi == idx.wins.end() || wi->second.n_cont != 1 || wi->second.n_concat != 1 || wi->second.other ||
            wi->second.cont <= g2_idx || wi->second.concat <= g2_idx) return fail(4);
    const int cont_idx = wi->second.cont;
    const int cc       = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4(cc)) return fail(5);

    // scope and addresses, all from the device tensors (-sm tensor: never from model constants)
    const ggml_tensor * cache = g1->src[0];
    const ggml_tensor * ids   = g1->src[1];
    const ggml_tensor * hist  = g2->src[0];
    const ggml_tensor * cols  = g2->src[1];
    if (g1->type != GGML_TYPE_F32 || !ggml_is_contiguous(g1) || g1->ne[1] != 1 || g1->ne[2] != 1 || g1->ne[3] != 1 ||
            cache->type != GGML_TYPE_F32 || cache->nb[0] != sizeof(float) || cache->ne[0] != g1->ne[0] || cache->ne[2] != 1 ||
            cache->ne[3] != 1 || cache->nb[1] % sizeof(float) != 0 ||
            ids->type != GGML_TYPE_I32 || ids->ne[0] != 1 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) return fail(6);
    if (g2->type != GGML_TYPE_F32 || !ggml_is_contiguous(g2) || g2->ne[1] != 3 || g2->ne[2] != 1 || g2->ne[3] != 1 ||
            cols->type != GGML_TYPE_I32 || cols->nb[0] != sizeof(int32_t) || cols->ne[0] != 3 || cols->ne[1] != 1 || cols->ne[2] != 1 ||
            cols->ne[3] != 1 || hist->type != GGML_TYPE_F32 || hist->nb[0] != sizeof(float) || hist->ne[0] != g2->ne[0] ||
            hist->ne[2] != 1 || hist->ne[3] != 1 || hist->nb[1] % sizeof(float) != 0) return fail(6);
    // the history is the whole row (n_blk == 1), from its start
    if ((const char *) hist->data != (const char *) g1->data || hist->ne[0] * hist->ne[1] != g1->ne[0] ||
            hist->nb[1] != (size_t) hist->ne[0] * sizeof(float)) return fail(7);
    ggml_cuda_gdn_conv_match row;
    row.row_cache = cache; row.row_ids = ids; row.row_cols = cols;
    row.row_offs  = 0;     row.row_cs  = (int64_t) (hist->nb[1] / sizeof(float));

    // the window form at the CONT, with its tail store
    ggml_cuda_gdn_conv_match gm;
    gdn_conv_norm_args na;
    int last = 0;
    bool with_norm = false;
    if (!gdn_conv_win_decide(ctx, cgraph, cont_idx, gm, na, last, with_norm, &row)) return fail(8);
    const ggml_tensor * p_g1 = nullptr, * p_cols = nullptr, * p_ids = nullptr;
    if (gm.state_win != g2 || !ggml_cuda_gdn_conv_row_pattern(gm, p_g1, p_cols, p_ids) || p_g1 != g1 || p_cols != cols ||
            p_ids != ids || gm.C != hist->ne[0]) return fail(9);
    int cc_idx = -1, cpy_idx = -1;
    if (!gdn_conv_tail_match(cgraph, gm, cc_idx, cpy_idx) || cc_idx != wi->second.concat || gm.tail_n < 1 || gm.T > 128) return fail(10);
    // the tail CONCAT must be inside the scan ggml_cuda_gdn_conv_tail_try_fuse makes for its CONT (64 nodes): farther, it
    // could not pend, and a record would abort instead of declining
    if (cont_idx - cc_idx > 64) return fail(10);
    // the graph loop skips nodes without the COMPUTE flag: every node the record names must run
    for (const int k : { g2_idx, cc_idx, cpy_idx, cont_idx }) {
        if ((cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return fail(9);
    }
    // the tail destination has the window's channel layout within its row (the same cache tensor)
    const ggml_tensor * cache_root = cache;
    while (cache_root->view_src != nullptr) cache_root = cache_root->view_src;
    const ggml_tensor * dst_root = gm.tail_dst;
    while (dst_root->view_src != nullptr) dst_root = dst_root->view_src;
    const ptrdiff_t dst_offs = (const char *) gm.tail_dst->data - (const char *) cache->data;
    if (dst_root != cache_root || gm.tail_dst->nb[0] != hist->nb[0] || gm.tail_dst->nb[1] != hist->nb[1] || dst_offs < 0 ||
            (size_t) dst_offs % cache->nb[1] != row.row_offs) return fail(11);
    // the alloc deps graph_optimize registered for this structure: through the conv output, and through the norm pair it folds
    if (with_norm && ggml_cuda_gdn_conv_norm_hold_until(cgraph, gm) == nullptr) return fail(12);
    // the row is read at the CONT instead of at G1: nothing in between may write the cache, but the store the launch takes
    const auto wr = idx.writers.find(cache_root);
    if (wr != idx.writers.end()) {
        for (const int j : wr->second) {
            if (j > g1_idx && j < cont_idx && j != cpy_idx) return fail(13);
        }
    }
    // one pending tail store at a time: no other store of that shape between G1 and the CONT
    for (int k = g1_idx + 1; k < cont_idx; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (k != cc_idx && t->op == GGML_OP_CONCAT && ggml_get_op_params_i32(t, 0) == 1 && t->src[0] &&
                t->src[0]->op == GGML_OP_VIEW && t->src[0]->view_src && t->src[0]->view_src->op == GGML_OP_GET_ROWS) return fail(14);
    }
    // win_cols / s_copy are read at the launch: nothing written from G2 through its last node may overlap them
    for (int k = g2_idx + 1; k <= cont_idx + last && k < cgraph->n_nodes; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (ggml_is_empty(t) || ggml_cuda_is_view_or_noop(t)) continue;
        if (gdn_conv_overlap(t, cols) || gdn_conv_overlap(t, ids)) return fail(15);
    }
    if (rec != nullptr) {
        rec->g1 = g1; rec->g2 = g2; rec->tail_cc = cgraph->nodes[cc_idx]; rec->tail_cpy = cgraph->nodes[cpy_idx];
        rec->cont = cgraph->nodes[cont_idx];
        rec->cache = cache; rec->ids = ids; rec->cols = cols; rec->offs = row.row_offs; rec->cs = row.row_cs;
    }
    return true;
}

// The window-form conv (the same body as gdn_conv_front_gb_kernel) and the Q8_0 merged gate / beta rows of the chain after it in
// ONE launch.  Blocks [0, nconv) are the conv, blocks [nconv, nconv + H) the rows exactly as ssm_gate_beta_fused_q8_0<8, NC>
// computes them (ssm_gate_beta_q8_0_row, the same source; its block (32, 8) is this block's 256 threads, warp = tid / 32).
// Blocks past nconv + H are grid-stall padding.
template <int TT, bool fuse_norm, bool from_row, int NC, int NW>
static __global__ void __launch_bounds__(256) gdn_conv_front_q8gb_kernel(const float * state, const float * __restrict__ x,
        const float * __restrict__ w, float * __restrict__ y, const int C, const int T, const gdn_conv_snap_args snap,
        const gdn_conv_norm_args norm, const int32_t * __restrict__ state_ids, const int64_t state_row, const int64_t xs,
        const int nconv, const ggml_cuda_gate_beta_q8_rows gb, const ggml_cuda_rows_copy_args rc, const int rc_nch) {
    if ((int) blockIdx.x < nconv) {
        constexpr bool apply_silu = true;
        constexpr bool state_t    = true;
#define GDN_CONV_BX blockIdx.x
#define GDN_CONV_BY blockIdx.y
#define GDN_CONV_STATE(c, j) (from_row ? state[(size_t) snap.row_cols[j] * snap.row_cs + (c)] : \
                              (state_t ? state[(size_t) (j) * C + (c)] : state[(c) * 3 + (j)]))
#include "gdn-conv-body.inc"
#undef GDN_CONV_STATE
#undef GDN_CONV_BX
#undef GDN_CONV_BY
        return;
    }
    const int r = (int) blockIdx.x - nconv;
    if (r >= gb.nrows) {
        // then the pending-input gather copies (one block per 1024-column chunk of a member row), as k_get_rows_batch_f32
        // copies them
        constexpr int chunk = 1024;
        const int b = r - gb.nrows;
        if (b >= rc.n*(int) rc.nrows*rc_nch) {
            return;   // grid-stall padding
        }
        const int     m  = b / ((int) rc.nrows*rc_nch);
        const int     q  = b % ((int) rc.nrows*rc_nch);
        const int64_t rr = q / rc_nch;
        const int64_t c0 = (int64_t) (q % rc_nch) * chunk;
        const float * s  = (const float *) (rc.src[m] + (int64_t) rc.ids[rr] * rc.nb01[m]);
        float *       d  = (float *) (rc.dst[m] + rr * rc.nb1[m]);
        const int64_t c1 = rc.ncols[m] < c0 + chunk ? rc.ncols[m] : c0 + chunk;
        for (int64_t c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
            d[c] = s[c];
        }
        return;
    }
    ssm_gate_beta_q8_0_row<NW, NC>(r, (int) threadIdx.x / 32, (int) threadIdx.x % 32, gb.x_alpha, gb.x_beta, gb.y, gb.dt, gb.a,
                                  gb.dst_gate, gb.dst_beta, gb.nrows, gb.ncols_x, gb.stride_col_y);
}

// The window-form conv launch at CONT node i (match gm, norm fold na or nullptr, fused through node i + last) together with
// the F32 gate / beta chain after it and its beta SIGMOID: returns the SIGMOID's index, or 0 with *why set (nothing
// launched; the caller launches the conv alone and the chain runs as before).  Called after the tail store and the
// replay-row record were settled exactly as for the conv alone.  Decided here, once, from the graph and its data pointers:
// the chain must be the one ggml_cuda_gdn_conv_front_gb_chain finds from the structure (so graph_optimize held the conv's
// inputs, its output, the CONCAT and the chain's input until the SIGMOID), every input of the chain must be computed before
// the CONT (no node from the CONT up to the chain produces one), the F32 pair launch would be the 256-thread mul_mat_vec_f
// for these 1..4 tokens, and the chain's two outputs must not overlap anything the conv reads or writes (the window or the
// cache row and its ids, x, the conv weights, conv_out, the norm outputs, the tail store), the chain's inputs, or each other.
static int gdn_conv_front_gb_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_cuda_gdn_conv_match & m, const gdn_conv_norm_args * na, int last, int & why,
        const ggml_cuda_rows_copy_args * rc_in, int & rc_taken) {
    why = 1;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!gdn_front_gb_on() || !m.from_win || m.snap || m.T < 1 || m.T > 4 || m.C % 256 != 0 ||
            (!GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4(cc))) {
        return 0;
    }
    why = 2;
    const int a = gdn_front_gb_next(cgraph, i + last);
    if (a < 0 || ggml_cuda_gdn_conv_front_gb_chain(cgraph, m) != a) {
        return 0;
    }
    why = 3;
    ggml_cuda_gate_beta_f32_rows gb;
    if (ggml_cuda_gate_beta_bf16_try_fuse(ctx, cgraph, a, &gb) != 7 || gb.ncols_dst != (int) m.T) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[a + 4];
    const ggml_tensor * sg  = cgraph->nodes[a + 8];
    if ((sg->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || sg->data == nullptr ||
            ggml_nelements(sg) != (int64_t) gb.nrows * gb.ncols_dst || gb.stride_col_dst != gb.nrows) {
        return 0;
    }
    gb.dst_beta = (float *) sg->data;   // the SIGMOID's tensor: [nrows, T] contiguous, as the beta projection
    // the chain's inputs are ready at the CONT: none is produced from the CONT up to the chain
    why = 4;
    {
        const auto root_of = [](const ggml_tensor * t) { while (t->view_src) t = t->view_src; return t; };
        const ggml_tensor * add = cgraph->nodes[a + 2];
        const ggml_tensor * dt  = add->src[0] == cgraph->nodes[a + 1] ? add->src[1] : add->src[0];
        const ggml_tensor * sa  = mul->src[0] == cgraph->nodes[a + 3] ? mul->src[1] : mul->src[0];
        const ggml_tensor * ins[5] = { root_of(cgraph->nodes[a]->src[1]), root_of(cgraph->nodes[a]->src[0]),
                                       root_of(cgraph->nodes[a + 6]->src[0]), root_of(dt), root_of(sa) };
        for (int k = i; k < a; ++k) {
            for (const ggml_tensor * t : ins) {
                if (cgraph->nodes[k] == t) {
                    return 0;
                }
            }
        }
    }
    // the outputs, written at the CONT now: nothing the conv reads or writes, nothing the chain reads, not each other
    why = 5;
    const auto ov = [](const void * p, size_t np, const void * q, size_t nq) {
        const uintptr_t p0 = (uintptr_t) p, q0 = (uintptr_t) q;
        return p != nullptr && q != nullptr && p0 < q0 + nq && q0 < p0 + np;
    };
    const auto ovt = [&ov](const void * p, size_t np, const ggml_tensor * t) {
        if (t == nullptr || t->data == nullptr) {
            return false;
        }
        uintptr_t lo, hi;
        gdn_conv_span(t, lo, hi);
        return ov(p, np, (const void *) lo, hi - lo);
    };
    const size_t nout  = (size_t) gb.nrows * gb.ncols_dst * sizeof(float);
    const size_t nnorm = na ? (size_t) na->nk*128*m.T*sizeof(float) : 0;
    const size_t ny    = ((size_t) (gb.ncols_dst - 1)*gb.stride_col_y2 + gb.ncols2) * 2 * sizeof(float);
    const ggml_tensor * reads[] = { m.x, m.w, m.row_cache ? m.row_cache : m.state_win, m.row_ids, m.row_cols, m.tail_dst,
                                    m.conv_out, cgraph->nodes[a]->src[0], cgraph->nodes[a + 6]->src[0] };
    for (const void * o : { (const void *) gb.dst_alpha, (const void *) gb.dst_beta }) {
        for (const ggml_tensor * t : reads) {
            if (ovt(o, nout, t)) {
                return 0;
            }
        }
        if ((na && (ov(o, nout, na->dst0, nnorm) || ov(o, nout, na->dst1, nnorm))) || ov(o, nout, gb.y, ny) ||
                ov(o, nout, gb.dt, gb.nrows*sizeof(float)) || ov(o, nout, gb.a, gb.nrows*sizeof(float))) {
            return 0;
        }
    }
    if (ov(gb.dst_alpha, nout, gb.dst_beta, nout)) {
        return 0;
    }
    // the chain's inputs (y, dt, a, both weights) against what the conv writes (the plain order ran the conv first)
    {
        uintptr_t w0lo, w0hi, w1lo, w1hi;
        gdn_conv_span(cgraph->nodes[a]->src[0], w0lo, w0hi);
        gdn_conv_span(cgraph->nodes[a + 6]->src[0], w1lo, w1hi);
        const struct { const void * p; size_t n; } ins[] = {
            { gb.y, ny }, { gb.dt, gb.nrows*sizeof(float) }, { gb.a, gb.nrows*sizeof(float) },
            { (const void *) w0lo, w0hi - w0lo }, { (const void *) w1lo, w1hi - w1lo } };
        for (const auto & in : ins) {
            if (ovt(in.p, in.n, m.conv_out) || ovt(in.p, in.n, m.tail_dst) ||
                    (na && (ov(in.p, in.n, na->dst0, nnorm) || ov(in.p, in.n, na->dst1, nnorm)))) {
                return 0;
            }
        }
    }
    why = 0;

    // the pending-input gather copies a GET_ROWS batch left to this launch (ggml_cuda_get_rows_batch_try_fuse), as the Q8_0
    // arm takes them: their destinations overlap nothing the launch reads or writes (nor each other: checked at the batch),
    // and their sources and ids nothing it writes.  Not accepted: they launch right ahead of this launch, as in the plain order.
    ggml_cuda_rows_copy_args rc{};
    if (rc_in != nullptr) {
        const ggml_tensor * touched[] = { m.x, m.w, m.row_cache ? m.row_cache : m.state_win, m.row_ids, m.row_cols, m.tail_dst,
                                          m.conv_out, cgraph->nodes[a]->src[0], cgraph->nodes[a + 6]->src[0] };
        const ggml_tensor * written[] = { m.tail_dst, m.conv_out };
        const struct { const void * p; size_t n; } touched_p[] = {
            { gb.y, ny }, { gb.dt, gb.nrows*sizeof(float) }, { gb.a, gb.nrows*sizeof(float) },
            { gb.dst_alpha, nout }, { gb.dst_beta, nout }, { na ? na->dst0 : nullptr, nnorm }, { na ? na->dst1 : nullptr, nnorm } };
        const struct { const void * p; size_t n; } written_p[] = {
            { gb.dst_alpha, nout }, { gb.dst_beta, nout }, { na ? na->dst0 : nullptr, nnorm }, { na ? na->dst1 : nullptr, nnorm } };
        const size_t nids = (size_t) rc_in->nrows*sizeof(int32_t);
        bool ok = rc_in->n > 0;
        for (int k = 0; ok && k < rc_in->n; ++k) {
            const size_t nd = (size_t) ((rc_in->nrows - 1)*rc_in->nb1[k] + rc_in->ncols[k]*(int64_t) sizeof(float));
            for (const ggml_tensor * t : touched) {
                ok = ok && !ovt(rc_in->dst[k], nd, t);
            }
            for (const auto & tp : touched_p) {
                ok = ok && !ov(rc_in->dst[k], nd, tp.p, tp.n);
            }
            for (const ggml_tensor * t : written) {
                ok = ok && !ovt(rc_in->src[k], rc_in->srcn[k], t) && !ovt(rc_in->ids, nids, t);
            }
            for (const auto & wp : written_p) {
                ok = ok && !ov(rc_in->src[k], rc_in->srcn[k], wp.p, wp.n) && !ov(rc_in->ids, nids, wp.p, wp.n);
            }
        }
        if (ok) {
            rc = *rc_in;
            rc_taken = 2;
        } else {
            ggml_cuda_rows_copy_launch(*rc_in, ctx.stream());
            rc_taken = 1;
        }
    }

    constexpr int TT = 128;
    GGML_ASSERT(m.T <= TT);   // one token tile: grid.y == 1
    gdn_conv_snap_args snap{};
    if (m.tail_n > 0) {
        snap.tail_dst = (float *) m.tail_dst->data; snap.tail_col0 = m.tail_col0; snap.tail_n = m.tail_n;
    }
    const float *   state     = (const float *) m.state_win->data;
    const int32_t * state_ids = nullptr;
    int64_t         state_row = 0;
    if (m.row_cache != nullptr) {
        // the replay-row form, as ggml_cuda_gdn_conv_direct
        GGML_ASSERT(m.tail_n > 0 && m.row_ids != nullptr && m.row_cols != nullptr);
        state     = (const float *) ((const char *) m.row_cache->data + m.row_offs);
        state_ids = (const int32_t *) m.row_ids->data;
        state_row = (int64_t) (m.row_cache->nb[1] / sizeof(float));
        snap.row_cols = (const int32_t *) m.row_cols->data; snap.row_cs = m.row_cs;
    }
    const int nconv = (int) (m.C / 256);
    int rc_nch = 1;   // 1024-column chunks per member row (the widest member)
    for (int k = 0; k < rc.n; ++k) {
        rc_nch = std::max(rc_nch, (int) ((rc.ncols[k] + 1023) / 1024));
    }
    dim3 grid((unsigned) (nconv + 2*gb.nrows + rc.n*rc.nrows*rc_nch), 1, 1);
    const dim3 block(256, 1, 1);
    if (ggml_cuda_grid_stall_pad(grid, block, "gdn_conv_front_gb")) {
        grid.x++;
    }
    grid.x += ggml_cuda_rdna3_wave_stall_pad(grid, block);
    const gdn_conv_norm_args nrm = na ? *na : gdn_conv_norm_args{};
    const auto launch = [&](auto nc_tag) {
        constexpr int NC = decltype(nc_tag)::value;
        if (na && m.row_cache) {
            gdn_conv_front_gb_kernel<TT, true, true, NC><<<grid, block, 0, ctx.stream()>>>(state, (const float *) m.x->data,
                (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, nrm, state_ids, state_row, m.xs, nconv, gb, rc, rc_nch);
        } else if (na) {
            gdn_conv_front_gb_kernel<TT, true, false, NC><<<grid, block, 0, ctx.stream()>>>(state, (const float *) m.x->data,
                (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, nrm, state_ids, state_row, m.xs, nconv, gb, rc, rc_nch);
        } else if (m.row_cache) {
            gdn_conv_front_gb_kernel<TT, false, true, NC><<<grid, block, 0, ctx.stream()>>>(state, (const float *) m.x->data,
                (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, nrm, state_ids, state_row, m.xs, nconv, gb, rc, rc_nch);
        } else {
            gdn_conv_front_gb_kernel<TT, false, false, NC><<<grid, block, 0, ctx.stream()>>>(state, (const float *) m.x->data,
                (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, nrm, state_ids, state_row, m.xs, nconv, gb, rc, rc_nch);
        }
    };
    switch (gb.ncols_dst) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
    return a + 8;
}

// The window-form conv launch at CONT node i together with the Q8_0 merged gate / beta chain after it (2..4 tokens, RDNA3 / RDNA4):
// returns the chain's SIGMOID index, or 0 with *why set (6..10; nothing launched -- the chain's Q8_1 input may have been
// quantized, which its own launch then finds cached).  The same decision shape as gdn_conv_front_gb_try: the chain is the one
// ggml_cuda_gdn_conv_front_q8gb_chain finds (graph_optimize held everything until the SIGMOID), none of its inputs is produced
// from the CONT up to it, and its two outputs (the gate MUL's and the SIGMOID's tensors) overlap nothing the conv reads or
// writes, nothing the chain reads, nor each other.
static int gdn_conv_front_q8gb_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_cuda_gdn_conv_match & m, const gdn_conv_norm_args * na, int last, int & why,
        const ggml_cuda_rows_copy_args * rc_in, int & rc_taken) {
    rc_taken = 0;   // 1: launched ahead of the fused kernel, 2: copied by it
    why = 6;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ctx.gdn_merged_gb || !gdn_front_q8gb_on() || !m.from_win || m.snap || m.T < 2 || m.T > 4 || m.C % 256 != 0 || na == nullptr ||
            !(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
        return 0;
    }
    why = 7;
    const int a = ggml_cuda_gdn_conv_gate_beta_next(cgraph, i + last);
    if (a < 0 || ggml_cuda_gdn_conv_front_q8gb_chain(cgraph, m) != a) {
        return 0;
    }
    const ggml_tensor * ba  = cgraph->nodes[a];
    const ggml_tensor * av  = cgraph->nodes[a + 1];
    const ggml_tensor * add = cgraph->nodes[a + 2];
    const ggml_tensor * sp  = cgraph->nodes[a + 3];
    const ggml_tensor * mul = cgraph->nodes[a + 4];
    const ggml_tensor * sg  = cgraph->nodes[a + 7];
    const ggml_tensor * W   = ba->src[0];
    const ggml_tensor * dt  = add->src[0] == av ? add->src[1] : add->src[0];
    const ggml_tensor * sa  = mul->src[0] == sp ? mul->src[1] : mul->src[0];
    const auto root_of = [](const ggml_tensor * t) { while (t->view_src) t = t->view_src; return t; };
    // the chain's inputs are ready at the CONT: none is produced from the CONT up to the chain
    why = 8;
    {
        const ggml_tensor * ins[4] = { root_of(ba->src[1]), root_of(W), root_of(dt), root_of(sa) };
        for (int k = i; k < a; ++k) {
            for (const ggml_tensor * t : ins) {
                if (cgraph->nodes[k] == t) {
                    return 0;
                }
            }
        }
    }
    // the outputs, written at the CONT now: nothing the conv reads or writes, nothing the chain reads, not each other
    why = 9;
    if ((mul->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (sg->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            mul->data == nullptr || sg->data == nullptr) {
        return 0;
    }
    {
        const size_t nnorm = (size_t) na->nk*128*m.T*sizeof(float);
        const auto ov = [](const void * p, size_t np, const void * q, size_t nq) {
            const uintptr_t p0 = (uintptr_t) p, q0 = (uintptr_t) q;
            return p != nullptr && q != nullptr && p0 < q0 + nq && q0 < p0 + np;
        };
        const ggml_tensor * reads[] = { m.x, m.w, m.row_cache ? m.row_cache : m.state_win, m.row_ids, m.row_cols, m.tail_dst,
                                        m.conv_out, W, dt, sa };
        for (const ggml_tensor * o : { mul, sg }) {
            for (const ggml_tensor * t : reads) {
                if (t != nullptr && t->data != nullptr && gdn_conv_overlap(o, t)) {
                    return 0;
                }
            }
            if (ov(o->data, ggml_nbytes(o), na->dst0, nnorm) || ov(o->data, ggml_nbytes(o), na->dst1, nnorm)) {
                return 0;
            }
        }
        if (gdn_conv_overlap(mul, sg)) {
            return 0;
        }
        // the chain's leaves against what the conv writes (the plain order ran the conv first)
        for (const ggml_tensor * in : { (const ggml_tensor *) ba->src[1], W, dt, sa }) {
            if (gdn_conv_overlap(in, m.conv_out) || (m.tail_dst && gdn_conv_overlap(in, m.tail_dst)) ||
                    ov(in->data, ggml_nbytes(in), na->dst0, nnorm) || ov(in->data, ggml_nbytes(in), na->dst1, nnorm)) {
                return 0;
            }
        }
    }
    // the pending-input gather copies the GET_ROWS batch left to this launch: their destinations overlap nothing the launch
    // reads or writes (nor each other: checked at the batch), and their sources and ids nothing it writes
    ggml_cuda_rows_copy_args rc{};
    if (rc_in != nullptr) {
        const auto ovp = [](const void * p, size_t np, const void * q, size_t nq) {
            const uintptr_t p0 = (uintptr_t) p, q0 = (uintptr_t) q;
            return p != nullptr && q != nullptr && p0 < q0 + nq && q0 < p0 + np;
        };
        const auto ovt = [&ovp](const void * p, size_t np, const ggml_tensor * t) {
            if (t == nullptr || t->data == nullptr) {
                return false;
            }
            uintptr_t lo, hi;
            gdn_conv_span(t, lo, hi);
            return ovp(p, np, (const void *) lo, hi - lo);
        };
        const size_t nnorm = (size_t) na->nk*128*m.T*sizeof(float);
        const ggml_tensor * touched[] = { m.x, m.w, m.row_cache ? m.row_cache : m.state_win, m.row_ids, m.row_cols, m.tail_dst,
                                          m.conv_out, W, dt, sa, ba->src[1], mul, sg };
        const ggml_tensor * written[] = { m.tail_dst, m.conv_out, mul, sg };
        bool ok = rc_in->n > 0;
        for (int k = 0; ok && k < rc_in->n; ++k) {
            const size_t nd = (size_t) ((rc_in->nrows - 1)*rc_in->nb1[k] + rc_in->ncols[k]*(int64_t) sizeof(float));
            for (const ggml_tensor * t : touched) {
                ok = ok && !ovt(rc_in->dst[k], nd, t);
            }
            ok = ok && !ovp(rc_in->dst[k], nd, na->dst0, nnorm) && !ovp(rc_in->dst[k], nd, na->dst1, nnorm);
        }
        for (const ggml_tensor * t : written) {
            for (int k = 0; ok && k < rc_in->n; ++k) {
                ok = !ovt(rc_in->src[k], rc_in->srcn[k], t) && !ovt(rc_in->ids, (size_t) rc_in->nrows*sizeof(int32_t), t);
            }
        }
        for (int k = 0; ok && k < rc_in->n; ++k) {
            ok = !ovp(rc_in->src[k], rc_in->srcn[k], na->dst0, nnorm) && !ovp(rc_in->src[k], rc_in->srcn[k], na->dst1, nnorm) &&
                 !ovp(rc_in->ids, (size_t) rc_in->nrows*sizeof(int32_t), na->dst0, nnorm) &&
                 !ovp(rc_in->ids, (size_t) rc_in->nrows*sizeof(int32_t), na->dst1, nnorm);
        }
        if (ok) {
            rc = *rc_in;
        }
    }
    const auto copies_first = [&]() {
        // the copies that do not ride on this launch run ahead of it, as in the plain order
        if (rc_in != nullptr && rc.n == 0) {
            ggml_cuda_rows_copy_launch(*rc_in, ctx.stream());
            rc_taken = 1;
        }
    };
    // last: the chain's own checks, the 8-warp block, and its Q8_1 input (quantized now if not cached)
    why = 10;
    ggml_cuda_gate_beta_q8_rows gb;
    if (ggml_cuda_gate_beta_merged_try_fuse(ctx, cgraph, a, nullptr, &gb) != 7 || gb.ncols != (int) m.T ||
            gb.dst_gate != (float *) mul->data || gb.dst_beta != (float *) sg->data) {
        return 0;
    }
    why = 0;
    copies_first();

    constexpr int TT = 128;
    GGML_ASSERT(m.T <= TT);   // one token tile: grid.y == 1
    gdn_conv_snap_args snap{};
    if (m.tail_n > 0) {
        snap.tail_dst = (float *) m.tail_dst->data; snap.tail_col0 = m.tail_col0; snap.tail_n = m.tail_n;
    }
    const float *   state     = (const float *) m.state_win->data;
    const int32_t * state_ids = nullptr;
    int64_t         state_row = 0;
    if (m.row_cache != nullptr) {
        // the replay-row form, as ggml_cuda_gdn_conv_direct
        GGML_ASSERT(m.tail_n > 0 && m.row_ids != nullptr && m.row_cols != nullptr);
        state     = (const float *) ((const char *) m.row_cache->data + m.row_offs);
        state_ids = (const int32_t *) m.row_ids->data;
        state_row = (int64_t) (m.row_cache->nb[1] / sizeof(float));
        snap.row_cols = (const int32_t *) m.row_cols->data; snap.row_cs = m.row_cs;
    }
    const int nconv = (int) (m.C / 256);
    int rc_nch = 1;   // 1024-column chunks per member row (the widest member)
    for (int k = 0; k < rc.n; ++k) {
        rc_nch = std::max(rc_nch, (int) ((rc.ncols[k] + 1023) / 1024));
    }
    dim3 grid((unsigned) (nconv + gb.nrows + rc.n*rc.nrows*rc_nch), 1, 1);
    const dim3 block(256, 1, 1);
    if (ggml_cuda_grid_stall_pad(grid, block, "gdn_conv_front_q8gb")) {
        grid.x++;
    }
    grid.x += ggml_cuda_rdna3_wave_stall_pad(grid, block);
    const gdn_conv_norm_args nrm = *na;
    const auto launch = [&](auto nc_tag, auto nw_tag) {
        constexpr int NC = decltype(nc_tag)::value;
        constexpr int NW = decltype(nw_tag)::value;
        if (m.row_cache) {
            gdn_conv_front_q8gb_kernel<TT, true, true, NC, NW><<<grid, block, 0, ctx.stream()>>>(state, (const float *) m.x->data,
                (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, nrm, state_ids, state_row, m.xs, nconv, gb, rc, rc_nch);
        } else {
            gdn_conv_front_q8gb_kernel<TT, true, false, NC, NW><<<grid, block, 0, ctx.stream()>>>(state, (const float *) m.x->data,
                (const float *) m.w->data, (float *) m.conv_out->data, (int) m.C, (int) m.T, snap, nrm, state_ids, state_row, m.xs, nconv, gb, rc, rc_nch);
        }
    };
    const auto launch_nc = [&](auto nc_tag) {
        // the row blocks reproduce the plain gate / beta launch's warp count: 8 on RDNA3_0 / RDNA4, 2 on RDNA3_5
        if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
            launch(nc_tag, std::integral_constant<int, 2>{});
        } else {
            launch(nc_tag, std::integral_constant<int, 8>{});
        }
    };
    switch (gb.ncols) {
        case 2: launch_nc(std::integral_constant<int, 2>{}); break;
        case 3: launch_nc(std::integral_constant<int, 3>{}); break;
        case 4: launch_nc(std::integral_constant<int, 4>{}); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
    if (rc.n > 0) {
        rc_taken = 2;
    }
    return a + 7;
}

// Depthwise causal conv1d fusion entry point (GDN).  Returns the number of graph nodes to skip
// when fused, 0 otherwise.  A/B / bisect kill switch: GGML_CUDA_DISABLE_CONV_FUSION=1.
int ggml_cuda_gdn_conv_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disable_conv_fusion = [] { const char * e = getenv("GGML_CUDA_DISABLE_CONV_FUSION"); return e != nullptr && std::atoi(e); }();
    if (disable_conv_fusion) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_CONCAT && node->op != GGML_OP_SSM_CONV && node->op != GGML_OP_CONT) {
        return 0;
    }
    ggml_cuda_gdn_conv_match gm;
    if (node->op == GGML_OP_CONT) {
        // the rs_replay window form (gdn_conv_check): the direct conv runs HERE, reading the window the CONT would transpose,
        // and the CONT, the no-op nodes after it, the CONCAT, SSM_CONV and SILU launch nothing.  Deciding at the CONT keeps it
        // one decision: if this declines, the CONT runs and the CONCAT takes its usual path over the materialized state.
        gdn_conv_norm_args na;
        int last = 0;
        bool with_norm = false;
        // a recorded replay-row conv (ggml_cuda_gdn_conv_row_decide) launches here, in the row form, without deciding again
        const bool row_rec = ctx.gdn_row_rec.g1 != nullptr && ctx.gdn_row_rec.cont == node;
        const ggml_cuda_gdn_conv_match row = gdn_conv_row_of(ctx.gdn_row_rec);
        if (!gdn_conv_win_decide(ctx, cgraph, i, gm, na, last, with_norm, row_rec ? &row : nullptr)) {
            if (ctx.gdn_grb_rec.cont == node) {
                ggml_cuda_rows_copy_launch(ctx.gdn_grb_rec.a, ctx.stream());
                ctx.gdn_grb_rec = {};
            }
            GGML_ASSERT(!row_rec && "a replay-row conv must launch the window form at its CONT");
            GGML_ASSERT(ctx.gdn_tail_pending == nullptr && "a skipped GDN conv tail store needs its window-form conv launch");
            return 0;
        }
        int cc_idx = -1, cpy_idx = -1;
        // the store was skipped at its CONCAT only when the same match held there (an earlier fusion may have taken that
        // node instead: then the store already ran and the kernel must not write it again)
        if (gdn_conv_tail_on() && gdn_conv_tail_match(cgraph, gm, cc_idx, cpy_idx) && ctx.gdn_tail_pending == cgraph->nodes[cpy_idx]) {
            ctx.gdn_tail_pending = nullptr;
        } else {
            GGML_ASSERT(!row_rec && "a replay-row conv needs its pended tail store");
            GGML_ASSERT(ctx.gdn_tail_pending == nullptr && "a skipped GDN conv tail store needs its window-form conv launch");
            gm.tail_n = 0;
        }
        if (row_rec) {
            GGML_ASSERT(gm.state_win == ctx.gdn_row_rec.g2 && cgraph->nodes[cpy_idx] == ctx.gdn_row_rec.tail_cpy && gm.tail_n > 0);
            ctx.gdn_row_rec = {};
        }
        // the pending-input gathers a GET_ROWS batch left to this CONT (ggml_cuda_get_rows_batch_try_fuse): the Q8_0 arm below
        // copies them in its launch; on any other path they launch here first, ahead of the conv, as in the plain order
        const bool grb = ctx.gdn_grb_rec.cont == node;
        const auto grb_first = [&]() {
            if (ctx.gdn_grb_rec.cont == node) {
                ggml_cuda_rows_copy_launch(ctx.gdn_grb_rec.a, ctx.stream());
                ctx.gdn_grb_rec = {};
            }
        };
        // the F32 gate / beta chain after the conv (and its beta SIGMOID) in the same launch, with the pending batch's copies
        // when the batch was recorded for this chain (GGML_CUDA_GDN_FRONT_GB_ROWS)
        int why = 0;
        {
            int grb_taken = 0;
            if (const int sg = gdn_conv_front_gb_try(ctx, cgraph, i, gm, with_norm ? &na : nullptr, last, why,
                                                     grb ? &ctx.gdn_grb_rec.a : nullptr, grb_taken)) {
                if (grb) {
                    GGML_ASSERT(grb_taken > 0 && ctx.gdn_grb_rec.until == sg);
                    ctx.gdn_grb_fold += grb_taken == 2 ? 1 : 0;
                    ctx.gdn_grb_rec = {};
                }
                ctx.gdn_fgb_fold++;
                return sg - i;
            }
        }
        // else the Q8_0 merged gate / beta chain (qwen4exp) in the same launch (its decline reason 8..10 replaces the F32
        // arm's when the Q8_0 chain was found; 6..7 keep the F32 reason)
        if (why <= 2) {
            int why_q8 = 0;
            int grb_taken = 0;
            if (const int sg = gdn_conv_front_q8gb_try(ctx, cgraph, i, gm, with_norm ? &na : nullptr, last, why_q8,
                                                       grb ? &ctx.gdn_grb_rec.a : nullptr, grb_taken)) {
                if (grb) {
                    GGML_ASSERT(grb_taken > 0);
                    ctx.gdn_grb_fold += grb_taken == 2 ? 1 : 0;
                    ctx.gdn_grb_rec = {};
                }
                ctx.gdn_fgb_fold++;
                return sg - i;
            }
            if (why_q8 >= 8) {
                why = why_q8;
            }
        }
        if (ctx.gdn_fgb_decl++ == 0) {
            ctx.gdn_fgb_why = why;
        }
        grb_first();
        ggml_cuda_gdn_conv_direct(ctx, gm, with_norm ? &na : nullptr);
        return last;
    }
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
        if (const int n_nc_cf = ggml_cuda_nc_gdn_conv_front_try(ctx, cgraph, i, gm)) {
            return n_nc_cf;
        }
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

// Shared temporary instrumentation counters (delivery) used by both ggml-cuda.cu and mm.cu.
#pragma once
#include "common-context.cuh"

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

inline int64_t g_pool_us = 0, g_pool_n = 0, g_pool_free_us = 0, g_pool_free_n = 0, g_pool_oom_n = 0;

// TEMP INSTRUMENT (wip/tensor-split-expert-split): per-call host cost + node count of the CUDA
// (exp6/exp7) per-call host cost + node count of the CUDA backend graph_compute,
// the per-op / per-matmul-branch / per-cublas-section / pool breakdown.
inline int64_t g_cb_us[6] = {0}, g_cb_n[6] = {0};
inline char    g_cb_worst[160] = {0}; static int64_t g_cb_worst_us = 0;
// backend's graph_compute.  Under the meta backend this is called once per (subgraph, device), i.e.
// ~648 times per pass with op-offload; with a single device it is called once per pass.
inline int64_t g_cgc_us = 0, g_cgc_nodes = 0, g_cgc_calls = 0;
inline bool    g_cgc_reg = false;
// finer breakdown (wip/tensor-split-expert-split, exp6): where the per-node host cost goes.
inline const bool g_cgc_on       = getenv("GGML_CUDA_GCDBG") != nullptr;
inline const bool g_op_timing_on = getenv("GGML_CUDA_OP_TIMING") != nullptr;
inline const bool g_stream_dbg_on = getenv("GGML_STREAMDBG") != nullptr;
inline const int  g_mmb_mark_log = [] { const char * e = getenv("GGML_CUDA_MMB_MARK_LOG"); return e ? atoi(e) : 0; }();
// Meta/op-offload A/B switch.  This sits on the per-copy staging path (thousands of calls per pass
// under -sm tensor), so it is resolved once instead of per call.
inline const bool g_cuda_splice_env_on = [] {
    const char * e = getenv("GGML_CUDA_SPLICE_GATHER");
    return e == nullptr || atoi(e) != 0;
}();
inline int64_t g_gc_pre_us = 0;    // graph_compute before evaluate_and_capture (q8_1 clear, graph-key probe)
inline int64_t g_ev_pre_us = 0;    // evaluate_and_capture before the main node loop (concurrent events, alloc)
inline int64_t g_ev_rest_us = 0;   // the main node loop + evaluate_and_capture's tail
inline int64_t g_fuse_us = 0;      // inside ggml_cuda_try_fuse
inline int64_t g_fwd_us = 0;       // inside ggml_cuda_compute_forward
inline int64_t g_fuse_calls = 0, g_fwd_calls = 0, g_loop_start = 0;
// per-op-type attribution of the forward cost
// MUL_MAT branch attribution: which branch of ggml_cuda_mul_mat, and how long its call takes.
// The remainder of the op's time is its own predicate chain (should_use_mmvf/mmf/mmvq/mmq, mmb).
inline int64_t g_mm_us[8] = {0};
inline int64_t g_mm_n[8]  = {0};
#define MMB_T(call, k) do { const int64_t t_ = g_cgc_on ? ggml_time_us() : 0; call; \
    if (t_) { g_mm_us[k] += ggml_time_us() - t_; g_mm_n[k]++; } } while (0)
inline int64_t g_opus[GGML_OP_COUNT] = {0};
inline int64_t g_opn[GGML_OP_COUNT] = {0};
inline void g_cgc_dump(void) {
    fprintf(stderr, "CUDAGC calls=%lld nodes=%lld host_total=%.1fms per_node=%.1fus per_call=%.1fus\n",
        (long long) g_cgc_calls, (long long) g_cgc_nodes, g_cgc_us/1000.0,
        g_cgc_nodes ? double(g_cgc_us)/double(g_cgc_nodes) : 0.0,
        g_cgc_calls ? double(g_cgc_us)/double(g_cgc_calls) : 0.0);
    {
        int idx[16]; double best[16];
        for (int k = 0; k < 16; ++k) { idx[k] = -1; best[k] = -1.0; }
        for (int o = 0; o < GGML_OP_COUNT; ++o) {
            if (g_opn[o] == 0) continue;
            double v = g_opus[o]/1000.0;
            for (int k = 0; k < 16; ++k) {
                if (v > best[k]) {
                    for (int m = 15; m > k; --m) { best[m] = best[m-1]; idx[m] = idx[m-1]; }
                    best[k] = v; idx[k] = o; break;
                }
            }
        }
        fprintf(stderr, "CUDAGC_OPS");
        for (int k = 0; k < 16 && idx[k] >= 0; ++k) {
            fprintf(stderr, " %s=%.1fms/%lld(%.1fus)", ggml_op_name((enum ggml_op) idx[k]),
                    best[k], (long long) g_opn[idx[k]], best[k]*1000.0/(double) g_opn[idx[k]]);
        }
        fprintf(stderr, "\n");
    }
    {
        static const char * cbn[5] = {"src0alloc+dequant","src1alloc+cvt","dst_temp","gemm","to_fp32"};
        fprintf(stderr, "CUDAGC_CUBLAS");
        for (int k = 0; k < 5; ++k) if (g_cb_n[k]) fprintf(stderr, " %s=%.1fms/%lld", cbn[k], g_cb_us[k]/1000.0, (long long) g_cb_n[k]);
        fprintf(stderr, " worst=%.1fms(%s)\n", g_cb_worst_us/1000.0, g_cb_worst);
        fprintf(stderr, "CUDAGC_POOL malloc=%.1fms/%lld free=%.1fms/%lld oom=%lld\n",
            g_pool_us/1000.0, (long long) g_pool_n, g_pool_free_us/1000.0, (long long) g_pool_free_n, (long long) g_pool_oom_n);
        static const char * nm[8] = {"mmb","mmvf","mmvfT","mmf","mmvq","mmq","cublas","fwht"};
        fprintf(stderr, "CUDAGC_MATMUL");
        for (int k = 0; k < 8; ++k) {
            if (g_mm_n[k]) fprintf(stderr, " %s=%.1fms/%lld(%.1fus)", nm[k], g_mm_us[k]/1000.0,
                (long long) g_mm_n[k], g_mm_us[k]/1000.0/g_mm_n[k]);
        }
        fprintf(stderr, "\n");
    }
    fprintf(stderr, "CUDAGC_BREAK pre=%.1fms ev_pre=%.1fms ev_rest=%.1fms | fuse=%.1fms/%lld fwd=%.1fms/%lld\n",
        g_gc_pre_us/1000.0, g_ev_pre_us/1000.0, g_ev_rest_us/1000.0,
        g_fuse_us/1000.0, (long long) g_fuse_calls, g_fwd_us/1000.0, (long long) g_fwd_calls);
}
struct cuda_gc_timer {
    int64_t t0; ggml_cgraph * cg;
    cuda_gc_timer(ggml_cgraph * c) : t0(g_cgc_on ? ggml_time_us() : 0), cg(c) {
        if (t0 && !g_cgc_reg) { g_cgc_reg = true; atexit(g_cgc_dump); }
    }
    ~cuda_gc_timer() { if (t0) { g_cgc_us += ggml_time_us() - t0; g_cgc_nodes += cg->n_nodes; g_cgc_calls += 1; } }
};


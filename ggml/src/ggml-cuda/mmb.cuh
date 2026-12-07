#pragma once
#include "common-context.cuh"
#include "common.cuh"

// RDNA4 MXFP4 grouped exact routed-expert path (default ON; GGML_CUDA_MMB_ROUTED_RDNA4=0
// restores stock routed MMQ on RDNA4).  The path uses tail-aware grouped tiling:
// BN=128 full tiles, a BN=96 single-tile band (65..96 rows), and BN=64/32 tails.
inline bool ggml_cuda_nemochonk_env_on(const char * name) {
    const char * e = getenv(name);
    return e == nullptr || e[0] == '\0' || atoi(e) != 0;
}
inline int ggml_cuda_nemochonk_mxfp4_expert_mode() {
    static const int mode = [] {
        return ggml_cuda_nemochonk_env_on("GGML_CUDA_MMB_ROUTED_RDNA4") ? 1 : 0;
    }();
    return mode;
}
inline bool ggml_cuda_nemochonk_mxfp4_expert_debug() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    return on;
}
inline bool ggml_cuda_nemochonk_mxfp4_expert_census() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    return on;
}
// NemoChonk prefill fusion kill switches.  Every bit is ON by default and a bit is cleared by
// its named FEATURE=0 environment variable.  Bit meanings follow the campaign overview:
//   1 xsplit Q8_1 activation cache, 2 indexer mask skip, 4 GDN front 128-thread fold,
//   8 prefill hc read/write+RMS_NORM+BF16 src1, 16/32 indexer filter K-tile bound + half2 pre-dequant,
//   64 split-after-down prefetch, 128 narrow RDNA4 rms_norm, 256 BV=32 GDN scan,
//   512 prefill GDN tail fusion, 1024 KKT K LDS staging, 2048 FFN-act BF16 producer,
//   4096 fused GDN conv + front.
inline int ggml_cuda_nemochonk_step6_mode() {
    static const int mode = [] {
        int m = 0;
        if (ggml_cuda_nemochonk_env_on("GGML_CUDA_MMB_ACT_Q8_XSPLIT"))          m |= 1;
        if (ggml_cuda_nemochonk_env_on("LLAMA_NEMOCHONK_INDEXER_MASK_SKIP"))   m |= 2;
        if (ggml_cuda_nemochonk_env_on("GGML_CUDA_GDN_FRONT_128T"))           m |= 4;
        if (ggml_cuda_nemochonk_env_on("GGML_CUDA_FUSE_HC_PREFILL_NORM"))     m |= 8;
        if (ggml_cuda_nemochonk_env_on("LLAMA_NEMOCHONK_INDEXER_FILTER_OPT")) m |= 16 | 32;
        if (ggml_cuda_nemochonk_env_on("GGML_SCHED_SPLIT_AFTER_DOWN"))        m |= 64;
        if (ggml_cuda_nemochonk_env_on("GGML_CUDA_RMS_NORM_NARROW"))          m |= 128;
        if (ggml_cuda_nemochonk_env_on("GGML_CUDA_GDN_SCAN_BV32"))            m |= 256;
        if (ggml_cuda_nemochonk_env_on("GGML_CUDA_GDN_TAIL_PREFILL"))         m |= 512;
        if (ggml_cuda_nemochonk_env_on("GGML_CUDA_GDN_KKT_STAGE_K"))          m |= 1024;
        if (ggml_cuda_nemochonk_env_on("GGML_CUDA_FFN_ACT_BF16_PRODUCER"))    m |= 2048;
        if (ggml_cuda_nemochonk_env_on("GGML_CUDA_GDN_CONV_FRONT_FUSE"))      m |= 4096;
        return m;
    }();
    return mode;
}
inline bool ggml_cuda_nemochonk_step6_census() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_NEMOCHONK_STEP6_CENSUS");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    return on;
}
bool ggml_cuda_mmb_ffn_act_q8_1_xsplit(ggml_backend_cuda_context & ctx, const ggml_tensor * x,
                                       float scale, float softcap, ggml_tensor * dst);
// MMB: dequant-to-BF16 WMMA GEMM path for IQ4_NL weights on gfx1151 (RDNA3.5). Env-gated: LLAMA_MMB=1, LLAMA_MMB_MIN_T (default 512).
bool ggml_cuda_mmb_supported_mm  (const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device = -1, bool capturing = false);
bool ggml_cuda_mmb_supported_mmid(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);
// Weight/arch/shape subset of ggml_cuda_mmb_supported_mmid used by the MoE expert cache before
// skipping L1 arena D2D copies during prefill staging (guarantees gfx1100/gfx1151 non-exact quant
// types and disabled-MMB configs always receive full staged copies).
bool ggml_cuda_mmb_routed_weight_ok(int device, ggml_type wtype, int64_t K, int64_t E,
                                    const void * arena_ptr = nullptr, size_t expert_stride = 0);
// MMB takes this dense GEMM and reads its activation via the bf16 activation cache (so the
// activation's F32 output is optional).
bool ggml_cuda_mmb_reads_bf16_act(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_mul_mat_mmb   (ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_mul_mat_id_mmb(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
                              const void * l1_arena = nullptr, const int32_t * l1_prs = nullptr, int l1_slots = 0,
                              ggml_tensor * act_dst = nullptr, float act_scale = 0.0f, float act_softcap = 0.0f);
void ggml_cuda_mmb_begin_graph();
// wip/slab-transient-absorption (step 2b-2): release THIS context's activation cache and producer-slot
// buffers at the END of a compute.  They are per-graph anyway (`ggml_cuda_mmb_begin_graph` frees the cache
// at the start of the next one); freeing them at the end instead means no MMB pool block is ever live
// ACROSS a graph boundary, which is what lets the slab's wide band serve them (the band is released at the
// prefill -> decode drop, i.e. between graphs).  The shadow weights (raw cudaMalloc) are NOT touched.
void ggml_cuda_mmb_yield_caches(const ggml_backend_cuda_context * ctx);
// producers that can emit a BF16 copy of an F32 output register it here; returns the BF16 buffer to fill (n elements)
uint16_t * ggml_cuda_mmb_cache_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n);
// BF16 copy of tensor t if one is cached for the current graph (consumers may read it instead of the F32 data)
const uint16_t * ggml_cuda_mmb_cache_lookup(const ggml_tensor * t);
// producer slots (pinned until the next producer of the same kind): 0 = HC normalized stream xn, 1 = HC gate
uint16_t * ggml_cuda_mmb_slot_reserve(ggml_backend_cuda_context & ctx, int slot, const ggml_tensor * t, size_t n);
// Producer-side BF16-copy reserve that honours a graph-assigned dedicated slot (xn).
uint16_t * ggml_cuda_mmb_reserve_auto(ggml_backend_cuda_context & ctx, const ggml_tensor * t, size_t n);
void ggml_cuda_mmb_mark_bf16_slot(const ggml_tensor * t, int slot);
int  ggml_cuda_mmb_bf16_slot(const ggml_tensor * t);
bool ggml_cuda_mmb_bf16_dense_exact_active();
void ggml_cuda_mmb_marks_clear();
// select the mark set used by the mark/lookup helpers below (per backend context; set at the start
// of ggml_backend_cuda_graph_optimize and _graph_compute before any op runs)
void ggml_cuda_mmb_set_active_ctx(const ggml_backend_cuda_context * ctx);
// per-context mark lifecycle: call optimize_begin(key) at the start of graph_optimize (it clears the
// marks when a new graph starts) and compute_done() at the end of graph_compute
bool ggml_cuda_mmb_optimize_begin(const void * graph_key);
void ggml_cuda_mmb_compute_done();
size_t ggml_cuda_mmb_marks_count();
void ggml_cuda_mmb_mark_bf16_only(const ggml_tensor * t);
bool ggml_cuda_mmb_is_bf16_only(const ggml_tensor * t);
// "also emit a BF16 copy" mark (the F32 output stays valid); set by the graph optimizer for MMB
// dense GEMM activations, honoured by the fused rms_norm+mul, fused sigmoid+mul and dsv4_hc_pre.
void ggml_cuda_mmb_mark_bf16_copy(const ggml_tensor * t);
bool ggml_cuda_mmb_wants_bf16_copy(const ggml_tensor * t);
bool ggml_cuda_mmb_gatemix();
bool ggml_cuda_mmb_hc16();
bool ggml_cuda_mmb_active();
// A fusion that stands down for MMB must ask ggml_cuda_mmb_supported_mm()/_supported_mmid() (the top
// of this header), i.e. the same predicate the dispatch uses -- never a weight-type-only test (TODO
// #115; the removed _dense_will_take/_routed_will_take answered only the type question and stood
// down for shapes MMB does not claim, disagreeing with the BF16-only activation marking).
bool ggml_cuda_mmb_down16();
bool ggml_cuda_mmb_res16();
bool ggml_cuda_mmb_blk16();
bool ggml_cuda_hc_gate_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * lo, const ggml_tensor * xn, ggml_tensor * dst, int hc, float scale, float bias, bool use_fma = false);
bool ggml_cuda_mmb_supported_glu(const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * glu);
void ggml_cuda_mul_mat_id_mmb_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * glu,
                                  const void * l1_arena_g = nullptr, const int32_t * l1_prs_g = nullptr, int l1_slots_g = 0,
                                  const void * l1_arena_u = nullptr, const int32_t * l1_prs_u = nullptr, int l1_slots_u = 0);
bool ggml_cuda_mmb_supported_dense_glu(const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * glu, int device = -1, bool capturing = false);
void ggml_cuda_mul_mat_mmb_dense_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, ggml_tensor * glu);
bool ggml_cuda_mmb_ffn_act_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const float scale,
        const float softcap, ggml_tensor * dst, const ggml_tensor * mm, const bool write_dst = true);
void ggml_cuda_mmb_fp8_invalidate_buffer(ggml_backend_buffer_t buffer, int device, const void * base, size_t size);
void ggml_cuda_mmb_fp8_invalidate_range(int device, const void * base, size_t size);
void ggml_cuda_mmb_fp8_note_declined(int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_mmb_fp8_log_census(int device);
void ggml_cuda_mmb_shadow_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * w);
void ggml_cuda_mmb_release_all();

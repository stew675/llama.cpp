typedef float v8f  __attribute__((ext_vector_type(8)));

// Fragment-layout shim.  Both gens compute a 16x16x16 tile with fp32 accumulation; only the lane
// bookkeeping differs (gated_delta_net_chunked_bf16.cu vs ..._gfx11.cu):
//   gfx11: 16 halfs/lane (the whole K row), accumulator m = 2*e + hi
//   gfx12:  8 halfs/lane ("two runs of four": k = 4*hi + {0..3} and 4*hi + 8 + {0..3}), m = 8*hi + e
typedef short    mmb_frag_t      __attribute__((ext_vector_type(8)));
typedef __bf16   mmb_bf16_frag_t __attribute__((ext_vector_type(8)));
typedef _Float16 mmb_f16_frag_t  __attribute__((ext_vector_type(8)));
typedef short mmb_frag_t      __attribute__((ext_vector_type(16)));
typedef short mmb_bf16_frag_t __attribute__((ext_vector_type(16)));
typedef short mmb_f16_frag_t  __attribute__((ext_vector_type(16)));
__global__ void mmb_cvt_f32_bf16(const float * __restrict__ x, uint16_t * __restrict__ y, const size_t n) {
}
__device__ __forceinline__ float gm_mul_rn(const float a, const float b) { float r; asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
__device__ __forceinline__ float gm_mul_rn(const float a, const float b) { return __fmul_rn(a, b); }
static mmb_ctx_state & mmb_state() {
}
static const mmb_arch_cfg & mmb_cfg() {
    /* Key the per-arch config to the cc of the device the kernel runs on, not the primary:
}
static const mmb_arch_cfg & mmb_cfg_for_device(int device) {
}
static T mmb_policy(F resolve) {
}
bool mmb_enabled() {
    // DEFAULT ON (maintainer policy 2026-09-21: a beneficial feature is on by default; the env var
    // exists only to disable it for A/B or debugging).  GGML_CUDA_MMB=0 turns the whole campaign off.
}
int mmb_min_t() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_MIN_T"); return e ? atoi(e) : mmb_cfg_for_device(d).min_t; }); }
// F32 dense weights: historically DEFAULT OFF (the 2026-09-19 session-4 note); SUPERSEDED by the
// shape-aware default below.  Kept only for the measured history: a 16x256 small-M tile was tried
// and is worse (870/847 vs 895/885 t/s -- BN=256 halves the block count).
// F32 dense weights: SHAPE-AWARE, default ON since 2026-09-19.  These GEMMs are tiny-M and both
// paths cost ~2.1 s at pp8192, but they do not agree on WHICH shape each wins.  Measured per shape
// (the launcher grid is ceil(M/128) x ceil(T/128) workgroups, so the launch identity is exact):
//
//   ffn_gate_inp        M=512 K=2560    rocBLAS 2.044 ms   MMB 0.846 ms   -> MMB 2.4x
//   hc_attn/ffn_inject  M=4   K=10240   rocBLAS 1.332 ms   MMB 1.825 ms   -> rocBLAS 1.37x
//   ssm_alpha/beta      M=48  K=2560    rocBLAS 0.359 ms   MMB (slower)   -> rocBLAS
//
// **The discriminator is M alone -- do not "improve" it with a K rule.**  An earlier version of
// this gate also took MMB for long K (>= 4096), expecting the hc inject pair (K=10240) to benefit
// from the WMMA path; profiling it showed the opposite (1.825 vs 1.332 ms/launch) and cost 375 ms.
// The trap that hid it: a first pass bucketed launches by grid alone, and the M<=128 bucket mixed
// hc_inject (760) + ssm (576) + others into one 1.065 ms average, which looked like a win for MMB.
// Split the bucket before believing a per-shape number.
//
// Why rocBLAS wins the small-M/short-K shapes: its MT32x32x8 kernel split-Ks hard (M=512/K=2560
// launches 262144 blocks for ~1.0M outputs, i.e. ~64 threads per output, so it pays partial-sum
// traffic) and loses the 2.4x there; on M=4/K=10240 the 128-row MMB tile wastes WMMA rows and loses.
// Net with the M>=128 rule: 1947 -> ~1537 ms of F32 (about -3 % prefill).
//
// Modes: 0 = off (all rocBLAS), 1 = shape-aware (default), 2 = every F32 GEMM through MMB (the
// pre-2026-09-19 behaviour, kept for A/B).
bool mmb_down16_flag() { return mmb_policy<int>([](int d) { const char * e = getenv("GGML_CUDA_MMB_DOWN16"); return e ? atoi(e) : mmb_cfg_for_device(d).down16; }) != 0; }
void ggml_cuda_mmb_set_active_ctx(const ggml_backend_cuda_context * ctx) { g_mmb_active_ctx = ctx; }
// returns true (and clears the marks) when the active context starts a new graph's optimize pass.
bool ggml_cuda_mmb_optimize_begin(const void * graph_key) {
}
void ggml_cuda_mmb_compute_done() {
}
size_t ggml_cuda_mmb_marks_count() { return mmb_state().bf16_only.size(); }
void ggml_cuda_mmb_mark_bf16_only(const ggml_tensor * t) {
}
bool ggml_cuda_mmb_is_bf16_only(const ggml_tensor * t) { return mmb_state().bf16_only.count(t) > 0; }
void ggml_cuda_mmb_mark_bf16_copy(const ggml_tensor * t) { mmb_state().bf16_copy.insert(t); }
void ggml_cuda_mmb_mark_bf16_slot(const ggml_tensor * t, int slot) { mmb_state().bf16_slot[t] = slot; }
void ggml_cuda_mmb_begin_graph() {
}
void ggml_cuda_mmb_yield_caches(const ggml_backend_cuda_context * ctx) {
}
void ggml_cuda_mmb_release_all() {
}
bool ggml_cuda_mmb_supported_mm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    // Null-safe: the fusion matchers ask this predicate about arbitrary graph node pairs (TODO #115),
    // where a short op with no src[1] can sit in front of a MUL_MAT.
}
bool ggml_cuda_mmb_reads_bf16_act(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
}
bool ggml_cuda_mmb_supported_mmid(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
}
void ggml_cuda_mul_mat_mmb(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
}
bool ggml_cuda_mmb_active() { return mmb_enabled(); }
// NOTE (TODO #115): there is deliberately no type-only "would MMB take this weight" predicate here.
// A fusion that stands down for MMB must ask ggml_cuda_mmb_supported_mm()/_supported_mmid(), the
// predicates the dispatch itself uses -- a weight-type-only answer stands down for shapes MMB does
// not claim (T < mmb_min_t(), n_used > 64, a K that is not a whole super-block count, ...) and,
// worse, disagrees with the graph optimizer's BF16-only activation marking, which may leave a
// preempted reader's F32 buffer unwritten.
bool ggml_cuda_mmb_down16() { return mmb_down16_flag(); }
bool ggml_cuda_mmb_blk16() { return mmb_policy<int>([](int d) { const char * e = getenv("LLAMA_HC_BLK16"); return e ? atoi(e) : mmb_cfg_for_device(d).blk16; }) != 0; }
bool ggml_cuda_mmb_res16() { return mmb_policy<int>([](int d) { const char * e = getenv("LLAMA_HC_RES16"); return e ? atoi(e) : mmb_cfg_for_device(d).res16; }) != 0; }
void ggml_cuda_mul_mat_id_mmb(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
}

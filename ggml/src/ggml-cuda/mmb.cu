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

#include <stdexcept>  // std::runtime_error (MSVC's STL does not pull it in; issue #406)

//
// wip/kv-residency (TODO #117): provider P1 for the KV cache -- a growable VMM region instead of one
// `cudaMalloc` of the whole context.
//
// The KV buffer is allocated BEFORE the movable-boundary slab exists, so `SLAB_INIT` maps `free VRAM -
// reserve` and every token of context comes out of the MoE expert arena 1:1.  A region reserves the KV's VA
// up front and maps physical only for the cells a run reaches, which keeps that arithmetic exact at any
// context length without touching a kernel: the region's base never moves, so a captured graph's baked
// pointers stay valid, and the graph's existing "view is [0, n_kv) cells" contract is exactly the mapped
// extent.
//
// Gated OFF (`LLAMA_KV_REGION=1` enables).  When the backend cannot provide a region -- no VMM, a driver
// refusal, or no such hook at all -- the plain device buffer type is used and the numbers are the old ones.
//

// `n_cells` = the PADDED extent the graph's views use (what must be MAPPED); `n_used` = the cells that
// actually exist (the windowed KV's spill boundary follows THIS -- issue #314 F7).

// Is the region PROVIDER usable at all?  Default yes: the buffer type is only ever taken when a window is
// actually asked for (`--kv-window`, or its `LLAMA_KV_RESIDENT_CELLS` alias), so the default path is the plain device buffer and this
// switch exists for A/B testing and bisection.  `LLAMA_KV_REGION=0` disables the provider outright.
typedef ggml_backend_buffer_type_t (*llama_kv_region_buft_fn)(ggml_backend_dev_t dev);

typedef ggml_backend_buffer_type_t (*llama_kv_pool_mirror_buft_fn)(ggml_backend_dev_t dev);

typedef size_t (*llama_kv_spill_budget_fn)(void);

typedef float (*llama_kv_link_gbps_fn)(ggml_backend_dev_t dev);

// The PCIe link constant every spill cost model divides by: the backend's own calibrated H2D number
// (~28.8 GB/s when the campaign was written, ~55 GB/s after the 2026-10 PCIe rework).  0 = unknown.
typedef float (*llama_kv_spill_read_gbps_fn)(ggml_backend_dev_t dev);

typedef void (*llama_kv_spill_reserve_fn)(size_t bytes);

// What is left of the pinned-spill ceiling for a NEW cache to plan, in bytes (SIZE_MAX = no ceiling).
bool llama_kv_cache::kv_pool_serves(uint32_t n_rows) const {
    // A resolve must not evict a page it claimed in the same launch, so one launch's worth of DISTINCT
    // blocks has to fit the pool.  `n_rows` selections of `blocks_row` blocks each is the conservative
    // bound (they overlap in practice); a wider batch simply takes the cell-indexed path instead.
}
bool llama_kv_cache_context::kv_pool_serves(uint32_t n_rows) const {
}
bool llama_kv_cache::has_kv_pool() const {
}
ggml_tensor * llama_kv_cache::get_k_pool(ggml_context * ctx, int32_t il) const {
}
ggml_tensor * llama_kv_cache::get_v_pool(ggml_context * ctx, int32_t il) const {
}
ggml_tensor * llama_kv_cache::build_kv_pool_resolve(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * wids, int32_t il) const {
}
ggml_tensor * llama_kv_cache::build_kv_pool_drop(ggml_context * ctx, ggml_tensor * wids, int32_t il) const {
    // LLAMA_KV_POOL_DROP=0: the pre-fix behaviour (stale pages after a prefill over resident cells), for A/B only
}
bool llama_kv_cache_context::has_kv_pool() const {
}
ggml_tensor * llama_kv_cache_context::get_k_pool(ggml_context * ctx, int32_t il) const {
}
ggml_tensor * llama_kv_cache_context::get_v_pool(ggml_context * ctx, int32_t il) const {
}
ggml_tensor * llama_kv_cache_context::build_kv_pool_resolve(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * wids, int32_t il) const {
}
ggml_tensor * llama_kv_cache_context::build_kv_pool_drop(ggml_context * ctx, ggml_tensor * wids, int32_t il) const {
}

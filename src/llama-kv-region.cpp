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

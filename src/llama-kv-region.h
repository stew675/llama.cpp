typedef ggml_backend_buffer_type_t (*llama_kv_region_buft_split_fn)(ggml_backend_dev_t dev, size_t cells);

// What a spilled cell costs per decode step, on EVERY device (issue #314 F4): the per-device read rates, ready
// for a message, and the wall time of the whole worst-case spill on a tensor split.
bool llama_kv_region_enabled(void);
ggml_backend_reg_t          llama_kv_region_dev_reg     (ggml_backend_dev_t dev);
ggml_backend_buffer_type_t  llama_kv_region_buft        (ggml_backend_dev_t dev);
ggml_backend_buffer_type_t  llama_kv_region_buft_split  (ggml_backend_dev_t dev, size_t cells);
ggml_backend_buffer_type_t  llama_kv_pool_mirror_buft   (ggml_backend_dev_t dev);
bool                        kv_pool_shared_pool_device  (const llama_model & model);
uint32_t                    kv_pool_cells_request       (int32_t req);
size_t                      llama_kv_region_spill_budget (ggml_backend_dev_t dev);
void                        llama_kv_region_spill_reserve(ggml_backend_dev_t dev, size_t bytes);
llama_kv_spill_cost         llama_kv_region_spill_cost  (const llama_model & model, size_t spill_bytes);
llama_kv_region_grow_fn     llama_kv_region_grow_hook        (void);
llama_kv_pool_grow_fn       llama_kv_pool_mirror_grow_hook   (void);

// wip/adaptive-kv-stream-comparison (DESIGN-overlapped-kv.md §2.5): the overlapped KV stage's DECLARE hook.
// `build_attn` calls it once per attention layer, right after the layer's K/V views are made, so the backend can
// map those view pointers to the region tensors that back them and cycle a staging ring on the layer ordinal.
// `cache` is the llama memory context (an opaque per-cache key); a provider that cannot stage simply does not
// export the proc address, and the hook resolves to nullptr.
extern bool g_kv_region_probe;

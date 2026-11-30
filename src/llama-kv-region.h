



typedef ggml_backend_buffer_type_t (*llama_kv_region_buft_split_fn)(ggml_backend_dev_t dev, size_t cells);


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

// The region PROBE (`llama_kv_region_set_probe`): true while the provider is being asked whether a device can
// host a window, so the cache can print what it found instead of silently falling back.  Shared state, one
// process (the provider is one per process).
extern bool g_kv_region_probe;

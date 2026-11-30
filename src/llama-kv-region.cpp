typedef ggml_backend_buffer_type_t (*llama_kv_region_buft_fn)(ggml_backend_dev_t dev);
typedef ggml_backend_buffer_type_t (*llama_kv_pool_mirror_buft_fn)(ggml_backend_dev_t dev);
typedef size_t (*llama_kv_spill_budget_fn)(void);
typedef float (*llama_kv_link_gbps_fn)(ggml_backend_dev_t dev);
typedef float (*llama_kv_spill_read_gbps_fn)(ggml_backend_dev_t dev);
typedef void (*llama_kv_spill_reserve_fn)(size_t bytes);

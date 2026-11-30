typedef ggml_backend_buffer_type_t (*llama_kv_region_buft_fn)(ggml_backend_dev_t dev);

typedef ggml_backend_buffer_type_t (*llama_kv_pool_mirror_buft_fn)(ggml_backend_dev_t dev);

typedef size_t (*llama_kv_spill_budget_fn)(void);

typedef float (*llama_kv_link_gbps_fn)(ggml_backend_dev_t dev);

// The PCIe link constant every spill cost model divides by: the backend's own calibrated H2D number
// (~28.8 GB/s when the campaign was written, ~55 GB/s after the 2026-10 PCIe rework).  0 = unknown.
typedef float (*llama_kv_spill_read_gbps_fn)(ggml_backend_dev_t dev);

typedef void (*llama_kv_spill_reserve_fn)(size_t bytes);

// What is left of the pinned-spill ceiling for a NEW cache to plan, in bytes (SIZE_MAX = no ceiling).

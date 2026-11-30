typedef ggml_backend_buffer_type_t (*llama_kv_region_buft_split_fn)(ggml_backend_dev_t dev, size_t cells);

// What a spilled cell costs per decode step, on EVERY device (issue #314 F4): the per-device read rates, ready
// for a message, and the wall time of the whole worst-case spill on a tensor split.

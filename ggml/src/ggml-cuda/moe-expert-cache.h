bool moe_cache_preflight(int device, size_t host_expert_bytes, size_t aux_reserve_bytes);
bool moe_cache_residency(int device, int64_t * covered, int64_t * host, int64_t * gather_read);
bool moe_cache_rearm();
bool moe_cache_pending(int device);
void moe_cache_set_host_pool(bool on);
void    moe_cache_set_host_pool_budget(size_t bytes, bool explicit_abs);
void    moe_cache_set_host_fill_mode(int direct);
bool moe_cache_serves_in_place(const struct ggml_tensor * weight, int64_t n_tok, int device);

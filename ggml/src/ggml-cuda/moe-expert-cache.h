int moe_cache_max_tok_dev(int device);
int moe_cache_max_tok();   // the current device's band
#define MOE_EXPERT_CACHE_MAX_TOK (moe_cache_max_tok())
bool moe_cache_enabled();
bool moe_cache_floor_active();
bool moe_cache_preflight(int device, size_t host_expert_bytes, size_t aux_reserve_bytes);
bool moe_cache_gtt_arena();
size_t moe_cache_gtt_arena_floor();
int64_t moe_cache_resident_bytes(int device);
bool moe_cache_residency(int device, int64_t * covered, int64_t * host, int64_t * gather_read);
bool moe_cache_release_arena();
bool moe_cache_shrink_step(int device);
void moe_cache_disable_streaming(const char * why);
bool moe_cache_rearm();
size_t moe_cache_evict_slab_range(int device, void * lo, void * hi);
void moe_cache_validate(const char * where);
bool moe_cache_ready();
bool moe_cache_pending(int device);
bool moe_cache_is_sized();
void moe_cache_set_host_pool(bool on);
bool moe_cache_host_pool_requested();
void    moe_cache_set_host_pool_budget(size_t bytes, bool explicit_abs);
void    moe_cache_set_host_fill_mode(int direct);
bool moe_cache_source_pageable(const void * p);
bool moe_cache_upload_pageable(void * dst, const void * src_host, size_t size, void * stream, int device);
size_t moe_cache_repair_copy(const struct ggml_tensor * weight_cpy, int device, void * stream);
int64_t moe_cache_pass_end(int device);
bool moe_cache_serves_in_place(const struct ggml_tensor * weight, int64_t n_tok, int device);
enum moe_cache_serve_status moe_cache_fusion_launched(enum moe_cache_serve_status status, int kind);
void moe_cache_init(int device);   // lazy, per device; safe to call repeatedly

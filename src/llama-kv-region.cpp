#include <stdexcept>  // std::runtime_error (MSVC's STL does not pull it in; issue #406)
typedef ggml_backend_buffer_type_t (*llama_kv_region_buft_fn)(ggml_backend_dev_t dev);
typedef ggml_backend_buffer_type_t (*llama_kv_pool_mirror_buft_fn)(ggml_backend_dev_t dev);
typedef size_t (*llama_kv_spill_budget_fn)(void);
typedef float (*llama_kv_link_gbps_fn)(ggml_backend_dev_t dev);
typedef float (*llama_kv_spill_read_gbps_fn)(ggml_backend_dev_t dev);
typedef void (*llama_kv_spill_reserve_fn)(size_t bytes);
bool llama_kv_cache::kv_pool_serves(uint32_t n_rows) const {
bool llama_kv_cache_context::kv_pool_serves(uint32_t n_rows) const {
bool llama_kv_cache::has_kv_pool() const {
ggml_tensor * llama_kv_cache::get_k_pool(ggml_context * ctx, int32_t il) const {
ggml_tensor * llama_kv_cache::get_v_pool(ggml_context * ctx, int32_t il) const {
ggml_tensor * llama_kv_cache::build_kv_pool_resolve(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * wids, int32_t il) const {
ggml_tensor * llama_kv_cache::build_kv_pool_drop(ggml_context * ctx, ggml_tensor * wids, int32_t il) const {
bool llama_kv_cache_context::has_kv_pool() const {
ggml_tensor * llama_kv_cache_context::get_k_pool(ggml_context * ctx, int32_t il) const {
ggml_tensor * llama_kv_cache_context::get_v_pool(ggml_context * ctx, int32_t il) const {
ggml_tensor * llama_kv_cache_context::build_kv_pool_resolve(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * wids, int32_t il) const {
ggml_tensor * llama_kv_cache_context::build_kv_pool_drop(ggml_context * ctx, ggml_tensor * wids, int32_t il) const {

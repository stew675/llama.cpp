#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
int64_t ggml_hip_win_available_ram_bytes();   // GlobalMemoryStatusEx (wddm-mem.cu)
bool    ggml_hip_win_shared_mem_info(int64_t * limit_mib, int64_t * resident_mib);
bool    ggml_hip_runtime_module_info(char * path_out, size_t path_cap, bool * system_dir_out, int * version_out);
static cudaError_t fill_slot_from_host(table_t & t, void * dst, size_t expert, cudaStream_t stream) {
void alloc_table_locked(table_t & t, int slots) {
void alloc_all_locked() {
int64_t moe_cache_pass_end(int device) {
int moe_cache_max_tok_dev(int device) {
int moe_cache_max_tok() {
bool moe_cache_enabled() {
bool moe_cache_floor_active() {
bool moe_cache_ready() {
bool moe_cache_preflight(int device, size_t host_expert_bytes, size_t aux_reserve_bytes) {
size_t moe_cache_gtt_arena_floor() {
bool moe_cache_gtt_arena() {
int64_t moe_cache_resident_bytes(int device) {
bool moe_cache_residency(int device, int64_t * covered, int64_t * host, int64_t * gather_read) {
bool moe_cache_shrink_step(int device) {
bool moe_cache_release_arena() {
void moe_cache_disable_streaming(const char * why) {
bool moe_cache_rearm() {
size_t moe_cache_evict_slab_range(int device, void * lo, void * hi) {
bool moe_cache_pending(int device) {
bool moe_cache_is_sized() {
void moe_cache_validate(const char * where) {
void moe_cache_set_host_pool(bool on) {
bool moe_cache_host_pool_requested() {
void moe_cache_set_host_pool_budget(size_t bytes, bool explicit_abs) {
void moe_cache_set_host_fill_mode(int transport) {
bool moe_cache_upload_pageable(void * dst, const void * src_host, size_t size, void * stream, int device) {
bool moe_cache_source_pageable(const void * p) {
size_t moe_cache_repair_copy(const ggml_tensor * weight_cpy, int device, void * stream) {
moe_cache_serve_status moe_cache_fusion_launched(moe_cache_serve_status status, int kind) {
bool moe_cache_serves_in_place(const ggml_tensor * weight, int64_t n_tok, int device) {
void moe_cache_init(int device) {

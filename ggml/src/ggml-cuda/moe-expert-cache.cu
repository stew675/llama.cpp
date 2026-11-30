#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
int64_t ggml_hip_win_available_ram_bytes();   // GlobalMemoryStatusEx (wddm-mem.cu)
// The adapter's SHARED (aperture) segments, all processes: what a pinned host allocation is charged
// against on Windows, and NOT the same figure as `ggml_hip_win_available_ram_bytes()` (issue #274).
bool    ggml_hip_win_shared_mem_info(int64_t * limit_mib, int64_t * resident_mib);
// The loaded HIP runtime module (`amdhip64_7.dll`) and whether it is the Windows driver's System32 copy
// rather than the ROCm/TheRock runtime shipped beside the binary (issue #278, r233).
bool    ggml_hip_runtime_module_info(char * path_out, size_t path_cap, bool * system_dir_out, int * version_out);
static cudaError_t fill_slot_from_host(table_t & t, void * dst, size_t expert, cudaStream_t stream) {
void alloc_table_locked(table_t & t, int slots) {
    // The arena and the remap staging are all raw cudaMalloc'd on
    // `t.device`, so make it current for the whole function.  `alloc_all_locked` runs the sweep on
    // the first table's owner device and this guard moves to each table's own device per iteration.
void alloc_all_locked() {
int64_t moe_cache_pass_end(int device) {
int moe_cache_max_tok_dev(int device) {
int moe_cache_max_tok() {
bool moe_cache_enabled() {
bool moe_cache_floor_active() {
bool moe_cache_ready() {
bool moe_cache_preflight(int device, size_t host_expert_bytes, size_t aux_reserve_bytes) {
    // Issue #136: `parse_env()` must not depend on `ggml_backend_cuda_init()` having run first.  With
    // `--fit off` the fit probe load is skipped, so this preflight runs before any backend init and
    // `g_enabled`/`g_auto` are still false; the old early return below then left `g_slab_armed` unset and
    // the expert cache ran on a raw cudaMalloc arena (the pre-slab crash mode).  Parse (once) now.
    {
size_t moe_cache_gtt_arena_floor() {
bool moe_cache_gtt_arena() {
int64_t moe_cache_resident_bytes(int device) {
bool moe_cache_residency(int device, int64_t * covered, int64_t * host, int64_t * gather_read) {
bool moe_cache_shrink_step(int device) {
    // WIP r42 (TODO #42): free ONE table arena -- the largest -- so the caller can retry the failed
    // allocation after each release and stop as soon as it fits.  The shortfall is usually a couple of
    // hundred MiB (a grow-in-place realloc only needs a block slightly larger than the one it freed), so
    // one or two tables is normally enough -- far better than releasing the whole cache.  The freed
    // table falls back to the host expert path; every other table keeps its arena and hit rate.
bool moe_cache_release_arena() {
    // WIP r42 (TODO #42) fail-soft guard: the arena is the LOWEST-priority VRAM consumer.  The compute
    // buffer is grow-only, so a later, wider graph can need VRAM the arena owns; rather than abort, the
    // caller (the CUDA alloc path) frees the whole arena once and retries.  The cache is disabled for
    // the rest of the run (the CPU expert path serves the experts); correctness is unaffected -- only
    // the decode speed.  Returns true when an arena was actually released.
void moe_cache_disable_streaming(const char * why) {
bool moe_cache_rearm() {
size_t moe_cache_evict_slab_range(int device, void * lo, void * hi) {
bool moe_cache_pending(int device) {
bool moe_cache_is_sized() {
void moe_cache_validate(const char * where) {
void moe_cache_set_host_pool(bool on) {
    // Enable the bounded host pool for the table's host experts that stay in the read-only model mapping
    // (the not-fitting band of `-lme auto`, i.e. the historical `--host-experts pool`).  The loader calls
    // this before any table is registered.  The size comes from MOE_HOST_POOL_MIB (default:
    // MOE_HOST_POOL_FRAC % of the MoE host expert bytes).  Idempotent, and inert until a table with a known
    // source is registered.
    //
    // wip/host-expert-tier: the loader decides the mode at MODEL LOAD, which can be after `parse_env()` has
    // already resolved the pool from the environment, so re-resolve it here.  Without this the pool stayed
    // off (parse_env had run with no request) and every hole fell back to the per-table bounce ring --
    // measured 37.4 t/s decode at 2 devices against the pool's 51.5.
bool moe_cache_host_pool_requested() {
void moe_cache_set_host_pool_budget(size_t bytes, bool explicit_abs) {
void moe_cache_set_host_fill_mode(int transport) {
bool moe_cache_upload_pageable(void * dst, const void * src_host, size_t size, void * stream, int device) {
bool moe_cache_source_pageable(const void * p) {
size_t moe_cache_repair_copy(const ggml_tensor * weight_cpy, int device, void * stream) {
moe_cache_serve_status moe_cache_fusion_launched(moe_cache_serve_status status, int kind) {
bool moe_cache_serves_in_place(const ggml_tensor * weight, int64_t n_tok, int device) {
void moe_cache_init(int device) {
    {

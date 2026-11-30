static cudaError_t fill_slot_from_host(table_t & t, void * dst, size_t expert, cudaStream_t stream) {
bool moe_cache_preflight(int device, size_t host_expert_bytes, size_t aux_reserve_bytes) {
    // Issue #136: `parse_env()` must not depend on `ggml_backend_cuda_init()` having run first.  With
    // `--fit off` the fit probe load is skipped, so this preflight runs before any backend init and
    // `g_enabled`/`g_auto` are still false; the old early return below then left `g_slab_armed` unset and
    // the expert cache ran on a raw cudaMalloc arena (the pre-slab crash mode).  Parse (once) now.
    {
bool moe_cache_residency(int device, int64_t * covered, int64_t * host, int64_t * gather_read) {
bool moe_cache_rearm() {
bool moe_cache_pending(int device) {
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
void moe_cache_set_host_pool_budget(size_t bytes, bool explicit_abs) {
void moe_cache_set_host_fill_mode(int transport) {
bool moe_cache_serves_in_place(const ggml_tensor * weight, int64_t n_tok, int device) {

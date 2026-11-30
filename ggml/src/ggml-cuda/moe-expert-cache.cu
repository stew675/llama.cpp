#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
int64_t ggml_hip_win_available_ram_bytes();   // GlobalMemoryStatusEx (wddm-mem.cu)
// The adapter's NON-LOCAL (system-memory) segment group for this process -- what a pinned host allocation is
// charged against on Windows, and NOT the same figure as `ggml_hip_win_available_ram_bytes()` (issue #274).
// `avail_res_mib` is the figure a pinned pool has to stay under: past it `hipHostMalloc` does not refuse
// cleanly, it stalls and trips a WDDM TDR (r493).
bool    ggml_hip_runtime_module_info(char * path_out, size_t path_cap, bool * system_dir_out, int * version_out);
size_t moe_cache_repair_copy(const ggml_tensor * weight_cpy, int device, void * stream) {
moe_cache_serve_status moe_cache_fusion_launched(moe_cache_serve_status status, int kind) {
bool moe_cache_serves_in_place(const ggml_tensor * weight, int64_t n_tok, int device) {
void moe_cache_init(int device) {
    {

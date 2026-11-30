bool ggml_cuda_gtt_store_wanted() {
}
size_t ggml_cuda_gtt_store_lockable() {
}
void ggml_cuda_gtt_store_free() {
}
void ggml_cuda_gtt_store_release(int device, void * p, size_t size) {
}
size_t ggml_cuda_gtt_store_free_bytes(int device) {
}
size_t ggml_cuda_gtt_store_largest_free(int device) {
}
void * ggml_cuda_gtt_store_carve(int device, size_t size) {
    // The ALL-RESIDENT placement arm: one allocation per load, never released.
}
void ggml_cuda_gtt_store_report(int device, size_t filled_bytes, int n_tables, int64_t n_slots) {
}

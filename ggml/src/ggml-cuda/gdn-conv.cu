// here is what does NOT work: it leaves the CONCAT fold in place with the snapshot CPY still in the graph, so the store
static bool gdn_conv_dst_is_state(const ggml_tensor * dst, const ggml_tensor * state) {
static bool gdn_conv_check(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_match & m) {
bool ggml_cuda_gdn_conv_pattern_at_concat(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_match & m) { return gdn_conv_check(cgraph, i, m); }
int ggml_cuda_gdn_conv_snap_try_fuse(const ggml_cgraph * cgraph, int i) {

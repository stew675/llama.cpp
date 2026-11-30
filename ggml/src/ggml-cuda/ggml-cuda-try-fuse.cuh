int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);
bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu);
bool ggml_cuda_gdn_state_gather_deferrable(const ggml_cgraph * cgraph, int node_idx);
const ggml_tensor * ggml_cuda_gdn_gather_candidate(const ggml_cgraph * cgraph, int node_idx);
struct ggml_cuda_gdn_gather_index {
    struct gather_info {
        int  gdn          = -1;    // index of the GATED_DELTA_NET whose state (src[5]) roots at the gather
        int  n_gdn        = 0;
        bool other_reader = false; // a non-view node other than that GDN reads the gathered rows
        int  concat       = -1;    // index of the GDN conv CONCAT whose state (src[0]) roots at the gather
        int  n_concat     = 0;
    };
void ggml_cuda_gdn_gather_index_build(const ggml_cgraph * cgraph, ggml_cuda_gdn_gather_index & idx);
bool ggml_cuda_gdn_state_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx);
bool ggml_cuda_gdn_conv_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx);

    const ggml_tensor * gather = nullptr;   // the GET_ROWS the state roots at (nullptr: none)
bool ggml_cuda_gdn_store_match_at_concat(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_store_match & m, bool with_data);
bool ggml_cuda_gdn_store_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx);

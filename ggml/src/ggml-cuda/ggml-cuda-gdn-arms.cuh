bool ggml_cuda_ssm_prescan_match_at(const ggml_cgraph * cgraph, int i);

// Launch the pre-scan fusion at i; returns the node count to skip, 0 = not ours.
int ggml_cuda_gdn_epi_verify_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

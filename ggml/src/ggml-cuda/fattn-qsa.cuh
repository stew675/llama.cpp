void ggml_cuda_flash_attn_qsa(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_flash_attn_qsa_supported(int device, const ggml_tensor * dst);

// packed-block WMMA prefill (fattn-qsa3.cu); the launcher above prefers it when it applies

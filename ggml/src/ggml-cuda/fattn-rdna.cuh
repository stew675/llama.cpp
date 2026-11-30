static inline bool ggml_cuda_fattn_type_pair_compiled(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:     return GGML_CUDA_FA_F16_F16;
        case GGML_TYPE_BF16:    return GGML_CUDA_FA_BF16_BF16;
        default:                return false;
    }
}
static inline ggml_type ggml_cuda_fattn_tile_type_op(const ggml_tensor * K, const ggml_tensor * V,
static inline bool ggml_cuda_fattn_kv_pair_native_host(int cc, ggml_type type_k, ggml_type type_v) {

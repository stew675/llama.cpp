static inline bool ggml_cuda_fattn_type_pair_compiled(const ggml_type type) {
    switch (type) {
        default:                return false;
    }
}

// The ggml_type a native code stands for (FATTN_KV_NATIVE_NONE -> F16, i.e. the staged type).

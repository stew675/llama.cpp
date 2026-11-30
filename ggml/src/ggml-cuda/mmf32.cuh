bool ggml_cuda_mmf32_supported(int cc, int64_t m, int64_t n, int64_t k, int64_t ldc);

// Launch.  Requires ggml_cuda_mmf32_supported() to have returned true.

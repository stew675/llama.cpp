bool ggml_cuda_mmf32_supported(int cc, int64_t m, int64_t n, int64_t k, int64_t ldc) {
    // The hipBLASLt surface this kernel covers: F32 weights x a prefill-width batch with a small
    // output-row count.  Everything else keeps the rocBLAS path.
}

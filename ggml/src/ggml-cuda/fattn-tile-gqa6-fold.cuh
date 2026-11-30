static __global__ void flash_attn_tile_gqa6_fold(
        const float * sinks_ptr,
        const fattn_bias_indexed bias) {
    const half   * GGML_CUDA_RESTRICT mask   = mask_ptr;
    const float  * GGML_CUDA_RESTRICT sinks  = sinks_ptr;
    // Fully-masked KV-group bitmap (issue #48): batch-wide on the derived path (mask == nullptr),
    // per query tile on the packed path.  See launch_fattn.
    GGML_UNUSED(bias);

    // Skip unused kernel variants for faster compilation:

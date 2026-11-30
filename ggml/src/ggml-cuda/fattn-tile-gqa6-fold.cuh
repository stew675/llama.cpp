        const float * sinks_ptr,
    const half   * GGML_CUDA_RESTRICT mask   = mask_ptr;
    const float  * GGML_CUDA_RESTRICT sinks  = sinks_ptr;
    // Fully-masked KV-group bitmap (issue #48): batch-wide on the derived path (mask == nullptr),
    // per query tile on the packed path.  See launch_fattn.

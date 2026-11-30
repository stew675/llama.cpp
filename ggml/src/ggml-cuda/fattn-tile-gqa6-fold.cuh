        const float * sinks_ptr,
    const half   * GGML_CUDA_RESTRICT mask   = mask_ptr;
    const float  * GGML_CUDA_RESTRICT sinks  = sinks_ptr;
    // The strides arrive divided by the instance's own element size (upstream's typed contract).

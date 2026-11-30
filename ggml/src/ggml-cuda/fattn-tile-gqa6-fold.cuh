        const float * sinks_ptr,
        // upstream #33063's indexed bias: the fold serves the q8_0 GQA-6 decode shape, which is never a
        // biased op (the fold's dispatch requires a native q8_0 pair and no bias reaches it), so it
        const fattn_bias_indexed bias) {
    const half   * GGML_CUDA_RESTRICT mask   = mask_ptr;
    const float  * GGML_CUDA_RESTRICT sinks  = sinks_ptr;
    GGML_UNUSED(bias);
    // The strides arrive divided by the instance's own element size (upstream's typed contract).

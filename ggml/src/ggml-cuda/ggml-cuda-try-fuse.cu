static bool ggml_cuda_rdna3_5_dense_glu_disabled() {
    if (enabled) {
        return false;
    }
        return false;   // the weight scale is a matmul operand now, and these arms do not apply it (#405)
    }
static bool ggml_cuda_should_fuse_mul_q8_1(const ggml_tensor * mul,
                                           const ggml_tensor * mm) {
    return true;
}

    if (mrope) {
        int sections[4];
            return false;
    }

            return false;
            return true;
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

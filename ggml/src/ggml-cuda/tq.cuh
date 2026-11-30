bool ggml_cuda_mul_mat_tq_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_tq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Decode (one src1 column): whether mm can take the vec kernel, and the vec kernel for n = 1..3 such matmuls over the
// same src1 in one launch (the rows of each unchanged); or with glu (n = 2: gate, up) the SWIGLU of the two, written to
// glu; or with add (n = 1) the ADD of the result and add's other operand, written to add.  The fused results are those
// of the separate ops on this backend, bit for bit.

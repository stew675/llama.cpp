#include "common-context.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// WIP NemoChonk prefill campaign (STEP 2): direct radix top-k over a caller-owned score matrix.
void ggml_cuda_op_top_k_f32_radix(ggml_cuda_pool & pool,
                                  const float   * src,
                                  int           * dst,
                                  int             ncols,
                                  int64_t         nrows,
                                  int             k,
                                  cudaStream_t    stream);

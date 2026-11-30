#pragma once

#include "common-context.cuh"

// The dynamic convolution of a DFlash-2 draft layer (build_dflash2_conv) in one launch:
//   dst[t] = sum over taps k of (coeff[k][t] per group + base[k]) * hidden[t - k], hidden before the block start = 0
// REPEAT(coeff view) at node i ... ADD. Returns the number of nodes to skip after i, 0 if the chain is not at i.
int ggml_cuda_dflash_conv_try_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

// The same match for the graph optimizer: number of nodes, the tensor that holds the coefficients and the output. The
// coefficients must stay allocated until the output, or the allocator may put it on top of them and the fusion declines.
int ggml_cuda_dflash_conv_match(const ggml_cgraph * cgraph, int i, int device, ggml_tensor ** coeff, ggml_tensor ** dst);

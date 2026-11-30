#include "common-context.cuh"
// GDN family seam surface (patch-restructure T4, LAYER-MAP.md §5.2 item H-1).
//
// The SSM conv-input fold and the conv + l2_norm + gate/beta pre-scan chain are GDN family code: their
// definitions live in ggml-cuda-gdn-arms.cu.  `ggml-cuda.cu` (the dispatcher), `ggml-cuda-try-fuse.cu` (the
// fusion extension) and `gdn-conv.cu` (the GDN direct conv, which steps aside for the pre-scan) ask them here,
// and each caller's context is a seam: a build without this family simply never calls these.
//
// The remaining GDN entry point is still in mmvq.cuh (`ggml_cuda_gdn_epi_verify_try_fuse`, which reads the mmvq
// table-id policy and `mmvq_gdn_epi_find`) -- moving it owes that policy an F2 home first.  The kill switches
// stay with the code that reads them.
#pragma once

#include "common.cuh"

// Fold the dim-0 CONCAT after a qkv_mixed MUL_MAT into the mmvq epilogue.  0 = not ours.
int ggml_cuda_ssm_conv_in_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// Would the pre-scan fusion take the SSM_CONV node at i?  (No launch, no side effect.)
bool ggml_cuda_ssm_prescan_match_at(const ggml_cgraph * cgraph, int i);

// Launch the pre-scan fusion at i; returns the node count to skip, 0 = not ours.
int ggml_cuda_ssm_prescan_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// The verify-band (2..MMVQ_MAX_BATCH_SIZE tokens) alpha+beta row-concat launch with the epilogue.
int ggml_cuda_gdn_epi_verify_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

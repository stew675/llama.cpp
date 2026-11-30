// RDNA/ROCm flash-attention predicates: the native-KV staging policy and selectors, and
// the RDNA4 decode/verify band (WMMA) helpers.  Split out of fattn-common.cuh (an upstream
// hub) so an upstream re-base collides with the predicate call points, not their bodies.
//
// This file is the KERNEL-SHAPE half: only what an INSTANCE translation unit needs at compile
// time -- the staged-chunk width, the native-type codes the device loaders compare against, and
// the constexpr per-instantiation mapping.  The RUNTIME POLICY half (the staging policy and its
// per-type predicates, the tile K/V pair selection, the band gates) is declared in
// fattn-rdna-policy.cuh and defined in fattn-rdna-policy.cu, deliberately OUTSIDE this header's
// include cone: every one of the 171 flash-attention instance TUs includes this file, so a body
// living here would be recompiled by every policy edit (see wip/fa-tu-decoupling/).
#pragma once

#include "common.cuh"
#include "fattn-rdna-policy.cuh"

// -------------------------------------------------------------------------------------------------
// V4: native q8_0 K/V in the flash-attention kernels.
//
// With a quantized KV cache the MMA/TILE kernels used to read an F16 copy of the *whole* cache that
// the launcher staged into a scratch region appended to the FA node (see get_f16_extra_data above),
// i.e. up to ~800 MiB per GPU at a 200k context.  The kernels can instead dequantize while staging
// K/V into their shared-memory tiles: a 16-byte half2 chunk covers exactly GGML_CUDA_FA_Q8_CHUNK (8)
// elements, a quarter of a q8_0 block.  The staged values are bit-identical to the ones the F16
// scratch holds: convert.cu's dequantize_block_q8_0_f16 (the contiguous conversion the launcher
// uses) computes a single F16 rounding of the exact int8 * F16-scale product, which is exactly what
// ggml_cuda_fattn_dequantize_q8_0_chunk() below computes.
//
// The F16 scratch (and its per-ubatch global conversion pass) is only skipped when the launcher and
// ggml_cuda_flash_attn_ext_get_alloc_size agree, and both ask the predicates in fattn-rdna-policy.cu,
// so they cannot disagree.  Everything else (other quantized types, mixed K/V types, tile layouts the
// kernels cannot chunk, builds without fast FP16) keeps the existing conversion.


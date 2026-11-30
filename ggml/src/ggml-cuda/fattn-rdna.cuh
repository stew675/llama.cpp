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

static constexpr int GGML_CUDA_FA_Q8_CHUNK = 8; // elements staged per 16-byte shared-memory chunk

// The staging source of one K/V operand, as the launcher and the kernel agree on it: either the
// launcher staged an F16 copy in the node's scratch, or the kernel reads the raw cache itself.
//
// r443: Q4_1 and Q5_0 are RETIRED and have no arm here (there is no instance for them, so a native
// read would name an uninstantiated kernel).  A `-ctk q4_1` / `-ctv q5_0` cache still works: it simply
// reaches FATTN_KV_NATIVE_NONE, i.e. the F16 staging path, which is what it already did while the
// default GGML_CUDA_FA_QUANTS list omitted them.  The values stay dense so a stored int is readable
// in a log; nothing persists them.
enum fattn_kv_native_type : int {
    FATTN_KV_NATIVE_NONE = 0, // F16-staged data (the usual path)
    FATTN_KV_NATIVE_Q8_0 = 1, // raw q8_0 rows, dequantized while staging the tiles (V4, default)
    FATTN_KV_NATIVE_BF16 = 2, // raw bf16 rows, converted to F16 while staging the tiles (block 15, opt-in)
    FATTN_KV_NATIVE_Q4_0 = 3, // raw q4_0 rows, dequantized while staging the tiles (V4 analogue, default)
    FATTN_KV_NATIVE_Q5_1 = 4, // raw q5_1 rows (issue #30 item 2, default)
    FATTN_KV_NATIVE_IQ4_NL = 5, // raw iq4_nl rows (issue #30 item 2, default)
};

// The MMA kernel reads each operand with its own native type; the tile and vec kernels have a single
// K/V type parameter and therefore one type for BOTH operands.  A caller passes this sentinel to
// launch_fattn when the kernel derives the type per operand.
static constexpr int FATTN_KV_NATIVE_PER_OPERAND = -1;

// The native K/V type a kernel instantiated with `type_KV` reads through the *dequant loaders*
// (constexpr, because the tile and vec kernels fix their K/V type at compile time).  BF16 and F16 are
// read through the kernel's own T_KV, so they map to NONE here.
template <ggml_type type_KV>
constexpr int ggml_cuda_fattn_native_type_from_kernel() {
    if constexpr (type_KV == GGML_TYPE_Q8_0)   { return FATTN_KV_NATIVE_Q8_0; }
    if constexpr (type_KV == GGML_TYPE_Q4_0)   { return FATTN_KV_NATIVE_Q4_0; }
    if constexpr (type_KV == GGML_TYPE_Q5_1)   { return FATTN_KV_NATIVE_Q5_1; }
    if constexpr (type_KV == GGML_TYPE_IQ4_NL) { return FATTN_KV_NATIVE_IQ4_NL; }
    return FATTN_KV_NATIVE_NONE;
}

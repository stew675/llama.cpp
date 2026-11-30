// RDNA/ROCm flash-attention POLICY: the runtime decision layer -- the native-KV staging policy and
// its per-type predicates, the tile K/V pair selection, and the RDNA4 decode/verify band (WMMA) gates.
//
// DECLARATIONS ONLY, and that is the point.  These predicates are asked by the launcher
// (`launch_fattn` in fattn-common.cuh, the per-family `_case` functions in fattn-tile.cuh /
// fattn-mma-f16.cuh) and by the dispatcher (fattn.cu) -- all of which every flash-attention INSTANCE
// translation unit compiles.  While the bodies sat in that include cone, editing one band threshold
// (a single integer) recompiled all 171 instance TUs plus the family TUs: 178 objects, ~5 min of wall
// at -j24, and ccache could not help because the preprocessed stream really had changed.  With the
// bodies in fattn-rdna-policy.cu a policy edit recompiles ONE object, and only an API change here (a
// new predicate, a new signature) still costs the set.  Numbers: wip/fa-tu-decoupling/MEASUREMENTS.md.
//
// What must NOT move here: GGML_CUDA_FA_Q8_CHUNK, `enum fattn_kv_native_type` and
// `ggml_cuda_fattn_native_type_from_kernel<>` stay in fattn-rdna.cuh -- the kernels read them at
// compile time (a `constexpr` in the tile/mma body), so they are kernel shape, not policy.
#pragma once

#include "common.cuh"

int       ggml_cuda_fattn_kv_native_type(const ggml_tensor * t);
int       ggml_cuda_fattn_tile_kv_native_type(const ggml_tensor * K, const ggml_tensor * V);
bool      ggml_cuda_fattn_type_pair_compiled(const ggml_type type);
ggml_type ggml_cuda_fattn_tile_type(const ggml_tensor * K, const ggml_tensor * V, const int cc);
ggml_type ggml_cuda_fattn_tile_type_op(const ggml_tensor * K, const ggml_tensor * V, const int cc, const bool indexed_bias);
// Optional block 0101 (mixed K/V): the tile instantiation's V type, which differs from its K type only for a
// mixed pair the build has a dedicated instance for.  Declared here because fattn-tile.cu, which selects the
// instance, is not this TU.
bool      ggml_cuda_fattn_tile_kv_mixed_ok(const ggml_tensor * K, const ggml_tensor * V);
ggml_type ggml_cuda_fattn_tile_type_V(const ggml_tensor * K, const ggml_tensor * V, const int cc);
bool      ggml_cuda_fattn_kv_pair_native_host(int cc, ggml_type type_k, ggml_type type_v);
int       ggml_cuda_fattn_band_wmma_ncols1(const ggml_tensor * dst);
int       ggml_cuda_fattn_band_wmma_split(const ggml_tensor * dst, const int tiles, const int nwarps);
bool      ggml_cuda_fattn_band_fetch_ahead_enabled();
bool      ggml_cuda_fattn_band_wmma_applies(const int cc, const ggml_tensor * dst);

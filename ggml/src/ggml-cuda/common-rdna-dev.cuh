// The delivery's NARROW device-side `common.cuh` additions, split out of it for build time.
//
// Same rule as `common-rdna-host.cuh` (read that header first): **`common.cuh` must never include this file**,
// and nothing here may be called from `common.cuh` itself.  These three are device helpers whose callers are
// `unary.cu` plus the two tile-kernel headers, so an edit rebuilds ~11 objects instead of 318.
#pragma once

#include "common.cuh"

template <typename T>
static __device__ __forceinline__ T ggml_cuda_nt_load(const T * p) {
    if constexpr (std::is_same<T, float>::value) {
        return GGML_CUDA_NT_LOAD(p);
    } else {
        return *p;
    }
}

// Pack the low (ll) or high (hh) 16 bits of two nv_bfloat162 into one nv_bfloat162.
// Used to pair BF16 values from two consecutive KV rows for v_dot2_f32_bf16 in the PV phase.
// The %2, %1 operand order was verified on RDNA3 (gfx1100), RDNA3.5 (gfx1151), and RDNA4 (gfx120x).

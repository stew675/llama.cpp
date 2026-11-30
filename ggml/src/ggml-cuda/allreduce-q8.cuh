#pragma once

// The 8-bit copy-engine wire (`GGML_CUDA_ALLREDUCE=q8ce`, r259): q8_0 blocks of Hadamard-rotated values
// (34 B per 32 values against bf16's 64 B).  One implementation for BOTH callers -- the delivery's comm layer
// (`ggml-cuda.cu`) and the cross-architecture collective module (`libggml-multi-ar.so`, which compiles
// `allreduce-hip.cu`) -- so the kernels and the two forms they serve cannot drift (`TODO` #495).
//
// WHY IT IS LOSSY AND OPT-IN: each element is quantized once (single exchange, 2 ranks) or twice (N-rank
// reduce-scatter + all-gather).  The Hadamard rotation is what makes the format usable -- a single outlier sets a
// whole block's scale otherwise, and LLM activations are full of them.  `GGML_CUDA_ALLREDUCE=q8ce` selects the
// wire; no default chain ever enters it.

#include "common-reduce.cuh"

#include <algorithm>
#include <cstdint>

#define GGML_CUDA_CE_Q8_GROUPS 8   // 32-lane workgroups per 256-thread block, one q8_0 block each
#define GGML_CUDA_CE_Q8_RANKS  16  // peer-pointer slots per launch (sum kernel argument)

template <int m>
static __device__ __forceinline__ float ggml_cuda_ce_xor(float v) {
#if defined(GGML_CUDA_DPP_XOR)
    return ggml_cuda_xor_lane<m>(v);
#else
    // width 32 partitions a wave (32 or 64 lanes) into 32-lane groups, which is the mapping the
    // kernels below use: `lane = threadIdx.x % 32`.  The mask comes from upstream's typed helper: HIP's
    // `__shfl_*_sync` now static_asserts a 64-bit mask, so a literal 0xffffffff does not compile (r328).
    return ggml_cuda_shfl_xor(v, m, 32);
#endif
}

template <int m>
static __device__ __forceinline__ float ggml_cuda_ce_fwht_step(float v, int lane) {
    const float o = ggml_cuda_ce_xor<m>(v);
    return (lane & m) ? (o - v) : (v + o);
}

// One normalized 32-point Walsh-Hadamard transform, five butterflies.  Its own inverse: each step is an
// involution that doubles the value, and 2^5/32 = 1.
static __device__ __forceinline__ float ggml_cuda_ce_fwht32(float v, int lane) {
    v = ggml_cuda_ce_fwht_step<1>(v, lane);
    v = ggml_cuda_ce_fwht_step<2>(v, lane);
    v = ggml_cuda_ce_fwht_step<4>(v, lane);
    v = ggml_cuda_ce_fwht_step<8>(v, lane);
    v = ggml_cuda_ce_fwht_step<16>(v, lane);
    return v * 0.17677669529663687f; // 1/sqrt(32)
}

// Quantize the 32 values held by one lane group into one q8_0 block, with the scale rounded to fp16
// FIRST so that the dequantize side of the same block sees exactly the scale the quantize side used.
static __device__ __forceinline__ void ggml_cuda_ce_q8_store(float v, block_q8_0 * __restrict__ dst, int lane) {
    const float     amax = warp_reduce_max<32>(fabsf(v));
    const ggml_half dh   = __float2half(amax / 127.0f);
    const float     d    = __half2float(dh);
    dst->qs[lane] = d > 0.0f ? (int8_t) max(-127, min(127, __float2int_rn(v / d))) : (int8_t) 0;
    if (lane == 0) {
        dst->d = dh;
    }
}

// phase 0: fp32 -> q8_0 of the rotated block
static __global__ void ggml_cuda_ce_q8_quant(const float * __restrict__ x, block_q8_0 * __restrict__ y,
                                             int64_t nblocks) {
    const int     lane = threadIdx.x % 32;
    for (int64_t b = (int64_t) blockIdx.x * GGML_CUDA_CE_Q8_GROUPS + threadIdx.x / 32; b < nblocks;
         b += (int64_t) gridDim.x * GGML_CUDA_CE_Q8_GROUPS) {
        ggml_cuda_ce_q8_store(ggml_cuda_ce_fwht32(x[b * QK8_0 + lane], lane), &y[b], lane);
    }
}

// phase 1b: own fp32 chunk (may be null = this rank holds no contribution) + every peer's dequantized
// slice -> one reduced q8_0 chunk, in the rotated domain (the peer slices already are).
struct ggml_cuda_ce_q8_peers {
    const block_q8_0 * p[GGML_CUDA_CE_Q8_RANKS];
};

static __global__ void ggml_cuda_ce_q8_sum_requant(const float * __restrict__ own,
                                                   ggml_cuda_ce_q8_peers peers, int npeers,
                                                   block_q8_0 * __restrict__ dst, int64_t nblocks) {
    const int lane = threadIdx.x % 32;
    for (int64_t b = (int64_t) blockIdx.x * GGML_CUDA_CE_Q8_GROUPS + threadIdx.x / 32; b < nblocks;
         b += (int64_t) gridDim.x * GGML_CUDA_CE_Q8_GROUPS) {
        float v = 0.0f;
        for (int p = 0; p < npeers; ++p) {
            v += __half2float(peers.p[p][b].d) * (float) peers.p[p][b].qs[lane];
        }
        if (own != nullptr) {
            v += ggml_cuda_ce_fwht32(own[b * QK8_0 + lane], lane);
        }
        ggml_cuda_ce_q8_store(v, &dst[b], lane);
    }
}

// phase 2b: q8_0 -> fp32, rotated back
static __global__ void ggml_cuda_ce_q8_dequant(const block_q8_0 * __restrict__ x, float * __restrict__ y,
                                               int64_t nblocks) {
    const int lane = threadIdx.x % 32;
    for (int64_t b = (int64_t) blockIdx.x * GGML_CUDA_CE_Q8_GROUPS + threadIdx.x / 32; b < nblocks;
         b += (int64_t) gridDim.x * GGML_CUDA_CE_Q8_GROUPS) {
        float v = __half2float(x[b].d) * (float) x[b].qs[lane];
        y[b * QK8_0 + lane] = ggml_cuda_ce_fwht32(v, lane);
    }
}

// 2-rank single-exchange phase 2: own q8_0 + peer q8_0 -> fp32, rotated back.
// One quantization rounding per element instead of two (roughly halving KLD), one peer transfer per
// rank instead of two, and commutative fp32 sum -> bit-identical across both ranks.
static __global__ void ggml_cuda_ce_q8_single_add_dequant(const block_q8_0 * __restrict__ a,
                                                          const block_q8_0 * __restrict__ b,
                                                          float * __restrict__ out, int64_t nblocks) {
    const int lane = threadIdx.x % 32;
    for (int64_t i = (int64_t) blockIdx.x * GGML_CUDA_CE_Q8_GROUPS + threadIdx.x / 32; i < nblocks;
         i += (int64_t) gridDim.x * GGML_CUDA_CE_Q8_GROUPS) {
        const float va = __half2float(a[i].d) * (float) a[i].qs[lane];
        const float vb = __half2float(b[i].d) * (float) b[i].qs[lane];
        out[i * QK8_0 + lane] = ggml_cuda_ce_fwht32(va + vb, lane);
    }
}

static inline unsigned ggml_cuda_ce_q8_grid(int64_t nblocks) {
    const int64_t g = (nblocks + GGML_CUDA_CE_Q8_GROUPS - 1) / GGML_CUDA_CE_Q8_GROUPS;
    return (unsigned) std::max<int64_t>(1, std::min<int64_t>(g, 4096));
}

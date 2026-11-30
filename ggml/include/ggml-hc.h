#pragma once

// Delivery-only ggml API (ggml-hc.h).  Kept out of ggml.h so a recut that
// touches these declarations does not invalidate every translation unit.
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

    // attach the packed-block K/V layouts the qsa3 (packed-block WMMA) prefill kernel reads.
    // Both must be the F16 tensors built by the reshape/permute/cont pack helpers; passing
    // NULL,NULL restores the VEC kernel (the packed srcs are optional).
    // HC_MIX output layout: planar stores the n_tokens mixed rows first, then the n_tokens inject rows
    // ([n_embd, T] then [hc, T]) instead of one [n_embd + hc] row per token, so both outputs are
    // contiguous views (no copy before batched consumers).  Same bytes; identical at T == 1.
    GGML_API void ggml_hc_mix_set_planar(struct ggml_tensor * a);

    // hc_mix: fused hyper-connection mixer (qwen4exp / Flash-Next decode).
    // x [n_embd, hc, n_tokens] F32 (the raw hc residual) -> dst [n_embd + hc,
    // n_tokens] whose head is mixed [n_embd, n_tokens] and whose tail is the
    // inject scatter [hc, n_tokens] (the model views both out of the one
    // tensor; the combine consumes the inject view). The op runs the grouped
    // RMSNorm over each stream (eps in op_params), the gamma scale (w_norm),
    // the two Q8_0 LoRA products with silu/sigmoid gating, the stream
    // collapse, and the F32 inject product:
    //   xn     = rms(x) * w_norm
    //   lo     = silu(w_down^T xn / hc)
    //   gate   = sigmoid(w_up^T lo)
    //   mixed  = (1/hc) * sum_c xn * gate
    //   inject = w_inject^T xn / hc (w_inject may be null: no tail, no inject)
    // Bit-exactness: the CUDA kernels mirror the unfused ops (rms_norm_f32,
    // the gamma MUL rounding, the chain's per-arch Q8_0 ksplit accumulation
    // for the down/inject/up dots, and the mmvf float2-pair FMA accumulation
    // for the BF16/F32 inject), so mixed and inject are byte-identical to the
    // unfused chain outputs for Q8_0-up and Q6_K-up (A2/A1); the BF16 mixer
    // stays its rounding-level family.  The 1/hc on `inject` is
    // build_hc_mix's SCALE: the tail is the *scatter logit* the combine
    // consumes, not the raw dot product.
    GGML_API struct ggml_tensor * ggml_hc_mix(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * w_norm,
            struct ggml_tensor  * w_down,
            struct ggml_tensor  * w_up,
            struct ggml_tensor  * w_inject,
            int64_t               hc,
            float                 eps);

    // hc_combine: fused hyper-connection residual combine (qwen4exp /
    // Flash-Next decode). residual [n_embd, hc, n_tokens] -> same shape:
    //   w[c] = 2 * sigmoid(inject[c])               (per stream)
    //   out[r, c] = residual[r, c] + block_out[r] * w[c]
    // which is the SIGMOID+SCALE+REPEAT+MUL+ADD chain of build_hc_combine, with
    // `inject` the scatter logit that chain is handed: the 1/hc is already in it
    // (build_hc_mix's SCALE, or ggml_hc_mix's inject tail), exactly as it is for
    // the unfused chain.  The kernel keeps each op's rounding (separate MUL
    // and ADD results, no FMA contraction) so decode stays bit-exact vs the
    // unfused chain.
    GGML_API struct ggml_tensor * ggml_hc_combine(
            struct ggml_context * ctx,
            struct ggml_tensor  * residual,
            struct ggml_tensor  * block_out,
            struct ggml_tensor  * inject,
            int64_t               hc);

#ifdef __cplusplus
}
#endif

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

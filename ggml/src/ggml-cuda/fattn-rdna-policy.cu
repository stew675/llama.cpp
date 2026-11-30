#include "common-context.cuh"
// RDNA/ROCm flash-attention policy layer -- the BODIES.  See fattn-rdna-policy.cuh for why they live in
// a translation unit of their own (a policy edit must not recompile the 171 flash-attention instance
// translation units) and wip/fa-tu-decoupling/ for the campaign and its measurements.
//
// This TU is the only one that compiles the policy, and therefore the only one that needs what the
// bodies use but the declarations do not: `FATTN_KQ_STRIDE` and
// `ggml_cuda_flash_attn_ext_has_mask` (both fattn-common.cuh).
#include "fattn-common.cuh"
#include "fattn-rdna-policy.cuh"

#include <algorithm>
#include <cstdint>


// ACTIVATION POLICY (amended 2026-09-14, issue #30 — refinement uncovered by the reporter; bf16
// flipped to default-ON 2026-09-25, the r6 block-15 amendment): native staging is the DEFAULT for the
// sub-F16 quantized K/V types (q8_0): the F16 scratch's
// per-ubatch conversion pass is proportional to n_kv and runs on every decode step, so removing it is
// worth +23 % decode at d = 65536 on gfx1201 (18.92 -> 23.29 tg64, ahead of stock's 22.43) while
// costing only ~1.2 % prefill, and it drops ~744 MiB of scratch at a 200k context.  A q8_0 cache is
// itself the memory-constrained configuration, so the scratch it removes matters there too.  bf16 (V5,
// below) is now default-ON for the same class of reason: it removes the MMA scratch, and since r5's
// band coverage the native arm is what puts bf16 on the RDNA4 GQA-6 decode/verify band (+14 %
// `draft-mtp n3` at ~30k on gfx1201), so it has the equivalent decode win the original opt-in note
// was waiting for.  The prefill cost it pays (0.2-2.4 % on the MMA path) is the trade.
//   GGML_CUDA_FA_KV_NATIVE unset -> auto: q8_0/q4_0/q4_1/q5_0/q5_1/iq4_nl native ON, bf16 native ON
//   GGML_CUDA_FA_KV_NATIVE=1     -> force all ON
//   GGML_CUDA_FA_KV_NATIVE=0     -> force all OFF (the pre-2026-09-14 behavior; the F16 scratch path)
bool ggml_cuda_fattn_type_pair_compiled(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:     return GGML_CUDA_FA_F16_F16;
        case GGML_TYPE_BF16:    return GGML_CUDA_FA_BF16_BF16;
        default:                return false;
    }
}

// The ggml_type a native code stands for (FATTN_KV_NATIVE_NONE -> F16, i.e. the staged type).
bool ggml_cuda_fattn_kv_pair_native_host(int cc, ggml_type type_k, ggml_type type_v) {
}

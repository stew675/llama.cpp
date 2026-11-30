#pragma once

#include "common.cuh"

// NOTE: this header relies on the includer (mmvq.cu) having already defined
// `enum mmvq_parameter_table_id` and `MMVQ_MAX_BATCH_SIZE`; it is included after the
// enum so that the RDNA policy can name the table ids.

// RDNA (gfx11/gfx12) mmvq launch-parameter policy.
//
// These helpers own the *delivery's* RDNA policy only; each returns 0 when the
// table_id/type is not ours, so mmvq.cu can call them at the top of its
// upstream-derived selector and otherwise leave upstream's own logic untouched.
// That keeps our rebase surface to a single call line instead of a rewrite of
// calc_nwarps()/calc_rows_per_block().
//
// Band uniformity (GREEDY-PURITY.md sections 19/24/25): nwarps participates in the
// K-split accumulation order, so decode (ncols_dst == 1) and the speculative verify
// batch (ncols_dst 2..MMVQ_MAX_BATCH_SIZE) must use the same value.  Every branch
// below therefore keys on the *band* (ncols_dst <= MMVQ_MAX_BATCH_SIZE), not just
// ncols_dst == 1.

// nwarps override for the block-selector table.  0 = no override.
//
// `small_m` (RDNA3_0 only, wip/nwarps): the ksplit weight kernel's wide (8-warp)
// block is a *large-M* win and a small-M loss on RDNA3_0 (35B-A3B / gemma-26B dense
// layers).  It is a weight-row-scoped choice -- M is fixed per tensor, so every
// width W = 1..8 of that tensor takes the same branch, which is what keeps the
// decode == verify invariant (GREEDY-PURITY.md section 19) intact.  The K-split
// order of mul_mat_vec_q_ksplit is `kbx = tid/(qi/vdr) + m*blocks_per_iter`, i.e.
// a per-thread residue class that does not depend on ncols_dst / rows_per_block,
// so one nwarps value per shape is exactly the width-invariance requirement.
// Pass the same value to the launch dims and the kernel (a host/kernel mismatch
// here launched 1 warp for an 8-warp kernel; GREEDY-PURITY.md section 20).
static constexpr __host__ __device__ int mmvq_rdna_nwarps(ggml_type type, int ncols_dst,
                                                          mmvq_parameter_table_id table_id,
                                                          bool small_m = false) {
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // Band-uniform nwarps=1 for the whole mmvq band (ncols_dst 1..8).  The Q8_0
        // *weight* kernel gets a per-(type,K) override from calc_nwarps_weight(); every
        // other launch (including the GDN/SSM and shared-expert fusions) stays at 1.
        (void) type;
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.  Q2_K / Q5_K / IQ4_XS regress in
        // full quant sweeps and stay 1; Q6_K uses 8 (gfx1100 sweep 2026-08-28, R5).
        if (ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return small_m ? 1 : 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_5) {
        // gfx1151 (Strix Halo iGPU): nwarps=2 wins on Q8_0 (~+0.6% decode on
        // Qwen3.6-35B-A3B Q8_0, swept 2025-08); everything else stays 1.
        if (ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
            switch (type) {
                case GGML_TYPE_Q8_0:
                    return 2;
                default:
                    return 1;
            }
        }
        return 1;
    }
    return 0;
}

// --- RDNA3_0 small-M weight policy (moved here from mmvq-rdna-params.cuh by patch-restructure T4) ----------
// It reads nothing but its own knob and the type/row count, so it belongs in this header rather than in the one
// whose functions build on mmvq.cu's calc_nwarps()/calc_rows_per_block(): the GDN family's verify-band matcher
// reads it from its own TU (ggml-cuda-gdn-arms.cu) and must not need that context to do it.

// wip/nwarps: RDNA3_0 per-shape nwarps for the dense mmvq *weight* kernel.
//
// GGML_CUDA_MMVQ_RDNA3_SMALL_M=<n>  DEFAULT 8192 (= the measured best policy);
// set it to 0 to restore the pre-2026-10-19 wide-block table (Q6_K short-K has its own switch) (kill-switch: the
// projection below then returns `false` for every shape, i.e. byte-identical to the
// delivery this block grew out of).
//   Q4_0/Q4_1/Q5_0/Q5_1 : always nwarps=1 (narrow block wins at every row count
//                         measured: gemma-26B-A4B Q4_K_XL d16384 125.1 -> 131.5 t/s,
//                         +5.0 %; the lm_head is part of that)
//   Q8_0                : nwarps=1 for MMVQ_RDNA3_SMALL_M_MIN <= M <= n, where M is
//                         the weight's row count.  8192 is the measured best: 35B-A3B
//                         +1.5-2.0 %, gemma-12B +0.4 %.  Above the band the wide
//                         block wins (12B ffn_gate/up M = 15360: -2 % narrow), and
//                         below it the 27B's M = 48 / 1024 Q8_0 shapes (K = 5120)
//                         lose 0.6 % narrow, so neither is flipped.
//   Q6_K, K <= 512      : nwarps=1 (mmvq_rdna3_0_q6k_short_k below; GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K=0 off)
//   Q6_K / IQ4_NL       : otherwise unchanged (the wide block wins: the 27B's Q6_K/IQ4_NL
//                         shapes lose 0.6 % narrow)
//
// The knob is shape-scoped, not width-scoped: M is fixed per weight tensor, so all
// widths W = 1..8 of a tensor take the same branch.  It must therefore be applied to
// *every* launch of that tensor -- including the fused ones (rms_norm->Q8_1 fold,
// gate/bias, SSM conv/gate-beta, shared expert).  Excluding the fused single-token
// launches was the original impurity: they kept the table's 8 warps while the W >= 2
// launches of the same tensor dropped to 1, so decode and the verify batch took
// different K-split orders (35B-A3B failed the width probe at M <= 2048, gemma-26B at
// 4096 with a 3.35 maxdiff).
#ifndef MMVQ_RDNA3_SMALL_M_MIN
#define MMVQ_RDNA3_SMALL_M_MIN 2048
#endif
static int mmvq_rdna3_0_small_m() {
    static const int v = [] {
        const char * s = getenv("GGML_CUDA_MMVQ_RDNA3_SMALL_M");
        return s ? atoi(s) : 8192;   // default-on; =0 is the kill-switch
    }();
    return v;
}

// The types the RDNA3_0 table widens to 8 warps; only these can be affected by the
// threshold, so only these instantiate the small_m kernel variant (keeps the HIP
// object growth to the affected types instead of doubling every ksplit instance).
static constexpr bool mmvq_rdna3_0_small_m_type(ggml_type type) {
    return type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
           type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_NL;
}

// Does this weight tensor take the narrow (1-warp) block?  `nrows` is the weight's row
// count M; it is a tensor property, not a batch property.
static bool mmvq_rdna3_0_small_m_weight(ggml_type type, int64_t nrows) {
    if (mmvq_rdna3_0_small_m() <= 0) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
            return true;
        case GGML_TYPE_Q8_0:
            return nrows >= MMVQ_RDNA3_SMALL_M_MIN && nrows <= mmvq_rdna3_0_small_m();
        default:
            return false;
    }
}

// Q6_K short-K (K <= 512 columns, i.e. at most two Q6_K super-blocks per row; the 256-wide hc up
// weights of Qwen4-35B-A3B UD-IQ4_XS): the 8-warp block leaves seven warps idle -- K = 256 is one
// block per row, so (vdr 2) only lanes 0..15 of warp 0 hold a dot -- and gfx1100 spends ~20 us on a
// 256 x 8192 weight.  The 1-warp block gives every row the same lanes, the same items and the same
// warp reduction (the other warps only added +0.0 to it): bit-identical at every width, so the
// fused launches that still pass only M stay exact against it.  GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K=0: off.
static bool mmvq_rdna3_0_q6k_short_k(ggml_type type, int64_t ncols) {
    static const bool on = [] { const char * s = getenv("GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K"); return !s || atoi(s) != 0; }();
    return on && type == GGML_TYPE_Q6_K && ncols <= 2*QK_K;
}

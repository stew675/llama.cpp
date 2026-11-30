#pragma once

#include "common.cuh"

// RDNA mmvq launch-parameter policy (part 2): per-type/per-shape overrides that build on the
// upstream calc_nwarps()/calc_rows_per_block() kept in mmvq.cu.  mmvq.cu includes this after
// calc_rows_per_block() so the calls resolve.

// nwarps for a dense mmvq *weight* launch (the ksplit kernel).  A Q8_0 weight with a
// short K (the MoE attention qkv/gate and the lm_head, K < 4096) wins from the
// pre-2026-09-11 wider block; the long-K Q8_0 hybrid projections (dense 27B
// attn_v/ssm_out, K >= 5120) lose from it and shift the MTP arithmetic, so they stay
// at 1.  The choice is per tensor shape (K is fixed for a weight), so W = 1..8 of the
// same tensor still agree.  Fusion ops (GDN/SSM, shared-expert, the gate fusions)
// MUST keep plain calc_nwarps -- their nwarps is a single-token reduction-order anchor.
// (wip/nwarps: a fusion kernel that *replaces* a dense mmvq weight launch is the
// exception -- it must use calc_nwarps_weight() with the same row-scoped small_m as
// the launch it replaces, see ggml_cuda_op_ssm_gate_beta / _conv_l2_gatebeta /
// _shexp_down_gate.)
static constexpr __host__ __device__ int calc_nwarps_weight(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool long_k, bool small_m = false) {
    if (table_id == MMVQ_PARAMETERS_RDNA4 && type == GGML_TYPE_Q8_0 && !long_k && ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        return 8;
    }
    return calc_nwarps(type, ncols_dst, table_id, false, false, small_m);
}

// rows_per_block override for dispatch-selected kernels (e.g. the small-K MoE
// down projection on RDNA, where a single 544 B row per block underutilizes the
// memory system). 0 = use calc_rows_per_block().
static constexpr __host__ __device__ int calc_rows_per_block_override(int rows_per_block, ggml_type type, int ncols_dst, int table_id, bool small_k, int nwarps) {
    return rows_per_block > 0 ? rows_per_block : calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
}

// rows per block for a dense mmvq *weight* launch (the ksplit kernel).  On RDNA4 a
// multi-token (verify) batch computes several rows per block so the ncols_dst q8_1
// activation columns are loaded once per block instead of once per row.  Each row's
// accumulation (thread mapping, K order, warp reduction) is unchanged, so W = 1..8
// stay bit-identical.
#ifndef GGML_MMVQ_RDNA4_WEIGHT_RPB
#define GGML_MMVQ_RDNA4_WEIGHT_RPB 4
#endif
// the RDNA4 verify-width row concat (block 0000) requires every segment to be a multiple of the rows per block
static_assert(GGML_MMVQ_RDNA4_WEIGHT_RPB == 4, "RDNA4 verify row concat: segments must be multiples of the rows per block");
// Multi-row blocks only pay off while the launch still has enough blocks to fill the GPU:
// with fewer than this many blocks (e.g. 1024-row K/V or 48-row SSM projections at 4 rows)
// the one-row launch is faster.
#ifndef GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS
#define GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS 512
#endif
// Largest grid of the single-token dense decode launch; larger weights loop over their rows (see launch_ksplit_rpb).
#ifndef GGML_MMVQ_RDNA4_DECODE_GRID
#define GGML_MMVQ_RDNA4_DECODE_GRID 1792
#endif
// The types that take that row loop (Q3_K loses 8-35 % from it); the others compile to the one-row kernel as before.
static constexpr __host__ __device__ bool mmvq_decode_grid_loop_type(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS ||
           type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S;
}
// gfx1100 (RDNA3_0) rows per block for a Q4_K verify batch (ncols_dst 2..8), same row-block
// decomposition as the RDNA4 rule below: each row's accumulation is unchanged (bit-identical).
// gfx1100 sweep (nwarps 1/2/4/8 x rows 1/2/4, Qwen3.8-27B Q4_K_M, MTP n-max 3): 4 rows at
// nwarps 1 was the fastest bit-identical point (~+7 % MTP decode), greedy text unchanged;
// nwarps > 1 changes the K-split order and was no faster.  With the 32-element dot product
// (vec_dot_q4_K_q8_1_vdr4_dense) 2 rows is faster: W = 4 kernel times vs 4 rows, ffn_gate/up
// 71.4 -> 69.4 us, attn_qkv 41.8 -> 39.3, attn_q 48.3 -> 46.5; 8 rows is slower everywhere.
// The multi-row guard in mmvq.cu is only compiled for types where RDNA4 also takes >1 row:
// extend it before adding other types here.
#ifndef GGML_MMVQ_RDNA3_Q4K_WEIGHT_RPB
#define GGML_MMVQ_RDNA3_Q4K_WEIGHT_RPB 2
#endif
// Q5_K and IQ4_XS sat at 1 row while Q4_K and Q6_K took 2, because the dense 32-element dot product
// that makes multiple rows pay (see the Q4_K dense kernel) only existed for Q4_K.  Issue #374: with
// vec_dot_q5_K_q8_1_vdr4_dense landed (and these rows), gfx1100 27B UD-Q4_K_M, m = 4096 k = 14336,
// us/call -- Q5_K 33.01/44.57/69.10/81.15/115.09 -> 22.23/27.20/41.61/51.08/70.21 at n = 1/2/4/5/8;
// IQ4_XS (rows only; the dot product is unchanged) 18.39/24.95/37.73/43.39/63.84 ->
// 18.40/22.06/30.51/34.84/47.37, i.e. flat at n = 1 as it must be because n = 1 takes one row either
// way.  The model's own Q5_K shapes gain the same ~30 % (n = 1, m = 6144/10240/12288 k = 5120:
// 18.54/28.87/34.35 -> 13.02/20.21/24.54), and every width above 8 is MMQ, so it is untouched.
// Rows are a row-block decomposition, so each row's accumulation -- and therefore the W = 1..8
// logits -- is unchanged (bit-identical, test-logits-width-probe PASS).
#ifndef GGML_MMVQ_RDNA3_Q5K_WEIGHT_RPB
#define GGML_MMVQ_RDNA3_Q5K_WEIGHT_RPB 2
#endif
#ifndef GGML_MMVQ_RDNA3_IQ4XS_WEIGHT_RPB
#define GGML_MMVQ_RDNA3_IQ4XS_WEIGHT_RPB 2
#endif
// gfx1100 (RDNA3_0) rows per block for a Q8_0 verify batch (ncols_dst 2..8): WIDE = 8-warp blocks (every M outside the small_m band),
// NARROW = one-warp blocks (small_m: M in 2048..GGML_CUDA_MMVQ_RDNA3_SMALL_M).  Only the row-to-block map changes: bit-identical.
#ifndef GGML_MMVQ_RDNA3_Q8_0_RPB_WIDE
#define GGML_MMVQ_RDNA3_Q8_0_RPB_WIDE 2
#endif
#ifndef GGML_MMVQ_RDNA3_Q8_0_RPB_NARROW
#define GGML_MMVQ_RDNA3_Q8_0_RPB_NARROW 1
#endif
static constexpr __host__ __device__ int calc_rows_per_block_weight(ggml_type type, int ncols_dst, int table_id, bool small_k, int nwarps) {
    if (table_id == MMVQ_PARAMETERS_RDNA3_0 && type == GGML_TYPE_Q8_0 && ncols_dst >= 2 && ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        return nwarps > 1 ? GGML_MMVQ_RDNA3_Q8_0_RPB_WIDE : GGML_MMVQ_RDNA3_Q8_0_RPB_NARROW;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0 && type == GGML_TYPE_Q4_K && ncols_dst >= 2 && ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        return GGML_MMVQ_RDNA3_Q4K_WEIGHT_RPB;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0 && type == GGML_TYPE_Q5_K && ncols_dst >= 2 && ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        return GGML_MMVQ_RDNA3_Q5K_WEIGHT_RPB;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0 && type == GGML_TYPE_IQ4_XS && ncols_dst >= 2 && ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        return GGML_MMVQ_RDNA3_IQ4XS_WEIGHT_RPB;
    }
    // (The 1-warp Q6_K short-K launches inherit these 2 rows; not separately measured.)
    // Q6_K (8-warp blocks) peaks at 2 rows: gfx1100 W = 4 kernel times vs 1 row, Qwen3.8-27B: lm_head 248320 x 5120
    // -18 %, attn_qkv 10240 x 5120 -14 %, ffn_down 5120 x 17408 -3 %; 4 rows is slower on the last two, 8 spills.
    if (table_id == MMVQ_PARAMETERS_RDNA3_0 && type == GGML_TYPE_Q6_K && ncols_dst >= 2 && ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        return 2;
    }
    // The three IQ types the rule above leaves at one row, and on a mostly-IQ 27B (Qwen3.8-27B UD-IQ3_S: 127 IQ3_S, 77
    // IQ3_XXS and 21 IQ2_S tensors at 5120..17408 rows) that is most of the weight bank it does not cover (issue #432).
    // Unlike the Q4_K/Q5_K rows this is NOT the dense 32-element dot product -- `_vdr4_dense` in vecdotq.cuh has no IQ
    // counterpart -- and the gain is much larger than the "halved y loads" that argument would predict, because a block
    // also reads its two weight rows once instead of twice.  Rows are a row-block decomposition over the dst axis, so
    // each row keeps its own dot product, K-split residue class and warp reduction: W = 1..8 stay bit-identical
    // (test-logits-width-probe RS=0 reads worst maxdiff 0 at P = 8/32/1024, and the same-seed greedy text is identical
    // in the one-row and two-row builds).  gfx1100, ROCm 10.2, us/call, one row -> two, n = 2/4/8: IQ3_S 10240x5120
    // 30.50/42.10/65.42 -> 24.80/31.78/47.67, 17408x5120 49.28/70.65/111.52 -> 40.08/52.26/80.31, 5120x17408
    // 49.80/69.59/114.15 -> 40.67/52.56/83.41; IQ2_S -18..-21 %; IQ3_XXS -9..-20 % (the weakest of the three, its dot
    // product is the most expensive).  n = 1 is flat in every row, as it must be: the rule is gated on ncols_dst >= 2.
    // The launch only takes it for an even row count of at least GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS * 2 (see
    // launch_ksplit), so a 1024-row weight is the floor and every one of the model's shapes above is inside the band.
    // Census: GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1 prints MMVQ_RDNA3_WEIGHT_RPB for every launch that takes rpb > 1.
    if (table_id == MMVQ_PARAMETERS_RDNA3_0 && ncols_dst >= 2 && ncols_dst <= MMVQ_MAX_BATCH_SIZE &&
            (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ2_S)) {
        return 2;
    }
    // RDNA3_5: the verify-width multi-row row-block decomposition was only the RDNA4 rule.  A
    // gfx1151 batched-decode sweep (npl 1/4/8, Qwen4 GSQ / NemoChonk GSQ/MXFP4 / Glimmer, q8_0 KV)
    // showed ncols_dst 2..4 flat and ncols_dst 5..8 a large win on dense k-quants (Glimmer Q4_K
    // npl8 +35 % TG, NemoChonk GSQ +4.2 %), so RDNA3_5 takes the rule for ncols 5..8 except Q8_0
    // (whose 2-warp block was flat/slightly worse).  Rows are an independent row-block
    // decomposition, so each row keeps its own unchanged dot product (bit-identical).
    // Kill switch (host, mmvq.cu): GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB=0 restores one row per block.
    if ((table_id == MMVQ_PARAMETERS_RDNA4 || (table_id == MMVQ_PARAMETERS_RDNA3_5 && ncols_dst >= 5 && type != GGML_TYPE_Q8_0)) && ncols_dst >= 2 && ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        // Multi-row blocks only pay off for one-wave blocks: the 8-wave Q8_0 short-K block
        // (calc_nwarps_weight) was measured slower at every row count (K = 2880, 8 tokens:
        // +21..41 %, issue #71). Two rows beat one from 4 tokens on (gfx1201, K 640 / 2560 / 2880, 512..10240
        // rows: -14..-17 % summed at 4..6 tokens, -3 % at 8, worst shape +3.7 %) but not at 2..3 tokens.
        // Single-token decode does not come here (see launch_ksplit).
        if (nwarps > 1) {
            return ncols_dst >= 4 ? 2 : 1;
        }
        constexpr int rpb_max = GGML_MMVQ_RDNA4_WEIGHT_RPB;
        switch (type) {
            // gfx1201 sweep (rows 1/2/4 x every type x n = 2..8 x 4 shapes): these gain
            // nothing from more rows (NVFP4 loses 40-60 %, Q1_0 ~10 %) and keep one row.
            case GGML_TYPE_NVFP4:
            case GGML_TYPE_Q1_0:
                return 1;
            // these peak at 2 rows
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_Q2_0:
                return rpb_max < 2 ? rpb_max : 2;
            // q5_1 is the exception: two rows regress the narrow verify widths on ROCm 7.14.
            // One row is 6.6-7.1 % faster at n = 2..4 (gfx1201, m=4096 k=14336), while two rows
            // stay ahead from n = 5 (up to +16 % at n = 8), so the row count follows the width.
            // rows-per-block is a weight-row block decomposition, not a K reduction knob.
            case GGML_TYPE_Q5_1:
                return ncols_dst <= 4 ? 1 : (rpb_max < 2 ? rpb_max : 2);
            // Q2_K's dot product exceeds the 256-VGPR budget at 4 rows x 7..8 columns and
            // spills to scratch; it keeps 2 rows there.
            case GGML_TYPE_Q2_K:
                return ncols_dst > 6 && rpb_max > 2 ? 2 : rpb_max;
            default:
                return rpb_max;
        }
    }
    return calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
}

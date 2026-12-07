#pragma once
#include "common-context.cuh"
#include "common.cuh"
struct ggml_cuda_gdn_conv_match {
    int concat_idx = -1, conv_idx = -1;   // node indices
    const ggml_tensor * x = nullptr;      // [C, T] F32, rows xs floats apart: the transposed tensor, or a row view of a wider
                                          // projection (a merged qkv + z GEMV: Qwen4-35B-A3B)
    const ggml_tensor * x_root = nullptr; // the tensor that owns x's memory (x itself when x is no view): the alloc deps hold it
    int64_t xs = 0;                       // x row stride in floats (C when contiguous)
    const ggml_tensor * state = nullptr;  // [3, C] F32 contiguous
    const ggml_tensor * concat = nullptr; // [T+3, C] F32
    const ggml_tensor * w = nullptr;
    ggml_tensor * conv_out = nullptr;
    int64_t C = 0, T = 0, tail_from = 0;  // first concat column that must be materialized
    bool silu = false;
    // snapshot fold: the direct kernel also writes the 3-column snapshot tails, CONCAT and the snapshot CPYs launch nothing
    static constexpr int SNAP_MAX = 8;
    bool snap = false;
    int  n_snap = 0;
    int  snap_idx[SNAP_MAX] = {};         // node indices of the snapshot CPYs
    int  snap_col[SNAP_MAX] = {};         // first concat column each one copies
    ggml_tensor * snap_dst[SNAP_MAX] = {};
    // rs_replay window form: state = CONT(TRANSPOSE(state_win)), state_win a contiguous [C, 3] GET_ROWS output, the CONT at
    // cont_idx (structure only); from_win: this launch reads state_win transposed and the CONT launches nothing
    const ggml_tensor * state_win = nullptr;
    int  cont_idx = -1;
    bool from_win = false;
    // the rs_replay tail store taken into the window-form launch (ggml_cuda_gdn_conv_tail_try_fuse): the last tail_n columns
    // of [window | x], from column tail_col0, written channel-first to tail_dst (the cache row); tail_n == 0: none
    ggml_tensor * tail_dst = nullptr;
    int tail_col0 = 0, tail_n = 0;
    // the replay-row form of the window form (ggml_cuda_gdn_conv_row_decide; row_cache != nullptr): window element (c, j) is
    // read from the cache row row_ids[0] of row_cache, history column row_cols[j], channel c -- the ids read on the device
    const ggml_tensor * row_cache = nullptr;
    const ggml_tensor * row_ids   = nullptr;
    const ggml_tensor * row_cols  = nullptr;
    size_t  row_offs = 0;                 // the history within the row, bytes
    int64_t row_cs   = 0;                 // the history's column stride, floats
};
bool ggml_cuda_gdn_conv_match_at_concat(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_match & m);
bool ggml_cuda_gdn_conv_pattern_at_concat(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_match & m);
// the pattern, and at one token also the q / k norm pair the decode fold needs (structure only): the delivery owns the chain
bool ggml_cuda_gdn_conv_claims_at_concat(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_conv_match & m);
ggml_tensor * ggml_cuda_gdn_conv_norm_hold_until(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m);
// WIP STEP 6 bit 12: structure-only hold target (last front node) for the fused NemoChonk prefill conv + front
// (ggml_cuda_nc_gdn_conv_front_try); nullptr when the fusion cannot apply.  g_root: the gate input's view root.
ggml_tensor * ggml_cuda_nc_gdn_conv_front_hold_until(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m,
                                                     const ggml_tensor ** g_root = nullptr);
bool ggml_cuda_gdn_conv_match_at_conv(const ggml_cgraph * cgraph, int j, ggml_cuda_gdn_conv_match & m);
void ggml_cuda_gdn_conv_write_tail(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_match & m);
struct gdn_conv_norm_args;
void ggml_cuda_gdn_conv_direct(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_match & m, const gdn_conv_norm_args * norm = nullptr);
int  ggml_cuda_gdn_conv_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
int  ggml_cuda_gdn_conv_snap_try_fuse(const ggml_cgraph * cgraph, int i);
int  ggml_cuda_gdn_conv_tail_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// The replay-row form's structure (graph_optimize and the decision alike, no data pointers): the window-form match gm's window is
// GET_ROWS(hist, cols) and hist a reshape of the history gather g1 = GET_ROWS(cache, ids).  Fills g1 / cols / ids.
bool ggml_cuda_gdn_conv_row_pattern(const ggml_cuda_gdn_conv_match & gm, const ggml_tensor *& g1, const ggml_tensor *& cols,
        const ggml_tensor *& ids);
// The replay-row decision at the history gather g1 (node g1_idx): a function of the graph, its data pointers and the gather index,
// plus "no record outstanding".  rec != nullptr: records it on success.  why (optional): 0 = no window gather reads g1, else the
// first failed condition.
struct ggml_cuda_gdn_gather_index;
bool ggml_cuda_gdn_conv_row_decide(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int g1_idx,
        const ggml_cuda_gdn_gather_index & idx, ggml_backend_cuda_context::gdn_conv_row_rec * rec, int * why = nullptr);

// the merged gate / beta chain right after the conv fold's last node (no-op nodes between): its MUL_MAT index, or -1
int ggml_cuda_gdn_conv_gate_beta_next(const ggml_cgraph * cgraph, int last);
// the gate / beta chain's last node when the conv + gate / beta one launch may take it (graph_optimize holds the conv's inputs until it)
ggml_tensor * ggml_cuda_gdn_conv_gate_beta_hold_until(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m);
// the F32 gate / beta chain (separate ssm_alpha / ssm_beta, then the beta SIGMOID) the window-form launch at the CONT may
// also run: its MUL_MAT index (the SIGMOID is + 8), or -1.  Structure only (graph_optimize holds the conv's inputs until it)
int ggml_cuda_gdn_conv_front_gb_chain(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m);
// the Q8_0 merged gate / beta chain the same launch may take at 2..4 tokens (its SIGMOID is node returned + 7), or -1
int ggml_cuda_gdn_conv_front_q8gb_chain(const ggml_cgraph * cgraph, const ggml_cuda_gdn_conv_match & m);
// the CONT of the window-form conv whose launch may also take the gate / beta chain after it -- the Q8_0 merged one (q8) or
// the separate F32 pair (!q8) -- within 16 nodes after node `from` (structure; the device checked by the caller): its index,
// and *until the chain's SIGMOID index; -1: none
int ggml_cuda_gdn_conv_front_cont_after(const ggml_cgraph * cgraph, int from, int * until, bool q8);

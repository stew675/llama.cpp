// The delivery's CUDA graph fusion dispatcher (matchers + per-concern try-fuse arms).
// Split out of ggml-cuda.cu (an upstream hub); declared here, defined in ggml-cuda-try-fuse.cu.
#pragma once
#include "common-context.cuh"

#include "common.cuh"

// fusion debugging / test-fusion interface (upstream 0447d8f3f)
struct ggml_cuda_fusion_info;

struct ggml_cuda_fusion_info * ggml_cuda_fusion_info_get(int device);
void ggml_cuda_fusion_info_stats_init (struct ggml_cuda_fusion_info * finfo);
void ggml_cuda_fusion_info_stats_reset(struct ggml_cuda_fusion_info * finfo);
int  ggml_cuda_fusion_info_stats_get  (struct ggml_cuda_fusion_info * finfo, const char ** labels, uint64_t * counts, int n);
void ggml_cuda_fusion_info_set_enabled(struct ggml_cuda_fusion_info * finfo, bool enabled);

bool ggml_cuda_fusion_disabled(int device);
bool ggml_cuda_fusion_stats_enabled(int device);
void ggml_cuda_fusion_count(int device, const char * label);

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// move MUL_MATs on one src1 together for MMVQ groups, return whether groups exist (called from graph_optimize)
bool ggml_cuda_fusion_reorder_mul_mat_vec_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph);

// Upstream #29948's dense fused gate/up/GLU MMQ predicate (defined in ggml-cuda.cu, next to the matcher the
// graph optimizer uses); the arm itself lives here with the rest of the dispatcher.
bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu);

// Also used by the graph optimizer in ggml-cuda.cu.
bool ggml_cuda_gdn_state_gather_deferrable(const ggml_cgraph * cgraph, int node_idx);

// Cheap prefilter: non-null (the gather's cache root) when the node is a GDN-state-gather candidate.
// The graph loop uses it so the index below is built only on a graph that actually has candidates.
const ggml_tensor * ggml_cuda_gdn_gather_candidate(const ggml_cgraph * cgraph, int node_idx);

// One pass over the graph answers ggml_cuda_gdn_state_gather_deferrable for every gather, replacing the
// per-gather forward walk (O(gathers x nodes): ~48 gathers x ~1900 nodes on a 64-layer GDN decode graph).
// Conservative relative to the walk -- any disagreement can only drop a deferral, never add one, so the
// kernel path is unchanged either way.  GGML_CUDA_GDN_GATHER_INDEX=0 selects the walk; =2 runs both and
// aborts on a different answer.
struct ggml_cuda_gdn_gather_index {
    struct gather_info {
        int  gdn          = -1;    // index of the GATED_DELTA_NET whose state (src[5]) roots at the gather
        int  n_gdn        = 0;
        bool other_reader = false; // a non-view node other than that GDN reads the gathered rows
        int  concat       = -1;    // index of the GDN conv CONCAT whose state (src[0]) roots at the gather
        int  n_concat     = 0;
        // the rs_replay window gather: a GET_ROWS whose source (src[0]) roots at the gather.  It still sets other_reader
        // (the deferrals above stay as they were); other_nonwin: a non-view reader other than that GDN and the window gathers
        int  win          = -1;
        int  n_win        = 0;
        bool other_nonwin = false;
    };
    // the non-view readers of a window gather (above): the window form's CONT (through its TRANSPOSE) and the tail store's
    // CONCAT (through a VIEW, its src[0])
    struct win_info {
        int  cont     = -1;
        int  n_cont   = 0;
        int  concat   = -1;
        int  n_concat = 0;
        bool other    = false;
    };
    std::unordered_map<const ggml_tensor *, gather_info>      gathers; // keyed by the candidate GET_ROWS
    std::unordered_map<const ggml_tensor *, win_info>         wins;    // keyed by the window GET_ROWS
    std::unordered_map<const ggml_tensor *, std::vector<int>> writers; // cache root -> non-view nodes rooted at it
    bool built = false;
};
void ggml_cuda_gdn_gather_index_build(const ggml_cgraph * cgraph, ggml_cuda_gdn_gather_index & idx);

// Per-graph READER COUNTS (TODO #379).  A fusion matcher that elides a node's output must know how many nodes
// read that output THROUGH VIEWS as well as directly, and every such count walked every source of every node.
// On a 64-layer hybrid a graphs-off decode step takes ~100 of those counts per graph_compute (three per GDN layer
// in ggml_cuda_gdn_norm_gate_match, one per gated MUL in ggml_cuda_find_mul_q8_1_matmul), which is most of the
// dispatcher's host time.  One pass fills every tensor's count instead -- the same numbers the walk returns, by
// construction: a source slot counts once for `src` and once for `src->view_src`.  Built on the first count taken
// inside one graph_compute and dropped with it (ggml_backend_cuda_context::use_counts_cur).
// GGML_CUDA_USE_COUNT_INDEX=0 walks (the pre-#379 behaviour); =2 runs both and aborts on a different answer, which
// is the decision-equivalence oracle.
struct ggml_cuda_use_counts {
    std::unordered_map<const ggml_tensor *, int> uses;   // tensor -> number of node source slots reading it
    bool built = false;
};
bool ggml_cuda_gdn_state_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx);
// the conv-state gather of a GDN layer whose direct conv reads the cache row itself (ggml_cuda_gdn_conv_direct)
bool ggml_cuda_gdn_conv_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx);
struct ggml_cuda_topk_moe_args;
bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, struct ggml_cuda_topk_moe_args & args);

// upstream 4f9c6e7bf fusion graph passes (defined in ggml-cuda-try-fuse.cu, called by graph_optimize): gather a
// conv-state chain or a GDN-prologue chain next to its consumer and keep its inputs alive until the fused kernel runs
struct ggml_backend_graph_optimize_params;
void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, struct ggml_backend_graph_optimize_params * params);
void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, struct ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] reserve the converted copy of producer outputs read by quantized matmuls (called from graph_optimize)
void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] the rows of src1 as type, written by its producer in this evaluation, or nullptr
const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type);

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
bool ggml_cuda_gdn_state_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx);
// the conv-state gather of a GDN layer whose direct conv reads the cache row itself (ggml_cuda_gdn_conv_direct)
bool ggml_cuda_gdn_conv_gather_deferrable(const ggml_cgraph * cgraph, int node_idx, const ggml_cuda_gdn_gather_index & idx);

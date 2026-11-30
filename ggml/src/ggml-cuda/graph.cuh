#pragma once

// CUDA graph capture and concurrent stream state, only needed by ggml-cuda.cu and fusion.cu

#include "common-context.cuh"

#include "graph-cache-lru.h"

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef USE_CUDA_GRAPH
// cudaGraphExecUpdate keeps stale kernel cluster dims (cuBLAS sm90), re-instantiate when they change
// TODO: add a test, fails on H100 (driver 590.48.01, CUDA runtime 12.9.79, cuBLAS 12.9.1.4) for F16 MUL_MAT with
//       ne01 1200 <-> 1040 (k=768, n=1024) between graph updates, see https://github.com/ggml-org/llama.cpp/pull/31284
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
#define USE_CUDA_GRAPH_CLUSTER_CHECK
#endif

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
// cluster dims of a clustered kernel node
struct ggml_cuda_graph_cluster {
    size_t   node;
    uint32_t x, y, z;

    bool operator==(const ggml_cuda_graph_cluster & other) const {
        return node == other.node && x == other.x && y == other.y && z == other.z;
    }
};
#endif

struct ggml_cuda_graph_instance {
    cudaGraphExec_t handle = nullptr;
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters;
#endif

    operator cudaGraphExec_t() const { return handle; }
};
#endif // USE_CUDA_GRAPH

struct ggml_cuda_graph {
#ifdef USE_CUDA_GRAPH
    ~ggml_cuda_graph() {
        for (cudaGraphExec_t instance : instances) {
            CUDA_CHECK(cudaGraphExecDestroy(instance));
        }
    }
    // the ggml graph is captured as a series of CUDA graphs, so the GPU can run one chunk while the next is enqueued
    std::vector<ggml_cuda_graph_instance> instances;
    size_t num_nodes = 0;
    std::vector<cudaGraphNode_t> nodes;
    bool disable_due_to_gpu_arch = false;
    bool warmup_complete = false;
    // A capture was deferred because the slab's wide band was armed: the direct runs in that stretch
    // served the graph's pool temporaries from the band, so they are NOT cached for a capture.  The
    // first disarmed compute runs directly to populate the pool (outside the slab), and the capture
    // follows on the next one.  See the graph-capture guard in ggml-cuda.cu.
    bool capture_deferred = false;
    bool disable_fusion = false;
    uint64_t uid = 0;
    int64_t last_used_time = 0;
    // ggml_cuda_graph_mem_gen() of the graph's device when it was captured: a captured graph bakes in
    // the addresses of pool temporaries and per-context scratch buffers, so it is recaptured once any
    // of that memory has been freed (see ggml_cuda_graph_mem_freed)
    uint64_t mem_gen = 0;
    // What a replay bakes in, per node, packed to the sources the node actually has.  The compare that
    // guards a replay is O(nodes) and runs on EVERY graph_compute (the scheduler mints a fresh
    // `cgraph->uid` per split, so the `uid` early-out in ggml_cuda_graph_update_required cannot fire),
    // so its per-node bytes are a decode-time cost: a fixed GGML_MAX_SRC layout spends 720 of its 1048
    // bytes on slots a node leaves empty (measured: 1.4 non-null sources per node on a decode split).
    //   `prop_nodes`   the node header verbatim, `src[]`/`view_src` object identity included (the backend
    //                  buffer handle is excluded where GGML_CUDA_GRAPH_IGNORE_BUFFER is on -- see
    //                  ggml_cuda_graph_node_match) -- that is what the guard compares, and it is why a
    //                  null/non-null source layout can be taken for granted when the src run is walked.
    //   `prop_srcs`    the data pointer, TYPE and geometry of every non-null source, in source index
    //                  order.  `data`/`ne`/`nb`/`type` is the complete set of source properties the
    //                  kernels' dispatch reads (a quantised type's block size, `ggml_is_quantized`,
    //                  `ggml_needs_scale` and the dequant family are all functions of it), and leaving
    //                  `type` out is not a hypothetical: two types with the same block geometry are
    //                  invisible to the other three, so a replay would run the wrong dequantisation.
    //                  Measured (TODO #453): iq3_s and q3_K are both 110 B/block and f16 and bf16 both
    //                  2 B/element, so a test-harness graph that rebuilds at the same addresses with a
    //                  different weight type matched every other field and replayed the previous case's
    //                  kernel -- NaN for iq3_s->q3_K, ~0.5 for f16->bf16.
    //   `prop_src_off` prop_nodes.size() + 1 entries delimiting each node's run in `prop_srcs`.
    struct src_properties {
        const void *    data;
        enum ggml_type  type;
        int64_t         ne[GGML_MAX_DIMS];
        size_t          nb[GGML_MAX_DIMS];
    };
    std::vector<ggml_tensor>    prop_nodes;
    std::vector<uint32_t>       prop_src_off;
    std::vector<src_properties> prop_srcs;
    // convert scratch data pointer per node (not a src of any node, but captured kernels use it)
    std::vector<const void *>   prop_extra;
    // P2-1: the buffer metadata of each node (its buffer-type object, usage and presence), compared
    // alongside the header.  The buffer HANDLE itself is excluded (see ggml_cuda_graph_node_match):
    // a drop and re-reserve creates a new handle at the same addresses, but a freed VA reused by a
    // different buffer type / usage (unified memory) or flipping null <-> non-null is caught here.
    // The type pointer is a buffer-type singleton, stable across buffer re-creation (never dereferenced).
    struct buffer_properties {
        const void * buft;
        uint32_t     usage;
        uint32_t     has;
    };
    std::vector<buffer_properties> prop_bufs;

    bool is_enabled() const {
        static const bool disable_cuda_graphs_due_to_env = (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr);
        return !(disable_due_to_gpu_arch || disable_cuda_graphs_due_to_env || ggml_cuda_pool_debug_enabled());
    }
#endif
};

struct ggml_cuda_concurrent_event {
    std::vector<cudaEvent_t> join_events;
    cudaEvent_t              fork_event = nullptr;

    int                                          n_streams = 0;
    std::unordered_map<const ggml_tensor *, int> stream_mapping;

    // Original order of nodes in this concurrent region (before interleaving)
    // Used to restore grouping for fusion within streams
    std::vector<const ggml_tensor *> original_order;

    const ggml_tensor * join_node;

    ggml_cuda_concurrent_event() = default;

    ggml_cuda_concurrent_event(const ggml_cuda_concurrent_event &) = delete;
    ggml_cuda_concurrent_event & operator=(const ggml_cuda_concurrent_event &) = delete;

    explicit ggml_cuda_concurrent_event(int n_streams) : n_streams(n_streams) {
        join_events.resize(n_streams);

        for (size_t i = 0; i < join_events.size(); ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&join_events[i], cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    }

    ggml_cuda_concurrent_event(ggml_cuda_concurrent_event && other) noexcept
    : join_events(std::move(other.join_events))
    , fork_event(other.fork_event)
    , n_streams(other.n_streams)
    , stream_mapping(std::move(other.stream_mapping))
    , original_order(std::move(other.original_order))
    , join_node(other.join_node) {
        other.fork_event = nullptr;
    }

    // 1. check if any branches write to overlapping memory ranges (except the join node)
    // 2. check whether all srcs are either within the branch or outside the nodes covered by ggml_cuda_concurrent_event
    // we assume all nodes have the same buffer
    bool is_valid() const {
        std::vector<std::vector<std::pair<int64_t, int64_t>>> write_ranges;
        write_ranges.resize(n_streams);

        // get join_node's memory range to exclude from overlap checking.
        // multiple nodes can use join_node's buffer; we synchronize on the join node.
        const ggml_tensor * join_t     = join_node->view_src ? join_node->view_src : join_node;
        const int64_t       join_start = (int64_t) join_t->data;
        const int64_t       join_end   = join_start + ggml_nbytes(join_t);

        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer.
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // concurrent streams live in the reserved branch range
            GGML_ASSERT(stream >= GGML_CUDA_STREAM_BRANCH_BASE &&
                        stream <  GGML_CUDA_STREAM_BRANCH_BASE + n_streams);
            write_ranges[stream - GGML_CUDA_STREAM_BRANCH_BASE].emplace_back(t_start, t_end);
        }

        for (int i = 0; i < n_streams; ++i) {
            // sorts first by start then by end of write range
            std::sort(write_ranges[i].begin(), write_ranges[i].end());
        }

        bool writes_overlap = false;
        bool dependent_srcs = false;
        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // check if this buffer's write data overlaps with another stream's
            std::pair<int64_t, int64_t> data_range = std::make_pair(t_start, t_end);
            for (int i = 0; i < n_streams; ++i) {
                if (i == stream - GGML_CUDA_STREAM_BRANCH_BASE) {
                    continue;
                }
                auto it = std::lower_bound(write_ranges[i].begin(), write_ranges[i].end(), data_range);

                if (it != write_ranges[i].end()) {
                    const std::pair<int64_t, int64_t> & other = *it;

                    // std::lower_bound returns the first element where other >= data_range (lexicographically).
                    // This guarantees other.first >= data_range.first.
                    // Therefore, overlap occurs iff other.first < data_range.second
                    // (i.e., the other range starts before this range ends).
                    if (other.first < data_range.second) {
                        GGML_LOG_DEBUG("Writes overlap for %s", tensor->name);
                        writes_overlap = true;
                        break;
                    }
                }
            }

            //check if all srcs are either in branch or don't have a branch
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (!tensor->src[i]) {
                    continue;
                }

                auto it = stream_mapping.find(tensor->src[i]);

                if (it == stream_mapping.end()) {
                    continue;
                }

                if (it->second != stream) {
                    dependent_srcs = true;
                    break;
                }
            }

            if (dependent_srcs || writes_overlap) {
                break;
            }
        }

        return !writes_overlap && !dependent_srcs;
    }

    ~ggml_cuda_concurrent_event() {
        if (fork_event != nullptr) {
            CUDA_CHECK(cudaEventDestroy(fork_event));
        }
        for (cudaEvent_t e : join_events) {
            if (e != nullptr) {
                CUDA_CHECK(cudaEventDestroy(e));
            }
        }
    }
};

struct ggml_cuda_stream_context {
    std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> concurrent_events;

    void reset() {
        concurrent_events.clear();
    }
};

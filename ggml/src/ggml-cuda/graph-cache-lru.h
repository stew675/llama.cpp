#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

// Count cap / LRU eviction policy for the CUDA graph cache (cuda_graphs, see
// ggml_backend_cuda_context::cuda_graph in ggml-cuda.cu).  Header-only and dependency-free so host
// unit tests can check the policy directly.

static constexpr size_t GGML_CUDA_GRAPH_MAX_ENTRIES_DEFAULT = 256;

// GGML_CUDA_GRAPH_MAX_ENTRIES: positive override; unset / <= 0 / unparsable keeps the default.
static inline size_t ggml_cuda_graph_max_entries(const char * env_value) {
    const long v = env_value != nullptr ? atol(env_value) : 0;
    return v > 0 ? (size_t) v : GGML_CUDA_GRAPH_MAX_ENTRIES_DEFAULT;
}

// Iterator of the least-recently-used entry (the smallest last_used value, first on ties), or
// last when the range is empty.
template <typename Iter, typename LastUsedFn>
static inline Iter ggml_cuda_graph_lru_victim(Iter first, Iter last, LastUsedFn last_used) {
    if (first == last) {
        return last;
    }
    Iter victim = first;
    int64_t best = last_used(*first);
    for (Iter it = first; ++it != last; ) {
        const int64_t t = last_used(*it);
        if (t < best) {
            best = t;
            victim = it;
        }
    }
    return victim;
}

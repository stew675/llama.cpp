#pragma once

// wip/slab-transient-absorption (step 1): DERIVE the slab's auxiliary ("draft") reserve from the draft
// model's own GGUF instead of the flat `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT`.
//
// Background: the movable-boundary slab holds back `headroom + aux` at creation, and the MTP / speculative
// draft context is created AFTER the slab, so its VRAM comes out of that reserve.  The reserve is a one-shot
// decision (the slab's mapping cannot be reduced later), and getting it wrong is asymmetric:
//   - too SMALL: the draft eats the headroom, the outside cushion collapses and an outside `cudaMalloc`
//     aborts the run (the slab cannot unmap sub-ranges to help);
//   - too LARGE: the surplus is reclaimed into the arena by `ggml_cuda_slab_extend` when the draft left more
//     than `headroom` outside, so it mostly costs nothing.
// Measured on the field config (2026-10-17): the draft's real footprint is 3 584 MiB at
// `-ub 4096 -c 131072` and 4 000 MiB at `-ub 6144 -c 204800` -- the flat 3 584 constant is exactly the
// first and ~416 MiB short for the second, which is why a long-context run needs a bigger reserve than the
// constant implies.  The weights are 2 647 MiB of it (the draft GGUF's tensor bytes, exact); the rest is KV
// + compute + load transients.
//
// This estimate is deliberately CONSERVATIVE where the metadata is ambiguous (it returns `ok = false`
// rather than guessing when a key it needs is missing, and the caller then keeps the constant).

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>

struct common_draft_reserve {
    size_t weights = 0;   // draft weights that must be resident on the device (sum of GGUF tensor bytes)
    size_t kv      = 0;   // KV cache for `n_ctx`: attention k+v per layer + any declared indexer cache
    size_t compute = 0;   // the draft context's compute buffer (a measured tier keyed on the ubatch)
    size_t slack   = 0;   // the draft's own load / steady-state transients
    size_t total   = 0;   // weights + kv + compute + slack  ->  MOE_EXPERT_CACHE_AUX_RESERVE_MIB

    bool        ok   = false;   // false: the GGUF did not declare what we need -> keep the constant
    std::string note;           // why it failed, for the log
};

// Estimate the post-slab VRAM `path` (a draft GGUF) will need for `n_ctx` with the given KV types.
// `shares_model`: the draft runs the TARGET's weights (an embedded MTP head), so the weights term is 0 and
// `path` is the target's GGUF -- the caller only passes `true` when the draft's KV window is active, so an
// un-windowed run keeps the flat `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT` it has always had.
// `n_seq_max` / `kv_unified` size the MTP draft window the same way the cache does
// (`llama_spec_draft_kv_cells()`): a unified cache holds every sequence in one stream, so its window is
// granted per sequence and its cell count is `(win + one batch) x n_seq_max` (issue #264).
static inline size_t common_draft_reserve_compute_bytes(
        uint32_t kv_layers,
        uint32_t n_ctx,
        uint32_t n_ubatch) {
    if (kv_layers == 1 && n_ubatch <= 512) {
        if (n_ctx <= 65536) {
            return (size_t) 384 << 20;
        }
        if (n_ctx <= 131072) {
            return (size_t) 512 << 20;
        }
        return (size_t) 768 << 20;
    }
    return (n_ubatch > 4096 ? (size_t) 1024 : (size_t) 768) << 20;
}

common_draft_reserve common_draft_reserve_estimate(const std::string & path,
                                                   uint32_t n_ctx,
                                                   uint32_t n_ubatch,
                                                   ggml_type type_k,
                                                   ggml_type type_v,
                                                   bool shares_model = false,
                                                   uint32_t n_seq_max = 1,
                                                   bool kv_unified = false,
                                                   int32_t draft_kv_window = -1);

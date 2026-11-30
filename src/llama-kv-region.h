// The KV cache's region providers (patch-restructure T5: moved out of `src/llama-kv-cache.cpp`).
//
// The delivery replaces the KV cache's single `cudaMalloc` with a growable VMM REGION and adds an attendance
// pool with a pinned host mirror; both are *providers* the cache asks questions of.  They used to be a 429-line
// file-scope block inside upstream's `llama-kv-cache.cpp`; they live here so a re-base only has to re-place the
// call sites, not re-resolve the provider.  See `INVARIANTS.md` (r247) and `patches/README.md` block 14 for the
// design -- this file adds no behaviour.
//
// The PUBLIC half of the interface (`llama_kv_region_set_window_request`, `..._set_resident_cells`,
// `..._resident_cells_decided`, `..._is_enabled`, `..._set_probe`, `..._resident_cells_requested`) is declared in
// `llama-ext.h`, where the CLI/context surface lives.  What is declared HERE is the cache-side half: the buffer
// types a device offers, the pool-mirror type, and the spill/link accounting the cache prices a placement with.
#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <string>

struct llama_model;

// The backend hooks a provider resolves by proc-address (one per provider kind).  `n_used` is the cells that
// actually exist -- the windowed KV's spill boundary follows THAT, issue #314 F7.
typedef int (*llama_kv_region_grow_fn)(ggml_backend_buffer_t buffer, uint32_t n_cells, uint32_t n_used);
// the attendance pool's pinned mirror grows with the same padded watermark; it has no window, so no n_used
typedef int (*llama_kv_pool_grow_fn)(ggml_backend_buffer_t buffer, uint32_t n_cells);
typedef ggml_backend_buffer_type_t (*llama_kv_region_buft_split_fn)(ggml_backend_dev_t dev, size_t cells);

// What a spilled cell costs per decode step, on EVERY device (issue #314 F4): the per-device read rates, ready
// for a message, and the wall time of the whole worst-case spill on a tensor split.
struct llama_kv_spill_cost {
    std::string text;         // the per-device rates, ready for a message
    double      ms    = 0.0;  // wall time of the whole worst-case spill
    bool        any   = false;
};

bool llama_kv_region_enabled(void);
ggml_backend_reg_t          llama_kv_region_dev_reg     (ggml_backend_dev_t dev);
ggml_backend_buffer_type_t  llama_kv_region_buft        (ggml_backend_dev_t dev);
ggml_backend_buffer_type_t  llama_kv_region_buft_split  (ggml_backend_dev_t dev, size_t cells);
ggml_backend_buffer_type_t  llama_kv_pool_mirror_buft   (ggml_backend_dev_t dev);
bool                        kv_pool_shared_pool_device  (const llama_model & model);
uint32_t                    kv_pool_cells_request       (int32_t req);
size_t                      llama_kv_region_spill_budget (ggml_backend_dev_t dev);
void                        llama_kv_region_spill_reserve(ggml_backend_dev_t dev, size_t bytes);
llama_kv_spill_cost         llama_kv_region_spill_cost  (const llama_model & model, size_t spill_bytes);
llama_kv_region_grow_fn     llama_kv_region_grow_hook        (void);
llama_kv_pool_grow_fn       llama_kv_pool_mirror_grow_hook   (void);

// wip/adaptive-kv-stream-comparison (DESIGN-overlapped-kv.md §2.5): the overlapped KV stage's DECLARE hook.
// `build_attn` calls it once per attention layer, right after the layer's K/V views are made, so the backend can
// map those view pointers to the region tensors that back them and cycle a staging ring on the layer ordinal.
// `cache` is the llama memory context (an opaque per-cache key); a provider that cannot stage simply does not
// export the proc address, and the hook resolves to nullptr.
typedef bool (*llama_kv_stage_declare_fn)(ggml_backend_buffer_t buf, const void * cache, int32_t il,
        const void * k_data, const void * v_data, const struct ggml_tensor * k, const struct ggml_tensor * v);
llama_kv_stage_declare_fn   llama_kv_stage_declare_hook      (void);

// wip/adaptive-kv-stream-comparison: the batch write notification for the overlapped KV stage.  The cache
// reports the lowest cell index a batch writes before growing; a write inside the spilled prefix invalidates
// the stage mirror.  `llama_kv_stage_dirty_buffer` is the unconditional invalidation for in-place graph
// rewrites (K-shift) that bypass the batch writer path.
typedef void (*llama_kv_stage_note_write_fn)(ggml_backend_buffer_t buffer, uint32_t first_cell);
typedef void (*llama_kv_stage_dirty_fn)(ggml_backend_buffer_t buffer);
llama_kv_stage_note_write_fn llama_kv_stage_note_write_hook (void);
void                         llama_kv_stage_dirty_buffer    (ggml_backend_buffer_t buffer);

// The region PROBE (`llama_kv_region_set_probe`): true while the provider is being asked whether a device can
// host a window, so the cache can print what it found instead of silently falling back.  Shared state, one
// process (the provider is one per process).
extern bool g_kv_region_probe;

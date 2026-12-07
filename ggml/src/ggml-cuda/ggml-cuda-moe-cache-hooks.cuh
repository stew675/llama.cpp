// MoE expert-cache callbacks + op-offload staging hooks and the FA/H2D staging accounting.
// Split out of ggml-cuda.cu (an upstream hub); declared here, defined in
// ggml-cuda-moe-cache-hooks.cu.  The thin device-API wrappers (which touch the private
// ggml_backend_cuda_device_context) stay in ggml-cuda.cu.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

void * ggml_backend_cuda_stage_buffer(ggml_backend_t backend, int slot, size_t size);
void   ggml_backend_cuda_stage_release(ggml_backend_t backend, int slot);
void   ggml_backend_cuda_stage_upload(ggml_backend_t backend, void * dst, const void * data, size_t size, size_t tail_zero, ggml_backend_event_t ev);
bool   ggml_backend_cuda_stage_gather(ggml_backend_t backend, int slot, const void * src, size_t offset, size_t width, size_t stride_src, size_t n_copies, size_t tail_zero, ggml_backend_event_t ev, bool src_pinned);
void   ggml_backend_cuda_stage_wait(ggml_backend_t backend, ggml_backend_event_t ev);
void   ggml_backend_cuda_stage_d2d(ggml_backend_t backend, void * dst, const void * src, size_t size);
float  ggml_backend_cuda_stage_h2d_gbps(ggml_backend_t backend);
// wip/flash-next-prefill: the same per-device H2D calibration, reachable from the expert cache (which has no
// backend handle) so a link-dependent policy can read the DEVICE's own link.  Returns the cached value once the
// scheduler has calibrated; 0.0 when it has not run yet (callers must treat 0 as "unknown", not "slow").
float  ggml_cuda_device_h2d_gbps(int device);

// issue #388/#389: what the STAGED FILL's copy actually costs, as an effective rate at the granularity the fill
// moves (`piece` bytes, pinned host -> device, median of a few copies).  `ggml_cuda_device_h2d_gbps` answers
// "how fast is one 512 MiB copy" and that is the wrong number for a fill that issues one ~2 MiB DMA per host run
// of experts: two boxes whose 512 MiB rates differ by 20 % can differ 2x here because of per-copy latency, and
// that is exactly the pair GitHub issues #388/#389 are about.  This one FORCES its own (small) probe -- the
// transport's carve decision is taken at the model-load preflight, long before the scheduler's calibration runs
// -- so a caller does not need the 512 MiB one.  0.0 = unknown (probe refused); callers treat that as "no
// verdict" and keep the pre-existing behaviour.
float  ggml_cuda_device_h2d_fill_gbps(int device, size_t piece);
// wip/flash-next-prefill: choose the H2D transport's buffer COUNT from the expert cache's SETTLED
// arena (`arena_bytes` = the arena this run got, `host_bytes` = the host expert set it serves).  Called from the
// cache's deferred sizing, i.e. after the slab has grown and the arena is settled; it applies the residency rule,
// freezes the count through `ggml_backend_cuda_transport_bufs_set` and re-requests the slab's transport region for it.
void   ggml_cuda_moe_transport_decide(int64_t arena_bytes, int64_t host_total_bytes);
bool   ggml_backend_cuda_moe_cache_update(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, const int32_t * ids, int64_t n_used, int64_t n_tok, size_t ids_nb0, size_t ids_nb1, size_t slice_off, int split_axis, const struct ggml_backend_moe_slice * slices, int n_slices);
bool   ggml_backend_cuda_moe_cache_take_over(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, int64_t n_tok);
bool   ggml_backend_cuda_moe_cache_in_place(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, int64_t n_tok);
bool   ggml_backend_cuda_moe_cache_identity_nosplit(ggml_backend_t backend, const ggml_tensor * weight, int64_t n_tok,
        size_t expert_bytes, size_t slice_off, int split_axis, size_t host_pitch,
        const struct ggml_backend_moe_slice * slices, int n_slices);
// TODO #388: in-place consume of a STAGED table (see `moe_cache_pass_view`): 1 = the cache serves `slot` for this
// graph, 0 = not a cache table, -1 = the cache owns it but cannot serve that slot (copy required).
int    ggml_backend_cuda_moe_cache_pass_view(ggml_backend_t backend, const ggml_tensor * weight,
        const ggml_tensor * weight_cpy, void * slot, size_t size);
// wip/apu-expert-gtt P5 (prefill streaming): fill the split-input copy for a prefill-band routed op from the GTT
// arena + a coalesced storage read of only what is not resident.  True = the caller skips its used-expert copy.
bool   ggml_backend_cuda_moe_cache_prefill_stream(ggml_backend_t backend, const ggml_tensor * weight,
        const ggml_tensor * weight_cpy, const void * used, int64_t n_expert, int64_t n_tok);
int64_t ggml_backend_cuda_moe_cache_band(ggml_backend_t backend);
bool   ggml_backend_cuda_moe_cache_pending(ggml_backend_t backend);
bool   ggml_backend_cuda_moe_cache_register(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, size_t slice_off, int split_axis, const struct ggml_backend_moe_slice * slices, int n_slices);
bool   ggml_backend_cuda_moe_cache_gather(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, const ggml_tensor * ids, size_t slice_off, int split_axis);
bool   ggml_backend_cuda_moe_cache_remap(ggml_backend_t backend, const ggml_tensor * weight, const ggml_tensor * weight_cpy, const ggml_tensor * ids, bool check_only);
size_t ggml_backend_cuda_fattn_stage_bound(ggml_backend_t backend, int type_k, int type_v);
size_t ggml_backend_cuda_fattn_stage_used(ggml_backend_t backend);
size_t ggml_backend_cuda_h2d_stage_used(ggml_backend_t backend);
size_t ggml_backend_cuda_h2d_stage_bound(ggml_backend_t backend, size_t max_table);

// --- SEAM TABLE (patch-restructure campaign, T3 shape + T4 fill; LAYER-MAP.md §5.1, items I-1/I-2) -----
// Each entry below is a question F1 code asks and a LATER layer answers: the expert-cache engine's pageability
// probes, its in-place serve check, the slab's eviction of a moved range and its residency counters (all F3),
// and the staging-arena bound's FA predicate (F3, the FA family).  F1 must not call those functions directly --
// that is the only real dependency inversion the layer map found in this area -- so it calls through here.  The
// contract is `mmvq-rdna.cuh`'s (SEAMS.md §1): a NULL entry means "that producer is not present in this build"
// and the caller keeps its pre-install behaviour.
//
// R3 (foundation-first provisioning, FOUNDATIONS.md): the *shape* is a foundation and lives here, in F1; the
// entries are FILLED PER ENTRY by the layer that owns each one -- the expert-cache engine sets its six from a
// file-scope initialiser in `moe-expert-cache.cu`, the FA family sets `fattn_kv_pair_native_host` from its own
// TU.  A partially filled table is therefore a legitimate state whose meaning is per entry ("that producer is
// absent"), NOT a half-installed whole-struct swap: an all-or-nothing install that left
// `fattn_kv_pair_native_host` NULL would restore the flat staging reserve of issue #367 (eight layers of
// offload on a 12 GiB card).
//
// Every consumer owns its "producer absent" answer, and it is the answer its pre-engine path gave: the
// pageability probes answer `false`, `serves_in_place`/`residency` answer `false`, `evict_slab_range` and
// `resident_bytes` answer `0`, and `ggml_backend_cuda_fattn_stage_bound` answers `0` (no FA family -- no
// staging arena to reserve -- and 0 is also the native-pair answer).  Writers run before `main`; a reader takes
// the (never-NULL) table once per call, so no lock is needed.
struct ggml_cuda_moe_cache_ops {
    bool    (* source_pageable)          (const void * p);
    bool    (* upload_pageable)          (void * dst, const void * src_host, size_t size, void * stream, int device);
    bool    (* serves_in_place)          (const struct ggml_tensor * weight, int64_t n_tok, int device);
    size_t  (* evict_slab_range)         (int device, void * lo, void * hi);
    int64_t (* resident_bytes)           (int device);
    bool    (* residency)                (int device, int64_t * covered, int64_t * host, int64_t * gather_read);
    bool    (* fattn_kv_pair_native_host)(int cc, ggml_type type_k, ggml_type type_v);
};

// Per-entry setters -- one per row above.  A setter installs exactly its own entry and leaves the rest alone, so
// two layers can fill their own rows in either order and a layer that is not built leaves its row NULL.
void ggml_cuda_moe_cache_ops_set_source_pageable          (bool    (* fn)(const void * p));
void ggml_cuda_moe_cache_ops_set_upload_pageable          (bool    (* fn)(void * dst, const void * src_host, size_t size, void * stream, int device));
void ggml_cuda_moe_cache_ops_set_serves_in_place          (bool    (* fn)(const struct ggml_tensor * weight, int64_t n_tok, int device));
void ggml_cuda_moe_cache_ops_set_evict_slab_range         (size_t  (* fn)(int device, void * lo, void * hi));
void ggml_cuda_moe_cache_ops_set_resident_bytes           (int64_t (* fn)(int device));
void ggml_cuda_moe_cache_ops_set_residency                (bool    (* fn)(int device, int64_t * covered, int64_t * host, int64_t * gather_read));
void ggml_cuda_moe_cache_ops_set_fattn_kv_pair_native_host(bool    (* fn)(int cc, ggml_type type_k, ggml_type type_v));

// The one table, zero-initialised (so every entry means "absent" before any layer fills it).  Never NULL: check
// the entry, not the pointer.  Setters run before `main`, so a reader needs no synchronisation.
const struct ggml_cuda_moe_cache_ops * ggml_cuda_moe_cache_ops(void);

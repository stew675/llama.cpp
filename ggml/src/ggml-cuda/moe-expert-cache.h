#pragma once

// wip/moe-expert-cache — Phase 1a foundation (2026-09-28).
//
// The `device_alias()` seam: every MoE expert blob address the compute kernel reads must go
// through `moe_cache_alias_get()`.  Under one GPU / `-sm layer` the resident alias is a VRAM slot
// holding the whole expert; under `-sm tensor` it is a VRAM slot holding *this device's slice*,
// and the cold alias is the host master (Phase 1b: a UVA view of the pinned host slice).  Nothing
// in this module assumes a whole-expert blob — it only knows "n_experts blobs of expert_bytes".
//
// Default OFF: `MOE_EXPERT_CACHE_MIB` unset/0 -> every entry point is a cheap no-op and backend
// behaviour (and output) is bit-identical to a cache-less build.
//
// Env (all read once):
//   MOE_EXPERT_CACHE_MIB=N     per-device VRAM budget in MiB; 0/unset disables (default 0).  Under
//                              `-sm layer` each device owns a disjoint set of layers, so N is
//                              allocated on EVERY device that owns cache tables.
//   MOE_EXPERT_CACHE_SLOTS=S   uniform slots/table override; 0 (default) derives it from the budget
//                              and the *measured* total expert bytes (adaptive and uniform)
//   MOE_EXPERT_CACHE_PERIOD=P  LFRU decay period in decode steps (default 32)
//   MOE_EXPERT_CACHE_TOUCH=T   re-touch threshold before admission (default 2; floored at 2)
//   MOE_EXPERT_CACHE_FILL=0    disable the master->slot copy (default 1; the kernel consumer
//                              reads the slot, so the copy must be on whenever the cache takes
//                              an op over)
//   MOE_EXPERT_CACHE_RESERVE_MIB=R  VRAM held back from the arena (default 1024; the arena is sized
//                              from *free* memory, so `--fit` need not know about it)
//   MOE_EXPERT_CACHE_PREFILL_SEED=0  disable the prompt-routing seed (default 1)
//   MOE_EXPERT_CACHE_PREFILL_SEED_N=N  cap the seeded experts/table (0 = all slots)
//   MOE_EXPERT_BUNDLE=0        campaign Stage 2 diagnostic/kill switch: disable the logical sibling
//                              expert-bundle registry and shared bundle access wave (default ON on the
//                              expert-bundles campaign branch; 0 restores per-table behavior).  Per-table
//                              arena slots/residency stay untouched either way.
//   MOE_EXPERT_HEATMAP=0             disable the persistent cross-run expert heat map (default 1;
//                                    only active when the cache serves host-expert tables)
//   MOE_EXPERT_HEATMAP=load          load and seed from the heat map but never write it (aliases ro,
//                                    read-only); a read-only heat-map FILE is also loaded and frozen,
//                                    with no fallback to a cache directory
//   MOE_EXPERT_HEATMAP_DIR=DIR       sidecar directory when the model directory is not writable
//   MOE_EXPERT_HEATMAP_DEBOUNCE_S=N  minimum seconds between heat-map writes (default 60)
//   MOE_EXPERT_HEATMAP_MAX_FAILS=N   consecutive write failures before persistence is disabled
//                                    for the session (default 3)
//   MOE_EXPERT_HEATMAP_DECODE_SAMPLE=N  tally a fully-resident (identity) table's DECODE routing from
//                                    the device, one op in N (default 64, 0 disables).  Every other
//                                    table's decode band is tallied exactly on the host; an identity
//                                    table's routing is never read back, so this is the only tally it
//                                    can have.  The sample is weighted by N, so the counts stay on the
//                                    same scale as the exact tallies.
//   MOE_EXPERT_TRACE=PATH      diagnostic (never default-on): write the raw routing of every
//                                    `mul_mat_id` to PATH for the offline policy replayer
//                                    (`scripts/moe-trace-replay.py`).  DECODE records come from the
//                                    scheduler hook (the ids are already on the host); PREFILL records
//                                    come from the device entry and pay one readback per op.  An
//                                    identity table's decode band is not traced (it cannot miss).
//   MOE_EXPERT_TRACE_MIB=N           trace file cap in MiB (default 1024); recording stops at the cap
//   MOE_EXPERT_CACHE_PROVISIONAL=0  disable reclaiming pre-filled/seed slots before first hit
//                              (default 1)
//   MOE_HOST_POOL_MIB=N        PROCESS-WIDE pinned host pool (L2) size in MiB; 0/unset disables it
//                              (default 0).  One pool per host tensor, shared by every device; the budget
//                              is split over the registered host tensors.  The pool is a GPU-readable
//                              BOUNCE BUFFER: the GPU reads it (pinned), and it is refilled from the GGUF
//                              BUFFERED, through the page cache, so a miss is a RAM read, not disk.
//                              Phase 2b of wip/host-expert-dio-cache.
//   MOE_HOST_POOL_DIO=1        fill the pool with O_DIRECT instead of buffered (debug fallback only:
//                              bypasses the page cache)
//   MOE_HOST_POOL_PREWARM=0    do not DIO/buffered-fill every pool slot when it is built (default on)

// Phase 1a status: registration + LFRU policy + arena + alias + fill + report.  The `mul_mat_id`
// dispatch calls `moe_cache_heat_observe()` (routing tally, both bands) and the scheduler hook
// `moe_cache_update_host()` drives the policy; see wip/ and archive/work/moe-expert-cache/.

#include "ggml-backend-impl.h"

#include <cstddef>
#include <cstdint>

struct ggml_tensor;

// The decode/verify band the cache serves.  Prefill (n_tokens > this) keeps the full-table path
// and its MoE fusions; the offload relaxation and the fusion guard both key off this value.
// The cache serves a routed MUL_MAT_ID only through the routed-expert MMVQ kernel (it reads the arena
// through the slot remap; MMQ/MMF do not), so the band is that kernel's band on the device: the narrowest
// ggml_cuda_mmvq_get_mmid_max_batch over the quantized types (16 on RDNA4, 8 on RDNA3 / NVIDIA), never below the
// historical 8.  GGML_MOE_CACHE_MAX_TOK lowers it (e.g. 8 = the pre-extension band).  This is the single
// source: the scheduler asks the backend through the `moe_cache_band` iface hook.
int moe_cache_max_tok_dev(int device);
int moe_cache_max_tok();   // the current device's band

#define MOE_EXPERT_CACHE_MAX_TOK (moe_cache_max_tok())

struct moe_cache_alias {
    void * ptr;        // device-usable address; nullptr if unknown
    bool   resident;   // true iff backed by a VRAM slot
};

bool moe_cache_enabled();
// true once the cache is sized with host-expert tables: the workspace pool then keeps a free-VRAM floor on its
// first attempt (ggml_cuda_pool_leg::alloc)
bool moe_cache_floor_active();

// Early auto-sizing decision (wip/moe-cache-autosize): called once by the model layer, after the target
// context's memory is allocated and before any auxiliary (MTP draft) context is created, with the
// bytes of host-resident expert weights on `device` and a per-device `aux_reserve_bytes` estimate for
// the auxiliary context's own memory (measured ~3.7 GiB for the MTP draft).  An auto cache whose
// projected arena would fall below the floor is disabled HERE, so an auxiliary context is never sized
// for a cache that will not serve it.  An explicit MOE_EXPERT_CACHE_MIB is left untouched.  Latched on
// the first call; returns true when the cache remains active.
bool moe_cache_preflight(int device, size_t host_expert_bytes, size_t aux_reserve_bytes);

// wip/apu-expert-gtt P3: enable the cache with the GTT store as its arena and `extent_bytes` as its budget.
// Returns false (cache left inert) when the store is too small to be a useful tier.
//
// P3c: `pinned_layers` are the MTP/nextn HEAD's expert layers.  Their tables are resident at their FULL slot
// count and their bytes are NOT part of `-lme`'s arithmetic: the head is metadata overhead read on every draft
// step, so the residency policy must not be able to trade it away, and it must not eat the trunk's budget.
bool moe_cache_preflight_store(int device, size_t extent_bytes, const int * pinned_layers, int n_pinned_layers);

// True when this run's arena is the GTT store (see `moe_cache_preflight_store`).
bool moe_cache_gtt_arena();

// TODO #319: the smallest `extent_bytes` `moe_cache_preflight_store` accepts.  The model loader's `-lme` plan
// asks for it (`ggml_backend_dev_gtt_store_arena_min`) so that "the store can stream" is decided with the
// same floor the cache declines on, instead of with one slot per expert table alone.
size_t moe_cache_gtt_arena_floor();

// WIP r42 (TODO #42): hold `bytes` of the free VRAM on `device` for the post-prefill compute layout,
// so the auto-sized arena does not take the space a later compute growth needs.  Called at the
// prefill -> decode transition, before the arena is sized.
void moe_cache_set_extra_reserve(int device, size_t bytes);

// WIP r42: aggregate the arena's cumulative counters for per-turn logging.  Returns false when the
// cache is disabled.  The counters are process-global (one shared cache), so a before/after delta is
// whole-process activity during the turn.
bool moe_cache_get_stats(int64_t * hits, int64_t * misses, int64_t * arena_bytes);

// wip/flash-next-prefill: the RESIDENT expert bytes, lock-free, for the slab's own stats line.
// `moe_cache_get_stats` gives the same figure but takes the cache mutex, and the cache calls INTO the slab
// with that mutex held, so a slab->cache take would invert the order.  This reads an atomic mirror that the
// cache maintains beside `g_arena_bytes`, so it is safe under `g_slab_mutex` and never blocks.
int64_t moe_cache_resident_bytes(int device);

// wip/flash-next-prefill: the transport selector's input -- how much of `device`'s host-resident expert set the
// cache can KEEP (`covered`) against one copy of that set (`host`), in bytes.  This is the figure the census prints
// as `resident=<covered> MiB total` beside the host set.
//
// issue #368: `gather_read` is the CUMULATIVE host bytes the device gather has actually moved (the experts in
// neither tier, so exactly the read the gather would repeat per ubatch).  The selector compares that measurement
// against `(host - covered)`, which is what a staged whole-table fill moves: coverage is the capacity the arena
// keeps, not the hit rate the routing achieves, and on a shape whose routing is concentrated the staged fill moves
// many times what the gather reads.  A snapshot-based caller takes deltas.
//
// False when the cache holds no tables for the device (a pinned master: covered = host = 0).
bool moe_cache_residency(int device, int64_t * covered, int64_t * host, int64_t * gather_read);

// issue #368: the cumulative host bytes a device gather has read (the experts it took from the pool or the master,
// counted in the gather kernel), stale by at most one graph and never behind a synchronize.
int64_t moe_cache_gather_read(int device);

// r143: the model that registered this device's host-resident expert tables is going away
// (`llama_model_free`), so drop them BEFORE its host masters are freed.  The cache is process-global and
// its deferred arena sizing fills every registered table, so a table whose master was freed is a
// host-memory use-after-free (a SIGSEGV inside the fill's host memcpy).  Frees each dropped table's arena
// slice, remap staging, bounce ring and host pool, then un-sizes the cache so the next model re-sizes on
// its own first band pass instead of silently running uncached.  `device < 0` drops every device.
void moe_cache_forget_all(int device);

// The backend context is about to destroy `stream` on `device`. Retire cache events recorded on
// this stream so a later context cannot query a handle bound to a destroyed stream.
void moe_cache_stream_destroyed(int device, void * stream);

// WIP r42: fail-soft guard -- free the whole arena (once) so a compute allocation that needs the VRAM
// can succeed; the cache is disabled for the rest of the run.  Returns true when it released anything.
bool moe_cache_release_arena();

// WIP r42: free the largest table arenas until `need_bytes` (+margin) is released, so a compute
// allocation that is only a little short of a contiguous block can succeed while most of the cache
// survives.  Returns true when anything was freed.
bool moe_cache_shrink_arena(size_t need_bytes);

// WIP r42: free ONE (the largest) table arena on `device`; the caller retries the failed allocation and
// calls this again only if it is still short.  Device-scoped: a failed allocation on one device must not
// evict another device's residency.  Returns false when there is nothing to free on that device.
bool moe_cache_shrink_step(int device);

// OPEN 2 (TODO #42): disable the cache outright (stream the experts from the host) because the
// movable-boundary slab cannot give it a usable arena.  MUST run before the first cache-consulting graph.
void moe_cache_disable_streaming(const char * why);

// issue #640: true when the operator asked for a bounded, explicit cache budget at or below the old
// 2048 MiB/device slab floor (MOE_EXPERT_CACHE_MIB, or --moe-cache-mib / MOE_EXPERT_CACHE_MIB_TOTAL
// divided across the visible devices).  A slab that cannot host such a budget may fall back to the
// plain (no-slab) raw-arena path instead of disabling the cache; the AUTO budget may not (issue #136).
bool moe_cache_explicit_small_budget();

// OPEN 2 (TODO #42): re-arm the arena after a compute-buffer drop returned the VRAM.  Re-allocates the
// stood-down tables to the slot count the sizing settled on; the surviving tables were never freed, so
// the cache resumes with its residents.  Run it with no graph in flight, after the compute buffer has
// been dropped, so the next graph's take-over decisions all see the same residency.  Returns true when
// anything was re-armed.
bool moe_cache_rearm();

// --bimodal: enter the complete-layer prefill arena layout (evict partial tables, pin as
// many complete identity layers above the prefill band as fit).  Leave via `moe_cache_rearm()`.
bool moe_cache_bimodal_enter();
bool moe_cache_bimodal_active();

// OPEN 2 (TODO #42): evict every table whose arena lies inside the slab range `[lo, hi)`, so the slab can
// reassign those chunks to the work pool (the movable-boundary design's boundary move).  This is the ONLY
// loss of resident entries: the tables that live in the taken chunks go non-resident -- their storage is
// now the work pool -- while every other table keeps its bytes.  Their slabs are handed back through
// `ggml_cuda_slab_arena_free`.  Returns the bytes released.
size_t moe_cache_evict_slab_range(int device, void * lo, void * hi);

// OPEN 2 debug validator: `MOE_EXPERT_CACHE_VALIDATE=1` checks the structural invariants every consumer
// relies on (slot/arena consistency, `g_arena_bytes`, remap/identity coherence) and logs any
// violation; `=2` additionally D2H-reads each resident slot's head and flags a non-finite f16 scale --
// the precondition of the repeated-`/` MMQ over-read corruption.  A no-op when the env var is unset, so
// a normal run pays nothing.  Call it after anything that changes the arena (a stand-down, a release,
// a sizing pass) and before the next graph consumes it.
void moe_cache_validate(const char * where);

// OPEN 2: evict the tables living in a slab range so the work pool can take those chunks.

// True when the in-place UVA cold transport is active.  Both the per-op consumer and the cache-band
// gate+up+GLU / down-fold kernels do the cold-region lookup, so no fusion has to stand down.
bool moe_cache_cold_active();

// True once the arena sizing has run (or an explicit slot count was given).  Before this the per-op read
// source can still change, so CUDA graph capture must wait; after it the source is a constant per table.
bool moe_cache_ready();

// True when this device's outstanding take-over promises are all still servable in place, so a CUDA/HIP
// graph that consumes them can be CAPTURED: a captured graph replays its launches without dispatching the
// consumer, so it cannot run `moe_cache_repair_copy` (whose transient bounce ring and per-call host copies
// are not graph-stable).  When a promise was broken before the graph (e.g. the slab stood the table down
// during staging, or the `MOE_EXPERT_TAKEOVER_FAULT` diagnostic injected a fault), capture must decline and
// the graph run directly so the repair fills the copy on this pass.  A stale promise is not a repair (issue
// #327: it is dropped by `moe_cache_pass_end`), so pending promises with a servable table keep capture on.
bool moe_cache_capture_safe(int device, const struct ggml_cgraph * cgraph);

// True only when the cache has at least one registered routed expert table (i.e. it observed
// host-resident expert weights and can participate in this run).  When false, the cache can never take
// an input over, so its fusions must behave exactly as if it were disabled.
bool moe_cache_has_tables();

// True when preflight recorded per-device state or disabled the cache via the auto floor.
bool moe_cache_has_preflight(int device);

// wip/host-pool-speed (#131): true when the routed expert table backing `weight` on `device` is served by
// the bounded pinned host POOL (`--host-experts pool`) instead of a pinned master.  The scheduler uses this
// to send a pool-backed table to the device gather unconditionally: its whole-table staging is the slow
// path at every width, while the gather reads the two pinned tiers on the device.
bool moe_cache_table_is_pool(const struct ggml_tensor * weight, int device);

// True only when EVERY table has a usable arena.  Kept for whole-cache queries that need all tables
// resident; per-table fusion uses `moe_cache_table_fusion_serves` below.  Returns false before sizing
// and for an empty cache.
bool moe_cache_has_arena();

// Per-table identity query: true when THIS table is an identity table (fully resident).  The P7b
// host-master guard and graph-capture guard require identity, because an uncopied host master can
// only be served by the identity arena.  `op` is the `MUL_MAT_ID` (for the layer suffix), `weight`
// is the tensor the op reads (the scheduler's copy or the original host master).
bool moe_cache_table_serves(const struct ggml_tensor * op, const struct ggml_tensor * weight, int device);

// Per-table decode fusion query: true when THIS table can serve a fused gate+up+GLU launch in
// place, either from the identity arena or from a non-identity arena with a published slot remap.
// `GGML_CUDA_MOE_NONID_GLU=0` keeps the non-identity arm off.  P7b host masters still require
// identity, so this never relaxes the host-lane guard.
bool moe_cache_table_fusion_serves(const struct ggml_tensor * op, const struct ggml_tensor * weight, int device);

// Geometry-only registration of a host-resident expert table (no routing needed).  The scheduler calls it
// for every routed host-expert input of every split BEFORE the first split of a graph runs, which is what
// arms the arena on a workload that never runs a <=8-token warmup pass and on `-sm tensor` (where the Meta
// update hook declines every prefill width).  Idempotent.  Returns the table id, or -1 when the table must
// stay on the scheduler's own copy path.  `slice_off`/`split_axis`/`slices` are this device's slice geometry
// (0/-1/null for an unsplit table), exactly as `moe_cache_update_host` takes them.
int moe_cache_register_host(const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy, int device,
                            size_t slice_off, int split_axis,
                            const struct ggml_backend_moe_slice * slices, int n_slices);

// The cache is enabled, this device expects host expert tables, and the arena has NOT armed yet: the
// scheduler keeps a routed host-expert table on the host path (off the staging ring) while this is true, so
// the cache can observe/register/prime its table set and latch the deferred sizing.  See the comment at the
// definition for the measurement that makes this necessary (a prefill-only workload never warmed up).
bool moe_cache_pending(int device);

// wip/slab-ring-region: the deferred arena sizing has run.  The slab's staging region must stay ARMED
// through sizing, so the auto-sized arena never allocates its highest tables into the hole (a disarm
// before that makes the next arm evict those hot tables, and the cold re-arm corrupts a wide consumer).
bool moe_cache_is_sized();

// Register (or look up) the expert table backing `src0` and return its id.  `layer`/`role` are for
// reporting.  `host` is the master the cache fills from (may be null).  Idempotent per `(src0, device)`.
// `device` is the CUDA ordinal whose kernels will read this table's arena (the layer's owner under
// `-sm layer`); a table's arena is a per-device cudaMalloc, so it must be allocated on that device.
//
// Phase 3 (`-sm tensor`): `expert_bytes` is *this device's* slice, while `host_bytes` is the full
// per-expert stride in the host master, `src_off` is the byte offset of the slice within a host expert
// and `split_axis` is the master's split axis (0/1, or -1 for an unsplit whole-expert table).  For a
// contiguous axis-1 slice `host_pitch` is 0 and the fill is one 1-D copy; for a strided axis-0 slice
// `host_pitch` is the host row pitch and the fill is a 2-D copy.
// wip/fix-gemma-4 (TODO #77/C): `slices`/`n_slices` describe a FUSED table whose device slot is the
// concatenation of several ranges of the host expert blob (gemma4 `ffn_gate_up_exps` under `-sm tensor`).
// `n_slices == 0` keeps the historical single-slice geometry (`src_off`/`host_pitch`/`split_axis`).
int moe_cache_table(const void * src0, int layer, const char * role, int n_experts, size_t expert_bytes,
                    size_t host_bytes, size_t src_off, size_t host_pitch, int split_axis,
                    const void * host, int device,
                    const struct ggml_backend_moe_slice * slices = nullptr, int n_slices = 0);

// wip/host-expert-dio-cache Phase 1 (plumbing, inert): register the on-disk source of a host-resident
// expert tensor, keyed by its host data pointer (== the `host` passed to `moe_cache_table`).  Called by
// the model loader with the GGUF path, the tensor's file offset and its whole-tensor geometry; the
// per-device slice geometry is merged in `moe_cache_table`.  A no-op unless the host pool is enabled
// (`--host-experts pool` or `MOE_HOST_POOL_MIB`), so with the pool off no state is created and behaviour
// is byte-identical.
void moe_cache_set_host_source(const void * tensor_data, const char * path, size_t offs,
                               int n_experts, size_t host_bytes, size_t total_bytes);

// `--host-experts pool`: enable the bounded pinned host pool (size from MOE_HOST_POOL_MIB, default
// MOE_HOST_POOL_FRAC % of the MoE host experts).  Called by the loader before tables are registered.
void moe_cache_set_host_pool(bool on);

// r362 (issue #368): did the LOADER ask for the explicit `--host-experts pool` tier?  Such a tier has no
// device-readable host master, so every routed table is gathered at every width by the default
// `GGML_SCHED_DEVGATHER` mode (see `sched_input_gatherable`) and the whole-table H2D staging transport holds
// nothing for it.  The slab therefore does not carve its stage region on this tier: the hole's whole extent
// otherwise comes out of the expert arena when the wide (prefill) compute view is placed.  Query only;
// never allocates.
bool moe_cache_host_pool_requested();

// wip/host-expert-coverage step 3: the RESOLVED host-pool verdict (MIRROR / NEAR-MIRROR / COMPLEMENT /
// NONE, slots/n_experts/coverage and the effective fill mode), for the device API and the server's
// /props field.  Returns true when this backend answered.
bool moe_cache_host_pool_verdict(char * state, size_t state_len, int * slots, int * n_experts,
                                 double * coverage_pct, char * fill_mode, size_t fill_len);
bool moe_cache_host_pool_layout_reported();

// wip/host-expert-tier: the persisted per-expert heat prior, exposed to the model loader so the pinned
// host-master tier can be filled in DESCENDING HOTNESS (the budget is usually smaller than the host
// expert set, and a pinned master is only worth its bytes for a tensor that is actually read).  The
// loader calls `moe_cache_heat_open` once, with the model path, before it decides any placement, and then
// `moe_cache_heat_table_score` per candidate tensor.  Both are inert (open: no path, score: -1) unless
// `MOE_EXPERT_HEATMAP` is on and a sidecar exists, in which case a caller that gets no score falls back to
// the model's own order.  The sidecar is the same one the residency prior uses, so a pinned set and a
// pool's contents are ranked by the same evidence.
void    moe_cache_heat_open(const char * model_path);

// wip/host-expert-pool-region (TODO #139): an explicit process-wide pinned-pool budget, in bytes.  The loader
// sets it from `-lme N` when N is below the host expert set -- the same non-swappable budget, spent per EXPERT
// (pool residency, ranked by the heat prior) instead of per TENSOR (a pinned master).  The pool's expert-indexed
// slots are also the region's presence bitmap, and with `MOE_HOST_POOL_COLD_MULTIDEV` a resident expert is read
// in place by any device's kernel, so residency there buys the native transport at any device count.
// `explicit_abs` (r273): the operator typed this number, so it is a reservation and is honoured in full.
// False = a DERIVED budget (`-lme auto`'s resolution), which the RAM ceiling may still scale.
void    moe_cache_set_host_pool_budget(size_t bytes, bool explicit_abs);
// r212: the loader's RESOLVED `--load-mode` (1 = O_DIRECT), so the host pool's fill mode can mirror it.
// The pool fills the same way the model was loaded, because `--load-mode` is the operator's caching
// decision; `MOE_HOST_POOL_DIO=0|1` still forces either arm.  -1 (never told) keeps the historical
// MemAvailable heuristic for a consumer that is not the CLI loader.
void    moe_cache_set_host_fill_mode(int direct);
int64_t moe_cache_heat_table_score(int layer, const char * name, int n_experts, size_t host_bytes);

// LFRU residency decision + alias for expert `expert` of `table`.  The single compute-path seam.
moe_cache_alias moe_cache_alias_get(int table, int expert);

// wip/moe-heatmap-persistence (R2): device-side routing tally.  Called from the CUDA `mul_mat_id`
// dispatch (the OUTER entry, before the cache's slot-remap redirect), so the routing is counted even
// when the host copy path is bypassed by the H2D staging transport (`stage_consumed`) and even when the ids
// are never read back.  `ids` is the raw routing on the device.  The PREFILL band is tallied exactly
// and, when `MOE_EXPERT_TRACE` is set, is also where the trace's PREFILL records come from; the DECODE
// band is tallied only for a fully-resident (identity) table and only SAMPLED
// (`MOE_EXPERT_HEATMAP_DECODE_SAMPLE`), because the eager host path tallies every other table exactly.
// A no-op unless `MOE_EXPERT_HEATMAP` is on (default on; `=load` to freeze) or a trace is requested.
void moe_cache_heat_observe(const struct ggml_tensor * op, const struct ggml_tensor * src0,
                            const struct ggml_tensor * ids, void * stream, int device);

// Drive the LFRU policy + slot fill from the scheduler, which is the only place the *host master*
// (`weight`/`weight->data`) and the host-readable routing are both available (the op-offload
// redirect makes `src0->data` point at the device `input_cpy`).  `weight_cpy` is the scheduler's
// redirected device tensor the op will actually read; the cache aliases it to the same table so
// `moe_cache_get_table()` can find the residency from the op.  `ids` is the contiguous host copy
// of the routing, `n_used x n_tok` int32.  Registers the table on first call and stages the
// slot-remapped ids (see `moe_cache_get_table`).  Returns true when it took the input over, i.e.
// the scheduler must skip its own expert copy and let the op read the compact arena.
// Called once per gate/up/down op per (layer, token); each weight tensor is its own table.
//
// `device` is the CUDA ordinal running this upload (the backend adapter's `ctx->device`); it is the
// device that will read the arena, and the cache allocates/migrates this table's arena onto it.
//
// `slice_off`/`split_axis` are the per-device slice geometry under `-sm tensor` (see `moe_cache_table`);
// they are `0`/`-1` for an unsplit table (1 GPU and `-sm layer`).  When the split backend is the Meta
// backend it computes them per device and forwards here once per simple device.
// Sync-free decode device remap (GGML_MOE_DEVREMAP): remap the device routing `ids` to slot ids on `stream` with the
// residency policy one call late; true = the op reads the arena through the table's remap.  `check_only`: report
// whether the call would take the input, change nothing.  Per table AND per device: each device maps the
// (global) routing through its own expert -> slot map, and the cold half of that map is expressed with this
// device's slot count -- `slots + e` for a pinned master, `slots + pool slot` for a host pool that covers the
// table (TODO #269).  Under `-sm tensor` the Meta backend forwards it to every simple device.
bool moe_cache_remap_dev(const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy, const struct ggml_tensor * ids,
                         void * stream, int device, bool check_only);
bool moe_cache_update_host(const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy,
                           const int32_t * ids, int64_t n_used, int64_t n_tok,
                           size_t ids_nb0, size_t ids_nb1, void * stream,
                           int device, size_t slice_off, int split_axis,
                           const struct ggml_backend_moe_slice * slices = nullptr, int n_slices = 0);

// Host-weight expert gather (B2, session 15).  For a `-ncmoe` `MUL_MAT_ID` prefill whose expert upload is
// NOT staged, copy only the routed experts from the host master into the scheduler's device `input_cpy`,
// on the device, instead of reading the routing back to the host and copying per-run.  Independent of the
// cache (it is a `-ncmoe` prefill feature; the tables need not be cache-managed).  `weight` is the host
// master, `weight_cpy` the device tensor the op reads, `ids` the device routing (strided).
// `slice_off`/`split_axis` are the per-device slice geometry (`0`/`-1` for an unsplit table).  `ids` is
// the routing tensor (device resident; `ne[0] x ne[1]`, strided).
bool moe_cache_gather_host(const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy,
                           const struct ggml_tensor * ids, void * stream, int device,
                           size_t slice_off, int split_axis);

// wip/host-expert-master-drop (TODO #55): true when `p` lies inside a host expert master that is NOT
// pinned (the pool-backed, file-mapping-backed master).  A device copy must not treat such a pointer as a
// pinned source, and a kernel must not read it in place.
bool moe_cache_source_pageable(const void * p);

// wip/host-expert-master-drop (TODO #55): copy `size` bytes of a POOL-BACKED host expert master (the
// pageable model mapping) at `src_host` into the device pointer `dst`, staging through the pinned pool or
// the per-table pinned bounce -- never a pageable H2D.  Returns false when `src_host` is not inside a
// registered pool-backed master of `device` (the caller keeps its normal copy path), so this is safe to
// call for every host-to-device upload.
bool moe_cache_upload_pageable(void * dst, const void * src_host, size_t size, void * stream, int device);

// Fill a whole-table staging copy from the expert-cache arena (the
// immutable prefill residency snapshot) + the pinned host master, instead of re-uploading every expert
// over PCIe.  `host_src`/`offset` identify a registered table; `width`/`stride_src`/`n_copies` are the
// exact copy the caller requested.  Fills `dst` on `copy_stream` (ordered after `compute_stream` when
// the arena may have been written) and returns true; the caller records its completion event.  A
// geometry mismatch or an unusable table declines (false) so the caller uses the plain upload.  Kill
// switch: `GGML_MOE_CACHE_STAGE=0` (the plain whole-table upload).
bool moe_cache_stage_table(int device, const void * host_src, size_t offset, size_t width, size_t stride_src,
                           size_t n_copies, void * dst, void * compute_stream, void * copy_stream,
                           void * order_event, uint64_t * order_seq, bool * order_valid);

// Prefill zero-copy L1 hot experts (`MOE_PREFILL_ZERO_COPY_L1=1`, default on, 0 disables).
// When prefill staging (`moe_cache_stage_used_table`, `moe_cache_stage_table`, or `moe_cache_gather_host`)
// stages an eligible table whose L1 arena holds hot experts, it skips the VRAM-to-VRAM D2D copies of those
// L1-resident experts into `dst` and registers `(device, dst)` with the immutable L1 arena + per-expert slot
// map (`prs_dev`: >= 0 arena slot, < 0 read from staged `dst`).
// `moe_cache_has_prefill_l1_staged()` is a lock-free atomic fast-path check (zero mutex overhead when
// inactive).  `moe_cache_get_prefill_l1()` resolves `(arena, prs_dev, prs_slots, expert_stride)` for
// MMQ and MMB routed GEMM / GLU consumers.  `moe_cache_materialize_prefill_l1()` fills any skipped L1 slots
// into `dst` on `stream` before an unsupported consumer or D2D drain reads `dst`, guaranteeing 0 possibility
// of uninitialized reads on fallback paths or other architectures.
struct moe_cache_l1_src {
    const char *    arena;
    const int32_t * prs;
    int             slots;
    size_t          stride;
};
bool moe_cache_has_prefill_l1_staged();
bool moe_cache_get_prefill_l1(const struct ggml_tensor * weight_cpy, int device,
                              const void ** arena_out, const int32_t ** prs_dev_out,
                              int * prs_slots_out, size_t * expert_stride_out,
                              bool count_hit = true);
void moe_cache_materialize_prefill_l1(const void * weight_data, int device, void * stream);
void moe_cache_invalidate_prefill_l1(int device, const void * dst, size_t bytes);

// wip/apu-expert-gtt P5 -- PREFILL STREAMING.  Fill the scheduler's split-input copy (`weight_cpy->data`) for a
// prefill-band routed op from the GTT arena (a D2D for every used expert that is RESIDENT) plus a COALESCED
// storage read of only the used experts that are not (`stage_span_fill`'s span shape, the tier's buffered read
// transport), and skip an expert the destination buffer still holds from a previous ubatch.  The used set comes
// from `ids` (host memory, the scheduler's own readback), so this never adds a readback.
//
// Returns true when `weight_cpy` holds every used expert of this op, in which case the caller MUST skip its
// used-expert copy.  Returns false on any decline or failure -- including a partial fill -- and the caller's
// own copy then serves the op exactly as before (it overwrites whatever this wrote), so a decline can only be
// slower, never wrong.  Prefill band only: at or below the cache's band the arena take-over owns the op.
// Kill switch: `MOE_EXPERT_GTT_PREFILL=0` (the whole path; the delivery's per-expert copy as before).
// Tuning: `MOE_EXPERT_GTT_PREFILL_READERS` (the reader-pool width, default 4).
bool moe_cache_prefill_stream(const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy,
                              const void * used, int64_t n_expert, int64_t n_tok, void * stream, int device);

// Kernel consumer seam.  Given the op (`op`) and the (redirected) expert table the op will read
// (`weight_cpy`) plus the CUDA ordinal running it, return the compact arena the op must read instead:
// `arena` holds `n_slots` experts of `expert_bytes`, and `remap_dev` holds the slot-remapped ids for
// the current routing (`n_used x n_tok` int32, device).  Returns false when this tensor is not
// cache-managed (caller uses the normal path).
bool moe_cache_get_table(const struct ggml_tensor * op, const struct ggml_tensor * weight_cpy, int device,
                         void ** arena, int64_t * n_slots,
                         size_t * expert_bytes, void ** remap_dev, int64_t * n_used, int64_t * n_tok,
                         size_t * slot_stride);

// TODO #388: IN-PLACE consume of a table a transport has STAGED into a ring slot.  `slot` holds this device's
// WHOLE slice of the table in the table's own layout (expert `e` at `e * expert_bytes`), so a registered view
// makes `moe_cache_get_table` serve the slot with the identity geometry (raw ids, no remap) and the transport
// needs no drain copy.  `slot` == NULL clears the view for the table `weight_cpy` resolves to.  Returns
// 1 = registered, 0 = `weight_cpy` is not a cache table (the op reads whatever the caller points it at),
// -1 = a cache table whose `size` does not match this device's whole slice (the caller must copy).  Per DEVICE
// (each device stages its own slot) and per graph execution (the transport clears it once the graph is queued).
int moe_cache_pass_view(const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy,
                        void * slot, size_t size, int device);

// TODO #335/#336: repair a take-over's broken promise.  `moe_cache_take_over` / `moe_cache_update_host` /
// `moe_cache_remap_dev` tell the scheduler it may skip filling `input_cpy`, and the slab can still evict the
// table's arena BETWEEN that hook and the consumer's launch (the eviction runs from inside a graph, when an
// op's workspace allocation moves the work boundary).  A consumer whose `moe_cache_get_table` then declined
// calls this with the same (redirected) tensor: when the outstanding promise is for THIS buffer, the table's
// whole master is copied back into it from the host source and the number of bytes re-filled is returned (0
// when there was no promise, i.e. the scheduler filled the buffer itself).  Runs on the caller's compute
// stream, so it is ordered before the kernel that reads the buffer.
size_t moe_cache_repair_copy(const struct ggml_tensor * weight_cpy, int device, void * stream);

// Lock-free fast-path predicate: true iff at least one table has an unconsumed take-over promise.
// Consumers and `moe_cache_pass_end` check this instead of `moe_cache_enabled()` so promises made before a
// mid-pass arena release (`g_enabled = false`) are still repaired/cleaned, while steady-state passes with no
// promises pay one atomic load and zero mutex traffic.
bool moe_cache_has_pending_promises();

// issue #327: END of a staging pass, called by the backend when it finishes computing one split's graph.
//
// A take-over promise ("I skip filling `input_cpy`, the consumer will read the arena") is only valid for the pass
// that made it: the scheduler stages a split's inputs and then computes that split, so a promise and the op it was
// made for are always inside ONE `graph_compute` call, while the next call's staging -- or a captured replay that
// never dispatches at all -- is a different one.  When `cgraph != nullptr`, only promises whose `weight_cpy`
// appears in `cgraph` are cleared (so Meta `-sm tensor` child subgraph 0 does not wipe promises belonging to
// child subgraphs `i >= 1`, while single-GPU CUDA/HIP graph replays still drop stale promises for `cgraph`).
// Returns the number of promises dropped, and adds it to the `stale` census counter.
int64_t moe_cache_pass_end(int device, const struct ggml_cgraph * cgraph = nullptr, void * stream = nullptr);
void moe_cache_split_scope(int device, void * stream, bool enter);

// Structural takeover for the decode/verify band: true when the table is cache-managed and the consumer
// can read the arena without the host routing (an identity table, served with the raw ids).  Every other
// table takes the eager host-routing path (`moe_cache_update_host`), which materializes the remap on the
// host and republishes it before the graph.
//
// r258 (TODO #133): the scheduler calls this at EVERY width now, not only in the decode/verify band.  An
// identity table is served from the arena with the raw ids whatever the ubatch is, so a wide prefill no
// longer stages the whole table into the split input only to read the same bytes back out of the arena
// (measured 1489.6 -> ~3.8 k t/s prefill on 3 x RDNA4, 35B-A3B Q8_0 `-ncmoe 48 -ub 2048 -sm tensor`).
bool moe_cache_take_over(const struct ggml_tensor * weight, const struct ggml_tensor * weight_cpy,
                         int64_t n_tok, int device);

// Side-effect-free form of `moe_cache_take_over`: true iff that call would take `weight` over, i.e. this
// table is an identity (fully resident) one with a usable arena.  The scheduler asks it BEFORE it plans a
// split's staging (`moe_cache_in_place`), so the staging never fills a ring slot the take-over then makes
// dead.  It must NOT bump `g_write_seq` or publish the alias the way the take-over does: the staging
// snapshot's freshness is keyed on that sequence, and a query that bumped it would force every other
// table in the pass to rebuild its two-tier map (and to order the copy stream behind the compute stream).
bool moe_cache_serves_in_place(const struct ggml_tensor * weight, int64_t n_tok, int device);

// P7b (GGML_SCHED_MOE_IDENTITY_NOSPLIT): may the scheduler leave this decode-band routed weight OUT of its split
// inputs altogether (no input_cpy, no per-layer split boundary)?  Side-effect free, like the query above; the
// scheduler re-asks it before every compute and falls back to per-op staging if it turns false.  A simple backend
// answers for the whole table (split_axis < 0, no slices); the Meta backend forwards each device's slice geometry
// (`expert_bytes`/`slice_off`/`split_axis`/`host_pitch`/`slices`), and this predicate accepts only an identity
// table whose registered slice geometry matches that descriptor exactly.  The GTT tier and fused slice lists are
// declined here (Meta declines fused tables before calling).
bool moe_cache_nosplit_ok(const struct ggml_tensor * weight, int64_t n_tok, int device,
        size_t expert_bytes, size_t slice_off, int split_axis, size_t host_pitch,
        const struct ggml_backend_moe_slice * slices, int n_slices);

// P7b slice-aware fallback: the registered slice geometry of an uncopied (collapsed) host-expert table for
// `device`, resolved by the same semantic key the routed-op cache lookup uses.  Returns false when the table is
// not a non-fused slice table or is unknown.  `total_bytes` is n_experts * expert_bytes (the device slice table).
bool moe_cache_nosplit_slice_geometry(const struct ggml_tensor * op, const struct ggml_tensor * weight, int device,
        size_t * total_bytes, size_t * host_bytes, size_t * expert_bytes, size_t * slice_off,
        size_t * host_pitch, int * split_axis, int * n_experts);

// P7b slice-aware fallback: stage this device's whole slice table from the host master into `dst` (contiguous
// expert-major, `n_experts * expert_bytes` bytes) on `stream`.  Only the non-fused axis-0/1 geometry is served;
// returns false on an unknown/unsupported geometry.
bool moe_cache_nosplit_stage_slice(void * dst, const struct ggml_tensor * op, const struct ggml_tensor * weight,
        int device, void * stream);

// Is the in-place prefill read armed at all (`MOE_EXPERT_PREFILL_IN_PLACE`)?  A fusion guard that stands a
// prefill MoE fusion down for a served-in-place table must ask this too, or the kill-switch arm would also
// lose its fusions and would no longer be the pre-r258 path -- every A/B of this feature, including the
// prefill-logit gate's `--ab` arm, would then measure two changes at once.
bool moe_cache_prefill_in_place_enabled();

// wip/moe-expert-cache: redirect a fused decode MoE (gate+up+GLU) onto the cache arenas.  When the
// routed up table (`src0`) and the gate table (`gate`) are both cache-managed for the current routing,
// fills the caller-owned shallow copies `src0_cpy`/`ids_cpy`/`gate_cpy` (arena base + slot-remapped ids)
// and returns true - the caller then passes them to the mmvq gate+up+GLU fusion, which reads the compact
// arena exactly as the unfused per-op consumer does.  When `gate_ids_cpy` is non-null it receives the
// gate table's own routing: its remap when published, otherwise the raw ids for an identity gate.
// Callers that cannot consume a separate gate routing (including the prefill MMB/MMQ fusions) pass
// `gate_ids_cpy == nullptr`; they safely stand down (MIXED) whenever either lane uses a slot remap,
// regardless of `GGML_CUDA_MOE_NONID_GLU`.  Pre-patch reused the up lane's remap for gate, which was
// unsafe for non-identity gate tables; standing down here is intentionally safer than that behavior.
// Returns false when the cache is not managing this op (declined for the shape, or disabled), in which
// case the caller keeps the original tensors - which the scheduler copied in full.  Both tables must be
// redirected together: the hook takes over each of them independently and skips the scheduler's copy,
// so a mixed redirect would read a stale table.
bool moe_cache_redirect_fused(const struct ggml_tensor * op,
                              const struct ggml_tensor * src0,
                              const struct ggml_tensor * gate,
                              const struct ggml_tensor * ids,
                              int device,
                              void * stream,
                              struct ggml_tensor * src0_cpy,
                              struct ggml_tensor * ids_cpy,
                              struct ggml_tensor * gate_cpy,
                              struct ggml_tensor * gate_ids_cpy = nullptr);

// TODO #327: the PREFILL fusions' in-place contract.  A prefill MoE fusion (the MMB gate+up+GLU triple, the MMQ
// gate+up+GLU triple, the MMQ shared-quantize pair, the MMQ swiglu->down fold) reads its expert table DIRECTLY
// instead of going through the `ggml_cuda_mul_mat_id` dispatch, so it never saw the dispatch's redirect and used
// to stand down for a table served in place -- which made a fully resident table run a different kernel set
// from a staged one, and a run's greedy text a function of the persisted heat prior (TODO #321, r284).  This
// answers the same question per lane as `moe_cache_get_table` and returns the placement the fusion must use:
//
//   MOE_CACHE_SERVE_NONE      -- no lane is served: keep the graph's tensors (the scheduler staged them).  The
//                                query has ALREADY re-filled any staged lane whose take-over promise a mid-pass
//                                eviction broke (`moe_cache_repair_copy`), so the fused launch reads live bytes.
//   MOE_CACHE_SERVE_IN_PLACE  -- every lane is served: pass `src0_cpy`/`gate_cpy`/`ids_cpy` (and
//                                `gate_ids_cpy` for a gate pair) to the fused launch.
//   MOE_CACHE_SERVE_MIXED     -- the lanes disagree (or a lane flipped unserveable mid-call): STAND THE FUSION
//                                DOWN.  A one-lane redirect would read a table the scheduler never copied (its
//                                in-place decision is per split), so the per-op chain, which resolves each table
//                                on its own, is the only correct consumer of that state.
//
// `gate == nullptr` is a SINGLE-lane caller (the decode down fold, the single-lane routed bias/scale folds, the
// RDNA3_5 swiglu->down fold): it is served exactly when its one lane is, so a staged table answers NONE (issue
// #332 -- reading it as "the gate lane is satisfied" made every gate-less fusion stand down for as long as its
// table was staged, i.e. residency selected its kernel set again).
//
// Every returned placement must be fed to `moe_cache_fusion_launched()` with the fusion's census `kind`
// (0 = mmb-glu, 1 = mmq gate+up+GLU triple, 2 = mmq shared-quantize pair, 3 = mmq swiglu->down fold,
//  4 = decode mmvf gate+up+GLU, 5 = decode mmvq gate+up+GLU), once the launch actually happens: that census is
// what a gate reads to prove residency no longer selects the kernel set.  Kinds 4/5 also cover the single-lane
// routed folds (bias / scale / shared-expert / down fold), which have no gate lane; their MIXED count is a
// decode one and now only comes from the mid-call flip, never from a plainly staged table.
enum moe_cache_serve_status {
    MOE_CACHE_SERVE_NONE     = 0,
    MOE_CACHE_SERVE_IN_PLACE = 1,
    MOE_CACHE_SERVE_MIXED    = 2,
};

enum moe_cache_serve_status moe_cache_fusion_serve(const struct ggml_tensor * op,
                                                  const struct ggml_tensor * src0,
                                                  const struct ggml_tensor * gate,
                                                  const struct ggml_tensor * ids,
                                                  int device,
                                                  void * stream,
                                                  struct ggml_tensor * src0_cpy,
                                                  struct ggml_tensor * ids_cpy,
                                                  struct ggml_tensor * gate_cpy,
                                                  bool keep_prefill_l1 = false,
                                                  struct ggml_tensor * gate_ids_cpy = nullptr);

enum moe_cache_serve_status moe_cache_fusion_launched(enum moe_cache_serve_status status, int kind);

// Phase 1b/3 UVA cold seam.  Given the arena base the op is reading (`src0->data` after the slot-remap
// redirect), return the pinned host master's device-accessible alias, the resident slot count, and the
// host geometry a cold read must use.  A remapped id `< *n_res` is a VRAM slot read with the arena's
// strides; `>= *n_res` is a COLD expert whose host index is `id - *n_res`, read from
// `*cold_base + (id - *n_res) * *cold_channel_bytes` with `*cold_channel_bytes` as the per-expert stride
// and `*cold_row_bytes` as the per-row stride (0 => the device slice's own row stride).  `*cold_base`
// already folds in the per-device tensor-split slice offset (`src_off`), so a Phase 3 slice reads the
// right host bytes.  The strides are in BYTES; the caller converts them to the kernel's type-block
// units.  Returns false when cold reads are disabled or this arena is not cache-managed, in which case
// every id is a resident slot (the 1a contract).
bool moe_cache_get_cold(const void * arena, void ** cold_base, int64_t * n_res,
                        size_t * cold_channel_bytes, size_t * cold_row_bytes);

struct moe_cpu_pool_table_desc;
bool moe_cache_get_cpu_pool_table(const void * arena, struct moe_cpu_pool_table_desc * out);

void moe_cache_init(int device);   // lazy, per device; safe to call repeatedly
void moe_cache_selftest();         // synthetic arena fill/verify
void moe_cache_report();           // hit/miss/fill/eviction summary

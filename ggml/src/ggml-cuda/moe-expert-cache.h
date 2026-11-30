int moe_cache_max_tok_dev(int device);
int moe_cache_max_tok();   // the current device's band

#define MOE_EXPERT_CACHE_MAX_TOK (moe_cache_max_tok())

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
bool moe_cache_gtt_arena();

// TODO #319: the smallest `extent_bytes` `moe_cache_preflight_store` accepts.  The model loader's `-lme` plan
// asks for it (`ggml_backend_dev_gtt_store_arena_min`) so that "the store can stream" is decided with the
// same floor the cache declines on, instead of with one slot per expert table alone.
size_t moe_cache_gtt_arena_floor();

// WIP r42 (TODO #42): hold `bytes` of the free VRAM on `device` for the post-prefill compute layout,
// so the auto-sized arena does not take the space a later compute growth needs.  Called at the
// prefill -> decode transition, before the arena is sized.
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
bool moe_cache_release_arena();

// WIP r42: free the largest table arenas until `need_bytes` (+margin) is released, so a compute
// allocation that is only a little short of a contiguous block can succeed while most of the cache
// survives.  Returns true when anything was freed.
bool moe_cache_shrink_step(int device);

// OPEN 2 (TODO #42): disable the cache outright (stream the experts from the host) because the
// movable-boundary slab cannot give it a usable arena.  MUST run before the first cache-consulting graph.
void moe_cache_disable_streaming(const char * why);

// OPEN 2 (TODO #42): re-arm the arena after a compute-buffer drop returned the VRAM.  Re-allocates the
// stood-down tables to the slot count the sizing settled on; the surviving tables were never freed, so
// the cache resumes with its residents.  Run it with no graph in flight, after the compute buffer has
// been dropped, so the next graph's take-over decisions all see the same residency.  Returns true when
// anything was re-armed.
bool moe_cache_rearm();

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
bool moe_cache_ready();

// True when this device's outstanding take-over promises are all still servable in place, so a CUDA/HIP
// graph that consumes them can be CAPTURED: a captured graph replays its launches without dispatching the
// consumer, so it cannot run `moe_cache_repair_copy` (whose transient bounce ring and per-call host copies
// are not graph-stable).  When a promise was broken before the graph (e.g. the slab stood the table down
// during staging, or the `MOE_EXPERT_TAKEOVER_FAULT` diagnostic injected a fault), capture must decline and
// the graph run directly so the repair fills the copy on this pass.  A stale promise is not a repair (issue
// #327: it is dropped by `moe_cache_pass_end`), so pending promises with a servable table keep capture on.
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
void moe_cache_set_host_pool(bool on);

// r362 (issue #368): did the LOADER ask for the explicit `--host-experts pool` tier?  Such a tier has no
// device-readable host master, so every routed table is gathered at every width by the default
// `GGML_SCHED_DEVGATHER` mode (see `sched_input_gatherable`) and the whole-table H2D staging transport holds
// nothing for it.  The slab therefore does not carve its stage region on this tier: the hole's whole extent
// otherwise comes out of the expert arena when the wide (prefill) compute view is placed.  Query only;
// never allocates.
bool moe_cache_host_pool_requested();

// wip/host-expert-tier: the persisted per-expert heat prior, exposed to the model loader so the pinned
// host-master tier can be filled in DESCENDING HOTNESS (the budget is usually smaller than the host
// expert set, and a pinned master is only worth its bytes for a tensor that is actually read).  The
// loader calls `moe_cache_heat_open` once, with the model path, before it decides any placement, and then
// `moe_cache_heat_table_score` per candidate tensor.  Both are inert (open: no path, score: -1) unless
// `MOE_EXPERT_HEATMAP` is on and a sidecar exists, in which case a caller that gets no score falls back to
// the model's own order.  The sidecar is the same one the residency prior uses, so a pinned set and a
// pool's contents are ranked by the same evidence.
void    moe_cache_set_host_pool_budget(size_t bytes, bool explicit_abs);
// r212: the loader's RESOLVED `--load-mode` (1 = O_DIRECT), so the host pool's fill mode can mirror it.
// The pool fills the same way the model was loaded, because `--load-mode` is the operator's caching
// decision; `MOE_HOST_POOL_DIO=0|1` still forces either arm.  -1 (never told) keeps the historical
// MemAvailable heuristic for a consumer that is not the CLI loader.
void    moe_cache_set_host_fill_mode(int direct);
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
bool moe_cache_serves_in_place(const struct ggml_tensor * weight, int64_t n_tok, int device);

// P7b (GGML_SCHED_MOE_IDENTITY_NOSPLIT): may the scheduler leave this decode-band routed weight OUT of its split
// inputs altogether (no input_cpy, no per-layer split boundary)?  Side-effect free, like the query above; the
// scheduler re-asks it before every compute and falls back to per-op staging if it turns false.  A simple backend
// answers for the whole table (split_axis < 0, no slices); the Meta backend forwards each device's slice geometry
// (`expert_bytes`/`slice_off`/`split_axis`/`host_pitch`/`slices`), and this predicate accepts only an identity
// table whose registered slice geometry matches that descriptor exactly.  The GTT tier and fused slice lists are
// declined here (Meta declines fused tables before calling).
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
void moe_cache_init(int device);   // lazy, per device; safe to call repeatedly

struct moe_cpu_pool_table_desc;
bool moe_cache_get_cpu_pool_table(const void * arena, struct moe_cpu_pool_table_desc * out);

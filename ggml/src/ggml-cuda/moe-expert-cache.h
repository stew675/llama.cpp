bool moe_cache_preflight(int device, size_t host_expert_bytes, size_t aux_reserve_bytes);

// wip/apu-expert-gtt P3: enable the cache with the GTT store as its arena and `extent_bytes` as its budget.
// Returns false (cache left inert) when the store is too small to be a useful tier.
//
// P3c: `pinned_layers` are the MTP/nextn HEAD's expert layers.  Their tables are resident at their FULL slot
// count and their bytes are NOT part of `-lme`'s arithmetic: the head is metadata overhead read on every draft
// step, so the residency policy must not be able to trade it away, and it must not eat the trunk's budget.
bool moe_cache_residency(int device, int64_t * covered, int64_t * host, int64_t * gather_read);

// issue #368: the cumulative host bytes a device gather has read (the experts it took from the pool or the master,
// counted in the gather kernel), stale by at most one graph and never behind a synchronize.
bool moe_cache_rearm();

// OPEN 2 (TODO #42): evict every table whose arena lies inside the slab range `[lo, hi)`, so the slab can
// reassign those chunks to the work pool (the movable-boundary design's boundary move).  This is the ONLY
// loss of resident entries: the tables that live in the taken chunks go non-resident -- their storage is
// now the work pool -- while every other table keeps its bytes.  Their slabs are handed back through
// `ggml_cuda_slab_arena_free`.  Returns the bytes released.
bool moe_cache_pending(int device);

// wip/slab-ring-region: the deferred arena sizing has run.  The slab's staging region must stay ARMED
// through sizing, so the auto-sized arena never allocates its highest tables into the hole (a disarm
// before that makes the next arm evict those hot tables, and the cold re-arm corrupts a wide consumer).
void moe_cache_set_host_pool(bool on);

// r362 (issue #368): did the LOADER ask for the explicit `--host-experts pool` tier?  Such a tier has no
// device-readable host master, so every routed table is gathered at every width by the default
// `GGML_SCHED_DEVGATHER` mode (see `sched_input_gatherable`) and the whole-table H2D staging transport holds
// nothing for it.  The slab therefore does not carve its stage region on this tier: the hole's whole extent
// otherwise comes out of the expert arena when the wide (prefill) compute view is placed.  Query only;
// never allocates.
void    moe_cache_set_host_pool_budget(size_t bytes, bool explicit_abs);
// r212: the loader's RESOLVED `--load-mode` (1 = O_DIRECT), so the host pool's fill mode can mirror it.
// The pool fills the same way the model was loaded, because `--load-mode` is the operator's caching
// decision; `MOE_HOST_POOL_DIO=0|1` still forces either arm.  -1 (never told) keeps the historical
// MemAvailable heuristic for a consumer that is not the CLI loader.
void    moe_cache_set_host_fill_mode(int direct);
bool moe_cache_serves_in_place(const struct ggml_tensor * weight, int64_t n_tok, int device);

// Is the in-place prefill read armed at all (`MOE_EXPERT_PREFILL_IN_PLACE`)?  A fusion guard that stands a
// prefill MoE fusion down for a served-in-place table must ask this too, or the kill-switch arm would also
// lose its fusions and would no longer be the pre-r258 path -- every A/B of this feature, including the
// prefill-logit gate's `--ab` arm, would then measure two changes at once.
// Lock-free fast-path predicate: true iff at least one table has an unconsumed take-over promise.
// Consumers and `moe_cache_pass_end` check this instead of `moe_cache_enabled()` so promises made before a
// mid-pass arena release (`g_enabled = false`) are still repaired/cleaned, while steady-state passes with no
// promises pay one atomic load and zero mutex traffic.
bool moe_cache_has_pending_promises();

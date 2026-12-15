#include "common-context.cuh"
// Movable-boundary slab (OPEN 2 / r42): the per-device VMM reserve + work/arena boundary move.
// Split out of ggml-cuda.cu (an upstream hub); the API is declared in ggml-cuda-vmm.h.

#include "ggml-cuda-vmm.h"
#include "ggml-cuda-vmm-region.h"
#include "common.cuh"
#include "common-rdna-host.cuh"
#include "ggml-cuda.h"
#include "ggml-cuda-moe-cache-hooks.cuh"
#include "ggml-impl.h"

#include <algorithm>
#if defined(_WIN32) && defined(GGML_USE_HIP)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <vector>

// The expert-cache engine's answers, through the F1 seam table (SEAMS.md §1; LAYER-MAP.md §5.1, item I-2).
// The slab needs three of them -- evict the tables a boundary move would orphan, and the two residency figures
// its stats line and the transport selector's carve decision read -- but it must not call the engine: the
// engine calls INTO the slab (arena alloc/free, with its own mutex held), so the dependency is real and has to
// point down.  Each wrapper owns this consumer's "engine absent" answer, which is the answer the direct call
// gave for a device with no cache-managed tables: nothing to evict (0 bytes released), nothing resident (0),
// no table covered by an arena (false).
//
// The eviction MUST NOT be called with `g_slab_mutex` held: `moe_cache_evict_slab_range` re-enters the slab
// through `ggml_cuda_slab_arena_free`.  The wrappers add no locking of their own -- the call sites' existing
// lock discipline is what keeps that ordering (`moe_cache_resident_bytes` is lock-free by construction: it
// reads an atomic mirror, precisely because this direction may hold `g_slab_mutex`).
static size_t slab_engine_evict_tables(int device, void * lo, void * hi) {
    const struct ggml_cuda_moe_cache_ops * ops = ggml_cuda_moe_cache_ops();
    return ops->evict_slab_range != nullptr ? ops->evict_slab_range(device, lo, hi) : 0;
}

static int64_t slab_engine_resident_bytes(int device) {
    const struct ggml_cuda_moe_cache_ops * ops = ggml_cuda_moe_cache_ops();
    return ops->resident_bytes != nullptr ? ops->resident_bytes(device) : 0;
}

static bool slab_engine_residency(int device, int64_t * covered, int64_t * host, int64_t * gather_read) {
    const struct ggml_cuda_moe_cache_ops * ops = ggml_cuda_moe_cache_ops();
    return ops->residency != nullptr && ops->residency(device, covered, host, gather_read);
}

// Map physical into an already-reserved VA range.  No slab lock (no shared state).
//
// NOTE: the range is mapped as ONE mapping.  ROCm rejects `hipMemUnmap` of a SUB-range (measured:
// hipErrorInvalidValue), so a per-table TAIL prune would need one mapping per granularity unit -- and a
// 11776 MiB compute buffer mapped as ~5900 unit mappings then fails an unrelated `hipMemcpy2DAsync`
// (cpy.cu:479, hipErrorInvalidValue) in-tree, even though a standalone 6144-unit map of the same size
// succeeds.  That is why the design maps the whole slab ONCE and never gives physical back: the boundary
// moves at runtime instead, and the arena reclaim is per-table (the tables in the taken chunks).
static bool ggml_cuda_vmm_map_phys(int device, CUdeviceptr addr, size_t aligned, uint32_t * granted_out) {
    const int phys = ggml_cuda_get_physical_device(device);

    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = phys;

    CUmemGenericAllocationHandle handle;
    if (cuMemCreate(&handle, aligned, &prop, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    // Every step below is checked explicitly rather than with CU_CHECK: a failure must leave the caller
    // able to fall back to the plain cudaMalloc path, and CU_CHECK ends the process.  The slab depends
    // on that (it is offered to every device, including ones whose driver refuses part of this sequence).
    if (cuMemMap(addr, aligned, 0, handle, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cuMemRelease(handle);
        return false;
    }
    if (cuMemRelease(handle) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cuMemUnmap(addr, aligned);
        return false;
    }

    // Grant READWRITE to THIS device and every PEER device.  The scheduler copies a split input
    // device-to-device (`hipMemcpyPeerAsync`) into the compute buffer, which is a view of this same
    // slab mapping; granting only the owning device left the peer's copy engine with no access to the
    // destination and it faulted `Page not present or supervisor privilege` (the parked `-sm tensor`
    // + partial-arena fault).  Devices that cannot peer-map the range keep their own access (best
    // effort): a failed peer descriptor must not fail the mapping.
    const int n_dev = ggml_backend_cuda_get_device_count();
    std::vector<CUmemAccessDesc> access;
    access.reserve((size_t) n_dev);
    {
        CUmemAccessDesc own = {};
        own.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        own.location.id   = phys;
        own.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access.push_back(own);
    }
    // ... and NOT AT ALL on Windows HIP: `hipMemSetAccess` access-violates (0xC0000005) inside `amdhip64_7.dll`
    // when it is handed a non-owner device descriptor, which is how the slab was first measured dying on that
    // platform (INVARIANTS.md r493), and WDDM grants no GPU-to-GPU peer access anyway.  Owner access below is what
    // the slab needs, and `ggml_cuda_slab_peer_copy_ok()` answers from the grants this leaves behind, so every
    // cross-device copy into the range takes the host-staged path that function exists for.
#if defined(_WIN32) && defined(GGML_USE_HIP)
    static const bool peer_note = [](const char * fn) {
        GGML_LOG_INFO("%s: Windows WDDM/HIP: the slab grants OWNER access only (hipMemSetAccess "
                      "access-violates on a non-owner descriptor); cross-device copies stage through host\n", fn);
        return true;
    }(__func__);
    (void) peer_note;
#else
    for (int d = 0; d < n_dev; d++) {
        const int p = ggml_cuda_get_physical_device(d);
        if (p == phys) {
            continue;
        }
        CUmemAccessDesc peer = {};
        peer.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        peer.location.id   = p;
        peer.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access.push_back(peer);
    }
#endif
    // Grant the OWNER first, then each peer ON ITS OWN: one refused peer descriptor would otherwise poison
    // the whole call.  That is exactly what used to happen -- a single all-descriptors call failed on the
    // second and third ~29 GiB slab (no free VRAM left in the peers for the driver to build a 29 GiB peer
    // mapping), the owner-only retry papered over it, and every peer copy into those slabs then either
    // returned `invalid argument` or faulted the GPU.  A refused peer keeps owner access only, and copies
    // between those devices stage through host memory (see `ggml_cuda_slab_peer_copy_ok`).
    if (cuMemSetAccess(addr, aligned, &access.front(), 1) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cuMemUnmap(addr, aligned);
        return false;
    }
    uint32_t granted = 1u << (uint32_t) phys;
    for (size_t i = 1; i < access.size(); i++) {
        if (cuMemSetAccess(addr, aligned, &access[i], 1) != cudaSuccess) {
            (void) cudaGetLastError();
            static std::set<std::pair<int,int>> warned;
            if (warned.insert({ device, (int) access[i].location.id }).second) {
                GGML_LOG_WARN("%s: device %d: the driver refused peer access to the %.2f GiB slab range for "
                              "device %d; copies between those two devices stage through host memory\n",
                              __func__, device, (double) aligned / (1ull << 30), (int) access[i].location.id);
            }
            continue;
        }
        granted |= 1u << (uint32_t) access[i].location.id;
    }
    if (granted_out != nullptr) {
        *granted_out = granted;
    }
    return true;
}


// ---------------------------------------------------------------------------------------------
// OPEN 2: the movable-boundary slab -- ONE per device.
//
// The whole allocatable VRAM is reserved and MAPPED EXACTLY ONCE as a single slab, then split by a
// BOUNDARY: the LOW region `[0, boundary)` is the work pool (the compute buffer) and the HIGH region
// `[boundary, size)` is the MoE expert-cache arena.  Growing the work pool is a BOUNDARY MOVE inside the
// already-mapped slab -- the lowest arena chunks are reassigned to the work pool and the arena tables
// that live there are dropped -- so `cuMemCreate`/`cuMemMap`/`cuMemUnmap` are NOT called at runtime: HIP
// is touched only when the slab is created and when it is destroyed.  Because the work region's base VA
// never moves, a growing layout keeps every tensor address it had.
//
// LOCKING: `g_slab_mutex` guards the map.  The boundary move must NOT hold it across the arena eviction
// (which re-enters via `ggml_cuda_slab_arena_free`), so `work_alloc` computes the range, unlocks, evicts,
// relocks.  Ordering is cache lock -> slab lock everywhere (the cache allocates arena slabs under its own
// lock); nothing takes the slab lock and then the cache lock.
struct ggml_cuda_slab {
    bool                     inited   = false;
    int                      device   = -1;
    CUdeviceptr              base     = 0;
    size_t                   size     = 0;      // VA reserved for the slab (chunk-aligned).  Physical is
                                                //  mapped into it in two steps -- `mapped` at creation and
                                                //  the rest by `ggml_cuda_slab_extend` -- so the arena can
                                                //  grow into reserve the model turned out not to need.
    size_t                   mapped   = 0;      // how much of `size` has physical behind it: the ARENA's
                                                //  top is `mapped`, NOT `size`
    size_t                   chunk    = 0;      // chunk unit for the BOUNDARY move
    size_t                   unit     = 0;      // finer unit for ARENA allocations (chunk-aligned slabs
                                                //  would waste up to chunk-1 bytes per table: ~9 GiB over
                                                //  288 tables, which made most tables fail to allocate)
    size_t                   boundary = 0;      // work = [0, boundary), arena = [boundary, size)
    // wip/flash-next-prefill (narrow -> cushion -> stage -> wide -> arena): the work region is split so the
    // always-resident NARROW (decode/verify) compute view owns [0, `narrow_floor`), the H2D staging transport
    // owns [`transport_base`, `transport_base + stage_region`), and the transient WIDE (prefill) compute view
    // owns [`transport_base + stage_region`, boundary).  The arena is always [boundary, mapped), i.e. above
    // the work, so the stage region is NEVER part of the arena and arming it is an ordinary work-boundary
    // move (it evicts the COLDEST tables, exactly like a prefill grow).  When the wide view is dropped the
    // boundary shrinks back to the band and the stage + wide regions return to the arena.
    size_t                   narrow_floor = 0;  // the fixed, always-resident narrow size (0 = not established)
    // wip/first-prefill-latency: the wide (prefill) compute size, recorded by the context.  The arena is
    // sized against the FULL region, but the seed is capped at `transport_base + stage_region +
    // wide_reserve_bytes` -- the band a wide prefill immediately reclaims -- so nothing is pre-seeded only to
    // be evicted; the stage band fills lazily during decode.  See `ggml_cuda_slab_seed_floor`.
    size_t                   wide_reserve_bytes = 0;
    // wip/moe-verify-fusions (narrow-2): a SECOND static narrow view -- the MTP draft context's compute
    // buffer -- is pinned at the TOP of the reserved VA: `[narrow2_off, size)`.  With MTP there are TWO
    // live compute buffers (the target's verify view and the draft context's), so without this they both
    // aliased at base 0 (measured: plain != MTP, near-tie flip at decode token 69).  Pinning narrow-2 at
    // the top of `size` (NOT `mapped`) lets `slab_extend` grow the arena only up to `narrow2_off`: nothing
    // moves and no arena table is evicted to make room.  It is never part of the work pool or the arena.
    size_t                   narrow2_floor = 0; // the pinned narrow-2 size (0 = not established)
    size_t                   narrow2_off   = 0; // = size - narrow2_floor, fixed once established
    int                      narrow2_live  = 0; // live narrow-2 views (diagnostic/guard)
    size_t                   stage_region  = 0;  // stage bytes above the band's base (0 = not carved)
    bool                     wide_armed   = false; // a wide (prefill) pass is live and the boundary covers
                                                //  its view: the WIDE BAND is armed, whether or not a stage
                                                //  region was carved (r362 declines it on a pool tier; the
                                                //  band's other consumers still live here)
    // wip/slab-transient-absorption: the WIDE-PHASE auxiliary region (the FA prefill staging arena), bump
    // allocated just above the boundary so it is reclaimed with the stage/wide band on the prefill -> decode
    // transition.  `wide_aux_off` is the base offset, `wide_aux_size` the bytes reserved (0 = none), and
    // `wide_aux_gen` changes whenever the region is released or moves, so a cached pointer can be validated
    // (the FA staging arena keeps one per stream and must not read a stale region).
    size_t                   wide_aux_off  = 0;
    size_t                   wide_aux_size = 0;
    size_t                   wide_aux_gen  = 0;
    // wip/slab-transient-absorption (step 2b-2): a batch of wide-aux frees collected from the PER-GRAPH
    // caches (MMB activation cache/slots, BF16 src1) and replayed highest-address first.  The region is a
    // bump stack that only pops its top, so freeing a group of blocks in its owners' order leaves holes and
    // the region then ratchets upward (measured: wide_aux grew to 13 GiB and the arena to 0 in one 80K
    // prefill).  Address order makes the whole group pop cleanly.
    // wip/slab-transient-absorption (step 2b-2): the LIVE blocks of the wide-aux region, `off -> size`
    // (slab-relative, unit-rounded).  A bump stack that only pops its exact top cannot survive a group of
    // blocks released in another order: every non-top free leaves a hole that is never reclaimed before the
    // wide drop, so the region ratchets upward (measured with the per-graph caches in it: 7.4 GiB of holes in
    // ONE 6.6k prefill, wide_aux 7392 MiB and 149 of 2135 frees unable to pop).  With the live set,
    // `wide_aux_size` is the extent of the HIGHEST live block: holes below it are bounded and cost nothing,
    // and a group of frees in any order still returns the region to the live high-water.
    std::map<size_t, size_t> wide_live;
    // TODO #70: the wide-aux GROWTH decision is made once per wide pass.  A refused grow used to be retried
    // on every allocation that needed the region -- a prefill asks ~61 times per ubatch (one per FA op), so a
    // starved region produced thousands of `SLAB_WIDE_AUX` attempts, each of which could evict a band of
    // arena tables (or evict one and then refuse on a racing boundary move) while a graph that still held
    // the previous placement was queued.
    //
    // The two refusal classes are NOT the same decision:
    //   * a VA-LIMIT refusal (`target > aux_limit`: the pinned narrow-2 region, or the top of the mapping)
    //     is structural -- `aux_limit` cannot grow within the pass and any later grow only raises the
    //     extent -- so it is latched for the rest of the pass;
    //   * a SNAPSHOT-RACE refusal (the boundary moved while `g_slab_mutex` was dropped for the eviction)
    //     is recoverable -- the racing thread is the MTP draft context's reserve and it has usually
    //     finished by the next request -- so it is retried, but only `GGML_CUDA_SLAB_WIDE_AUX_RACE_MAX`
    //     times per pass, because each attempt costs an arena-band eviction and the old code's unbounded
    //     retry is what faulted the graph that still held the previous placement.
    // `wide_aux_denied_want` is the smallest request refused in this pass (0 = nothing latched yet); a
    // request at least that large is refused without touching the layout, a smaller one may still fit (a
    // grow only ever raises the extent).  It -- and the race counter -- are cleared by `stage_set` on a pass
    // transition, whenever the boundary shrinks (which hands VA back to the region), and on slab (re-)init.
    size_t                   wide_aux_denied_want = 0;
    size_t                   wide_aux_denied_n    = 0;   // refusals recorded in this pass (diagnostic)
    size_t                   wide_aux_race_n      = 0;   // snapshot-race refusals in this pass (bounded)
    // wip/slab-transient-absorption (step 2b-2) DIAGNOSTIC: why the wide-aux region grows.
    size_t                   wide_n_pop    = 0;   // frees that shrank the region
    size_t                   wide_n_hole   = 0;   // frees of a block that was not live (stale/hole)
    size_t                   wide_n_inval  = 0;   // `work_alloc` released the region (gen bump)
    size_t                   wide_n_rebase = 0;   // the base was re-established after the stack emptied
    bool                     stage_requested = false; // the context classified the live ubatch as wide (prefill)
                                                //  (`stage_set`, n_tokens >= 64).  `work_alloc` places
                                                //  such a view above the stage region even when its buffer is
                                                //  no wider than the narrow floor (see the classification there)
    size_t                   stage_used    = 0;  // bump cursor within the transport region
    // wip/flash-next-prefill: a narrow-floor raise that arrived while the transport region was in use, kept
    // until the first window where it is idle (see `ggml_cuda_slab_set_narrow_floor`).
    size_t                   narrow_floor_pending = 0;
    // wip/flash-next-prefill (the cushion): the transport region's BASE offset, held
    // `GGML_CUDA_SLAB_TRANSPORT_HEADROOM_CHUNKS` compute chunks above the decode/verify band.  The region sits
    // directly above that band, so without a cushion every band raise moves the region's VA and can only be
    // applied while nothing holds a region block -- and on a server a prefill precedes every drop, so that window
    // never comes: the floor stays at the sizing estimate, each drop returns less band than the decode view
    // needs, and whole layers are cut to 2-4 slots.  With the cushion a raise that fits UNDER the base is applied
    // immediately and moves nothing.
    // Established at the first carve and FIXED for the run; re-based only when the band grows past it (the
    // deferred path, applied at the idle window -- the correctness fallback).  0 = not established
    // (`narrow_floor` is then the base, i.e. the layout without a cushion).
    size_t                   transport_base = 0;
    size_t                   band_raise_n   = 0;  // band raises the cushion absorbed without a VA move
    size_t                   band_overrun_n = 0;  // band raises that EXCEEDED the cushion (deferred)
    int                      stage_slots   = 0;  // buffers the region was sized for (capacity = region/slots)
    std::multiset<size_t>    work_needs;        // REQUESTED size of every live work view -- the floor the
                                                //  boundary may shrink to (see `work_alloc`)
    bool                     cache_unusable = false; // the slab was declined because `work + min arena`
                                                //  does not fit: the cache must stream instead
    bool                     fit_failed = false; // the slab could not be CREATED because the reserve
                                                //  plus chunks (or the work buffer) did not fit: an AUTO
                                                //  budget may fall back to the plain no-slab arena
    // Issue #136 (item F): the slab was armed/wanted for this device but could not be CREATED at all.
    // `decline_reason` is a static-lifetime string for the diagnostic.  Either decline means the cache
    // must stream; it must never fall back to a raw arena (the pre-slab crash mode).
    bool                     declined       = false;
    const char *             decline_reason = nullptr;
    // PHYSICAL devices granted READWRITE on the whole mapped range (bit p; the owner is always set).  The
    // grant is best effort: with three ~29 GiB slabs there is no free VRAM left in the peers for the driver
    // to grant a range that large, and `cuMemSetAccess` refuses it.  A peer copy into a range that was NOT
    // granted FAULTS the GPU (`HSA_STATUS_ERROR_MEMORY_FAULT`, `__amd_rocclr_copyBuffer`, "Page not
    // present"), it does not return an error, so every cross-device copy asks `ggml_cuda_slab_peer_copy_ok`
    // first and stages through pinned host memory when the grants are incomplete.
    uint32_t                 peer_mask     = 0;
    std::map<size_t, size_t> arena_free;        // arena free runs: offset -> size (chunk-aligned)
};

static std::mutex    g_slab_mutex;
static ggml_cuda_slab g_slabs[GGML_CUDA_MAX_DEVICES];

// The slab exists for ONE reason: to let a wide prefill's work region and the MoE expert-cache arena
// coexist on a driver that will not coalesce.  With no arena to arbitrate (a dense model, or `-ncmoe 0`)
// the movable boundary serves nothing and the slab only parks nearly all of the card's free VRAM in an
// "arena" that will never hold a table.  It is therefore ARMED by the MoE preflight, which runs before the
// context and only for models that actually have host-resident expert weights; the env var alone can no
// longer switch it on for a dense model.  `GGML_CUDA_SLAB=0` still kills it outright.
static bool g_slab_armed = false;
// issue #640 / #663: a slab that could not fit an explicit small cache budget, or could not be created at all
// for an AUTO budget on a memory shortfall (`fit_failed`), fell back to the plain (no-slab) raw-arena path.
// Latched so a later preflight cannot re-arm the slab under the live arena.
static bool g_slab_plain_fallback = false;

// wip/moe-verify-fusions: when false, COMPUTE buffers bypass the slab (raw cudaMalloc from the slab
// reserve).  The A/B arm (`GGML_CUDA_SLAB_NARROW2=0`) sets it for the MTP draft context so its compute
// buffer cannot alias the target's narrow verify buffer at slab base 0 (the session's "quick fix").
static bool g_slab_compute_enabled = true;

// wip/moe-verify-fusions (narrow-2): when true, the COMPUTE buffer being allocated belongs to the MTP
// draft context and is routed to the slab's second pinned narrow region (the top of the reserved VA).
// Set/cleared around the draft's reserve and alloc_graph calls by `llama_context`.
static bool g_slab_compute_narrow2 = false;

// when true, the COMPUTE buffer being allocated is one the slab never serves (the MTP draft's second scheduler):
// it bypasses the slab and the chunk quantization.  Set/cleared around that allocation by `llama_context`.
static bool g_slab_compute_plain = false;

// `GGML_CUDA_SLAB_NARROW2=0` is the A/B arm: the draft's compute buffers then bypass the slab entirely
// (raw cudaMalloc), which is the session's quick fix.  Default on.
static bool ggml_cuda_slab_narrow2_enabled() {
    static int on = -1;
    if (on < 0) {
        const char * e = getenv("GGML_CUDA_SLAB_NARROW2");
        on = e != nullptr ? atoi(e) : 1;
    }
    return on != 0;
}

// TODO #70: how many times ONE wide pass may retry a wide-aux grow whose layout snapshot was invalidated by
// another thread (the MTP draft context's reserve) before the pass gives up and lets the callers fall back to
// their capped raw allocations.  A retry costs an arena-band eviction, so the bound is small; 4 covers the one
// racing reserve a session actually performs with room to spare, and a bounded retry is deliberately kept (a
// blanket latch would write the pass off after one benign race).  No knob: not a tuning axis.
#define GGML_CUDA_SLAB_WIDE_AUX_RACE_MAX 4

// wip/slab-ring-region: the transport region the slab must carve (0 = the staging transport stays a cudaMalloc
// outside the slab).  Set before the slab is created from one buffer's bytes x the transport's depth.
static size_t g_slab_stage_region_bytes = 0;
// r440 (issue #440): set when the transport region was YIELDED at creation because `work + arena floor + transport`
// did not fit.  Latched so a later request (`ggml_cuda_slab_set_stage_region`, the arena settle's re-request) cannot
// re-arm a region the device has no room for -- decoding without the expert cache costs far more than prefill
// without the staging ring, so the region is the term that gives way (the reporter's `GGML_SCHED_STAGE=0` finding on
// issue #117 is the same trade, made by hand).
static bool   g_slab_stage_yielded   = false;
static size_t ggml_cuda_slab_up(size_t x, size_t a);   // defined below (used by the band-floor pin)
void ggml_cuda_slab_set_stage_region(size_t bytes) {
    if (bytes == g_slab_stage_region_bytes) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    if (g_slab_stage_yielded) {
        return;   // r440: the device had no room for it at creation; do not re-request it
    }
    g_slab_stage_region_bytes = bytes;
    // wip/flash-next-prefill: the request is derived from the transport's DEPTH, and the depth is chosen when the
    // expert cache's arena settles -- which can be after a carve already happened (the warmup carves at the
    // provisional depth).  A carve that is IDLE (nothing staged, no wide view placed above it) is therefore dropped
    // here, so the next wide view re-carves at the decided size instead of the provisional one.  Guarded on
    // `wide_armed` because a live wide view sits ABOVE the region: moving the region under it would move the view.
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        ggml_cuda_slab & s = g_slabs[d];
        if (s.inited && !s.wide_armed && s.stage_used == 0 && s.stage_region != 0) {
            s.stage_region = 0;
        }
    }
}

// wip/flash-next-prefill: the region this slab was last ASKED for.  One buffer's bytes is this over the depth,
// which is how the residency rule prices a buffer (see `ggml_cuda_moe_transport_decide`).
size_t ggml_cuda_slab_stage_request(void) {
    return g_slab_stage_region_bytes;
}

// wip/flash-next-prefill: the unit a decode/verify COMPUTE-band raise actually moves in -- the compute buffer's
// own chunk (`GGML_COMPUTE_BUFFER_CHUNK_MIB`, the unit `ggml_vbuffer_chunk_alloc_size` rounds a compute buffer
// to).  The transport region's headroom is denominated in THESE, never in a magic 256/512 MiB: a raise is always
// a whole number of chunks.
static size_t ggml_cuda_slab_compute_chunk_bytes() {
    static const size_t cchunk = []() {
        const char * e = getenv("GGML_COMPUTE_BUFFER_CHUNK_MIB");
        return (size_t) (e ? atoll(e) : 256) << 20;
    }();
    return cchunk;
}

// wip/flash-next-prefill: the transport region's headroom CUSHION, in compute chunks
// (`GGML_CUDA_SLAB_TRANSPORT_HEADROOM_CHUNKS`, default 2; 0 = no cushion).  It is a CUSHION, not a guarantee: a
// very long prompt can still want more band than it holds, and that case keeps the deferred raise as the
// CORRECTNESS fallback.  The default is the smallest cushion that covers the observed case -- the field shape
// needed exactly two chunks, 1536 -> 1792 -> 2048 MiB -- and if the overrun counter in the census is non-zero, N
// is too small for that shape, which is the number to tune (not the presence of the fallback).
static size_t ggml_cuda_slab_headroom_chunks() {
    static const size_t n = []() {
        const char * e = getenv("GGML_CUDA_SLAB_TRANSPORT_HEADROOM_CHUNKS");
        return (size_t) (e ? atoll(e) : 2);
    }();
    return n;
}

// The transport region's base offset: the narrow floor plus the cushion, FIXED for the run once
// established.  Every reader goes through this one value -- `arena_alloc_transient` (the region's blocks),
// the wide placement and the seed floor -- because the region's VA must not move under a live block.
static size_t ggml_cuda_slab_transport_base(const ggml_cuda_slab & s) {
    if (s.narrow_floor == 0) {
        return 0;
    }
    return s.transport_base > s.narrow_floor ? s.transport_base : s.narrow_floor;
}

// Establish (or re-base) the transport region's base for a band of `narrow_floor` bytes: the floor plus N
// compute chunks, clamped to what the mapping can actually hold (never its last slab chunk, which the wide
// view and a usable arena need).  A base that already covers the band is KEPT, so raising the band inside
// the cushion moves nothing; only a raise past the base re-derives it, and that may only happen in a window
// where no region block and no wide view is live (`ggml_cuda_slab_set_narrow_floor` defers otherwise).
// Caller holds `g_slab_mutex`.
static void ggml_cuda_slab_transport_base_establish(ggml_cuda_slab & s, size_t narrow_floor) {
    if (narrow_floor == 0 || s.transport_base >= narrow_floor) {
        return;
    }
    const size_t cchunk = ggml_cuda_slab_compute_chunk_bytes();
    // `room` is what the mapping has above the band with one slab chunk left for the wide view/arena.
    const size_t room = s.mapped > narrow_floor + s.chunk ? s.mapped - narrow_floor - s.chunk : 0;
    size_t headroom = ggml_cuda_slab_headroom_chunks() * cchunk;
    if (cchunk > 0 && headroom > room) {
        headroom = room / cchunk * cchunk;   // whole chunks only; 0 when none fit
    }
    const size_t base = ggml_cuda_slab_up(narrow_floor + headroom, s.chunk);
    s.transport_base = base + s.chunk <= s.mapped ? base : narrow_floor;
}

// wip/slab-ring-region / first-prefill-latency: the chunk-aligned transport region to CARVE from the current
// request (0 when there is no room -- staging then stays on the cudaMalloc path).  Used only at the point the
// region is actually carved into the work layout.  Caller holds `g_slab_mutex`.
//
// `s` is mutable because carving is also where the transport region's BASE is established -- the two are one
// layout decision (`ggml_cuda_slab_transport_base_establish`), and the room test below must use the base, not the
// floor, or the cushion is not accounted for and the region overlaps the wide view.
static size_t ggml_cuda_slab_stage_candidate(ggml_cuda_slab & s, size_t narrow_floor, int device) {
    size_t stage = g_slab_stage_region_bytes;
    if (stage == 0) {
        return 0;
    }
    // wip/flash-next-prefill: carve only when the cache CANNOT keep the whole host expert set.  The transport
    // selector decides per prefill width from `(host - covered)`; the region is what makes staging possible at all
    // (`stage_buffer` -> `arena_alloc_transient` refuses a zero-carve slab), and the carve itself is a cost: it
    // sits above the narrow floor, so the wide (prefill) view must be placed above it and the arena loses that
    // band (r362: +2.5 % prefill / +2.5 % decode on the gather arm, 51 tables stood down per prefill).  Measured
    // on a 2-card `-sm tensor` split, where each device's arena covers its own shard completely: carving anyway
    // cost **3419 -> 3060 t/s** (-10 %) for a region the selector then never used.  The cache is sized before the
    // slab init, so this is a measurement, not a guess -- and it is the SAME number the selector reads, so the two
    // decisions cannot disagree in the expensive direction.
    {
        int64_t covered = 0, host = 0;
        if (slab_engine_residency(device, &covered, &host, nullptr) && host > 0 && covered >= host) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_INFO("%s: dev=%d: no transport region carved -- the expert cache already keeps the "
                              "whole host set (%.1f MiB), so the gather has no host read to hide\n",
                              __func__, device, (double) host / 1048576.0);
            }
            return 0;
        }
    }
    stage = ggml_cuda_slab_up(stage, s.chunk);
    // The region lives at the transport BASE (floor + cushion), so the cushion is part of this layout test.
    {
        const size_t base_before = ggml_cuda_slab_transport_base(s);
        ggml_cuda_slab_transport_base_establish(s, narrow_floor);
        const size_t base = ggml_cuda_slab_transport_base(s);
        if (base != base_before) {
            GGML_LOG_INFO("%s: dev=%d: transport region base %.1f MiB = decode/verify band %.1f MiB + a "
                          "%.1f MiB headroom cushion (%zu x %.0f MiB compute chunks); a band raise that fits "
                          "under the base moves nothing\n",
                          __func__, device, (double) base / 1048576.0, (double) narrow_floor / 1048576.0,
                          (double) (base - narrow_floor) / 1048576.0, ggml_cuda_slab_headroom_chunks(),
                          (double) ggml_cuda_slab_compute_chunk_bytes() / 1048576.0);
        }
        if (base + stage + s.chunk > s.mapped) {
            stage = 0;   // no room for a meaningful region: leave the staging path a cudaMalloc slot
        }
    }
    return stage;
}

// The base offset of the wide (prefill) view:
//   narrow    = [0, `narrow_floor`)                       -- may GROW into the cushion without a VA move
//   cushion   = [`narrow_floor`, `transport_base`)
//   transport = [`transport_base`, `transport_base` + `stage_region`)
//   wide      = [`transport_base` + `stage_region`, boundary)
//   arena     = [boundary, mapped)
//
// `s.stage_region` is the region the slab ACTUALLY reserved.  `g_slab_stage_region_bytes` is only the
// current REQUEST and is re-armed after the carve (the context applies its auto-size cap): using it here
// moves the wide view below the carved region and the wide compute buffer overwrites the staging buffers
// (measured r74: region carved 1216 MiB, request re-armed to 975 MiB -> wide placed at 1792 instead of 1984,
// a GPU VM fault in `k_get_rows_float` on the 35B-A3B + MTP path).  Placement must follow the carve -- and
// the region's BASE is `ggml_cuda_slab_transport_base()`, never `narrow_floor` directly.
static size_t ggml_cuda_slab_wide_offset(const ggml_cuda_slab & s) {
    return ggml_cuda_slab_transport_base(s) + s.stage_region;
}

// The base offset the WIDE (prefill) view is actually PLACED at.  With a carved stage region it sits above
// it (the region's VA must not move).  With NO stage region (a pool-backed tier since r362) there is nothing
// to protect, so the wide view takes the narrow base -- the pre-hierarchy layout, one growing compute view
// -- and only its extent floors the boundary.  Placement and `wide_armed` must agree, so both use this.
static size_t ggml_cuda_slab_wide_place(const ggml_cuda_slab & s) {
    return s.stage_region > 0 ? ggml_cuda_slab_wide_offset(s) : 0;
}

// wip/flash-next-prefill: pin the always-resident narrow (decode/verify) floor.  The context knows the real
// decode/verify compute size (from the narrow re-reserve), which is more reliable than inferring it from the
// reserve sizes -- a decode view can be LARGER than the first small reserve (measured: the field's target
// decode is 1792 MiB while the first small reserve is 768 MiB, and treating 1792 as a wide view kept the
// boundary high so the stage region was never reclaimed).  Only honored before the first wide view is placed
// above the ring, so the ring's VA does not move.
void ggml_cuda_slab_set_narrow_floor(int device, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited) {
        return;
    }
    // The `split_only` probe reports the LAYOUT size; the real compute allocation is rounded up to whole
    // `GGML_COMPUTE_BUFFER_CHUNK_MIB` units plus one spare unit (`ggml_vbuffer_chunk_alloc_size`).  Apply
    // the same formula so the pinned floor matches the size the first narrow reserve will actually request
    // (otherwise the floor is a chunk short and that reserve is misclassified as wide).
    const size_t cchunk = ggml_cuda_slab_compute_chunk_bytes();
    size_t nf = ggml_cuda_slab_up(bytes, s.chunk);
    if (cchunk > 0) {
        nf = ggml_cuda_slab_up(bytes, cchunk) + cchunk;
    }
    if (nf <= s.narrow_floor) {
        return;   // not a raise: nothing to apply and nothing to report
    }
    // wip/flash-next-prefill (the cushion): the transport region sits at `transport_base` (band + cushion), so a
    // raise that stays UNDER that base costs no VA move at all and is applied right here -- even while the region
    // holds the pipeline buffers.  Measured on the field GSQ server: the band grows 1536 -> 1792 -> 2048 MiB across
    // the first two requests, and with a 2-chunk cushion every one of those raises landed immediately.
    const size_t tbase = ggml_cuda_slab_transport_base(s);
    if (nf <= tbase) {
        s.band_raise_n++;
        GGML_LOG_INFO("%s: dev=%d: decode/verify compute band (narrow floor) raised %.1f -> %.1f MiB, inside "
                      "the transport region's headroom cushion (base %.1f MiB, %.1f MiB of cushion left); the "
                      "region's VA does not move, so this needs no idle window\n",
                      __func__, device, (double) s.narrow_floor / 1048576.0, (double) nf / 1048576.0,
                      (double) tbase / 1048576.0, (double) (tbase - nf) / 1048576.0);
        s.narrow_floor = nf;
        return;
    }
    if (s.stage_used > 0 || s.wide_armed) {
        // The region's base (and, for a live wide view, the view itself) must not move RIGHT NOW, so the raise is
        // KEPT and applied in the idle window `work_alloc` has (it releases the transport carve there), where it
        // also RE-BASES the cushion.  Dropping it instead leaves the floor at the sizing estimate (1536 instead of
        // 1792/2048 on the field shape), so each drop returns less band than the decode view needs and the re-arm
        // has to shrink whole layers to 2-4 slots: measured arena 16 111.8 -> 11 329.6 MiB, and only 13 268.6 back
        // on the next request.
        if (nf > s.narrow_floor_pending) {
            s.narrow_floor_pending = nf;
        }
        s.band_overrun_n++;
        GGML_LOG_WARN("%s: device %d: narrow floor raise to %.1f MiB exceeds the transport_base headroom by "
                      "%.1f MiB -> deferred (base %.1f MiB = band %.1f + a %.1f MiB cushion; %.1f MiB of the "
                      "%.1f MiB region is live%s).  Applied at the next idle window (nothing staged, prefill "
                      "band disarmed).  If this counter keeps climbing, the cushion is too small for this "
                      "shape -- that is the number to tune, the fallback stays.\n",
                      __func__, device, (double) nf / 1048576.0, (double) (nf - tbase) / 1048576.0,
                      (double) tbase / 1048576.0, (double) s.narrow_floor / 1048576.0,
                      (double) (tbase - s.narrow_floor) / 1048576.0, (double) s.stage_used / 1048576.0,
                      (double) s.stage_region / 1048576.0, s.wide_armed ? ", and the prefill band is armed" : "");
        return;
    }
    // Nothing holds the region and no wide view is live, so the VA may move: apply the raise and re-derive
    // the base (which stays put whenever the cushion already covers the new band).
    s.narrow_floor = nf;
    s.stage_region = ggml_cuda_slab_stage_candidate(s, nf, device);
    s.stage_slots  = ggml_backend_cuda_context::h2d_stage_slots();
    s.stage_used   = 0;
}

// wip/first-prefill-latency: record the wide (prefill) compute size.  The arena is sized against the FULL
// region (the boundary is NOT raised), but this lets the seed stop at `narrow_floor + stage + wide` -- the
// band a wide prefill immediately reclaims -- so the seeded experts are never the ones about to be
// evicted.  The band's tables are left unseeded and fill lazily during decode.  The offset comes from
// `ggml_cuda_slab_wide_offset` (the CARVED stage region), never from the mutable request.
void ggml_cuda_slab_reserve_wide(int device, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited || bytes == 0) {
        return;
    }
    if (bytes > s.wide_reserve_bytes) {
        s.wide_reserve_bytes = bytes;
    }
}

// The offset below which the seed must NOT run: the reclaim band `[narrow_floor, narrow_floor + ring +
// wide)` a wide prefill takes back.  This is exactly the wide placement's layout, so the seed boundary and
// the wide placement cannot disagree.  Uses the CARVED stage region, never the mutable request.  Tables
// whose arena starts below it are the coldest (heat-ordered last) and are seeded only lazily.  0 when not
// established.
size_t ggml_cuda_slab_seed_floor(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited || s.narrow_floor == 0) {
        return 0;
    }
    const size_t wide_off = ggml_cuda_slab_wide_place(s);
    return wide_off + (s.wide_reserve_bytes > 0 ? ggml_cuda_slab_up(s.wide_reserve_bytes, s.chunk) : 0);
}

static size_t ggml_cuda_slab_chunk_bytes() {
    static size_t chunk_mib = SIZE_MAX;
    if (chunk_mib == SIZE_MAX) {
        const char * env = getenv("GGML_CUDA_SLAB_CHUNK_MIB");
        chunk_mib = env != NULL ? (size_t) atoll(env) : 64;
    }
    return chunk_mib * 1024 * 1024;
}

// fit-slab-accounting revival (G3): the MTP/DFlash draft context's VRAM, passed to the MoE preflight
// before the slab is armed.  The reserve uses it because the draft is created AFTER the slab.
static size_t g_slab_aux_reserve_bytes = 0;
// wip/slab-draft-aux-reserve: the target's context-derived reserve (common) is AUTHORITATIVE.  The
// model-load preflight can only pass the flat weights-inclusive default, and a separate draft model's
// own load preflights after the target and used to overwrite the derived value with it (3 584 MiB vs
// 684/1 223 MiB measured on a one-card QFN run: the arena lost ~2.4 GiB).  Once a derived value has
// been recorded, a non-derived call must not change it; a derived call always updates (a second
// load / server wake may derive a different reserve).
static bool   g_slab_aux_reserve_derived = false;
void ggml_cuda_slab_set_aux_reserve(size_t bytes, bool derived) {
    if (g_slab_aux_reserve_derived && !derived) {
        return;
    }
    g_slab_aux_reserve_bytes = bytes;
    if (derived) {
        g_slab_aux_reserve_derived = true;
    }
}

// Forward declaration: the reserve policy reads the (single-sourced) headroom.
size_t ggml_cuda_slab_headroom_bytes();

static size_t ggml_cuda_slab_reserve_bytes(size_t total_b) {
    static size_t reserve_mib = SIZE_MAX;
    if (reserve_mib == SIZE_MAX) {
        const char * env = getenv("GGML_CUDA_SLAB_RESERVE_MIB");
        if (env != NULL) {
            reserve_mib = (size_t) atoll(env);
        } else {
            // fit-slab-accounting revival (G3): size the reserve from what actually appears AFTER the
            // slab, not a flat guess.  The slab is born during `sched_reserve`, and `llama_context`
            // allocates the KV cache BEFORE that (`create_memory` at llama-context.cpp:543 vs
            // `sched_reserve` at :609), so the reserve does NOT need to cover the weights or the KV --
            // they are already resident and are counted in `free_b`.  It only has to cover the
            // allocations that follow: the MTP draft context (the `aux_reserve_bytes` the preflight was
            // given, ~3.7 GiB when a draft is present, 0 otherwise) plus the slab's own headroom (the
            // workspaces hipBLASLt and the FA staging draw on).  A flat max(8192, total/4) still charged
            // a no-draft run 8 GiB, so under partial offload `want` fell below `work + min_arena` and the
            // slab DECLINED -- the cache streamed from the host (measured on a 32 GiB card, Q8_0 35B-A3B,
            // `-ncmoe 16`: 47 t/s, vs 55-59 t/s once the reserve fits).  `GGML_CUDA_SLAB_RESERVE_MIB`
            // remains the explicit override.
            const size_t headroom_mib = ggml_cuda_slab_headroom_bytes() / (1024 * 1024);
            const size_t aux_mib      = g_slab_aux_reserve_bytes / (1024 * 1024);
            reserve_mib = std::max<size_t>(headroom_mib + aux_mib, (size_t) 1024);
        }
    }
    return reserve_mib * 1024 * 1024;
}

// MiB form for messages.
static size_t ggml_cuda_slab_reserve_mib(size_t total_b) {
    return ggml_cuda_slab_reserve_bytes(total_b) / (1024 * 1024);
}

// HARD MINIMUM for the slab: the estimated maximum work buffer PLUS a floor for the MoE expert cache.
// Below the floor the cache's fixed per-op cost can outweigh the host bytes it saves, so the default is
// 2048 MiB.  issue #640: an EXPLICIT cache budget below that floor (MOE_EXPERT_CACHE_MIB, or the
// per-device share of --moe-cache-mib / MOE_EXPERT_CACHE_MIB_TOTAL) makes the slab floor follow the
// budget it was asked to host -- otherwise a 576 MiB cache could never be served at all.  The AUTO
// budget keeps the 2048 MiB default.  `GGML_CUDA_SLAB_MIN_ARENA_MIB` still overrides both.
//
// NOTE this is a floor at the ESTIMATE, not an absolute cap: a later graph needing more than the estimate
// moves the boundary again and eats into the floor.  The cache's own auto floor at sizing
// (`MOE_EXPERT_CACHE_MIN_MIB`) is the second, later guard for that case.
static size_t ggml_cuda_slab_explicit_cache_mib() {
    const char * mib = getenv("MOE_EXPERT_CACHE_MIB");
    if (mib != NULL && mib[0] != '\0') {
        const long long v = atoll(mib);
        return v > 0 ? (size_t) v : 0;
    }
    const char * tot = getenv("MOE_EXPERT_CACHE_MIB_TOTAL");
    if (tot != NULL && tot[0] != '\0') {
        char * end = nullptr;
        const long long v = strtoll(tot, &end, 10);
        if (end != tot && end != nullptr && *end == '\0' && v > 0) {
            const int n_dev = ggml_backend_cuda_get_device_count();
            return (size_t) v / (size_t) (n_dev > 0 ? n_dev : 1);
        }
    }
    return 0;
}

static size_t ggml_cuda_slab_min_arena_bytes() {
    static size_t mib = SIZE_MAX;
    if (mib == SIZE_MAX) {
        const char * env = getenv("GGML_CUDA_SLAB_MIN_ARENA_MIB");
        if (env != NULL) {
            mib = (size_t) atoll(env);
        } else {
            mib = 2048;
            const size_t explicit_mib = ggml_cuda_slab_explicit_cache_mib();
            if (explicit_mib > 0 && explicit_mib < mib) {
                mib = explicit_mib;
            }
        }
    }
    return mib * 1024 * 1024;
}

// How much VRAM to leave OUTSIDE the slab once the model's own buffers are resident, when the slab GROWS
// into the reserve the fitting probe made it hold back (`ggml_cuda_slab_extend`).  The slab is created
// before the weights exist, so `GGML_CUDA_SLAB_RESERVE_MIB` has to be a guess; this is the measured
// correction -- whatever the weights / KV / draft did NOT use comes back to the arena, minus this much for
// the allocations that can still appear later.  `0` disables the extension (the slab then keeps exactly
// the reserve it took at creation).
//
// DEFAULT: **1408 MiB per GPU, plus 128 MiB for every additional GPU** (wip/slab-transient-absorption,
// 2026-10-18; base raised 640 -> 1152 in r206, then 1152 -> 1408 in r343): 1 GPU -> 1536, 2 -> 1664,
// 3 -> 1792 MiB.  See `ggml_cuda_slab_headroom_bytes`.
//
// 2026-11-22 (r343): the base moved 1152 -> 1408 (+256 MiB on every config) so that ONE GPU gets the 1536 MiB
// that used to be the 3-GPU value.  This cushion is drawn on by **every allocation made after the slab has
// extended**, and the class that motivated it is not a transient at all: a **second context's graph** comes up
// mid-run (a draft context, or wip/prefill-decode-arms' decode arm, `RESULTS-2026-11-22.md` pass 5) and its
// reserve is a single large allocation.  Measured need: the two-arm server's **2-row decode graph asks for
// 741.48 MiB in ONE allocation**, and its first 2-row step at 1280 failed exactly here --
// `the movable-boundary slab holds the VRAM; the arena cannot yield physical back to the driver` -- while the
// identical shape with `GGML_CUDA_SLAB_HEADROOM_MIB=1536` ran with zero OOMs.  The r206 sizing below used a
// PREFILL transient (~300 MiB + one hipBLASLt workspace) as T; a late, whole-graph allocation is a different
// and larger T, and it is the general case (any op that allocates after the extension).
//
// Measured cost of the bump (the campaign's product shape: 35B-A3B Q4_K_M, `-ncmoe 40 -lme auto`,
// `MOE_EXPERT_CACHE_MIB=5000`, `-c 16384 -b 2048 -ub 512`, `GGML_CUDA_SLAB_STATS=1`, 2 arms):
// 1280 -> arena 4957.1 MiB / h 0.7159 / 51.12 t/s, 1536 -> **arena 4957.1 MiB / h 0.7159 / 51.36 t/s**, i.e.
// **zero**: with an explicit `MOE_EXPERT_CACHE_MIB` the arena is a budget and the extra 256 MiB comes out of
// the slab's own unclaimed reserve (`size(VA)` 28.12 -> 27.88 GiB).  It only costs arena where the arena is
// sized from free VRAM, and there the documented rate applies (~1 pt of expert hit rate per GiB withheld).
// The cost is therefore a slightly larger chance that the slab DECLINES on a card packed to the edge -- which
// is the r206 trade, taken deliberately.
//
// 2026-11-01 (r206): the base moved 640 -> 1152 (+512 on every config) so that ONE GPU gets 1280 MiB.  The
// 640 base was sized on the field GSQ / `-ub 4096` shape, whose widest transient is ~300 MiB per device; the
// `-c 262144` Flash-Next runme (`-ncmoe 48`, q8_0 KV, host experts) is a harder one and OOMed its first
// prefill with 768 ("one hipBLASLt workspace short", block 15's r194 note, where 1536 was the workaround).  A
// default that needs the operator to know that shape is the wrong default: 1280 covers it with the ~1.2x
// margin the comment below asks for, and still leaves the arena the majority of the freed reserve.  The
// cost is the documented trade (~1 pt of expert hit rate per GiB withheld) -- on the field GSQ shape the
// arena loses 512 MiB and the hit rate ~0.5 pt.
//
// 2026-10-18: the base moved 512 -> 640 (+128 on every config).  The 2-GPU MTP measurement
// (`Qwen3.8-Flash-Next` IQ4_NL, `-ncmoe 48`, 131k ctx, 73k-token prefill) left the cards at **148 MiB free
// in the decode steady state** at 768 -- the decode-phase graph captures' pool temporaries are outside the
// slab by design and cached for the run, and the reduce temp takes its 400 MiB out of the same cushion.
// The old table below still measures correctly; every value is the OLD default's excess.  With 896 the same
// run settles at ~276 MiB (measured).  Keep raising the base rather than adding a per-device term: the
// decode pool high-water is a per-DEVICE cost, not a per-extra-GPU one (the per-GPU term is for the
// multi-GPU peer/reduce transients, which is where the 90 MiB/extra-device figure came from).
//
// The headroom is the STEADY-STATE FREE VRAM kept outside the slab: the cushion every allocation that cannot
// live in the slab draws on.  Since the transient work it is (measured) only `T` = the hipBLASLt/Tensile
// workspace (104 MiB, library-owned), the Q8_1 arena, and the transients that are not slab-served -- every
// other prefill transient now lives in the slab (H2D ring, FA staging, QSA3/GDN scratch, the calibration
// probe, the workspace pool's large temporaries) and the two per-graph caches are released at the graph end
// (wip/slab-transient-absorption §10.6-§10.8).  It is NOT slack to be maximised: it is permanently withheld
// from the arena, and the arena is where the expert cache lives (~1 pt of hit rate per GiB moved).
//
// T IS PER DEVICE (each card runs its own pools, Q8_1 arena and rocBLAS workspace), which is why the default
// scales with the device count instead of being flat.  Measured 2026-10-17 (derived draft reserve,
// `GGML_CUDA_SLAB_STATS=1`; "excess" = free VRAM outside the slab at the worst arm/drop of the run):
//
//   headroom | field GSQ seesaw (-ub 4096, 1 GPU) | wide IQ4_NL (-ub 6144) | 2-GPU tensor | 2-GPU layer
//   ---------+-------------------------------------+-----------------------+---------------+-------------
//       512  | floor 214.5 MiB                     | drop 471 MiB          | -             | -
//       600  | floor 346.5 MiB                     | -                     | -             | 209.5 MiB/dev
//       640  | floor 346.5 MiB  (pre-r206 1-GPU)   | ~559 (T=41)           | -             | -
//       768  | -                                   | -                     | -             | 401.5 MiB/dev (pre-r206 2-GPU)
//      1024  | floor 714.5 MiB                     | drop 983 MiB          | 1552.5 /dev   | 657.5 MiB/dev
//      2048  | -                                   | -                     | 2576.5 /dev   | 1681.5 MiB/dev
//
// So T ~= 300 MiB per device plus ~90 per extra device, and the shipped default leaves ~350-400 MiB of excess
// on every measured config (the target was ~300).  A FLAT 600 was measured and REJECTED: the 2-GPU
// `-sm layer` case drops to 209.5 MiB there, because T there is ~390, not ~300 -- that is the whole reason the
// default scales with the device count.  (512 flat is 214.5 on the 1-GPU field seesaw: also under target.)
//
// The effective quantum is the slab CHUNK (64 MiB): the reserve is `headroom + aux` mapped in chunk units, so
// values inside one chunk of each other measure identically (600 and 640 are the same on 1 GPU).
//
// A thin headroom can fail SILENTLY rather than loudly (see the 2048 table in
// `archive/work/fit-slab-accounting/README.md` §2.2: `!!!!!!!!`, 475 t/s, and the older `hipModuleLoad failed`
// abort at `-ub 4096 -c 163860`), which is why the cushion is kept at ~1.2x T per device rather than at the
// measured value.
//
// `-sm layer` with a partially host-resident MoE on more than one device raises this further
// (`ggml_cuda_slab_headroom_at_least_mib(6144)` from `alloc_all_locked`, the r36 255k needle floor) -- that
// floor only ever RAISES the value and only when the env is unset, so a lower default cannot weaken it.  A
// FULLY RESIDENT model (no `-ncmoe`) has no slab and no arena at all, so nothing is sized there.
//
// `GGML_CUDA_SLAB_HEADROOM_MIB` sets the value VERBATIM (no per-GPU addition), like every other explicit
// override; the per-GPU scaling applies only to the default.  The value is the steady-state free VRAM kept
// outside the slab after `ggml_cuda_slab_extend` reclaims the reserve.
#define GGML_CUDA_SLAB_HEADROOM_MIB_DEFAULT 1408  // base; the default is 1408 + 128 x n_gpu
#define GGML_CUDA_SLAB_HEADROOM_MIB_PER_GPU 128   // per device, so 1->1536, 2->1664, 3->1792 MiB

static size_t g_slab_headroom_min_mib = 0;
void ggml_cuda_slab_headroom_at_least_mib(size_t mib) {
    g_slab_headroom_min_mib = mib;
}
size_t ggml_cuda_slab_headroom_bytes() {
    static size_t mib = SIZE_MAX;
    static bool   env_set = false;
    if (mib == SIZE_MAX) {
        const char * env = getenv("GGML_CUDA_SLAB_HEADROOM_MIB");
        env_set = env != NULL;
        mib = env_set ? (size_t) atoll(env) : GGML_CUDA_SLAB_HEADROOM_MIB_DEFAULT;
    }
    // The outside transients are PER DEVICE, so the default grows with the number of cards (`1408 + 128 x n`,
    // i.e. 1536 / 1664 / 1792 MiB for 1 / 2 / 3 GPUs); an explicit `GGML_CUDA_SLAB_HEADROOM_MIB` is taken
    // verbatim (an operator asks for a total, not a per-card value).
    size_t eff = mib;
    if (!env_set) {
        // `1408 + 128 x n_devices`: 1 GPU -> 1536, 2 -> 1664, 3 -> 1792 MiB.
        const int n_phys = std::max(1, ggml_cuda_info().physical_device_count);
        eff += (size_t) n_phys * GGML_CUDA_SLAB_HEADROOM_MIB_PER_GPU;
    }
    if (!env_set && g_slab_headroom_min_mib > eff) {
        eff = g_slab_headroom_min_mib;
    }
    return eff * 1024 * 1024;
}

// Public MiB form, for the cache's own fallback message.
size_t ggml_cuda_slab_min_arena_mib() {
    return ggml_cuda_slab_min_arena_bytes() / (1024 * 1024);
}

static size_t ggml_cuda_slab_up(size_t x, size_t a) {
    return a * ((x + a - 1) / a);
}

// wip/moe-verify-fusions: the arena's VA ceiling and usable top when a narrow-2 region is pinned at the
// top of the reserved VA.  Before narrow-2 exists the ceiling is the whole reserved VA (`size`); after, it
// stops at `narrow2_off` so neither `slab_extend` nor `arena_alloc` can touch the pinned region.  The
// usable top is the mapped extent, clamped to the ceiling -- and the clamp is LOAD-BEARING, not defensive:
// a narrow-2 region wider than the unmapped spare straddles `mapped` (`narrow2_off < mapped`) and its
// commit then maps the VA above `mapped` as well, so `mapped` ends up ABOVE `narrow2_off` (TODO #143).
static size_t ggml_cuda_slab_arena_limit(const ggml_cuda_slab & s) {
    return s.narrow2_floor > 0 ? s.narrow2_off : s.size;
}
static size_t ggml_cuda_slab_arena_top(const ggml_cuda_slab & s) {
    const size_t lim = ggml_cuda_slab_arena_limit(s);
    return s.mapped < lim ? s.mapped : lim;
}

// The arena's allocation unit: fine (the VMM granularity).  The slab is ONE mapping, so this is pure
// bookkeeping -- the sub-slab ranges are not separately mapped -- which is why it can be much finer than
// the boundary's chunk without any extra HIP work.
static size_t ggml_cuda_slab_unit_bytes(int device) {
    const size_t g = ggml_cuda_info().devices[device].vmm_granularity;
    return g != 0 ? g : (2u * 1024 * 1024);
}

size_t ggml_cuda_slab_arena_unit(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    return s.inited ? s.unit : ggml_cuda_slab_unit_bytes(device);
}

#if defined(GGML_USE_HIP)
// The env kill switch, read once.  Nonzero = the user wants the movable-boundary slab.
static int ggml_cuda_slab_env() {
    static int enabled = -1;
    if (enabled < 0) {
        // DEFAULT ON (RDNA/ROCm scope): the movable-boundary slab is what keeps a wide prefill and a large
        // expert-cache arena able to coexist, and without it a later wide prefill on a server aborts
        // (`cudaMalloc failed` -> assert) -- see WORKLOG / the OPEN 2 handover.  It costs a few percent of
        // decode because the arena region is smaller than the double-booked one the plain path gets away
        // with, so it is a kill switch, not an opt-in: GGML_CUDA_SLAB=0 restores the plain allocation path
        // (and the abort).  The slab declines per device where VMM is unavailable, and falls back cleanly.
        const char * env = getenv("GGML_CUDA_SLAB");
#if defined(_WIN32) && defined(GGML_USE_HIP)
        // On Windows WDDM/HIP (amdhip64_7.dll), mapping a VMM slab of size S consumes 2x S of Windows
        // system commit charge (1x in hipMemCreate + 1x in hipMemMap) AND 1x S of physical host RAM
        // (until hipMemAddressFree), whereas plain hipMalloc consumes 1x commit and 0 physical host RAM.
        // Keep default OFF on Windows WDDM so the expert cache does not compete with host-resident experts
        // for desktop RAM; GGML_CUDA_SLAB=1 opts in cleanly with a WDDM commit/RAM-aware per-device cap.
        enabled = env != NULL ? atoi(env) : 0;
        if (env == NULL) {
            GGML_LOG_INFO("%s: Windows WDDM/HIP: movable-boundary VMM slab default OFF "
                          "(WDDM hipMemMap consumes 1x host RAM + 2x commit; GGML_CUDA_SLAB=1 overrides)\n",
                          __func__);
        }
#else
        enabled = env != NULL ? atoi(env) : 1;
#endif
    }
    return enabled;
}
#endif

bool ggml_cuda_slab_enabled() {
#if defined(GGML_USE_HIP)
    // Armed only for host-resident-expert models (see `g_slab_armed`): a dense model has no arena, so the
    // slab would just withhold the free VRAM the model/KV/workspaces need.
    return ggml_cuda_slab_env() != 0 && g_slab_armed;
#else
    return false;   // RDNA/ROCm-scoped
#endif
}

// The env kill switch alone (ignoring `g_slab_armed`): "the user asked for the slab".  Needed because
// `ggml_cuda_slab_enabled()` is false until the MoE preflight arms it, so the not-armed diagnostic cannot
// use it to tell "configured off" from "configured on but never armed" (issue #136, item B).
bool ggml_cuda_slab_configured() {
#if defined(GGML_USE_HIP)
    return ggml_cuda_slab_env() != 0;
#else
    return false;
#endif
}

// Is the slab live on THIS device?  (The gate can be on while a device failed to create one.)
bool ggml_cuda_slab_active(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    return g_slabs[device].inited;
}

// Total mapped VMM slab bytes on all devices OTHER than `exclude_device`.
// Used on Windows WDDM/HIP where each GPU's hipMemMap bills host shared/non-local memory,
// while ggml_hip_win_shared_mem_budget() only queries the current adapter's resident usage.
size_t ggml_cuda_slab_mapped_bytes_other(int exclude_device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    size_t total = 0;
    const int n_dev = ggml_backend_cuda_get_device_count();
    for (int d = 0; d < n_dev && d < GGML_CUDA_MAX_DEVICES; ++d) {
        if (d != exclude_device && g_slabs[d].inited) {
            total += g_slabs[d].mapped;
        }
    }
    return total;
}

// RDNA2 (gfx103x) direct cross-device copies are not safe on every topology: on the issue #563 two-card box
// a raw `cudaMemcpyPeerAsync` between the two RDNA2 slabs wedged the SDMA engine during the first warmup
// forward (`ring sdma3 timeout`, then SMU no-response), while a NO_PEER_COPY build completed the same warmup
// through the host bounce.  A granted VMM mapping is therefore not proof that a peer DMA can complete on
// RDNA2, and a pair the runtime answers has no bidirectional P2P cannot take one on any arch.  This predicate
// decides a cross-device copy that touches slab/VMM memory: true stages it through pinned host memory.
// Same-device and invalid ordinals are left to the caller's existing grant logic (the VMM selftest probes an
// ungranted ordinal and expects that answer).
static bool ggml_cuda_peer_copy_must_stage(int src_physical, int dst_physical) {
    if (src_physical == dst_physical) {
        return false;
    }
    const ggml_cuda_device_info & info = ggml_cuda_info();
    const bool valid_src = src_physical >= 0 && src_physical < GGML_CUDA_MAX_DEVICES &&
                           info.physical_to_device[src_physical] >= 0;
    const bool valid_dst = dst_physical >= 0 && dst_physical < GGML_CUDA_MAX_DEVICES &&
                           info.physical_to_device[dst_physical] >= 0;
    if (!valid_src || !valid_dst) {
        return false;
    }
    const int cc_src = info.devices[info.physical_to_device[src_physical]].cc;
    const int cc_dst = info.devices[info.physical_to_device[dst_physical]].cc;
    if (GGML_CUDA_CC_IS_RDNA2(cc_src) || GGML_CUDA_CC_IS_RDNA2(cc_dst)) {
        return true;
    }
    static std::once_flag   p2p_once;
    static bool             can_p2p[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(p2p_once, [] {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        if (n > GGML_CUDA_MAX_DEVICES) {
            n = GGML_CUDA_MAX_DEVICES;
        }
        for (int a = 0; a < n; ++a) {
            for (int b = 0; b < n; ++b) {
                if (a == b) {
                    continue;
                }
                int ok = 0;
                if (cudaDeviceCanAccessPeer(&ok, a, b) == cudaSuccess) {
                    can_p2p[a][b] = ok != 0;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
    });
    return !(can_p2p[src_physical][dst_physical] && can_p2p[dst_physical][src_physical]);
}

// May a raw cross-device peer copy run between `(src, src_physical)` and `(dst, dst_physical)` for `nbytes`?
// A peer copy touching ANY slab range the driver's grants do not cover FAULTS the GPU (or access-violates
// inside HIP) instead of returning an error, because the grant is best effort: three ~29 GiB slabs leave the
// peers no free VRAM to build it, and Windows WDDM grants the OWNER access only.  Both endpoints are checked
// against every live slab, and when either lies in one the query requires BOTH the process-wide grant
// intersection (a copy fails while ANY live slab's grants are incomplete -- even between two fully granted
// devices) AND both physical copy endpoints: asymmetric configs (one GPU holds an owner-only slab, its peer
// fell back to plain `cudaMalloc`) are otherwise approved by a `pending` set that holds only the slabbed
// device's bit.  Neither endpoint in a slab: plain memory peer copies stage inside the driver, so `true`.
// false => stage the copy through pinned host memory.
bool ggml_cuda_slab_peer_copy_ok(const void * dst, int dst_physical, const void * src, int src_physical, size_t nbytes) {
    if (nbytes == 0 || (dst == nullptr && src == nullptr)) {
        return true;
    }
    if (ggml_cuda_peer_copy_must_stage(src_physical, dst_physical)) {
        static std::set<std::pair<int, int>> staged_warned;
        if (staged_warned.insert({ src_physical, dst_physical }).second) {
            GGML_LOG_INFO("%s: peer copy %d -> %d stages through host memory (RDNA2 or no bidirectional P2P "
                          "on this pair)\n", __func__, src_physical, dst_physical);
        }
        return false;
    }
    std::unique_lock<std::mutex> lock(g_slab_mutex);
    int      n_live  = 0;
    uint32_t pending = 0;                         // physical ordinals that have a live slab (matches s.peer_mask)
    uint32_t common  = ~0u;                       // INTERSECT of every live slab's grant mask
    bool     in_slab = false;
    const uintptr_t d_lo = (uintptr_t) dst;
    const uintptr_t d_hi = d_lo + nbytes - 1;
    const uintptr_t src_lo = (uintptr_t) src;
    const uintptr_t src_hi = src_lo + nbytes - 1;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        const ggml_cuda_slab & s = g_slabs[d];
        if (!s.inited || s.base == 0 || s.mapped == 0) {
            continue;
        }
        n_live++;
        const int phys = ggml_cuda_get_physical_device(d);
        if (phys >= 0 && phys < 32) {
            pending |= 1u << (uint32_t) phys;
        }
        common &= s.peer_mask;
        const uintptr_t s_lo = (uintptr_t) s.base;
        const uintptr_t s_hi = s_lo + s.mapped - 1;
        if ((dst != nullptr && d_hi >= s_lo && d_lo <= s_hi) ||
            (src != nullptr && src_hi >= s_lo && src_lo <= s_hi)) {
            in_slab = true;
        }
    }
    if (n_live == 0 || !in_slab) {
        // Neither endpoint sits inside a live slab: plain `cudaMalloc` peer copies stage inside the driver,
        // unless an endpoint lies inside a live VMM region (e.g. `--kv-window`) whose grants are incomplete.
        lock.unlock();
        return ggml_cuda_vmm_region_peer_copy_ok(dst, dst_physical, src, src_physical, nbytes);
    }
    // An endpoint IS in a slab, so its peer-access grants decide it -- both PROCESS-WIDE (measured on three
    // ~28 GiB slabs with masks {0,1,2} / {0,1} / {0}, a peer copy between 0 -> 1 still fails `invalid argument`
    // while a third slab's grants are incomplete) AND for BOTH physical endpoints of this copy: when only one
    // GPU has an owner-only slab and its peer fell back to plain `cudaMalloc` (e.g. Windows WDDM commit cap),
    // `pending` alone holds only the slabbed device's bit and would falsely approve the ungranted peer.
    // A wrong "yes" faults the GPU or access-violates in HIP (uncatchable, process-killing).
    uint32_t need = pending;
    if (src_physical >= 0 && src_physical < 32) {
        need |= 1u << (uint32_t) src_physical;
    }
    if (dst_physical >= 0 && dst_physical < 32) {
        need |= 1u << (uint32_t) dst_physical;
    }
    if ((common & need) != need) {
        // The answer is "stage" -- a pinned-host round trip that is otherwise INVISIBLE: a wrong "no" only
        // costs bandwidth, so no text hash and no census can see this decision.  Name it once per
        // (src, dst) physical pair at -lv 4 (DIAGNOSTIC.md section 1.3), which is what makes the guard
        // non-vacuous on a box whose grants are refused (measured: three ~27 GiB slabs refuse 3 of the 6
        // ordered grants, and every cross-device copy then stages).
        static std::set<std::pair<int, int>> staged_warned;
        if (staged_warned.insert({ src_physical, dst_physical }).second) {
            GGML_LOG_INFO("%s: peer copy %d -> %d touches slab memory whose grants do not cover both ends "
                          "(granted 0x%x, needed 0x%x); staging it through host memory\n",
                          __func__, src_physical, dst_physical, common, need);
        }
        return false;
    }
    lock.unlock();
    return ggml_cuda_vmm_region_peer_copy_ok(dst, dst_physical, src, src_physical, nbytes);
}

// The slab declined because `work estimate + cache floor` does not fit on this device (see
// `ggml_cuda_slab_min_arena_bytes`).  The expert cache must then stream from the host rather than build an
// arena that a wide prefill would have to evict wholesale.
bool ggml_cuda_slab_cache_unusable(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    return g_slabs[device].cache_unusable;
}

// The slab could not be CREATED because the reserve + two chunks (or the work buffer after the reserve)
// did not fit -- a memory shortfall, not a capability/configuration refusal.  An AUTO-budget run may then
// fall back to the plain no-slab arena instead of disabling the cache; `cache_unusable` (work + minimum
// arena does not fit) stays the #136 streaming case.
bool ggml_cuda_slab_fit_failed(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    return g_slabs[device].fit_failed;
}

// Issue #136 (item F): the slab was armed for a host-expert model but could not be created on this device.
bool ggml_cuda_slab_declined(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    return g_slabs[device].declined;
}

const char * ggml_cuda_slab_decline_reason(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    return g_slabs[device].decline_reason;
}

// r440 (issue #440): how much VA `ggml_cuda_slab_extend` could still map -- the reserve the model turned out not to
// need.  `ggml_cuda_slab_extend` computes the gain from the free VRAM, so this is the bound (`size - mapped`,
// capped by the arena limit); a caller that only wants to know whether anything is being withheld reads this.
size_t ggml_cuda_slab_reclaimable(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited || s.mapped == 0) {
        return 0;
    }
    const size_t lim = ggml_cuda_slab_arena_limit(s);
    if (s.mapped >= lim) {
        return 0;
    }
    return lim - s.mapped;
}

size_t ggml_cuda_slab_chunk_size(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    return s.inited ? s.chunk : ggml_cuda_slab_chunk_bytes();
}

void * ggml_cuda_slab_work_base(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    return s.inited ? (void *) s.base : nullptr;
}

size_t ggml_cuda_slab_work_size(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    return s.inited ? s.boundary : 0;
}

// The arena region's total size on this device -- what the expert cache may size itself against (the
// slab, not the free VRAM, owns it).  Free runs may be smaller than this total; it is the CAP.
// `mapped`, not `size`: the VA reserved above `mapped` has no physical behind it (yet).
size_t ggml_cuda_slab_arena_total(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited) {
        return 0;
    }
    // wip/moe-verify-fusions: the arena is [boundary, arena_top) -- never past a pinned narrow-2 region.
    // wip/slab-ring-region: the cache's real allocations are bounded by `arena_free`, so this is the CAP
    // it sizes its budget against and it must reflect what is allocatable NOW (an inflated cap here makes
    // `alloc_table_locked` fail and self-disable).
    const size_t top = ggml_cuda_slab_arena_top(s);
    const size_t total = top > s.boundary ? top - s.boundary : 0;
    return total;
}

size_t ggml_cuda_slab_arena_free_above(int device, size_t min_offset) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited) {
        return 0;
    }
    const size_t top  = ggml_cuda_slab_arena_top(s);
    const size_t lo_f = min_offset > s.boundary ? min_offset : s.boundary;
    if (top <= lo_f) {
        return 0;
    }
    size_t total = 0;
    for (const auto & kv : s.arena_free) {
        const size_t a = kv.first;
        const size_t b = kv.first + kv.second;
        const size_t lo = a > lo_f ? a : lo_f;
        const size_t hi = b < top ? b : top;
        if (hi > lo) {
            total += hi - lo;
        }
    }
    return total;
}

// GROW the slab into the VA it reserved at creation but left unmapped, down to `headroom` of free VRAM.
//
// The reserve had to be a guess (the slab is born before the weights exist); once they ARE resident this
// measures what is actually free and maps it, so the arena gets the VRAM the model turned out not to need
// instead of it sitting idle (measured: ~1.9 GiB/card idle with an 8 GiB reserve).  Called once, from the
// cache's sizing; harmless to call again (it is a no-op when there is no room or nothing to map).
//
// This is the design's second (and last) HIP touch: the extension maps a NEW range above everything in
// use, so it moves no address -- the work region and every arena table keep theirs -- and nothing needs
// unmapping, which is what ROCm cannot do at sub-range granularity.
bool ggml_cuda_slab_extend(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited) {
        return false;
    }
    const size_t headroom = ggml_cuda_slab_headroom_bytes();
    if (headroom == 0) {
        return false;
    }
    ggml_cuda_set_device(device);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (free_b <= headroom + s.chunk) {
        return false;
    }
    // `free_b` is what is free OUTSIDE the slab, so the gain is a DELTA: map that much MORE VA, bounded by
    // what the creation reservation left spare.  (Treating it as a total extent would compare a few GiB of
    // free VRAM against a 20+ GiB `mapped` and never fire.)
    size_t add = (free_b - headroom) / s.chunk * s.chunk;
    // wip/moe-verify-fusions: never map into a pinned narrow-2 region -- the VA left for the arena.
    const size_t lim = ggml_cuda_slab_arena_limit(s);
    if (s.mapped >= lim) {
        return false;                                    // no VA left below narrow-2 (or the full reserved VA)
    }
    const size_t room = lim - s.mapped;                  // VA left unmapped by the creation reservation
    if (add > room) {
        add = room;
    }
    if (add < s.chunk) {
        return false;                                    // less than a chunk to gain: not worth a mapping
    }
    uint32_t granted = 0;
    if (!ggml_cuda_vmm_map_phys(device, (CUdeviceptr) ((uintptr_t) s.base + s.mapped), add, &granted)) {
        GGML_LOG_WARN("%s: device %d: could not map a further %.2f GiB into the slab; the arena stays at "
                      "%.2f GiB (raise GGML_CUDA_SLAB_HEADROOM_MIB if this repeats)\n",
                      __func__, device, (double) add / (1ull << 30),
                      (double) (s.mapped - s.boundary) / (1ull << 30));
        return false;
    }
    // A peer granted the first range is not automatically granted this one: keep a bit only when BOTH
    // ranges were granted, so the query can never over-report (a wrong "yes" is a GPU fault, a wrong "no"
    // only costs a staged copy).
    s.peer_mask &= granted;
    // Hand the new range to the arena (coalescing with the run below it if there is one; the arena fills
    // top-down, so normally the top of the region IS the free run).
    const size_t lo = s.mapped;
    const size_t hi = s.mapped + add;
    s.mapped = hi;
    auto next = s.arena_free.lower_bound(lo);
    size_t new_lo = lo, new_hi = hi;
    if (next != s.arena_free.end() && next->first == new_hi) {
        new_hi = next->first + next->second;
        s.arena_free.erase(next);
    }
    if (s.arena_free.find(new_lo) != s.arena_free.end()) {   // not expected, but never clobber an entry
        new_lo = lo;
        new_hi = hi;
    }
    s.arena_free[new_lo] = new_hi - new_lo;
    GGML_LOG_WARN("%s: device %d: slab grew by %.2f GiB into the reserve the model did not need "
                  "(now %.2f GiB: work %.2f GiB + arena %.2f GiB; %.2f GiB left free AFTER this mapping, "
                  "which is GGML_CUDA_SLAB_HEADROOM_MIB -- not extra headroom)\n",
                  __func__, device, (double) add / (1ull << 30), (double) s.mapped / (1ull << 30),
                  (double) s.boundary / (1ull << 30), (double) (s.mapped - s.boundary) / (1ull << 30),
                  (double) (free_b - add) / (1ull << 30));
    return true;
}

// Extend every device's slab (see above).  Called by the expert cache before it sizes itself, which is the
// first moment the weights / KV / draft are all resident.
void ggml_cuda_slab_extend_all() {
    if (!ggml_cuda_slab_enabled()) {
        return;
    }
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        ggml_cuda_slab_extend(d);
    }
}

// r440 (issue #440): print the WHOLE fit arithmetic, not the reserve term alone.  The reporter of issue #440 swept
// `-ncmoe` values for hours because the failure read as "not enough VRAM for this -ncmoe" while the binding term was
// another FEATURE's reserve (the MTP draft's 3584 MiB), and the message named only `GGML_CUDA_SLAB_RESERVE_MIB` --
// the shape of the ladder, not the terms in it.  These lines name every term with its size and every knob with the
// value that would have fit; the `MIN_ARENA_MIB` number is computed, not suggested.  Caller holds the mutex.
//
// `avail` is what the slab may claim; `w`/`min_arena`/`stage` are what it requires (0 when the failure is earlier
// than that term: the slab cannot be created at all, or the work estimate does not fit).
static void ggml_cuda_slab_report_fit(int device, size_t free_b, size_t total_b, size_t avail,
                                      size_t w, size_t min_arena, size_t stage) {
    const size_t headroom    = ggml_cuda_slab_headroom_bytes();
    const size_t aux         = g_slab_aux_reserve_bytes;
    const size_t reserve_mib = ggml_cuda_slab_reserve_mib(total_b);
    const size_t reserve     = ggml_cuda_slab_reserve_bytes(total_b);
    const bool   env_reserve = getenv("GGML_CUDA_SLAB_RESERVE_MIB") != nullptr;
    const double MiB         = 1048576.0;
    GGML_LOG_ERROR("%s: device %d: the movable-boundary slab cannot serve the MoE expert cache here.  FREE %.0f of "
                   "%.0f MiB, less the reserve %zu MiB (headroom %.0f%s + draft/aux %.0f%s) leaves %s%.0f MiB.\n",
                   __func__, device, (double) free_b / MiB, (double) total_b / MiB, reserve_mib,
                   (double) headroom / MiB, env_reserve ? " from GGML_CUDA_SLAB_RESERVE_MIB" : "",
                   (double) aux / MiB,
                   aux > 0 ? ", the speculative context's reserve: see the `draft reserve` line above" : "",
                   free_b > reserve ? "" : "NOTHING (the reserve alone exceeds the free VRAM): ",
                   free_b > reserve ? (double) (free_b - reserve) / MiB : (double) 0);
    if (w > 0) {
        const size_t need = w + min_arena + stage;
        if (stage > 0) {
            GGML_LOG_ERROR("%s: device %d: it needs work %.0f + arena floor %.0f + transport %.0f = %.0f MiB: "
                           "SHORT by %.0f MiB.\n", __func__, device, (double) w / MiB, (double) min_arena / MiB,
                           (double) stage / MiB, (double) need / MiB,
                           (double) (need > avail ? need - avail : 0) / MiB);
        } else if (min_arena > 0) {
            GGML_LOG_ERROR("%s: device %d: it needs work %.0f + arena floor %.0f = %.0f MiB: SHORT by %.0f MiB.\n",
                           __func__, device, (double) w / MiB, (double) min_arena / MiB, (double) need / MiB,
                           (double) (need > avail ? need - avail : 0) / MiB);
        } else {
            GGML_LOG_ERROR("%s: device %d: it needs the work buffer, %.0f MiB: SHORT by %.0f MiB.\n",
                           __func__, device, (double) w / MiB,
                           (double) (need > avail ? need - avail : 0) / MiB);
        }
    } else {
        GGML_LOG_ERROR("%s: device %d: a mapping needs the reserve plus two %.0f MiB chunks just to EXIST.\n",
                       __func__, device, (double) ggml_cuda_slab_chunk_bytes() / MiB);
    }
    // The knobs.  The work estimate and the chunk geometry follow the layout and are not knobable here.  The FLOOR
    // is the one term an operator can spend down, so it is always named: `MOE_EXPERT_CACHE_MIB` is what a requested
    // arena turns into a floor, and `GGML_CUDA_SLAB_MIN_ARENA_MIB` is the floor itself -- with the value that would
    // have fitted, and a warning when that is below the shipped default (a small arena measured slower than
    // streaming on some shapes, so it is a measure-it-yourself trade).
    const size_t fit_floor = avail > w ? (avail - w) / MiB : 0;
    char floor_hint[384] = "";
    if (w > 0) {
        if (fit_floor == 0) {
            snprintf(floor_hint, sizeof(floor_hint),
                     "the arena floor is NOT the binding term (the %.0f MiB work buffer alone does not fit): ",
                     (double) w / MiB);
        } else {
            snprintf(floor_hint, sizeof(floor_hint), "the arena floor: MOE_EXPERT_CACHE_MIB / "
                     "GGML_CUDA_SLAB_MIN_ARENA_MIB=%zu%s; ", fit_floor,
                     fit_floor < min_arena / MiB
                         ? " (BELOW the shipped floor, which exists because a small arena measured slower than "
                           "streaming: check the plain path before taking it)"
                         : "");
        }
    }
    GGML_LOG_ERROR("%s: device %d: knobs -- %sthe draft reserve: --spec-draft-kv-window <cells> shrinks a "
                   "derived one and MOE_EXPERT_CACHE_AUX_RESERVE_MIB overrides it; the headroom/whole reserve: "
                   "GGML_CUDA_SLAB_HEADROOM_MIB / GGML_CUDA_SLAB_RESERVE_MIB=<MiB>; the model's own footprint: "
                   "-ncmoe N hosts more trunk layers and frees device VRAM.  Without the slab the experts STREAM "
                   "from the host (the stock -ncmoe path) and decode loses the cache.\n",
                   __func__, device, floor_hint);
}

// Reserve + map the whole slab ONCE.  `work_min` sets the initial boundary (the first work need).
static bool ggml_cuda_slab_init_locked(int device, ggml_cuda_slab & s, size_t work_min) {
    // VMM capability first: on a device that does not report it the driver API calls below are not
    // merely useless, they abort (CU_CHECK), so the slab must decline before touching them.  This is
    // what lets the slab be offered by default without endangering other devices/backends.
    if (!ggml_cuda_info().devices[device].vmm) {
        s.declined       = true;
        s.decline_reason = "the device does not report VMM (virtual memory management) support";
        return false;
    }
    s.device = device;
    s.chunk  = ggml_cuda_slab_chunk_bytes();
    s.unit   = ggml_cuda_slab_unit_bytes(device);
    if (s.chunk == 0 || s.unit == 0 || s.chunk % s.unit != 0) {
        s.declined       = true;
        s.decline_reason = "the slab chunk/unit geometry is invalid";
        return false;
    }
    // `cuMemAddressReserve` requires a power-of-two alignment; a hand-set chunk that is not one would
    // otherwise fail after the fact, so decline now and let the plain path serve the buffer.
    if ((s.chunk & (s.chunk - 1)) != 0) {
        s.declined       = true;
        s.decline_reason = "GGML_CUDA_SLAB_CHUNK_MIB is not a power of two";
        return false;
    }
    ggml_cuda_set_device(device);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        s.declined       = true;
        s.decline_reason = "cudaMemGetInfo failed";
        return false;
    }
    const size_t reserve = ggml_cuda_slab_reserve_bytes(total_b);
    if (free_b <= reserve + 2 * s.chunk) {
        // r440: nothing at all fits, so there is no `avail` to compare against -- report the terms and their knobs
        // rather than the reason string alone (see `ggml_cuda_slab_report_fit`).
        ggml_cuda_slab_report_fit(device, free_b, total_b, /*avail*/ 0, /*w*/ 0, /*min_arena*/ 0, /*stage*/ 0);
        s.declined       = true;
        s.fit_failed     = true;
        s.decline_reason = "there is not enough free VRAM for the slab reserve plus two chunks";
        return false;
    }
    size_t want = (free_b - reserve) / s.chunk * s.chunk;   // (W + A), chunk-aligned
    size_t wddm_cap = SIZE_MAX;
#if defined(_WIN32) && defined(GGML_USE_HIP)
    // Measured on Windows WDDM/HIP (amdhip64_7.dll): hipMemCreate(S) consumes 1x S of system commit charge
    // and hipMemMap(S) consumes another 1x S of commit charge PLUS 1x S of physical host RAM (held until
    // hipMemAddressFree).  Without capping per GPU, device 0 greedily maps ~28 GiB (consuming ~56 GiB commit
    // and ~28 GiB host RAM), starving device 1's hipMemCreate (hipErrorOutOfMemory) on a 2-GPU 64 GiB host.
    // Divide available commit/2 and physical RAM (minus a 4 GiB OS/runtime safety margin) across all devices
    // that have not yet initialized or declined a slab.
    {
        MEMORYSTATUSEX ms = {};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            const int n_dev = ggml_backend_cuda_get_device_count();
            int n_rem = 0;
            for (int d = 0; d < n_dev && d < GGML_CUDA_MAX_DEVICES; ++d) {
                if (!g_slabs[d].inited && !g_slabs[d].declined) {
                    ++n_rem;
                }
            }
            if (n_rem < 1) {
                n_rem = 1;
            }
            size_t mapped_so_far = 0;
            for (int d = 0; d < n_dev && d < GGML_CUDA_MAX_DEVICES; ++d) {
                if (g_slabs[d].inited) {
                    mapped_so_far += g_slabs[d].mapped;
                }
            }
            // WDDM non-local/shared GPU memory cliff is ~50% of TotalPhys across ALL GPUs + pinned host pool
            // combined (and each hipMemMap byte bills 1x non-local + 1x phys RAM + 2x Windows commit charge).
            // Cap total mapped slabs across all GPUs to 35% of TotalPhys (70% of the 50% WDDM shared cliff,
            // leaving room for the pinned host pool and OS) as well as available commit/2 and phys RAM.
            const size_t margin = 4ull * 1024 * 1024 * 1024;
            const size_t avail_commit = (size_t) ms.ullAvailPageFile;
            const size_t avail_phys   = (size_t) ms.ullAvailPhys;
            const size_t shm_budget   = (size_t) ((ms.ullTotalPhys * 35ull) / 100ull);
            const size_t shm_rem      = shm_budget > mapped_so_far ? (shm_budget - mapped_so_far) : 0;
            const size_t shm_cap      = shm_rem / (size_t) n_rem;
            const size_t commit_cap   = avail_commit > margin ? (avail_commit - margin) / (2u * (size_t) n_rem) : 0;
            const size_t phys_cap     = avail_phys   > margin ? (avail_phys   - margin) / (size_t) n_rem : 0;
            wddm_cap = std::min(shm_cap, std::min(commit_cap, phys_cap)) / s.chunk * s.chunk;
            if (wddm_cap < want) {
                GGML_LOG_INFO("%s: device %d: capping WDDM VMM slab %.2f -> %.2f GiB "
                              "(avail phys %.2f GiB, avail commit %.2f GiB, %d device(s) remaining; "
                              "hipMemMap uses 1x phys + 2x commit)\n",
                              __func__, device, (double) want / (1ull << 30), (double) wddm_cap / (1ull << 30),
                              (double) avail_phys / (1ull << 30), (double) avail_commit / (1ull << 30), n_rem);
                want = wddm_cap;
            }
        }
    }
#endif
    const size_t w    = ggml_cuda_slab_up(work_min, s.chunk);
    if (w == 0 || w + s.chunk > want) {
        ggml_cuda_slab_report_fit(device, free_b, total_b, want, w, /*min_arena*/ 0, /*stage*/ 0);
        s.declined       = true;
        s.fit_failed     = true;
        s.decline_reason = "the estimated work buffer does not fit after the reserve";
        return false;
    }
    // HARD MINIMUM (see `ggml_cuda_slab_min_arena_bytes`): the work estimate plus a usable cache floor.
    // Report it and decline the slab -- `cache_unusable` then makes the expert cache stream from the host
    // instead of building an arena that a wide prefill would have to evict wholesale (the r21 abort).
    // wip/flash-next-prefill: the stage region sits ABOVE the narrow floor and its size only needs to be
    // reserved against the arena budget (it is work space while the wide view is reserved).
    size_t stage = g_slab_stage_region_bytes;
    if (stage > 0) {
        stage = ggml_cuda_slab_up(stage, s.chunk);
        if (stage + s.chunk > want) {
            stage = 0;   // no room for a meaningful region: leave the staging path a cudaMalloc slot
        }
    }
    size_t min_arena = ggml_cuda_slab_min_arena_bytes();
    // issue #640: an explicit small cache budget needs room for the wide prefill's work growth above the
    // narrow floor as well, or the slab would create and then immediately evict most of the cache on the
    // first wide pass (measured on a tight 5 GiB-free card: a 576 MiB budget shrank to 199 MiB after the
    // wide reserve).  Require 2x the budget of mapped arena space; if it cannot fit, decline so the
    // explicit-small-budget path falls back to the plain no-slab arena with the full budget.  An explicit
    // GGML_CUDA_SLAB_MIN_ARENA_MIB override is respected verbatim.
    if (getenv("GGML_CUDA_SLAB_MIN_ARENA_MIB") == nullptr) {
        const size_t explicit_mib = ggml_cuda_slab_explicit_cache_mib();
        if (explicit_mib > 0 && explicit_mib <= 2048) {
            const size_t want_min = 2 * explicit_mib * 1024 * 1024;
            if (want_min > min_arena) {
                min_arena = want_min;
            }
        }
    }
    // r440 (issue #440): the TRANSPORT REGION is the one term here that is a prefill throughput feature rather than
    // the cache itself, so it is the term that gives way when the two cannot coexist.  A decode without the expert
    // cache costs a multiple (the issue's reporter: 85.6 -> 45 t/s on a 24 GiB card); a prefill without the staging
    // ring costs 10-15 %.  Until now the only way to make that trade was `GGML_SCHED_STAGE=0` by hand -- which is
    // exactly what the same reporter found on issue #117 ("the 640 MiB that frees is exactly enough for the arena").
    if (stage > 0 && want < w + min_arena + stage && want >= w + min_arena) {
        GGML_LOG_WARN("%s: device %d: the transport region (%.0f MiB) does not fit beside the work region plus the "
                      "%.0f MiB arena floor (%.0f MiB available), so it is YIELDED: the expert cache is worth more "
                      "than the staging ring on this device.  Prefill will not be staged; decode keeps the arena.  "
                      "(GGML_SCHED_STAGE=0 makes the same trade explicitly.)\n",
                      __func__, device, (double) stage / (1024 * 1024), (double) min_arena / (1024 * 1024),
                      (double) want / (1024 * 1024));
        g_slab_stage_region_bytes = 0;
        g_slab_stage_yielded      = true;
        stage = 0;
    }
    if (want < w + min_arena + stage) {
        s.cache_unusable = true;
        ggml_cuda_slab_report_fit(device, free_b, total_b, want, w, min_arena, stage);
        s.declined       = true;
        s.decline_reason = "there is not enough room for the work region plus the minimum expert-cache arena";
        return false;
    }
    // Reserve VA for the whole slab, but only MAP `want`: the reserve has to be a guess because the
    // weights do not exist yet, so `ggml_cuda_slab_extend` later maps the part of it the model turned out
    // not to need (down to `headroom`) and the arena uses it.  A VA reservation holds no physical, so
    // reserving wide costs nothing and cannot deprive the weights' cudaMalloc of anything.
    size_t va = ggml_cuda_slab_headroom_bytes() > 0
                    ? (free_b - ggml_cuda_slab_headroom_bytes()) / s.chunk * s.chunk
                    : want;
    if (va > wddm_cap) {
        va = wddm_cap;
    }
    s.size   = va > want ? va : want;
    s.mapped = want;
    if (cuMemAddressReserve(&s.base, s.size, s.chunk, 0, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!ggml_cuda_vmm_map_phys(device, s.base, s.mapped, &s.peer_mask)) {
        (void) cuMemAddressFree(s.base, s.size);
        return false;
    }
    s.boundary     = w;
    s.narrow_floor = 0;   // established on the first narrow reserve or by `ggml_cuda_slab_set_narrow_floor`
    s.narrow2_floor = 0;  // established lazily on the draft context's first narrow compute allocation
    s.narrow2_off   = 0;
    s.narrow2_live  = 0;
    s.stage_region  = 0;
    s.wide_armed   = false;
    s.stage_used    = 0;
    s.transport_base = 0;  // the region's base is established at the first carve (floor + cushion)
    s.band_raise_n   = 0;
    s.band_overrun_n = 0;
    s.wide_aux_off  = 0;
    s.wide_aux_size = 0;
    s.wide_aux_gen  = 0;
    s.wide_aux_denied_want = 0;   // TODO #70: this pass's wide-aux growth has not been refused
    s.wide_aux_denied_n    = 0;
    s.wide_aux_race_n      = 0;
    s.stage_slots   = ggml_backend_cuda_context::h2d_stage_slots();
    s.arena_free.clear();
    s.arena_free[w] = s.mapped - w;
    s.inited = true;
    // TEMP diagnostic (wip/moe-verify-fusions): the full layout accounting.
    GGML_LOG_WARN("SLAB_INIT dev=%d free=%.2f GiB reserve=%.2f GiB headroom=%.2f GiB aux=%.2f GiB "
                  "size(VA)=%.2f GiB mapped=%.2f GiB boundary=%.2f GiB va_spare=%.2f GiB chunk=%.1f MiB "
                  "transport_req=%.2f GiB\n",
                  device, (double) free_b/(1ull<<30), (double) ggml_cuda_slab_reserve_bytes(total_b)/(1ull<<30),
                  (double) ggml_cuda_slab_headroom_bytes()/(1ull<<30), (double) g_slab_aux_reserve_bytes/(1ull<<30),
                  (double) s.size/(1ull<<30), (double) s.mapped/(1ull<<30), (double) s.boundary/(1ull<<30),
                  (double) (s.size - s.mapped)/(1ull<<30), (double) s.chunk/(1024*1024),
                  (double) g_slab_stage_region_bytes/(1ull<<30));
    GGML_LOG_WARN("%s: device %d: slab %.2f GiB (chunk %.1f MiB): work %.2f GiB + arena %.2f GiB "
                  "(%.2f GiB reserve, %.2f GiB VA spare for `ggml_cuda_slab_extend`; transport region %s)\n",
                  __func__, device, (double) s.mapped / (1ull << 30), (double) s.chunk / (1024 * 1024),
                  (double) s.boundary / (1ull << 30), (double) (s.mapped - s.boundary) / (1ull << 30),
                  (double) ggml_cuda_slab_reserve_bytes(total_b) / (1ull << 30),
                  (double) (s.size - s.mapped) / (1ull << 30),
                  g_slab_stage_region_bytes > 0 ? "pending (above the narrow floor)" : "off");
    return true;
}

// A work-region view was dropped (`reported` = the size the buffer reported, i.e. the boundary at its
// alloc).  Removing it lowers the floor the boundary may shrink to; the actual shrink happens on the next
// `work_alloc`, which knows the new need.
//
// This is a MULTISET, not a flag: more than one compute buffer is live at a time (the main context and the
// MTP draft context each own one), so a release must not make the slab believe the work region is idle.
// Tracking each view's REPORTED size is also required, not its request: a narrow view allocated while the
// boundary was wide was handed the wide range, so the graph allocator may have laid its tensors out
// anywhere in it.
// A work-region view was dropped (`need` = the size it requested).  Removing it lowers the floor the
// boundary may shrink to; the actual shrink happens on the next `work_alloc`, which knows the new need.
//
// wip/moe-verify-fusions (narrow-2): establish the MTP draft's pinned compute region at the top of the
// reserved VA and map its physical.  Idempotent: the draft reserves at construction, DROPS those buffers
// (`llama_context_drop_compute_buffers`, before the target's first prefill) and lazily re-reserves on its
// first real (n_max+1-token) graph, so this is called repeatedly.  Returns the region's base offset, or 0
// when it cannot be established (no room for the work region + a usable arena above `boundary`, the top
// overlaps already-mapped physical, or `ggml_cuda_vmm_map_phys` failed); the caller then falls back to
// the plain cudaMalloc path for that buffer.
//
// The size is FIXED at the first establishment: narrow-2 is anchored at the top (`off = size - floor`), so
// a later, larger request would move a live view's base.  In practice the first request is the draft's
// `sched_reserve` pp layout, which is its widest graph, so the region never needs to grow.
// Decide where the narrow-2 (draft compute) region goes.  Returns `off` (0 = nowhere) and reports whether
// the arena already holds mapped physical in [off, mapped) that has to be evicted first: the region is
// pinned at the TOP of the reserved VA, so anything the arena mapped above `off` is in the way.
//
// Two placements, in order of preference:
//   * ABOVE `mapped`: the VA the creation reservation left unmapped (`reserve - headroom`, i.e. the
//     draft-context estimate).  Nothing has to be moved and no arena byte is spent -- the MTP-draft case.
//   * STRADDLING `mapped` (`off < mapped < off + nf2`): the shortfall case -- the draft's compute region
//     is bigger than the unmapped spare the creation reservation left.  The arena yields [off, mapped)
//     (evicted, `ggml_cuda_slab_arena_limit`) AND the VA above `mapped` is mapped here, because the
//     region the buffer occupies is [off, off + nf2) whatever the split: mapping only the part the arena
//     happened to have mapped leaves the top of the region with no physical behind it, and a device
//     access there is a hard GPU page fault on a no-XNACK part (TODO #143: `HSA_STATUS_ERROR_MEMORY_FAULT`
//     in `rms_norm_f32` on the MTP's `mtp_h_state`, 1.31-1.37 GiB of the draft's compute region
//     unmapped, 2 devices at `-c 204800`; `-c 131072` and one device fit the spare and never hit it).
//     NEEDED because a TENSOR-SPLIT drafter's per-device compute buffer is much larger than an MTP
//     draft's: measured 1280 MiB for a DFlash2 drafter under `-sm tensor` against the estimator's 512 MiB
//     tier, i.e. bigger than the whole unmapped spare, which used to leave the draft on the cudaMalloc
//     path with the slab holding the VRAM (`graph_reserve: failed to allocate compute buffers`).
static size_t ggml_cuda_slab_narrow2_pin_locked(int device, ggml_cuda_slab & s, size_t bytes, bool * evict) {
    *evict = false;
    if (!s.inited || bytes == 0) {
        return 0;
    }
    const size_t nf2 = ggml_cuda_slab_up(bytes, s.chunk);
    if (s.narrow2_floor == 0) {
        if (nf2 == 0 || nf2 >= s.size) {
            return 0;
        }
        const size_t off = s.size - nf2;
        const size_t min_arena = ggml_cuda_slab_min_arena_bytes();
        // The work region (`boundary`, which includes the wide prefill view and the ring) and a usable
        // arena must both fit below narrow-2, and enough VA must be left for the mapping.
        if (off < s.boundary + min_arena + s.chunk) {
            GGML_LOG_WARN("%s: device %d: no room for a %.2f GiB narrow-2 region above the work region "
                          "(%.2f GiB) and a %.2f GiB arena floor in a %.2f GiB slab (mapped %.2f GiB); "
                          "the draft compute buffer stays on the cudaMalloc path\n",
                          __func__, device, (double) nf2 / (1ull << 30), (double) s.boundary / (1ull << 30),
                          (double) min_arena / (1ull << 30), (double) s.size / (1ull << 30),
                          (double) s.mapped / (1ull << 30));
            return 0;
        }
        // mapped physical above `off` is in the way: it has to be evicted before the pin (the eviction
        // re-enters the slab through `arena_free`, so it cannot run under this lock).
        *evict = off < s.mapped;
        return off;
    }
    if (nf2 > s.narrow2_floor) {
        GGML_LOG_WARN("%s: device %d: narrow-2 request %.2f GiB exceeds the pinned %.2f GiB and the region "
                      "cannot grow without moving a live view; falling back\n",
                      __func__, device, (double) nf2 / (1ull << 30), (double) s.narrow2_floor / (1ull << 30));
        return 0;
    }
    return s.narrow2_off;
}

// Commit a pin decided above: map whatever part of [off, off + nf2) has no physical behind it, and cap
// the arena at `off`.
//
// TWO ranges can need a mapping, and only the first used to be handled:
//   * the whole region lying above `mapped` (the ordinary short-nothing case), and
//   * the TAIL above `mapped` when the region straddles it -- the shortfall case, where the region is
//     wider than the spare.  The pre-fix code took the "arena gave it up" branch for a straddle and
//     mapped nothing at all, so the top of the draft's compute buffer was reserved-but-absent VA and the
//     first device access past `mapped` was an unrecoverable page fault (TODO #143).
static void ggml_cuda_slab_narrow2_commit_locked(int device, ggml_cuda_slab & s, size_t bytes) {
    if (!s.inited || s.narrow2_floor != 0 || bytes == 0) {
        return;
    }
    const size_t nf2 = ggml_cuda_slab_up(bytes, s.chunk);
    if (nf2 == 0 || nf2 >= s.size) {
        return;
    }
    const size_t off  = s.size - nf2;
    const size_t want = off + nf2;              // == s.size; the top of the region, always
    const size_t mapped_before = s.mapped;
    if (off < mapped_before) {
        // The arena gave the range up: drop every free run at or above the new top, so a later
        // `arena_alloc` cannot hand out memory that now belongs to the draft's compute view.
        for (auto it = s.arena_free.begin(); it != s.arena_free.end(); ) {
            const size_t lo = it->first;
            const size_t hi = lo + it->second;
            if (lo >= off) {
                it = s.arena_free.erase(it);
                continue;
            }
            if (hi > off) {
                it->second = off - lo;
            }
            ++it;
        }
    }
    if (mapped_before < want) {
        // [mapped_before, want) is reserved VA with no physical behind it -- either the whole region (the
        // arena never mapped up there) or its tail above the arena's mapped extent.  Map it, so the VA
        // the draft's compute buffer occupies is ACTUALLY PRESENT for the whole region.
        const size_t map_off = mapped_before > off ? mapped_before : off;
        const size_t map_len = want - map_off;
        ggml_cuda_set_device(device);
        uint32_t granted = 0;
        if (!ggml_cuda_vmm_map_phys(device, (CUdeviceptr) ((uintptr_t) s.base + map_off), map_len, &granted)) {
            GGML_LOG_WARN("%s: device %d: could not map the %.2f GiB of the %.2f GiB narrow-2 region at "
                          "[%.2f, %.2f) GiB; the draft compute buffer stays on the cudaMalloc path\n",
                          __func__, device, (double) map_len / (1ull << 30), (double) nf2 / (1ull << 30),
                          (double) map_off / (1ull << 30), (double) want / (1ull << 30));
            return;
        }
        s.peer_mask &= granted;
        s.mapped     = want;
    }
    s.narrow2_floor = nf2;
    s.narrow2_off   = off;
    GGML_LOG_WARN("%s: device %d: narrow-2 (draft compute) pinned at [%.2f, %.2f] GiB "
                  "(%.2f GiB, %s); the arena now tops out at %.2f GiB\n",
                  __func__, device, (double) off / (1ull << 30), (double) s.size / (1ull << 30),
                  (double) nf2 / (1ull << 30),
                  off >= mapped_before ? "unmapped VA spare"
                                       : off + nf2 <= mapped_before ? "taken from the arena (tables evicted)"
                                                                   : "taken from the arena (tables evicted) "
                                                                     "plus the VA above the mapped extent mapped",
                  (double) (ggml_cuda_slab_arena_top(s) - s.boundary) / (1ull << 30));
}

// The draft context's narrow-2 compute allocation.  Runs OUTSIDE `g_slab_mutex` because pinning may have to
// evict arena tables first (that callback re-enters the slab).
static void * ggml_cuda_slab_narrow2_alloc(int device, size_t need) {
    size_t off = 0;
    bool   evict = false;
    {
        std::lock_guard<std::mutex> lock(g_slab_mutex);
        ggml_cuda_slab & s = g_slabs[device];
        if (!s.inited) {
            if (s.declined) {
                return nullptr;
            }
            if (!ggml_cuda_slab_init_locked(device, s, need)) {
                return nullptr;
            }
        }
        // narrow-2 is ONE region: two simultaneous draft views would alias each other exactly as the
        // pre-fix defect did at base 0.  The MTP draft's buffers are sequential (the construction
        // reserve is released before the live verify buffer), but fall back to cudaMalloc rather than
        // alias if that ever changes.
        if (s.narrow2_live > 0) {
            GGML_LOG_WARN("%s: device %d: a narrow-2 view is already live (need %.2f MiB); falling back "
                          "to cudaMalloc to avoid an alias\n",
                          __func__, device, (double) need / (1ull << 20));
            return nullptr;
        }
        off = ggml_cuda_slab_narrow2_pin_locked(device, s, need, &evict);
    }
    if (off == 0) {
        return nullptr;
    }
    if (evict) {
        size_t base = 0, top = 0;
        {
            std::lock_guard<std::mutex> lock(g_slab_mutex);
            ggml_cuda_slab & s = g_slabs[device];
            base = (size_t) s.base;
            top  = s.mapped;
        }
        slab_engine_evict_tables(device, (void *) (uintptr_t) (base + off),
                                 (void *) (uintptr_t) (base + top));
    }
    void * ret = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_slab_mutex);
        ggml_cuda_slab & s = g_slabs[device];
        ggml_cuda_slab_narrow2_commit_locked(device, s, need);
        if (s.narrow2_floor != 0 && ggml_cuda_slab_up(need, s.chunk) <= s.narrow2_floor) {
            s.narrow2_live++;
            ret = (void *) (uintptr_t) ((char *) s.base + s.narrow2_off);
            if (ggml_cuda_work_alloc_debug()) {
                GGML_LOG_WARN("NARROW2_ALLOC dev=%d need=%.1f MiB off=%.1f MiB live=%d\n",
                    device, (double) need/1048576.0, (double) s.narrow2_off/1048576.0, s.narrow2_live);
            }
        }
    }
    return ret;
}

// Public form: pin narrow-2 from a known (worst-case) narrow size.  Called by the draft context after its
// reserve so the region covers the widest layout the scheduler reserved, not just the first graph.
void ggml_cuda_slab_narrow2_floor(int device, size_t bytes) {
    // Same placement decision as the allocation path, but never grows/evicts for a live view: if the
    // region is not pinned yet this pins it from the measured size.
    size_t off = 0;
    bool   evict = false;
    {
        std::lock_guard<std::mutex> lock(g_slab_mutex);
        ggml_cuda_slab & s = g_slabs[device];
        if (!s.inited) {
            return;
        }
        off = ggml_cuda_slab_narrow2_pin_locked(device, s, bytes, &evict);
    }
    if (off == 0) {
        return;
    }
    if (evict) {
        size_t base = 0, top = 0;
        {
            std::lock_guard<std::mutex> lock(g_slab_mutex);
            ggml_cuda_slab & s = g_slabs[device];
            base = (size_t) s.base;
            top  = s.mapped;
        }
        slab_engine_evict_tables(device, (void *) (uintptr_t) (base + off),
                                 (void *) (uintptr_t) (base + top));
    }
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    ggml_cuda_slab_narrow2_commit_locked(device, g_slabs[device], bytes);
}

// This is a MULTISET, not a flag: more than one compute buffer is live at a time (the main context and the
// MTP draft context each own one), so a release must not make the slab believe the work region is idle --
// doing that is what corrupted the no-drop runs (a release shrank the boundary under a live view and the
// arena re-took chunks that view was still using: MTP acceptance 0.010, `////` output).
void ggml_cuda_slab_work_release(int device, size_t off, size_t need) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited) {
        return;
    }
    // wip/moe-verify-fusions: a narrow-2 view owns no boundary/arena contribution -- the region is pinned
    // at the top of the reserved VA and never enters `work_needs`.
    if (s.narrow2_floor > 0 && off == s.narrow2_off) {
        if (s.narrow2_live > 0) {
            s.narrow2_live--;
        }
        if (ggml_cuda_work_alloc_debug()) {
            GGML_LOG_WARN("NARROW2_RELEASE dev=%d need=%.1f MiB off=%.1f MiB live=%d\n",
                device, (double) need/1048576.0, (double) off/1048576.0, s.narrow2_live);
        }
        return;
    }
    // Remove this view's boundary contribution (`off + up(need)`), the same value `work_alloc` inserted.
    const size_t contrib = off + ggml_cuda_slab_up(need, s.chunk);
    const auto it = s.work_needs.find(contrib);
    if (it != s.work_needs.end()) {
        s.work_needs.erase(it);
    }
    // TEMP diagnostic (wip/moe-verify-fusions): trace alloc/release overlap.
    if (ggml_cuda_work_alloc_debug()) {
        GGML_LOG_WARN("WORK_RELEASE dev=%d off=%.1f MiB need=%.1f MiB found=%d live_needs=%zu boundary=%.1f narrow_floor=%.1f\n",
            device, (double) off/1048576.0, (double) need/1048576.0, (int)(it != s.work_needs.end()),
            s.work_needs.size(), (double) s.boundary/1048576.0, (double) s.narrow_floor/1048576.0);
    }
}

// The work pool's base for a `need`-byte compute buffer, moving the boundary up if required.  The arena
// tables in the taken range are evicted (the callback frees their slabs back through `arena_free`).
//
// wip/slab-ring-region (0 -> narrow -> RB -> wide -> arena): TWO stable bases are handed out.  A NARROW
// request (the decode/verify compute view) always gets `s.base`; a WIDE request (the prefill view) always
// gets `s.base + narrow_floor + stage_region`, i.e. above the fixed narrow region and the ring.  The
// always-resident narrow view never moves; the ring and wide regions are transient and return to the arena
// when the wide view is dropped.  The ring is never part of the arena, so arming it is an ordinary
// boundary move (evicting the COLDEST tables), not an independent arena eviction.
void * ggml_cuda_slab_work_alloc(int device, size_t need) {
    if (g_slab_compute_narrow2) {
        // the draft context's compute buffers: a pinned region of their own (may evict arena tables, so it
        // runs outside the lock below)
        return ggml_cuda_slab_narrow2_alloc(device, need);
    }
    size_t lo = 0, hi = 0;
    bool   move = false;
    size_t ret_off = 0;
    CUdeviceptr base = 0;
    {
        std::lock_guard<std::mutex> lock(g_slab_mutex);
        ggml_cuda_slab & s = g_slabs[device];
        if (!s.inited) {
            if (s.declined) {
                return nullptr;   // declined once: do not retry init or repeat the diagnostic
            }
            if (!ggml_cuda_slab_init_locked(device, s, need)) {
                return nullptr;
            }
            s.work_needs.insert(ggml_cuda_slab_up(need, s.chunk));
            // Provisional base 0: the first reserve is the WIDE one, before the narrow floor exists.
            return (void *) s.base;
        }
        // Establish the fixed narrow floor: the first reserve smaller than the boundary (the
        // prefill -> decode drop re-reserves the decode/verify layout there).  Its stage region then sits
        // just above it, and the wide view above that.  The live wide view (the target/draft context keeps
        // one) stays at base 0 until the graph allocator re-creates it above the ring on the next wide
        // reserve; `work_needs` still floors the boundary at the wide need meanwhile.
        if (s.narrow_floor == 0 && need < s.boundary) {
            s.narrow_floor = ggml_cuda_slab_up(need, s.chunk);
            s.stage_region = ggml_cuda_slab_stage_candidate(s, s.narrow_floor, device);
            s.stage_slots  = ggml_backend_cuda_context::h2d_stage_slots();
            s.stage_used   = 0;
        }

        // wip/slab-ring-region (prefill arming): the context marks a prefill ubatch (`n_tokens >= 64`) via
        // `stage_set(true)`.  Such a view must go ABOVE the ring even when its buffer is no wider than the
        // narrow (decode/verify) floor -- the 35B-A3B and GSQ configs have a size-independent compute
        // layout, so a size-only test left the prefill at base 0, `boundary == narrow_floor`, and the
        // carved stage region was never armed (`ring_slot_capacity() == 0`): the H2D staging fell back to a
        // capped cudaMalloc and the prefill streamed.  A wide (prefill) pass is therefore classified by the
        // CONTEXT's mark, not by its size, on every slab layout -- with no stage region carved (a pool-backed
        // tier since r362) the mark also keeps the view out of the narrow band, so it cannot raise
        // `narrow_floor` to the prefill size (measured: floor 1792 -> 3328 MiB, the band lost at decode).
        const bool   ring_wide = s.stage_requested && s.narrow_floor > 0;
        // A view that is NOT a requested wide (prefill) pass belongs to the always-resident narrow band even
        // when it is wider than the floor established so far.  The stage region is only carved while a wide
        // pass is live, so when it is not (`boundary <= narrow_floor` and the ring is disarmed) a wider
        // narrow view simply grows the band; pushing it above the ring instead costs `stage_region` of arena,
        // and the prefill -> decode drop (which records the band it just reserved) then re-drops on every
        // pass.  Measured on the field config (MTP verify/draft graph 2304 MiB against a 1792 MiB floor):
        // 66 tables re-armed and ~3.65 GiB/device evicted per decode step, decode 17 t/s instead of 40+.
        // While a wide view IS live the ring VA must not move, so that case keeps the above-the-ring
        // placement (a later decode pass drops the wide view first, then the band grows here).
        // A live wide view is the only thing that makes the stage region part of the reserved layout:
        // `wide_armed` is set exactly when the boundary covers the LIVE wide view -- a carved stage region is
        // one consumer of the band, not its definition.  `stage_used` is NOT a
        // usable test (it is a bump cursor that stays at the end after a prefill) and neither is
        // `boundary > narrow_floor` (the boundary can sit a chunk or two above the floor for an
        // unrelated narrow view) -- treating either as "the ring may not move" stopped the band from
        // being learned on a single device: measured gfx1100 `-ncmoe 40`, floor 1280 MiB against a
        // 1536 MiB decode view, one arena eviction per prefill -> decode transition.
        const bool   narrow   = s.narrow_floor > 0 && !ring_wide && (!s.wide_armed || need <= s.narrow_floor);
        if (narrow && need > s.narrow_floor) {
            // Learn the band from the real graph: the floor is estimated before the first carve from a
            // reserve that is not necessarily the widest narrow layout (the `n_rs_batch` probe measures
            // 1792 MiB where the MTP decode/verify graph needs 2304), and `ggml_cuda_slab_set_narrow_floor`
            // cannot correct it afterwards because the region's VA is frozen once it holds blocks.  Here no
            // wide view is live and the region is idle, so moving its base is safe -- and with the cushion a
            // raise that fits UNDER the transport base moves nothing at all, so it neither re-carves the region
            // nor resets the cursor.
            const size_t nf = ggml_cuda_slab_up(need, s.chunk);
            const bool   absorbed = nf <= ggml_cuda_slab_transport_base(s);
            s.narrow_floor = nf;
            if (absorbed) {
                s.band_raise_n++;
            } else {
                s.stage_region  = ggml_cuda_slab_stage_candidate(s, s.narrow_floor, device);
                s.stage_slots   = ggml_backend_cuda_context::h2d_stage_slots();
                s.stage_used    = 0;
            }
            s.wide_armed   = false;
        }

        // The boundary may shrink only to the TALLEST live view's boundary contribution.  Each view's
        // contribution is `base_off + up(need)` (a narrow view at base 0, a wide view above the ring), so
        // the multiset stores that directly and a view placed before the narrow floor existed cannot
        // inflate the floor after the fact.
        // wip/flash-next-prefill: the CARVE is released here too, not only the buffers.  The scheduler releases the
        // buffers at every prefill -> decode transition (`h2d_stage_release` -> `ggml_cuda_slab_transport_reset` for
        // the bump cursor) and the wide view is dropped, so at the point a NARROW view is placed with the wide pass
        // disarmed NOTHING holds the region -- but a carve that stays set would withhold `slots x (largest split
        // set)` (3 456 MiB on the field GSQ shape) from the arena's expert residency for the life of the run.  This
        // is the only window where the VA may move: the next WIDE view is placed below, at `narrow_floor +
        // stage_region`, so it is re-carved (the same deterministic value) just before that placement.
        if (narrow && !s.stage_requested && s.stage_used == 0 && s.narrow_floor_pending > s.narrow_floor) {
            // A raise that arrived while the region was in use (see `ggml_cuda_slab_set_narrow_floor`).  The region
            // is idle here -- no block is live and the wide pass is disarmed -- so its VA may move, which is what
            // the floor needs.  Applying it here is what lets the NEXT drop return the band the decode view
            // actually needs instead of the sizing estimate.  This is the OVERRUN path (a raise past the cushion),
            // so the re-carve below re-bases the region: floor + a fresh cushion.
            GGML_LOG_INFO("%s: dev=%d: decode/verify compute band (narrow floor) applied from the deferred "
                          "raise: %.1f -> %.1f MiB (transport region idle, prefill band disarmed; the region "
                          "is re-based above the new band)\n", __func__, device,
                          (double) s.narrow_floor / 1048576.0, (double) s.narrow_floor_pending / 1048576.0);
            s.narrow_floor = s.narrow_floor_pending;
            s.narrow_floor_pending = 0;
            s.stage_region = ggml_cuda_slab_stage_candidate(s, s.narrow_floor, device);
            s.stage_slots  = ggml_backend_cuda_context::h2d_stage_slots();
            s.stage_used   = 0;
        }
        // wip/flash-next-prefill: the CARVE is deliberately NOT released here.  It used to be, on the argument that
        // it withheld `slots x (largest split set)` from the arena for the life of the run -- which is not true: the
        // region lives INSIDE the work band, so while the wide pass is disarmed the boundary shrinks below it and
        // the arena has that VA anyway (`arena_alloc_transient` additionally requires `wide_armed`).  Zeroing it
        // here is also a live hazard, not just dead weight: `llama_context` forces the narrow -> wide layout drop
        // only when `slab_stage_region() > 0`, so a decode width that places a narrow view AFTER the scheduler
        // released its buffers would zero the carve, the next prefill would reuse the narrow compute buffer, no
        // wide view would be placed, the region would never be re-carved -- and a selector that then gathers for
        // the whole prefill is the 16 % staging loss, or, if it stages instead, the serial whole-table upload (the
        // 12.3 s / 47 t/s field defect).  The measured field sequence never reached it only because the drop's
        // narrow placement happens BEFORE the scheduler's buffer release (`transport=960.0` is still carved at the
        // next `wide-arm`), which is an ordering to depend on, not a rule.  A depth change still drops an idle
        // carve in `ggml_cuda_slab_set_stage_region`, which is the one thing this block was needed for.
        //
        // ... and re-carve a missing region for a WIDE view, before its offset is computed (nothing holds the
        // region here: the buffers were released at the drop and the previous wide view is gone).
        if (!narrow && s.narrow_floor > 0 && s.stage_region == 0 && s.stage_requested) {
            s.stage_region = ggml_cuda_slab_stage_candidate(s, s.narrow_floor, device);
            s.stage_slots  = ggml_backend_cuda_context::h2d_stage_slots();
            s.stage_used   = 0;
        }
        ret_off = narrow ? 0 : ggml_cuda_slab_wide_place(s);
        // TEMP diagnostic (wip/moe-verify-fusions): show the base offset each compute buffer gets.
        if (ggml_cuda_work_alloc_debug()) {
            GGML_LOG_WARN("WORK_ALLOC dev=%d need=%.1f MiB narrow=%d ret_off=%.1f MiB narrow_floor=%.1f ring=%.1f boundary=%.1f\n",
                device, (double) need/1048576.0, (int) narrow, (double) ret_off/1048576.0,
                (double) s.narrow_floor/1048576.0, (double) s.stage_region/1048576.0, (double) s.boundary/1048576.0);
        }
        // wip/slab-transient-absorption: the wide-phase auxiliary region sits just above the boundary,
        // i.e. above the wide view this request is about to place.  If the view now reaches into it,
        // release the region so the view cannot overwrite it.  The previous graph has already been
        // enqueued (the FA staging arena re-acquires the region on its next staging pass), and the
        // generation bump invalidates any pointer it cached.
        if (s.wide_aux_off != 0 && ret_off + ggml_cuda_slab_up(need, s.chunk) > s.wide_aux_off) {
            s.wide_aux_off  = 0;
            s.wide_aux_size = 0;
            s.wide_live.clear();
            s.wide_aux_gen++;
            s.wide_n_inval++;
        }
        const size_t contrib = ret_off + ggml_cuda_slab_up(need, s.chunk);
        size_t floor = s.narrow_floor;
        if (s.wide_aux_size > 0) {
            const size_t aux_end = s.wide_aux_off + s.wide_aux_size;
            if (aux_end > floor) {
                floor = aux_end;
            }
        }
        if (!s.work_needs.empty()) {
            const size_t mx = *s.work_needs.rbegin();
            if (mx > floor) {
                floor = mx;
            }
        }
        if (contrib > floor) {
            floor = contrib;
        }
        const size_t target = ggml_cuda_slab_up(floor, s.chunk);
        if (s.wide_aux_off != 0 && target < s.wide_aux_off) {
            // The boundary is about to shrink below the (empty but retained) wide-aux base, so those
            // bytes go back to the arena: drop the base so the next wide aux allocation re-bases.
            s.wide_aux_off  = 0;
            s.wide_aux_size = 0;
            s.wide_live.clear();
            s.wide_aux_gen++;
        }
        base    = s.base;
        // wip/moe-verify-fusions: never grow the work pool into a pinned narrow-2 region (the draft's
        // compute VA).  A request that does not fit falls back to cudaMalloc rather than corrupt it.
        if (target > ggml_cuda_slab_arena_limit(s)) {
            GGML_LOG_WARN("%s: device %d: work request %.2f MiB (target %.2f GiB) does not fit below the "
                          "pinned narrow-2 region at %.2f GiB; falling back to cudaMalloc\n",
                          __func__, device, (double) need / (1ull << 20), (double) target / (1ull << 30),
                          (double) s.narrow2_off / (1ull << 30));
            return nullptr;
        }
        if (target <= s.boundary) {
            // Shrink to the live need so the slack goes back to the arena (the decode layout should not hold
            // the wide region).  Safe while a view is live: the target never goes below the floor.
            if (target < s.boundary) {
                const size_t old = s.boundary;
                s.boundary = target;
                s.wide_aux_denied_want = 0;   // TODO #70: the VA above the boundary grew; allow one new grow
                s.wide_aux_denied_n    = 0;
                s.wide_aux_race_n      = 0;
                // ISSUE #187: a captured CUDA/HIP graph bakes the addresses of the work region's tensors
                // into the executable graph.  The bytes above `target` have just gone back to the arena,
                // so any graph captured against the old boundary must be recaptured before its next
                // replay -- `mem_gen` is the existing invalidation for exactly this ("recapture a graph
                // whose pool temporaries or scratch buffers were freed since its capture").  This is the
                // prefill -> decode drop: `ggml_backend_sched_drop_buffers` releases the wide compute
                // view and the narrow re-reserve shrinks the boundary here.  Without the bump a
                // 4-stream MTP decode replayed a graph whose KV `set_rows` source indices pointed into
                // the released wide region and faulted with
                // HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION.
                ggml_cuda_graph_mem_freed(device);
                if (ggml_cuda_work_alloc_debug()) {
                    GGML_LOG_WARN("WORK_SHRINK dev=%d old=%.1f MiB new=%.1f MiB (captured graphs invalidated)\n",
                            device, (double) old/1048576.0, (double) target/1048576.0);
                }
                // return [target, old) to the arena free list (coalescing)
                size_t lo2 = target, hi2 = old;
                auto next = s.arena_free.lower_bound(target);
                if (next != s.arena_free.end() && next->first == hi2) {
                    hi2 = next->first + next->second;
                    next = s.arena_free.erase(next);
                }
                if (next != s.arena_free.begin()) {
                    auto prev = std::prev(next);
                    if (prev->first + prev->second == lo2) {
                        lo2 = prev->first;
                        s.arena_free.erase(prev);
                    }
                }
                s.arena_free[lo2] = hi2 - lo2;
            }
            s.wide_armed = s.stage_requested && s.narrow_floor > 0 && s.boundary >= contrib;
            s.work_needs.insert(contrib);
            return (void *) (uintptr_t) ((char *) s.base + ret_off);
        }
        lo   = s.boundary;
        hi   = target;
        move = true;
    }
    if (move) {
        // Evict everything the arena still holds in [lo, hi).  MUST run without `g_slab_mutex`.
        slab_engine_evict_tables(device, (void *) (uintptr_t) ((char *) base + lo), (void *) (uintptr_t) ((char *) base + hi));
        std::lock_guard<std::mutex> lock(g_slab_mutex);
        ggml_cuda_slab & s = g_slabs[device];
        if (s.inited && hi > s.boundary) {
            s.boundary = hi;
            // drop/clip every arena free run at or below the new boundary
            for (auto it = s.arena_free.begin(); it != s.arena_free.end(); ) {
                const size_t off = it->first;
                const size_t end = off + it->second;
                if (end <= s.boundary) {
                    it = s.arena_free.erase(it);
                } else if (off < s.boundary) {
                    const size_t keep_off = s.boundary;
                    const size_t keep_sz  = end - keep_off;
                    s.arena_free.erase(it);
                    s.arena_free[keep_off] = keep_sz;
                    break;
                } else {
                    ++it;
                }
            }
        }
        if (s.inited) {
            const size_t contrib = ret_off + ggml_cuda_slab_up(need, s.chunk);
            s.wide_armed = s.stage_requested && s.narrow_floor > 0 && s.boundary >= contrib;
            s.work_needs.insert(contrib);
        }
        return (void *) (uintptr_t) ((char *) base + ret_off);
    }
    return nullptr;
}

// Chunk-aligned arena allocation from [boundary, size).
//
// PLACEMENT IS THE EVICTION POLICY.  A boundary move can only take a CONTIGUOUS range of chunks at the
// bottom of the arena, so there is no "evict the coldest table" decision to make at move time -- the
// only lever is where a table sits.  Filling from the TOP DOWN therefore keeps the band just above the
// boundary free for as long as the arena has slack, and a boundary move walks through empty chunks and
// evicts nothing.  A bottom-up fill would put the very first table hard against the boundary and make
// every growth of the work pool cost a table even when the arena is nearly empty.
void * ggml_cuda_slab_arena_alloc(int device, size_t size) {
    if (size == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited) {
        return nullptr;
    }
    const size_t want = ggml_cuda_slab_up(size, s.unit);
    // Highest run that fits, and take its TOP.  (Erase by key: the run's offset is unique.)
    for (auto it = s.arena_free.rbegin(); it != s.arena_free.rend(); ++it) {
        if (it->second < want) {
            continue;
        }
        const size_t run_off = it->first;
        const size_t run_sz  = it->second;
        s.arena_free.erase(run_off);
        if (run_sz > want) {
            s.arena_free[run_off] = run_sz - want;
        }
        return (void *) (uintptr_t) ((char *) s.base + (run_off + run_sz - want));
    }
    return nullptr;   // the arena region is full (the work pool may take more, or the cache is capped)
}

void ggml_cuda_slab_arena_free(int device, void * ptr, size_t size) {
    if (ptr == nullptr || size == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited) {
        return;
    }
    const size_t want = ggml_cuda_slab_up(size, s.unit);
    const size_t off  = (size_t) ((char *) ptr - (char *) s.base);
    if (off < s.boundary) {
        return;   // already reassigned to the work pool: nothing to give back
    }
    size_t lo = off;
    size_t hi = off + want;
    auto next = s.arena_free.lower_bound(off);
    if (next != s.arena_free.end() && next->first == hi) {
        hi = next->first + next->second;
        next = s.arena_free.erase(next);
    }
    if (next != s.arena_free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == lo) {
            lo = prev->first;
            s.arena_free.erase(prev);
        }
    }
    s.arena_free[lo] = hi - lo;
}

// wip/slab-ring-region: the H2D staging transport.
//
// The ring is the sub-region `[narrow_floor, narrow_floor + stage_region)` of the work region, i.e. ABOVE the
// always-resident narrow (decode/verify) view and BELOW the transient wide (prefill) view.  It is not part
// of the arena, so there is no arm/disarm and no arena eviction: it is reserved exactly when the wide view
// is (`boundary >= narrow_floor + stage_region`), and when the wide view is dropped the boundary shrinks to
// `narrow_floor` and the stage region returns to the arena as its coldest space.  `arena_alloc_transient`
// bump-allocates the slots within it; the ring calls it once per slot with the full per-slot capacity, so
// each slot has a stable VA.
size_t ggml_cuda_slab_stage_slot_capacity(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited || !s.wide_armed || s.stage_region == 0 || s.stage_slots <= 0) {
        return 0;
    }
    return (s.stage_region / (size_t) s.stage_slots) / s.unit * s.unit;
}

// The size of the reserved staging region (0 when none was carved).  Unlike
// `ggml_cuda_slab_stage_slot_capacity`, this is valid BEFORE the ring is armed: the narrow -> wide drop
// in `llama_context` runs on the narrow side of the transition, when the hole exists but is disarmed.
size_t ggml_cuda_slab_stage_region(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited) {
        return 0;
    }
    return s.stage_region;
}

// wip/slab-transient-absorption (F5, step 0): was the transport region requested for this model?  Distinct from
// `stage_region > 0` (which is the CARVE): a requested-but-not-carved region must refuse the staging fallback,
// while `GGML_SCHED_STAGE=0` (requested == false) keeps the pre-slab cudaMalloc slot.
bool ggml_cuda_slab_stage_requested() {
    return g_slab_stage_region_bytes > 0;
}

// wip/slab-transient-absorption: one-line steady-state accounting for the headroom budget.
// Gated on GGML_CUDA_SLAB_STATS (the arm/disarm transitions and the destructor call it); it reports
// the layout and the live transient sizes so "what still lives outside the slab" is measured, not assumed.
// Caller holds `g_slab_mutex`.
static void ggml_cuda_slab_log_stats_locked(int device, const char * tag) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_SLAB_STATS");
        return e != nullptr && atoi(e) != 0;
    }();
    if (!on) {
        return;
    }
    const ggml_cuda_slab & s = g_slabs[device];
    const size_t mapped       = s.mapped;
    const size_t boundary     = s.boundary;
    const size_t arena        = s.mapped > s.boundary ? s.mapped - s.boundary : 0;
    const size_t narrow_floor = s.narrow_floor;
    const size_t ring         = s.stage_region;
    const size_t tbase        = ggml_cuda_slab_transport_base(s);
    const size_t headroom     = tbase > narrow_floor ? tbase - narrow_floor : 0;
    const size_t narrow2      = s.narrow2_floor;
    const size_t aux          = s.wide_aux_size;
    const bool   inited       = s.inited;
    size_t free_b = 0, total_b = 0;
    // cudaMemGetInfo reports the free VRAM of the CURRENT device, so it must be selected here: without
    // this, every device's line repeats the first device's figure and a per-device shortfall is invisible.
    ggml_cuda_set_device(device);
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    ggml_cuda_free_min_sample(device, free_b);
    // wip/flash-next-prefill: EVERY field here is one of four kinds of number, and the point of the audit is
    // that they are not called by two names.  Read them as:
    //   mapped      the slab's MAPPED extent (grows/shrinks as the arena is mapped and released)
    //   narrow      the always-resident decode/verify floor (a CARVE)
    //   transport   the pipeline's reserved region (a CARVE; 0 = not carved)
    //   transport_used  bytes of that carve the transport buffers actually hold (USAGE)
    //   work        the movable boundary, i.e. where `mapped`'s work part ends (a CARVE)
    //   arena_region    mapped - boundary: the arena's REGION (an extent, NOT residency)
    //   arena_resident  the expert bytes actually resident (USAGE; the census prints the same figure)
    //   pool/pool_wide   the workspace pool's bytes (USAGE, from the pool's own accounting)
    // `arena_region` is an EXTENT and `arena_resident`/the MoE census' `resident=` are USAGE: comparing one to
    // the other is how a resident figure and a region extent get mistaken for the same quantity.
    GGML_LOG_WARN("SLAB_STATS %s dev=%d slab=%d free=%.1f MiB free_min=%.1f MiB total=%.1f MiB mapped=%.1f MiB "
                  "work=%.1f MiB (narrow=%.1f transport=%.1f transport_used=%.1f transport_base=%.1f headroom=%.1f "
                  "wide_aux=%.1f narrow2=%.1f) "
                  "arena_region=%.1f MiB arena_resident=%.1f MiB "
                  "pool=%.1f MiB pool_wide=%.1f MiB/%zu refused=%.1f MiB outside_max=%.1f MiB "
                  "outside_failed=%.1f MiB headroom_cfg=%.1f MiB aux_cfg=%.1f MiB "
                  "wide[n_pop=%zu hole=%zu inval=%zu rebase=%zu aux_refused=%zu] "
                  "band_raise[absorbed_by_cushion=%zu overrun_deferred=%zu]\n",
                  tag, device, (int) inited,
                  (double) free_b / 1048576.0, (double) ggml_cuda_free_min_bytes(device) / 1048576.0,
                  (double) total_b / 1048576.0, (double) mapped / 1048576.0,
                  (double) boundary / 1048576.0, (double) narrow_floor / 1048576.0,
                  (double) ring / 1048576.0, (double) s.stage_used / 1048576.0,
                  (double) tbase / 1048576.0, (double) headroom / 1048576.0,
                  (double) aux / 1048576.0, (double) narrow2 / 1048576.0,
                  (double) arena / 1048576.0,
                  // arena_resident: the EXPERT bytes resident -- the same figure the MoE census calls
                  // `resident=`.  Lock-free by construction (`slab_engine_resident_bytes` -> `moe_cache_resident_bytes`
                  // reads an atomic mirror), because the cache's own mutex is held ABOVE the slab's in the other direction.
                  (double) slab_engine_resident_bytes(device) / 1048576.0,
                  (double) ggml_cuda_pool_mapped_bytes(device) / 1048576.0,
                  (double) ggml_cuda_pool_wide_bytes(device) / 1048576.0,
                  ggml_cuda_pool_wide_blocks(device),
                  (double) ggml_cuda_pool_wide_refused(device) / 1048576.0,
                  (double) ggml_cuda_outside_alloc_max_bytes(device) / 1048576.0,
                  (double) ggml_cuda_outside_fail_max_bytes(device) / 1048576.0,
                  (double) ggml_cuda_slab_headroom_bytes() / 1048576.0,
                  (double) g_slab_aux_reserve_bytes / 1048576.0,
                  s.wide_n_pop, s.wide_n_hole, s.wide_n_inval, s.wide_n_rebase, s.wide_aux_denied_n,
                  s.band_raise_n, s.band_overrun_n);
}

void ggml_cuda_slab_log_stats(int device, const char * tag) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    ggml_cuda_slab_log_stats_locked(device, tag);
}

// wip/flash-next-prefill: give the transport region's BUMP CURSOR back.
//
// The region is a bump allocator (`stage_used`), and `ggml_cuda_slab_arena_free` cannot reclaim a block that
// lives INSIDE the work band -- it returns early for `off < s.boundary` ("already reassigned to the work
// pool"), which is exactly where a transport slot sits.  So without this the region would hand out its slots
// ONCE per carve: the first prefill allocates `slots x per-slot capacity` = the whole region, and every later
// prefill is refused (no per-slot capacity left) and falls back to the scheduler's serial upload.  A server
// issues many prefills per process, so a run that only ever measures one prefill per process never sees it.
//
// The caller (the backend's stage-slot bookkeeping) calls this only when NO slot is live, so this cannot
// reclaim a block something still reads; a wide prefill graph is never CUDA-graph captured, and nothing
// stages at a decode width (the staging width gate), so no captured graph can hold a region pointer.
void ggml_cuda_slab_transport_reset(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    g_slabs[device].stage_used = 0;
}

void * ggml_cuda_slab_arena_alloc_transient(int device, size_t size) {
    if (size == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    ggml_cuda_slab & s = g_slabs[device];
    if (!s.inited || !s.wide_armed || s.stage_region == 0) {
        return nullptr;
    }
    const size_t want = ggml_cuda_slab_up(size, s.unit);
    if (s.stage_used + want > s.stage_region) {
        // Region exhausted.  `want` is one slot's per-slot capacity, so this means every buffer the region was
        // sized for is still accounted for -- either genuinely live (a bug in the caller's release) or left over
        // from a pass that never released.  Say so, with the numbers, rather than returning a bare nullptr.
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("%s: dev=%d: transport region exhausted: %.1f of %.1f MiB in use, this slot wants "
                          "%.1f MiB (slots=%d).  The scheduler falls back to its SERIAL upload (slow) for this "
                          "pass.\n", __func__, device, (double) s.stage_used / 1048576.0,
                          (double) s.stage_region / 1048576.0, (double) want / 1048576.0, s.stage_slots);
        }
        return nullptr;
    }
    void * p = (void *) (uintptr_t) ((char *) s.base + ggml_cuda_slab_transport_base(s) + s.stage_used);
    s.stage_used += want;
    return p;
}

// wip/slab-transient-absorption: the WIDE-PHASE auxiliary region (currently the FA prefill staging arena).
//
// It is a bump allocation placed immediately ABOVE the live work boundary -- which already holds the wide
// (prefill) compute view -- and sized on demand.  Because it sits in the wide band, it is reserved only
// while a wide prefill is, and `stage_set(false)` releases it so a decode-only stretch returns the bytes to
// the arena exactly like the ring and the wide view.  The FA staging arena is only ever touched by a
// multi-token graph, which is never CUDA-graph captured, so its VA does not have to survive the release;
// the caller caches the pointer and validates it with `ggml_cuda_slab_wide_aux_gen`.
//
// Growing the region is an ordinary work-boundary move: the arena tables in the taken band are evicted
// (the same cold band a wide prefill already reclaims).  A refusal (no slab, ring disarmed, or the region
// would reach the pinned narrow-2 view) is fail-soft: the caller falls back to its capped raw allocation.
//
// TODO #70: the growth decision is made ONCE per wide pass (see `wide_aux_denied_want`).  A refusal is
// logged once per pass and the rest of the pass is served by the caller's fallback, so a starved region
// cannot turn into thousands of boundary moves under a graph that still holds the previous placement.
void * ggml_cuda_slab_wide_aux_alloc(int device, size_t size, size_t * gen_out) {
    if (gen_out != nullptr) {
        *gen_out = 0;
    }
    if (size == 0) {
        return nullptr;
    }
    size_t lo = 0, hi = 0, off = 0;
    CUdeviceptr base = 0;
    bool move = false;
    {
        std::lock_guard<std::mutex> lock(g_slab_mutex);
        ggml_cuda_slab & s = g_slabs[device];
        const size_t want = ggml_cuda_slab_up(size, s.unit);
        // One refusal log per wide pass, whatever the reason.  The no-slab / ring-disarmed case is NOT
        // latched: the ring can be armed later in the same pass (the first prefill ubatch of a session can
        // arrive before the narrow floor is pinned).
        const auto refuse_once = [&s, device, size](const char * why, size_t extra) {
            if (s.wide_aux_denied_n++ == 0) {
                GGML_LOG_WARN("SLAB_WIDE_AUX dev=%d req=%.1f MiB refused for this wide pass (%s%s%.0f MiB): "
                              "the callers fall back to their raw allocations until the pass ends\n",
                              device, (double) size/1048576.0, why, extra > 0 ? ", " : "",
                              extra > 0 ? (double) extra/1048576.0 : 0.0);
            }
        };
        if (!s.inited || !s.wide_armed) {
            if (ggml_cuda_slab_stats_on()) {
                if (s.wide_aux_denied_n == 0) {
                    GGML_LOG_WARN("SLAB_WIDE_AUX dev=%d req=%.1f MiB refused: slab=%d wide_armed=%d\n",
                                  device, (double) size/1048576.0, (int) s.inited, (int) s.wide_armed);
                }
                s.wide_aux_denied_n++;
            }
            return nullptr;   // narrow-only stretch: the region belongs to the arena
        }
        if (s.wide_aux_denied_want != 0 && want >= s.wide_aux_denied_want) {
            s.wide_aux_denied_n++;
            return nullptr;   // this pass's growth was already refused: do not touch the layout again
        }
        if (s.wide_aux_size == 0 && s.wide_aux_off == 0) {
            s.wide_aux_off = s.boundary;   // just above the wide compute view
            s.wide_n_rebase++;
        }
        const size_t aux_end = s.wide_aux_off + s.wide_aux_size;
        const size_t target  = ggml_cuda_slab_up(aux_end + want, s.chunk);
        // Never grow past the MAPPED region (the arena's top): the slab's VA may carry spare unmapped
        // space above `mapped`, and a kernel writing there would fault.
        const size_t aux_limit = std::min(ggml_cuda_slab_arena_limit(s), s.mapped);
        if (ggml_cuda_slab_stats_on()) {
            GGML_LOG_WARN("SLAB_WIDE_AUX dev=%d req=%.1f MiB want=%.1f MiB off=%.1f MiB aux=%.1f MiB "
                          "target=%.1f MiB boundary=%.1f MiB limit=%.1f MiB armed=%d\n",
                          device, (double) size/1048576.0, (double) want/1048576.0,
                          (double) aux_end/1048576.0, (double) s.wide_aux_size/1048576.0,
                          (double) target/1048576.0, (double) s.boundary/1048576.0,
                          (double) aux_limit/1048576.0, (int) s.wide_armed);
        }
        // Never grow into the pinned narrow-2 region (the draft's compute VA) or past the mapping.
        if (target > aux_limit) {
            if (s.wide_aux_size == 0) {
                s.wide_aux_off = 0;
                s.wide_live.clear();
            }
            s.wide_aux_denied_want = want;
            refuse_once("VA limit", target > aux_limit ? target - aux_limit : 0);
            return nullptr;
        }
        off  = aux_end;
        base = s.base;
        if (target > s.boundary) {
            lo   = s.boundary;
            hi   = target;
            move = true;
        } else {
            s.wide_live[off] = want;
            s.wide_aux_size += want;
            if (gen_out != nullptr) {
                *gen_out = s.wide_aux_gen;
            }
            return (void *) (uintptr_t) ((char *) s.base + off);
        }
    }
    if (move) {
        // The arena may hold tables in [lo, hi): evict them (this syncs the devices).  MUST run without
        // `g_slab_mutex` (the eviction callback re-enters via `ggml_cuda_slab_arena_free`).
        slab_engine_evict_tables(device, (void *) (uintptr_t) ((char *) base + lo),
                                 (void *) (uintptr_t) ((char *) base + hi));
        std::lock_guard<std::mutex> lock(g_slab_mutex);
        ggml_cuda_slab & s = g_slabs[device];
        // Another thread (the MTP draft context's reserve) may have moved the boundary or released the
        // region while the lock was dropped.  Only the exact snapshot we sized against is usable: `target`
        // was computed from `lo`, so ANY boundary change invalidates it.  (Comparing `s.boundary > off`
        // instead looks equivalent but is not: the base is set to the boundary BEFORE the move, and the
        // move then rounds the boundary up to `chunk`, so the retained base normally sits a whole chunk
        // below the boundary -- every later growth would be refused and fall back outside the slab.)
        if (!s.inited || !s.wide_armed || s.boundary != lo || s.wide_aux_off + s.wide_aux_size != off) {
            // TODO #70: the growth was ALREADY paid for (a band of arena tables was evicted) and the layout
            // it was sized against moved while the lock was dropped, so this snapshot is unusable.  This is
            // the RECOVERABLE class: the racing thread is the MTP draft context's reserve and retrying from
            // the new state normally succeeds.  Retry, but at most `GGML_CUDA_SLAB_WIDE_AUX_RACE_MAX` times
            // per pass -- each attempt evicts another band, which is what made the pre-r168 code fault a
            // queued graph that still held the previous placement -- and then latch the pass.
            const size_t want_denied = ggml_cuda_slab_up(size, s.unit);
            s.wide_aux_race_n++;
            if (s.wide_aux_race_n < GGML_CUDA_SLAB_WIDE_AUX_RACE_MAX) {
                return nullptr;   // next allocation re-reads the layout and tries again
            }
            s.wide_aux_denied_want = s.wide_aux_denied_want != 0
                ? std::min(s.wide_aux_denied_want, want_denied)
                : want_denied;
            if (s.wide_aux_denied_n++ == 0) {
                GGML_LOG_WARN("SLAB_WIDE_AUX dev=%d req=%.1f MiB refused for this wide pass (%zu layout moves "
                              "during the grow); the callers fall back to their raw allocations until the "
                              "pass ends\n", device, (double) size/1048576.0, s.wide_aux_race_n);
            }
            return nullptr;
        }
        if (hi > s.boundary) {
            s.boundary = hi;
            for (auto it = s.arena_free.begin(); it != s.arena_free.end(); ) {
                const size_t f_off = it->first;
                const size_t f_end = f_off + it->second;
                if (f_end <= s.boundary) {
                    it = s.arena_free.erase(it);
                } else if (f_off < s.boundary) {
                    const size_t keep_off = s.boundary;
                    const size_t keep_sz  = f_end - keep_off;
                    s.arena_free.erase(it);
                    s.arena_free[keep_off] = keep_sz;
                    break;
                } else {
                    ++it;
                }
            }
        }
        const size_t want2 = ggml_cuda_slab_up(size, s.unit);
        s.wide_live[off] = want2;
        s.wide_aux_size += want2;
        if (gen_out != nullptr) {
            *gen_out = s.wide_aux_gen;
        }
        return (void *) (uintptr_t) ((char *) s.base + off);
    }
    return nullptr;
}

// wip/slab-transient-absorption: is the wide band available (slab live AND the wide view armed)?  The
// prefill-only scratch users gate on this so a decode/verify graph (ring disarmed) keeps the workspace pool.
bool ggml_cuda_slab_wide_available(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    const ggml_cuda_slab & s = g_slabs[device];
    return s.inited && s.wide_armed;
}

// The current generation of the wide-phase auxiliary region.  A caller that caches a pointer from
// `ggml_cuda_slab_wide_aux_alloc` must re-acquire when this changes.
size_t ggml_cuda_slab_wide_aux_gen(int device) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    return g_slabs[device].wide_aux_gen;
}

// LIFO release of a wide-phase auxiliary block (the QSA3 prefill workspace, allocated and freed around one
// op launch).  Only the block at the top of the stack is popped; anything else leaves a hole that the wide
// drop reclaims, so a non-LIFO caller is safe, just less efficient.  When the stack empties, the region is
// re-based on the next allocation and the generation is bumped (no live pointer can exist at that point).
// Release one wide-aux block.  `g_slab_mutex` must be held; no ROCm call.
//
// The block's OWN size comes from the live map, not from the caller, so a free can never corrupt the stack
// and the region shrinks to the extent of the highest block that is still live.  (A bump stack that only
// pops its exact top turns every out-of-order free into a permanent hole; see `wide_live`.)
static void ggml_cuda_slab_wide_aux_free_locked(ggml_cuda_slab & s, void * ptr, size_t size) {
    GGML_UNUSED(size);
    if (ptr == nullptr) {
        return;
    }
    if (!s.inited || s.wide_aux_size == 0) {
        return;
    }
    const size_t rel = (size_t) ((uintptr_t) ptr - (uintptr_t) s.base);
    const auto it = s.wide_live.find(rel);
    if (it == s.wide_live.end()) {
        s.wide_n_hole++;
        return;   // not a live block of this region (a stale pointer, or already released at the drop)
    }
    s.wide_live.erase(it);
    const size_t top = s.wide_live.empty()
                     ? 0
                     : s.wide_live.rbegin()->first + s.wide_live.rbegin()->second - s.wide_aux_off;
    if (top < s.wide_aux_size) {
        s.wide_aux_size = top;
        s.wide_n_pop++;
    }
    // The base is RETAINED when the block set empties: the next layer's blocks are the same sizes and land in
    // the same place, so the boundary does not walk a fresh chunk per layer (measured: 8064 -> 11136 MiB
    // over one 15.7k prefill before this, i.e. ~3 GiB of the arena churned per prefill).  `work_alloc`
    // invalidates the base if a wider view would overlap it or if the boundary shrinks below it.
}

void ggml_cuda_slab_wide_aux_free(int device, void * ptr, size_t size) {
    if (ptr == nullptr || size == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    ggml_cuda_slab_wide_aux_free_locked(g_slabs[device], ptr, size);
}

// The context classifies each ubatch (prefill: `n_tokens >= 64`; decode/verify: below) and tells the slab
// here.  The ring itself is still carved with a wip view -- arming is just `boundary >= narrow_floor +
// stage_region` -- but the classification must NOT be inferred from the work request size: for the
// 35B-A3B / GSQ configs the whole compute layout is size-independent (`GRAPH_RESERVE n_tokens=2048` and
// the narrow probe both measure 1280 MiB), so a size test left the prefill at base 0 with
// `boundary == narrow_floor` and `wide_armed == false`.  `work_alloc` reads this flag and places the
// prefill view above the ring.  A no-op for the generic arm/disarm plumbing stays valid for a future
// non-slab allocator.
// The stage region is released on the prefill -> decode transition (see `ggml_cuda_slab_stage_set`), and so is
// the wide-phase auxiliary region: it only ever serves a wide pass, so a decode-only stretch returns its
// bytes to the arena.  A cached FA staging pointer is validated against `wide_aux_gen` before use.
void ggml_cuda_slab_stage_set(int device, bool arm) {
    std::lock_guard<std::mutex> lock(g_slab_mutex);
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    ggml_cuda_slab & s = g_slabs[device];
    const bool was = s.stage_requested;
    s.stage_requested = arm;
    if (arm && !was) {
        ggml_cuda_pool_wide_refused_reset(device);   // per-pass diagnostic (reported at the drop)
        // A prefill layout that fits the existing (narrow) compute buffer is not re-placed by the graph
        // allocator, so `work_alloc` never reaches its own re-carve.  Re-derive the requested region on
        // the narrow -> wide transition here so `llama_context` sees `slab_stage_region() > 0` and drops
        // the narrow buffer, forcing the wide view above the ring even when the size is unchanged.
        if (s.inited && s.narrow_floor > 0 && s.stage_region == 0) {
            s.stage_region = ggml_cuda_slab_stage_candidate(s, s.narrow_floor, device);
            s.stage_slots  = ggml_backend_cuda_context::h2d_stage_slots();
            s.stage_used   = 0;
        }
    }
    const bool transition = was != arm;
    if (transition && s.inited) {
        // wip/slab-transient-absorption: the prefill -> decode transition is the point where the wide
        // band (stage + wide compute + FA staging) is about to be handed back to the arena, so it is the
        // right place to report what the prefill actually claimed and what is free outside the slab.  It
        // is logged BEFORE the auxiliary region is cleared so the wide_aux figure is the prefill's.
        // `ggml_cuda_slab_log_stats_locked` gates itself on GGML_CUDA_SLAB_STATS.
        ggml_cuda_slab_log_stats_locked(device, arm ? "wide-arm" : "wide-drop");
    }
    if (transition) {
        // TODO #70: one wide pass has ended -- the next one gets its own wide-aux growth decision, so a
        // region that was starved under this pass's layout is retried rather than written off for the run.
        s.wide_aux_denied_want = 0;
        s.wide_aux_denied_n    = 0;
        s.wide_aux_race_n      = 0;
    }
    if (!arm) {
        // The live set must not outlive the region it describes.
        s.wide_live.clear();
    }
    if (!arm && s.wide_aux_size > 0) {
        // The next `work_alloc` shrinks the boundary back to the narrow floor, returning the region to
        // the arena.  Bump the generation so a stream's cached FA staging pointer is re-acquired rather
        // than read after the arena has taken the bytes.
        s.wide_aux_off  = 0;
        s.wide_aux_size = 0;
        s.wide_aux_gen++;
    }
    if (!arm) {
        // wip/slab-transient-absorption (step 2b) TRIPWIRE: the workspace pool serves large prefill
        // allocations from this band and returns them on free, so NOTHING may still hold a band block
        // here -- the bytes are about to go back to arena tables that a later prefill overwrites.  A
        // non-zero count means a retained site (an activation cache, a comm scratch, ...) was not pinned
        // with `ggml_cuda_pool_wide_pin`: the delivery would be a silent use-after-free, so say so loudly
        // (not gated on GGML_CUDA_SLAB_STATS).
        const size_t live = ggml_cuda_pool_wide_blocks(device);
        if (live > 0) {
            GGML_LOG_WARN("POOL_WIDE_LEAK dev=%d blocks=%zu bytes=%.1f MiB still live at the wide drop: a "
                          "pool allocation outlived the prefill band (pin the retained site)\n",
                          device, live, (double) ggml_cuda_pool_wide_bytes(device) / 1048576.0);
        }
    }
}

// --- Phase-2 (item 6b): state accessors for the device wrappers kept in ggml-cuda.cu ---
// `g_slab_armed` / `g_slab_compute_enabled` / `g_slab_compute_narrow2` are module-local to the slab.
void ggml_cuda_slab_arm() {
    // r165: this model offloads experts to host memory, so the large all-reduce arm is RCCL's ring
    // rather than the copy engine (a host-offloaded prefill is PCIe-saturated by the expert streaming:
    // Flash-Next IQ4_NL 2 GPU `-ncmoe 20` pp2048 809 vs 604 t/s at `-ncmoe 32` 555 vs 414).  The flag is
    // never cleared: a dense model simply never arms the slab, and a later disarm (a declined cache)
    // does not change where the experts live.  See ggml-cuda.cu's comm_init_auto / select_arm.
    extern bool g_comm_host_experts;
    g_comm_host_experts = true;
    if (g_slab_plain_fallback) {
        return;   // the plain-path fallback (explicit small or AUTO fit failure) took it; never re-arm
    }
    g_slab_armed = true;
}

bool ggml_cuda_slab_plain_fallback() {
    return g_slab_plain_fallback;
}

bool ggml_cuda_slab_plain_fallback_begin() {
    {
        std::lock_guard<std::mutex> lock(g_slab_mutex);
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
            if (g_slabs[d].inited) {
                return false;   // a live slab on another device owns its mappings; leave the global model alone
            }
        }
    }
    g_slab_armed         = false;
    g_slab_plain_fallback = true;
    return true;
}

// Undo a previous arm.  The MoE preflight runs at MODEL LOAD (universal, aux 0) and again from `common`
// with the draft/MTP aux; if the second, better-informed call declines the cache (auto floor), the slab
// must not stay armed for a cache that is off (it would withhold the VRAM the decline was protecting).
// Safe only before a slab exists; a live slab is left alone.
void ggml_cuda_slab_disarm() {
    {
        std::lock_guard<std::mutex> lock(g_slab_mutex);
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
            if (g_slabs[d].inited) {
                return;   // a live slab owns its mappings; do not yank the gate out from under it
            }
        }
    }
    g_slab_armed = false;
}

bool ggml_cuda_slab_compute_enabled() {
    return g_slab_compute_enabled && !g_slab_compute_plain;
}

void ggml_cuda_slab_set_compute_plain(bool enable) {
    g_slab_compute_plain = enable;
}

bool ggml_cuda_slab_compute_plain() {
    return g_slab_compute_plain;
}

void ggml_cuda_slab_set_compute_narrow2(bool enable) {
    if (enable && !ggml_cuda_slab_narrow2_enabled()) {
        g_slab_compute_enabled = false;
        g_slab_compute_narrow2 = false;
    } else if (enable) {
        g_slab_compute_enabled = true;
        g_slab_compute_narrow2 = true;
    } else {
        g_slab_compute_enabled = true;
        g_slab_compute_narrow2 = false;
    }
}

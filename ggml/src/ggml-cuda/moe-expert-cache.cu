#include "common-context.cuh"
// wip/moe-expert-cache — Phase 1a foundation.  See moe-expert-cache.h for the contract.

#include "moe-expert-cache.h"
#include "moe-expert-cache-plan.h"
#include "ggml-cuda-moe-cache-hooks.cuh"   // wip/flash-next-prefill: ggml_cuda_device_h2d_gbps()
#include "gtt-expert-store.cuh"
#include "ggml-cuda-vmm.h"
#include "moe-glu-fuse.h"

#include "common.cuh"
#include "common-rdna-host.cuh"
#include "mmvq.cuh"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdint.h>
#if !defined(_WIN32)
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>   // the pool's disk tier: CreateFileA/ReadFile(OVERLAPPED)/FILE_FLAG_NO_BUFFERING
#include <malloc.h>    // _aligned_malloc/_aligned_free (the aligned bounce the unbuffered reads need)
#endif
#include <set>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// int64_t min/max without `std::min`/`std::max` (issue #217).  With HIP on Windows (clang + the MSVC STL)
// clang's force-included `cuda_wrappers/algorithm` and the MSVC STL `<utility>` each define an inline
// template `std::min<long long>` (int64_t is `__int64` there, so the mangled name is the same -- the
// `enable_if` that makes clang's version win overload resolution is not part of the mangling), and a
// translation unit that instantiates both fails to codegen with "definition with same mangled name".
static inline int64_t moe_cache_min_i64(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t moe_cache_max_i64(int64_t a, int64_t b) { return a > b ? a : b; }

// ---------------------------------------------------------------------------------------------
// install this engine's rows of the F1 seam table (patch-restructure T4; LAYER-MAP.md §5.1, FOUNDATIONS.md R3)
// ---------------------------------------------------------------------------------------------
//
// The expert-cache engine owns six rows of `ggml_cuda_moe_cache_ops`: the two pageability probes, the in-place
// serve check, the slab eviction the slab asks for when it moves its boundary, and the two residency figures
// the slab's own stats line and the transport selector read back.  F1 must not call those functions directly
// -- that is the one real dependency inversion this area had -- so the engine fills its rows here, at file
// scope: that runs before `main`, which is what makes the table readable by every graph, and it cannot race
// any caller.  The seventh row (`fattn_kv_pair_native_host`) belongs to the FA family and is installed by its
// own TU; deliberately NOT touched here, because a table is filled per entry, not installed as a whole (a
// whole-struct install with that pointer NULL restores issue #367's flat staging reserve).
namespace {
struct ggml_cuda_moe_cache_ops_engine_install {
    ggml_cuda_moe_cache_ops_engine_install() {
        ggml_cuda_moe_cache_ops_set_source_pageable(moe_cache_source_pageable);
        ggml_cuda_moe_cache_ops_set_upload_pageable(moe_cache_upload_pageable);
        ggml_cuda_moe_cache_ops_set_serves_in_place(moe_cache_serves_in_place);
        ggml_cuda_moe_cache_ops_set_evict_slab_range(moe_cache_evict_slab_range);
        ggml_cuda_moe_cache_ops_set_resident_bytes(moe_cache_resident_bytes);
        ggml_cuda_moe_cache_ops_set_residency(moe_cache_residency);
    }
};
const ggml_cuda_moe_cache_ops_engine_install g_ggml_cuda_moe_cache_ops_engine_install;
} // namespace

// ---------------------------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------------------------


// The kernel stages a token's admitted experts in shared memory before the block cooperatively copies them
// into the arena.  A table can see up to `n_used * n_tok` routed experts in one pass (16 x 16 = 256 at the
// widened band); the admission loop stops admitting once the list is full, so an expert is never marked
// resident without its fill (it stays cold and is served from the host alias instead).
#define MOE_CACHE_POLICY_MAX_FILL 256

// wip/moe-heatmap-persistence: defined after the anonymous namespace (it is used by the global
// `moe_cache_get_stats`/`moe_cache_report`), but called from inside it too.
static void heat_pull_locked();
// P4c: defined at file scope after the anonymous namespace, called from `pool_post_sizing_overflow_locked`.
#if defined(GGML_USE_HIP) && defined(_WIN32)
int64_t ggml_hip_win_available_ram_bytes();   // GlobalMemoryStatusEx (wddm-mem.cu)
// The adapter's NON-LOCAL (system-memory) segment group for this process -- what a pinned host allocation is
// charged against on Windows, and NOT the same figure as `ggml_hip_win_available_ram_bytes()` (issue #274).
// `avail_res_mib` is the figure a pinned pool has to stay under: past it `hipHostMalloc` does not refuse
// cleanly, it stalls and trips a WDDM TDR (r493).
bool    ggml_hip_win_shared_mem_budget(int64_t * budget_mib, int64_t * avail_res_mib, int64_t * resident_mib);
// The loaded HIP runtime module (`amdhip64_7.dll`) and whether it is the Windows driver's System32 copy
// rather than the ROCm/TheRock runtime shipped beside the binary (issue #278, r233).
bool    ggml_hip_runtime_module_info(char * path_out, size_t path_cap, bool * system_dir_out, int * version_out);
void    ggml_cuda_win32_flush_active_comm(int kind);
#endif

namespace {

// A pool file descriptor: an `int` on POSIX and a pointer-sized `HANDLE` on Windows, where `int` is 32-bit
// and would truncate it.  Declared here (not with the I/O helpers below) because the table and pool structs
// carry one.
#if defined(_WIN32)
typedef intptr_t pool_fd_t;
#else
typedef int      pool_fd_t;
#endif

// wip/host-expert-tier: the loader opens the persisted prior BEFORE it places any host-expert tensor (see
// `moe_cache_heat_open` at the bottom of this file), which is earlier than the first
// `moe_cache_set_host_source` call.  The definition is in this anonymous namespace, so the declaration has
// to be too (a file-scope `static` declaration of the same name is a DIFFERENT entity, and every call
// becomes ambiguous).
static void heat_map_open_locked(const char * model_path);

// issue #471: can this table's weight TYPE be served through the slot remap at all?
//
// The remap hands the op an id space of `0 .. slots-1` (arena slots) plus a COLD space `slots + e` (an expert
// with no slot, read in place from the pinned master / pool).  That cold seam is implemented by ONE kernel:
// the routed-expert MMVQ (`mul_mat_vec_q_moe_launch`, mmvq-moe.cu).  Every other kernel the routed op can
// dispatch to -- MMVF, MMB, MMQ, and the sorted per-expert fallback -- indexes the compact arena with
// whatever id it is handed, so a cold id there reads PAST the arena: silent garbage, not a fault.
//
// So a table is remap-servable only when its type is a type that kernel is instantiated for.  Anything else
// (BF16 / F16 / F32, and the TQ types mmvq.cu does not instantiate) must be served as IDENTITY -- its FULL
// slot count, raw routing ids over a byte-for-byte mirror -- or not served at all.  This is not academic:
// an unsloth "UD" quant keeps its LAST layer at higher precision, so a `--cpu-moe` Q8_K_XL Gemma-4 carries
// two BF16 expert tables among sixty Q8_0 ones, and the cache took those two over and emitted `<unused*>`.  Keep
// this list identical to the `GGML_CUDA_MMVQ_MOE_INSTANTIATE` block in mmvq-moe.cu.
static bool moe_cache_type_remap_servable(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:    case GGML_TYPE_Q4_1:   case GGML_TYPE_Q5_0:   case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:    case GGML_TYPE_MXFP4:  case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:    case GGML_TYPE_Q3_K:   case GGML_TYPE_Q4_K:   case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S:   case GGML_TYPE_IQ1_M:  case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:   case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:  case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

// wip/host-expert-master-drop (TODO #55): one pinned, one-host-expert staging entry for a PAGEABLE master
// (see `expert_host_src`).  `busy` means a device copy is reading it, so it must not be rewritten until
// `ev` signals.
struct bounce_t {
struct table_t {
    int         layer       = -1;
    std::string role;
    int         n_experts   = 0;
    int         split_axis  = -1;   // -1 = whole expert; 0/1 = the master axis this slice was split on
    bool        cold_safe   = true; // false: the host geometry is not representable by a single UVA read
    // issue #471: this table's weight type is not one the routed-expert MMVQ kernel serves, so its remap can
    // carry no cold id (`moe_cache_type_remap_servable`).  Such a table is placed at its FULL slot count so
    // the identity fast path serves it from a byte-for-byte mirror, or it runs uncached -- never at a partial
    // count, which is the arena-plus-remap state its type cannot resolve.
    bool        need_full   = false;
    // wip/fix-gemma-4 (TODO #77/C): a FUSED table under `-sm tensor` (gemma4 `ffn_gate_up_exps`, whose
    // device slot is `[gate_slice | up_slice]`).  The slot is assembled by concatenating these host
    // ranges in order; `n_slices == 0` means the historical single slice (`src_off`/`host_pitch`).
    int         n_slices    = 0;
    std::string src_path;
    bool        src_known   = false;
    // wip/host-expert-master-drop (TODO #55): the file the pool-backed master came from, opened lazily for
    // the bounce path in `MOE_HOST_POOL_DIO` mode (the only mode where the bounce reads the disk instead of
    // the mapped page cache).
    pool_fd_t   src_fd      = -1;
    const void * host       = nullptr;
    void *      host_dev    = nullptr;  // device-accessible alias of `host` (UVA), Phase 1b cold reads
    bool        host_dev_bound = false; // the alias was resolved (or ruled out) once
    // TODO #271: this table's PREFILL STAGING decline has been recorded (once per table, for the exit
    // census).  A declined table's whole-table upload stays on the scheduler's own path, so it is not
    // staged and not counted in the staging census -- which is exactly how 50 of 144 tables stayed
    // invisible on a pinned master.  See `stage_decline_note`.
    bool        stage_declined = false;
    bool        host_pinned = false;    // `host` is pinned (cudaHostGetDevicePointer succeeded): the in-place reads need it
    // wip/host-expert-master-drop (TODO #55): pinned per-table bounce ring for a PAGEABLE master, grown on
    // demand (see `expert_host_src`).  Empty for a pinned master.
    int         device      = -1;       // CUDA ordinal that owns (allocates and reads) this table's arena

    int         slots       = 0;        // 0 => disabled (no budget / alloc failed)
    bool        primed      = false;    // registered on a previous (uncached) pass
    bool        allocated   = false;    // arena decided (allocated, or deliberately 0 slots)
    void *      arena       = nullptr;
    // OPEN 2: when the arena is VMM-backed, `arena` is a RESERVED VA range that stays valid for the
    // table's life (only physical is unmapped on a yield and re-mapped on a re-arm), and
    // `arena_reserved` is its size.  0 for a legacy cudaMalloc arena.
    bool        arena_in_gtt   = false;
    std::vector<int32_t> slot_expert;   // slots -> expert id, -1 empty
    std::unordered_map<int32_t, int32_t> expert_slot;
    // The table's SEMANTIC role (`sem_role` of the host master: "ffn_up_exps.weight", ...).  The alias
    // guard compares it on every consumer lookup, so a scheduler buffer reused for a sibling role of the
    // same layer can never resolve the wrong table (TODO #336).
    std::string sem;
    bool        slot_dirty  = false;    // a slot changed since the last device-map upload
    std::vector<int64_t> count;         // per expert, decaying LFU counter (uses while RESIDENT)
    std::vector<int64_t> ghost;         // per expert, decaying demand counter (uses while NON-resident)
    std::vector<int64_t> last;          // per expert, last use (per-table clock)

    int64_t     last_decay  = 0;
    int64_t     hits        = 0;
    int64_t     misses      = 0;
    int64_t     fills       = 0;
    int64_t     evictions   = 0;
    bool        alloc_failed= false;
    // issue #274: the once-per-table report of a FAILED fill (a failure used to be silent apart from a
    // per-occurrence warn, and the slot stayed resident).
    bool        fill_fail_warned = false;
    // A table whose fills have FAILED is not servable: the eager take-over and the consumer must decline it
    // wholesale from then on (the same policy `alloc_failed`/`!moe_cache_has_arena()` already use), because a
    // take-over that still emitted a remap would skip the scheduler's `input_cpy` copy AND the arena holds
    // nothing -- measured as corrupt greedy text on the issue-#274 forced-failure arm.  One failed fill is
    // enough: a source that failed once (no pool, no bounce, no mapping) does not come back.
    bool        fill_failed  = false;
    // Diagnostic counter for `MOE_HOST_POOL_FILL_FAULT=late` (see `pool_fill_fault`): how many times THIS
    // table's demand path asked for a source, so the fault can be "this table is already warm".
    int32_t     fill_src_calls = 0;
    // Session 7 identity fast path: slots == n_experts, slot == expert, the whole table was copied
    // in at sizing time, and the consumer reads the arena with the raw routing ids (no remap, no
    // per-token host routing readback).
    const void * taken_cpy  = nullptr;

    // TODO #388: in-place consume of a STAGED table.  A transport can land this device's whole table slice in a
    // ring slot (`stage_input` under `-sm tensor`) and hand the cache an identity view of it, so the consuming op
    // reads the slot instead of the arena and the transport's drain copy disappears.  Set for ONE graph
    // execution and cleared by the transport when that graph's launches are queued, never shared between graphs.
    int64_t     pf_pass           = 0;
    int64_t     pf_used_bytes     = 0;
    int64_t     pf_read_bytes     = 0;
    int64_t     pf_arena_bytes    = 0;
    int64_t     pf_held_bytes     = 0;
    int64_t     pf_fallback_bytes = 0;

    // slot-remapped ids for the most recent routing (device), and its shape.
    int32_t *   remap_dev   = nullptr;
    int64_t     remap_cap   = 0;        // capacity in int32 elements
    int64_t     remap_n_used= 0;
    int64_t     remap_n_tok = 0;
    std::vector<int32_t> remap_host;    // persistent staging (the async H2D must not race its source)
    std::vector<int32_t> hook_experts;  // the routing the hook last consumed (read-check only)
    // Sync-free decode device remap (GGML_MOE_DEVREMAP): expert -> slot map (slots + e = cold) on the device, its
    // pinned staging, and the previous call's routing written back by the remap kernel into mapped pinned memory.
    int         dr_device   = -1;
    int64_t     dr_cap      = 0;
    int32_t *   dr_map_dev  = nullptr;
    int32_t *   dr_map_host = nullptr;
    int32_t *   dr_lag_host = nullptr;
    int32_t *   dr_lag_dev  = nullptr;
    cudaEvent_t dr_map_ev   = nullptr;
    cudaEvent_t dr_lag_ev   = nullptr;
    int64_t     dr_lag_n    = 0;
    int64_t     dr_lag_nused = 0;   // n_used of the lagged call (its decay_call_locked step)
    int32_t     dr_lag_seq  = 0;
    bool        dr_lag_flag = false;
    bool        dr_map_ok   = false;
    bool        dr_failed   = false;
    // TODO #269: this table's cold source at sizing was a host pool that COVERS it (every expert has a
    // resident pool slot), so the remap's cold ids can be `slots + pool_slot`.  Decided once, at sizing:
    // it is a per-shape constant for a graph capture, and (see `pool_rerank_from_heat_locked`) a covering
    // pool's layout is write-once, so a cold id stays valid for the life of the run.
    bool        dr_pool_ok  = false;
    const void * dr_pool_ptr = nullptr;      // sub-mirror L2 pool pointer + generation reflected in dr_map_dev
    uint64_t     dr_pool_gen = 0;
    void *       dr_last_stream = nullptr;   // only when both match, so a launch never touches another context's table

    // Prefill residency snapshot (PRS): a small device copy of
    // `expert_slot` (-1 = not resident) consumed ONLY by the prefill staging kernel.  It is rebuilt from
    // the authoritative host map (immutable while in use), never mutated by the decode path, and is not
    // the removed device-remap policy.  Rebuilt when the cache write generation moves, the arena moves,
    // or the slot count changes (a slab stand-down/re-arm invalidates it).
    int32_t *   prs_dev     = nullptr;
    int64_t     prs_n       = 0;        // allocated elements
    uint64_t    prs_gen     = 0;        // `g_write_seq` the current snapshot reflects
    void *      prs_arena   = nullptr;  // arena base the snapshot was built against
    int         prs_slots   = 0;        // slot count the snapshot was built against
    std::vector<int32_t> prs_host;      // persistent staging (the async H2D must not race its source)

    // Immutable L1-only prefill residency snapshots (`MOE_PREFILL_ZERO_COPY_L1`):
    // Encode ONLY L1 arena slots (>= 0 = arena slot, -1 = not in L1).  Deliberately split into
    // two stream-private buffers mirroring `prs_*` vs `gprs_*`: `l1_prs_copy` is written/read
    // exclusively on `copy_stream` (`moe_cache_stage_table`), while `l1_prs_compute` is
    // written/read exclusively on `compute_stream` (`moe_cache_stage_used_table` /
    // `moe_cache_gather_host`), preventing any cross-stream write/read race.
    int32_t *            gprs_dev  = nullptr;
    int64_t              gprs_n    = 0;
    void *               gprs_arena = nullptr;
    int                  gprs_slots = 0;
    std::vector<int32_t> gprs_host;
    std::vector<int32_t> gprs_last;

    // Provisional slots (MOE_EXPERT_CACHE_PROVISIONAL=1): a pre-filled/loaded expert is "provisional"
    // until it is hit.  While it is, the touch doorkeeper is bypassed for it, so the entry is evictable
    // like an empty slot while still serving hits - the model-both-ways behaviour arbitrary pre-fill
    // needs.  slot_prov_dev is the device mirror; the host vector drives the eager/remap path.
    std::vector<uint8_t> slot_prov;

    // TODO #317 (wip/prefill-in-place-arena P1): the slots a PREFILL pass admitted into.  A prefill pass
    // NEVER evicts a decode resident -- the arena's fills are the expensive, hard-earned thing, and a
    // prefill re-reading the file is bounded while a decode re-reading it is not.  So it fills an EMPTY
    // slot, and when none is left it reuses one of its OWN landing slots (a slot a previous prefill pass
    // filled that decode has never asked for).  A landing expert decode DOES reach is promoted where it is
    // hit (`access_locked`), and from then on it is an ordinary LFRU resident.
    std::vector<uint8_t> slot_land;
    // True while `remap_dev`/`remap_n_used` hold a PREFILL-width remap, so `moe_cache_get_table` may serve
    // the remap path above the band.  Cleared by every decline, by the decode band's own publish, and by
    // anything that frees the remap.
    bool        remap_prefill = false;
    bool        pfip_served   = false;  // census: this table has been served in place at prefill width

    // Cross-token decode/MTP deduplication scratch (MOE_EXPERT_CACHE_DEDUP): generation-stamped
    // table avoids per-call heap allocations and O(n_experts) clears.
    std::vector<uint32_t> dedup_seen;
    uint32_t              dedup_gen = 0;
    std::vector<int32_t>  dedup_used;

    // Prefill seed (MOE_EXPERT_CACHE_PREFILL_SEED=1): per-expert tally of the experts the prefill
    // routing touched, accumulated in `moe_cache_update_host`'s prefill branch and bulk-admitted at
    // arena sizing by `apply_prefill_seed_locked`.  The decode band never uses it.
    std::vector<int64_t> prefill_count;     // [n_experts], 0 until a prefill touches this table
    int64_t     prefill_tokens = 0;         // prefill tokens tallied (reporting)

    // wip/moe-heatmap-persistence (R2): long-horizon per-expert heat, the persistence source.
    // Fed on the DECODE band by the eager path (`moe_cache_update_host`, host ids) and on the PREFILL
    // band by the device tally (`moe_cache_heat_observe`, so the staged path and the identity path
    // are covered).  NOT decayed (unlike `count`/`ghost`) - it is a workload prior, not eviction state.
    std::vector<uint32_t> heat;             // [n_experts], saturating
    // TODO #88: the DECODE-band part of `heat`.  `heat` is one counter fed by both bands, and a prefill
    // ubatch routes ~n_tok experts, so on a long prompt the prefill outweighs the decode by tens of times
    // and the ranking degenerates toward "nearly every expert is hot".  The ARENA serves the
    // decode/verify band only, so its seed is ranked by THIS vector (`heat_rank_vec`); the host pool
    // stages whole tables for prefill and keeps using the combined one.  Measured on a real trace: a
    // decode-only prior covers 95.3 % of the decode mass where the combined one covers 80.3 %.
    std::vector<uint32_t> heat_dec;         // [n_experts], saturating
    // The part of `heat` already folded into `g_heat_loaded`.  The persisted prior is loaded *into*
    // `heat` at registration, so without this the save's merge re-added the whole running total at every
    // flush: the map doubled per flush, saturated at 0xffffffff within ~6 flushes of a server session,
    // and every heat-driven ranking silently degenerated to expert-id order (measured 2026-10-17).
    std::vector<uint32_t> heat_merged;      // [n_experts], saturating
    std::vector<uint32_t> heat_dec_merged;  // [n_experts], saturating (TODO #88)
    uint32_t *  heat_dev  = nullptr;        // device mirror for the prefill tally (lazy, fail-soft)
    uint32_t *  heat_dec_dev = nullptr;     // device mirror for the sampled identity DECODE tally (TODO #88)
    int64_t     heat_dev_cap = 0;           // capacity in elements
};

// TODO #88: the band a heat-driven arena decision ranks by (defined with the heat-map code below).
static const std::vector<uint32_t> & heat_rank_vec(const table_t & t);

std::mutex                          g_mutex;
std::vector<table_t>                g_tables;
// Stable registration key: (host master weight, device).  It must not be the tensor the op reads
// (`weight_cpy`): the graph allocator reuses those pointers across layers, so the consumer alias map
// below is re-pointed on every hook call while registration stays fixed.
std::map<std::pair<const void*, int>, int> g_key_to_id;
// Consumer alias: the tensor the op actually reads (the redirected `input_cpy`, or a per-device simple
// tensor under `-sm tensor`) -> table.  Refreshed each hook call.
std::unordered_map<const void*, int>       g_alias_to_id;
static std::map<std::pair<const void *, int>, int> g_dr_key_to_id;   // (host master, device) -> table (device remap)
std::set<std::pair<const void*, long long>> g_heads_zeroed;   // (buffer, expert_bytes) whose expert heads were zeroed once
// Semantic key (layer, normalized role, device) -> table.  Robust under `-sm tensor`, where the
// per-device simple tensor a hook saw may be a different pointer than the one the op reads after a meta
// graph rebuild: the consumer falls back to this when the pointer alias misses.
std::map<std::tuple<int, std::string, int>, int> g_sem_to_id;

// issue #471: latch `need_full` on a table whose type the slot remap cannot serve (see
// `moe_cache_type_remap_servable`).  Called once per registration, so it also states the consequence: the
// table is placed at its FULL slot count and served as identity, or it runs uncached (the scheduler's
// whole-table copy, exactly as with the cache off).  Without the line the placement is the only evidence,
// and it looks like an ordinary shortfall.
static void mark_type_pinned_locked(int table, ggml_type type) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (table < 0 || table >= (int) g_tables.size()) {
        return;
    }
    table_t & t = g_tables[table];
    if (t.need_full) {
        return;
    }
    t.need_full = true;
    GGML_LOG_INFO("%s: layer=%d role=%s: %s expert tables are not served by the routed-expert MMVQ kernel, so "
                  "the slot remap can never name a cold expert of them (issue #471): the table is pinned at its "
                  "FULL slot count (identity) and runs uncached if that does not fit\n",
                  __func__, t.layer, t.role.c_str(), ggml_type_name(type));
}

// wip/host-expert-dio-cache Phase 1: host tensor data pointer -> on-disk source.  Populated by the
// loader only when `MOE_HOST_POOL_MIB > 0`; later phases open the file lazily and fill the pool from it.
struct host_src_t {
    int         n_experts   = 0;
std::unordered_map<const void *, host_src_t> g_host_src;
// wip/host-expert-dio-cache Phase 2: a bounded, pinned host tier (L2) that is the GPU-readable BOUNCE
// BUFFER between the page cache and the VRAM arena.  One pool per host tensor, keyed by `t.host`,
// holding WHOLE host experts (so a refill is one contiguous read and every per-device slice can be
// served from the same slot); LRU eviction.  Fills read the GGUF BUFFERED (through the page cache, the
// default) so a miss is a RAM read, not disk; `MOE_HOST_POOL_DIO=1` forces O_DIRECT as a debug fallback.
// The arena fill in `access_locked` sources a pool slot and the GPU never reads the pool (invisible L2);
// the full pinned master stays for now (Phase 3 removes it).
// rNNN: the ALIGNMENT the placement reads are aligned TO.  Every pool reserves this much slack at both ends and
// shifts its base by `file_offs % POOL_PLACE_ALIGN`, so `base` is address-congruent to the tensor's file offset
// and an O_DIRECT read lands in the pool directly (see `pool_dio_read`'s congruent branch).  4096 is XFS/ext4's
// `st_blksize` here and the granularity the NVMe path wants; a filesystem that reports a LARGER alignment simply
// keeps the whole-blob bounce (the fill checks the congruence against the fd's real alignment, never this value).
struct host_pool_t {
    char *      base        = nullptr;   // cudaHostAlloc(portable|mapped), slots * host_bytes
    // rNNN: the ALLOCATION start.  `base` is shifted from it by `file_offs % POOL_PLACE_ALIGN` so the pool's
    // address is CONGRUENT to the GGUF tensor offset for every slot -- which is what lets a placement read go
    // straight into the pool instead of bouncing through an aligned buffer and then memcpying the whole expert
    // (see `pool_dio_read`).  The slack (`2 * POOL_PLACE_ALIGN`) also absorbs the alignment round-out at the
    // mirror's two ends, so the covering fill is ONE aligned window over the tensor.  Keep this for free/munmap/
    // register: `base` must never be handed to a CUDA allocator or `cudaHostRegister` (both want the allocation).
    void *      base_alloc  = nullptr;
    void *      base_dev    = nullptr;   // UVA device alias of `base` (== base under UVA); the cross-device
                                         // fill source (a plain H2D from `base` on another ROCm context is
                                         // treated as pageable and crashes in the runtime's staging memmove)
    int         slots       = 0;
    int         n_experts   = 0;
    pool_fd_t   fd          = -1;
    // wip/host-expert-master-drop (TODO #55): the host tensor this pool belongs to when it is backed by
    // the read-only model mapping.  A miss is then a plain memcpy out of the page cache (no syscall, no
    // second copy) instead of a pread; `MOE_HOST_POOL_DIO=1` still reads the file with O_DIRECT, which is
    // the only mode that bypasses the page cache.  It is the TENSOR BASE (expert `e` at `+ e*host_bytes`),
    // unlike `file_offs`, which is the tensor's offset in the GGUF.
    const void * src_host   = nullptr;
    std::vector<int32_t>                 slot_expert;   // slot -> expert, -1 empty
    std::unordered_map<int32_t, int32_t> expert_slot;
    // Lifecycle per slot (TODO #87): 0 = free (never filled, or handed over and retired),
    // 1 = resident, 2 = retiring (a bulk seed copied it into the arena wholesale, so it is freed once every
    // in-flight copy drains).  There is no reserved/background state: the demand path fills and hands over
    // inline, never off the critical path.
    std::vector<uint8_t>                 slot_state;
    uint64_t                             gen = 1;       // bumped on every slot_expert / slot_state mutation
    // wip/host-expert-split W2: 1 = this slot's content was DEMOTED from the arena (not a promotion or a
    // bulk-layout placement), so a run can answer the question that decides whether the demote pays: how
    // often is a demoted victim used again?  `copies` alone cannot -- a demote never read back is pure waste.
    std::vector<uint8_t>                 slot_demoted;
    // Per (slot, device) in-flight events.  The pool is PROCESS-WIDE, so the same slot can be copied to
    // several devices and every copy must drain before the slot is reused or retired.  Indexed
    // `slot * GGML_CUDA_MAX_DEVICES + device`, nullptr = never used; created lazily on the recording
    // device (a single event per slot + a cross-device record/sync fails with `invalid resource handle`).
    std::vector<cudaEvent_t>             slot_ev;
    std::vector<int64_t>                 last;          // per expert, last use
    int64_t     clock       = 0;
    int64_t     hits        = 0;
    int64_t     misses      = 0;
    int64_t     fills       = 0;
    int64_t     evictions   = 0;
    // r273: can the arena->pool DEMOTE be expressed for this pool at all?  A demote is one contiguous D2H of
    // a whole expert (`pool->host_bytes`) from an arena slot (`t.expert_bytes`), so a `-sm tensor` split (each
    // device owning a SLICE) or a fused/multi-slice table can never do it -- measured: 766 758 declines out of
    // 766 758 attempts on a 2-device tensor split.  Decided ONCE, from the table that builds the pool, and
    // consumed by `pool_sink_active()`: without it the exchange is "engaged" on a table that can never demote,
    // which both reserves slots no demote can use AND (before this fix) retired every promoted expert's pool
    // copy with nothing to refill the vacancy -- 792 321 retirements against 52 704 slots, 701 706 refills,
    // h=0.347, and every host read turned into a page-cache/disk read.
    bool        registered  = false;     // the mmap region above has been pinned
};
// Keyed by the host tensor only: the pool is PROCESS-WIDE (one copy of each whole expert for every
// device), and `MOE_HOST_POOL_MIB` is the total non-swappable budget, split equally over the registered
// host tensors.  Per-(slot, device) events make a shared slot safe to copy to several devices.
// Deliberately LEAKED (a heap object with no destructor): the pool is filled on the critical path, but a
// process-lifetime container that other threads may still be walking while the runtime tears down has
// bitten this code before (`double free or corruption` in `pool_reap_locked` at exit, once the pool became
// the ONLY host source in wip/host-expert-master-drop).  Leaking it costs one map.
std::map<const void *, host_pool_t> & g_host_pools = *new std::map<const void *, host_pool_t>();   // node-based: pointers stay valid
bool    g_pool_enabled     = false;
// wip/host-expert-pool-region (TODO #139): an explicit PROCESS-WIDE budget for the pinned pool, in bytes
// (-1 = no override; the MOE_HOST_POOL_* knobs decide).  The loader sets it from `-lme N` when N is below the
// host expert set: the same non-swappable budget, spent per EXPERT (residency) instead of per TENSOR.
int64_t g_pool_budget_override = -1;
bool    g_pool_requested   = false;  // --host-experts pool (set by the loader before tables are registered)
int     g_pool_rank        = 0;      // MOE_HOST_POOL_RANK: 0 combined | 1 decode | 2 floor+decode
int     g_pool_rank_floor  = 50;     // MOE_HOST_POOL_RANK_FLOOR: the prefill-hot % kept ahead (mode 2)
int     g_pool_ram_pct     = 85;     // MOE_HOST_POOL_RAM_PCT: ceiling on the WHOLE pinned pool, as a % of
                                     //   MemAvailable at the first pool build (0 = no ceiling).  The FRAC is
                                     //   a percentage of the model's host expert set, which says nothing about
                                     //   whether the box can PIN that much: on a tight box an oversized pool
                                     //   makes each table's cudaHostAlloc fail and silently falls back to the
                                     //   per-table bounce (disk reads), so bound it by real RAM instead.
                                     //   85 % (r114, was 80) is the measured knee: on the 30 GiB gfx1100
                                     //   field box the pinned set is 32.6 GiB, so the FRAC wants more than the
                                     //   ceiling allows; 85 % of MemAvailable pins ~2 GiB more of the set and
                                     //   stays clear of swap (see ENVIRONMENT.md).
int64_t g_pool_ram_cap     = -1;     // bytes; -1 = not computed yet
// Which ceiling set g_pool_ram_cap: 0 = MOE_HOST_POOL_RAM_PCT, 1 = MOE_HOST_POOL_WIN32_SHM_PCT,
// 2 = Windows WDDM fallback 30% of MemAvailable (always 0 on non-Windows/non-HIP).
int     g_pool_ram_cap_src = 0;
int     g_pool_ram_cap_win32_pct = 0;
int64_t g_pool_ram_used    = 0;      // bytes pinned by the pools built so far
// wip/host-pool-speed W3: the ceiling's DISTRIBUTION.  The clamp used to shave the REGISTRATION-ORDER TAIL
// down to the one-slot floor, which starved the last ~14 tables of a 144-table model at RAM_PCT 70 and cost
// 40 % of decode for 10 % fewer slots (README §14.6).  Instead the planned total is compared with the
// ceiling ONCE and every table's slot count is scaled by the same factor, so a tightened ceiling now costs
// coverage everywhere instead of killing a few tables.  -1 = the scale has not been decided yet.
double  g_pool_ram_scale   = -1.0;
// r273: the budget arrived as a number the OPERATOR typed (`-lme N`, `MOE_HOST_POOL_MIB`) rather than as a
// resolution of `auto`/FRAC/COV.  An explicit absolute budget is a reservation: MOE_HOST_POOL_RAM_PCT does
// not scale it (a refused pinned allocation reports itself instead), which is what made `-lme 70` mean 70.
bool    g_pool_budget_explicit = false;
int64_t g_preflight_host_bytes = 0;  // Σ host expert bytes over host-expert devices (the AUTO basis)
bool    g_pool_prewarm     = true;   // MOE_HOST_POOL_PREWARM: fill every pool slot when it is built
// wip/host-read-transport (TODO #306, widened): WHICH SOURCE a BUFFERED per-expert host read uses.  The
// delivered code copies out of the read-only model mapping -- one demand fault per 4 KiB page -- and only
// takes the file when O_DIRECT is on.  A mapping fault pays a kernel trap per page (~150 per expert) and
// collapses under memory pressure (measured 273 MiB/s on Linux, ~250 MiB/s on Windows, and <100 MiB/s once
// the page cache is being reclaimed); a buffered `pread` is one syscall per expert and gets readahead.  Both
// arms read the SAME page-cache pages, so the bytes and the output are identical -- only the transport moves.
// `=file` on either knob is the A/B arm; BOTH DEFAULT TO THE DELIVERED MAPPING ARM, so this patch is inert
// unless asked (`file` is a candidate default for the promotion, not this instrument).
bool    g_pool_fill_src_file   = false;  // MOE_HOST_POOL_FILL_SRC=file:   the pool FILL reads the file
bool    g_pool_demand_src_file = false;  // MOE_HOST_POOL_DEMAND_SRC=file: the bounce/demand read does
// wip/host-read-transport DESIGN.md: the ADAPTIVE host-read transport.  `MOE_HOST_POOL_TRANSPORT` (or the
// loader's `--load-mode`, see `moe_cache_set_host_fill_mode`) owns the decision when set; UNSET leaves the
// delivered `pool_decide_dio_locked` heuristic untouched.
//
// The three arms read the SAME page-cache pages into the same buffer, so a transport change can only change
// TIMING -- proven: greedy text `de81b28cab7d` is byte-identical in all four arm combinations.
enum { POOL_TR_MAP = 0, POOL_TR_FILE = 1, POOL_TR_DIO = 2, POOL_TR_N = 3 };
static int     g_pool_tr_mode     = -1;    // -1 unset, 0|1|2 = PINNED arm, 3 = auto (optimistic start + monitor)
static int     g_pool_transport   = POOL_TR_MAP;
static bool    g_pool_tr_applied  = false;
static int     g_pool_tr_switches = 0;
// STALL detection: purely relative -- a read that took K times this arm's own recent mean, N times running.
// No latency in ms and no rate in MiB/s, because both are box-specific guesses.
static double  g_pool_tr_stall_k  = 4.0;   // MOE_HOST_POOL_TR_STALL_K  (x this arm's own mean)
static int     g_pool_tr_stall_n  = 4;     // MOE_HOST_POOL_TR_STALL_N  (consecutive, then switch)
static double  g_pool_tr_ewma_us  = 0.0;   // this arm's mean per-read latency
static int64_t g_pool_tr_reads    = 0;     // reads observed on this arm
static int     g_pool_tr_stalls   = 0;
// THE PROBE-FILL A/B (maintainer decision 2026-11-11: "detect stalls", no hard-coded MiB/s anywhere).  Every
// Nth fill is served by the NEXT arm instead of the current one.  Same bytes, so the pool content is identical
// either way and the sample costs NO extra I/O -- it IS a fill that had to happen.  That makes it an exact A/B
// (two latencies, same bytes, same box, same moment, same cache state) with no ahead-of-time prediction, which
// is impossible in-process: fadvise skips pages the process has mapped and madvise keeps the page cache.
// `MOE_HOST_POOL_TR_PROBE_N` consecutive wins by `MOE_HOST_POOL_TR_PROBE_GAIN` latch the ladder one step, for
// good: a box that fell short once is likely to again, and the page cache a reverse switch would rebuild may be
// the very thing causing the shortfall.  One-way is the DECISION, not an omission.
static int64_t g_pool_tr_probe_every  = 128;   // MOE_HOST_POOL_TR_PROBE_FILLS (0 = off)
static double  g_pool_tr_probe_gain   = 1.5;   // MOE_HOST_POOL_TR_PROBE_GAIN  (the other arm must be X faster)
// The LAST step needs stronger evidence than the first.  `file` is a graceful arm (it populates the page cache,
// which other paths then re-read); `dio` bypasses the cache entirely, so a single-read win can be a mirage --
// measured: under a cold but not starving shape the probe stepped map -> file -> dio on read latency while the
// pinned arms showed the mapping 9 200 MiB/s against file 5 976 on the demand path, and decode lost.  So
// entering `dio` requires `MOE_HOST_POOL_TR_PROBE_GAIN_DIO` (default 3x) or a stall.
static double  g_pool_tr_probe_gain_dio = 3.0; // MOE_HOST_POOL_TR_PROBE_GAIN_DIO
static int     g_pool_tr_probe_n      = 3;     // MOE_HOST_POOL_TR_PROBE_N     (consecutive wins to latch)
static int     g_pool_tr_probe_wins   = 0;
static int64_t g_pool_tr_probe_calls = 0;
static int64_t g_pool_tr_probe_us    = 0;
static int64_t g_pool_tr_impl_us     = 0;
static int     g_pool_tr_samples_bounce = 0;
static bool    g_pool_tr_bounce_seen    = false;

// TODO #87 (1): `MOE_HOST_POOL_DIO` is AUTO by default -- decided once, at the first pool build, from
// MemAvailable vs the host expert set (the same measurement `MOE_HOST_POOL_RAM_PCT` takes).  Buffered fills
// (DIO=0) let the page cache act as an L3, which is worth +90 % decode / +155 % prefill when the set fits;
// O_DIRECT (DIO=1) is right when it does not, because a page cache that cannot hold the set just competes
// with the pinned pool for the same RAM.  `MOE_HOST_POOL_DIO=0|1` forces either arm (and keeps the A/B
// reproducible); the decision and its inputs are logged.
bool    g_pool_dio         = false;  // the EFFECTIVE mode (forced, or decided by `pool_decide_dio_locked`)
bool    g_pool_dio_decided = false;
// r212: the loader's resolved `--load-mode` as a fill mode: 1 = O_DIRECT, 0 = mapped/page-cache,
// -1 = nobody told us (a consumer that is not the CLI loader -> the historical heuristic).
int     g_pool_load_mode    = -1;
bool    g_pool_stage_batch = true;   // MOE_HOST_POOL_STAGE_BATCH=0: one cudaMemcpyAsync per expert for the
                                     //   pool-backed prefill staging (the pre-r114 arm; A/B only)
// wip/host-expert-split W4 (prefill read granularity): the experts of a run that is in NEITHER tier are
// contiguous in the file, so their bytes are ONE read instead of one per expert.  A single 0.6 MiB O_DIRECT
// read is latency-bound on this box (measured 520 MiB/s at depth 1 against 4.2 GiB/s for a 16 MiB read on the
// same drive), and a prefill stages the whole host set per ubatch, so read SIZE -- not the drive -- is the
// ceiling.  `MOE_HOST_POOL_STAGE_SPAN=0` is the kill switch (the pre-W4 per-expert arm) and
// `MOE_HOST_POOL_STAGE_SPAN_EXPERTS` is the chunk size (16 experts ~= 10.9 MiB on the field config).
bool    g_pool_stage_span  = true;   // MOE_HOST_POOL_STAGE_SPAN=0: kill switch for the coalesced read
int     g_pool_stage_span_n = 16;    // MOE_HOST_POOL_STAGE_SPAN_EXPERTS: experts per coalesced read
// The shortest run worth a span read is a CODE CONSTANT, not a knob: it is a property of the read-latency /
// copy-ordering geometry, it is load-bearing (measured at -lme 36: 1 -> 362 t/s, 2 -> 379, 4 -> 331), and a
// deployment that got it wrong would be silently 12 % slower with no symptom to point at.  2 experts is where a
// span stops reading about as many bytes as the single expert it replaces and starts amortising the ring
// bookkeeping; below it the per-expert path is the same shape and pays nothing.
static const int MOE_STAGE_SPAN_MIN = 2;
int64_t g_pool_total_bytes = 0;   // PROCESS-WIDE total budget (split over all registered host tensors)
// wip/host-pool-speed: per-table pool SIZING.  `MOE_HOST_POOL_FRAC` gives every host table the same slot count
// (`n_experts * FRAC/100`), so the pinned bytes go to a table with a long cold tail exactly as to one with a flat
// hot set.  What differs between tables is not their routed mass (a top-k router hands every table `n_used`
// experts per token, so the total is a constant) but its CONCENTRATION: `cov` sizing asks for the slots a table
// needs to hold `MOE_HOST_POOL_COV_PCT` of its own prior mass, fitted to the same total byte budget.  Offline on
// the 122B-A10B trace at FRAC 80 that takes the disk tier from 48.7 to 28.5 MiB per decode token with `h`
// unchanged (`wip/host-pool-speed/tools/pool-sizing-sim.py`, HANDOVER §4/F6).  0 = uniform (default until gated).
int     g_pool_sizing      = 0;      // MOE_HOST_POOL_SIZING: 0 = uniform, 1 = cov
int     g_pool_cov_pct     = 90;     // MOE_HOST_POOL_COV_PCT: the mass fraction `cov` sizing targets
bool    g_pool_cov_fit     = false;  // the one-shot fit has run
std::map<const void *, int> g_pool_cov_slots;   // host tensor -> pool slots (the fit's result)
// wip/host-pool-speed W3: the byte total the fit actually planned.  The RAM ceiling is applied as a
// proportional scale over the SIZING's own plan, so it needs that plan's total as its denominator --
// using the uniform FRAC total instead would scale a ceiling-fitted cov plan a second time.
int64_t g_pool_cov_bytes = 0;
// P4a: overflow-only host pool (L2) sizing (`MOE_HOST_POOL_OVERFLOW_ONLY=1`, default ON; 0 restores legacy
// uniform/cov sizing across all registered host tensors).  Full-VRAM host tensors (`overflow_experts == 0`)
// receive 0 L2 slots (0 MiB pinned RAM), and the existing WDDM-safe L2 byte budget is redistributed
// proportionally across overflowing host tensors only, up to a full mirror (the byte budget still bounds total pinned RAM).
bool    g_arena_sizing      = moe_cache_sizing_default;
// #11c: lift the legacy n_experts - 1 planner cap and allow deterministic cold-tail slot donations
// to graduate full-residency identity layers.  Default ON; PROMOTE_ID=0 restores the legacy cap.
bool    g_decode_dedup      = moe_cache_dedup_default;
bool    g_sizing_applied    = false;
bool    g_sizing_identity_mode = false;
int     g_sizing_min_s      = 0;
int     g_sizing_med_s      = 0;
int     g_sizing_max_s      = 0;
int     g_sizing_n_ident    = 0;
int     g_sizing_n_layers   = 0;
double  g_sizing_uni_pct    = 0.0;
double  g_sizing_plan_pct   = 0.0;
int64_t g_dedup_raw         = 0;
int64_t g_dedup_uniq        = 0;
int     g_shadow_rearm_slots[512]  = {};
int     g_shadow_settle_slots[512] = {};
int     g_shadow_cur_slots[512]    = {};
size_t  g_shadow_settle_avail[512] = {};
bool    g_rearm_need_full[512]     = {};
static std::atomic<int> g_observed_n_used{0};

static inline void moe_cache_note_n_used(int n_used) {
    if (n_used <= 0) {
        return;
    }
    int prev = g_observed_n_used.load(std::memory_order_relaxed);
    while (n_used > prev && !g_observed_n_used.compare_exchange_weak(prev, n_used, std::memory_order_relaxed)) {}
}

// An alias is keyed by a scheduler tensor address, and the graph allocator reuses those addresses across graphs - with
// several devices, for a split input on ANOTHER device.  A lookup that is not preceded by a registration in the same
// graph can therefore hit a stale alias: another layer's table, another device's (its arena/counters are then read
// or written from the wrong GPU - a page fault or garbage, with -sm layer on 2 GPUs), or -- the one the layer and
// device checks cannot see -- ANOTHER ROLE OF THE SAME LAYER (`TODO` #336).
// Only trust an alias whose table is on the calling device, belongs to the op's layer and holds the op's ROLE.
//
// The ROLE check is load-bearing, not belt-and-braces.  A layer's gate/up/down tables share a device and a layer
// number, and a whole layer's routed ops are issued back to back, so the scheduler's copy buffer for
// `blk.43.ffn_down_exps` is routinely reused for `blk.43.ffn_up_exps` (the allocator recycles the split input).
// Without the role the alias resolves the neighbouring role's table, and every consumer acts on it: the take-over
// hook (keyed on the HOST master, so it resolves the RIGHT table) declines `up` because that table is not identity,
// the scheduler fills the copy -- and then the consumer's redirect serves `down`'s ARENA in place, so `up` is read
// out of `down`'s bytes.  Measured (Flash-Next GSQ-IQ3_XXS + MTP, 2 devices `-sm layer`, `-c 32768`): a NaN at
// `blk.43.ffn_up_exps` (-2.1e7 at `down`), one near-tie token flip, and on a VRAM-pressure arm a wholly degenerate
// continuation (`TODO` #335).  `sem_role_matches` compares in place (no allocation, no string build on the
// decode path).
static int64_t g_alias_stale = 0;
// A/B and bisection knob for the role half of the alias guard (`TODO` #336).  Default ON; `0` restores the
// pre-r298 behaviour (device + layer only), which is the arm that reads a sibling role's arena.
static const bool g_alias_role_check = [] {
    const char * e = getenv("MOE_EXPERT_ALIAS_ROLE_CHECK");
    return e == nullptr || atoi(e) != 0;
}();
// Diagnostic fault injection for the take-over repair (`TODO` #335): make the identity take-over break its own
// promise, so `moe_cache_repair_copy` is exercised (see `moe_cache_take_over`).  Never on by default.
//   0 / unset   : off
//   1 / slab    : evict the table's arena via `moe_cache_evict_slab_range`
//   2 / shrink  : stand the table down via `stand_down_table_locked` (B1 repro)
//   3 / release : release all arenas and flip `g_enabled = false` via `moe_cache_release_arena` (B2 repro)
    const char * e = getenv("MOE_EXPERT_TAKEOVER_FAULT");
static void sem_source_range(const char * name, const char * & b, const char * & e) {
    b = name;
    e = name + strlen(name);
    const char * first = strchr(name, '#');
    const char * last  = strrchr(name, '#');
    if (first == nullptr || last == nullptr) {
        return;
    }
    if (name[0] == 's' && first > name + 1 && last > first + 1 && last + 1 < e) {
        bool digits = true;
        for (const char * p = name + 1; p < first; ++p) {
            digits = digits && *p >= '0' && *p <= '9';
        }
        if (digits) {
            b = last + 1;
            return;
        }
    }
    if (last > first + 1 && last + 1 < e) {
        b = first + 1;
        e = last;
    }
}

static bool sem_role_matches(const char * name, const std::string & sem) {
    if (name == nullptr || sem.empty() || sem == "?") {
        return true;   // nothing to compare against: behave as before
    }
    const char * b;
    const char * e;
        if (d != nullptr) {
            b = d + 1;
        }
    }
    for (const char * p = e; p > b + 1; p--) {
        if (p[-1] == '-' && p < e && *p >= '0' && *p <= '9') {
            e = p - 1;
            break;
        }
    }
static int alias_find_checked(const ggml_tensor * key, int device, int layer) {
    const auto it = g_alias_to_id.find((const void *) key);
    if (it == g_alias_to_id.end()) {
        return -1;
    }
    const int id = it->second;
        (device >= 0 && g_tables[id].device != device) ||
        (layer >= 0 && g_tables[id].layer >= 0 && g_tables[id].layer != layer) ||
        (g_alias_role_check && !sem_role_matches(key != nullptr ? key->name : nullptr, g_tables[id].sem))) {
        if (g_alias_stale++ == 0 || (g_alias_stale % 10000) == 0) {
            // Warn on the first, then every 10000th: the guard is doing its job either way, but the
            // magnitude is what tells a one-off (a scheduler address reused across graphs, which is
            // routine) from a runaway (the graphs being re-planned constantly).
            GGML_LOG_WARN("%s: ignoring a stale MoE-cache alias (table device %d layer %d role %s, op device %d "
                          "layer %d); %lld refused so far\n",
                          device, layer, (long long) g_alias_stale);
        }
        return -1;
    }
    return id;
}
bool                                g_enabled    = false;
// wip/apu-expert-gtt P3: this run's ARENA is the GTT store (the UMA tier), not VRAM.  The store allocates the
// tables' slot storage (it is a real allocator now), the movable-boundary slab is never used, and the in-place
// cold read is off -- on an APU the "cold" source is the pageable model mapping, and a GPU read of that is the
// fatal fault, not a slow path (no PageableMemoryAccess, no XNACK).  Set by `moe_cache_preflight_store()`.
bool                                g_gtt_arena  = false;
// wip/apu-expert-gtt P3c: layers whose expert tables are the MTP/nextn HEAD's (see `moe_cache_preflight_store`).
// Sized at their FULL slot count and excluded from the budget the trunk's residency is computed from.
int                                 g_gtt_head_layer[512] = {0};
int                                 g_gtt_n_head_layers = 0;
int64_t                             g_gtt_head_bytes = 0;   // resident bytes the head holds outside `-lme`
// wip/apu-expert-gtt P5 (prefill streaming): the tier's prefill-band fill path.  `MOE_EXPERT_GTT_PREFILL=0` is
// the kill switch and the A/B arm (the delivery's per-expert used-expert copy, which reads every used expert
// out of the pageable mapping).  `MOE_EXPERT_GTT_PREFILL_READERS` is the reader-pool width (tuning).
bool                                g_gtt_prefill      = true;
bool                                g_init_done  = false;
bool                                g_report     = true;
// Teardown snapshot of the report's STRUCTURAL aggregates (tables/slots/arena, hits/misses/fills/evictions and
// the host pool's tensors/slots/pinned bytes).  `moe_cache_report` is an `atexit` hook and the model teardown
// (`moe_cache_forget_all`) un-sizes the cache first, so without this every run ends with
// "tables=0, slots=0, arena=0.0 MiB" and "host pool (L2): 0 tensors, 0 slots, 0.0 MiB pinned" -- in BOTH modes,
// which reads as "the pool never activated" (it cost one full investigation, 2026-11-02).  The snapshot is taken
// at the first forget, when every device's tables are still registered, and the report prefers it when present.
struct moe_report_snapshot {
    bool    have      = false;
    int64_t hits = 0, misses = 0, fills = 0, evictions = 0;
    int     n_tables = 0, n_slots = 0;
    int64_t dev_slots [GGML_CUDA_MAX_DEVICES] = {0};
    int64_t dev_arena [GGML_CUDA_MAX_DEVICES] = {0};
    int     dev_tables[GGML_CUDA_MAX_DEVICES] = {0};
    int64_t arena_bytes = 0;
    int64_t n_pools = 0, p_slots = 0, p_hits = 0, p_misses = 0, p_fills = 0, p_evict = 0, p_bytes = 0;
    int64_t head_evictions = 0;
    int64_t head_slots     = 0;
    int64_t head_experts   = 0;
    int     head_tables    = 0;
    // wip/apu-expert-gtt P5: the per-layer prefill read bytes, so the report can give the distribution the plan
    // asks for ("the census's per-layer read bytes") after the tables are gone.
    std::vector<int64_t> pf_reads;
};
static moe_report_snapshot g_report_snap;
// issue #274 follow-up (@DanoPTT): the exit census is printed ONCE, by whichever teardown reaches it first --
// `moe_cache_forget_all` (while the caller's log is still open) or the `atexit` hook (a run with no teardown).
// On Windows the atexit hook runs after `main` has returned and llama-server's async log is already gone, so
// the forget path is the one an operator actually sees.
static bool g_report_printed = false;
bool                                g_fill       = false;   // opt-in: copy the master into the slot
int                                 g_device     = -1;
int                                 g_unified    = 0;      // MOE_EXPERT_CACHE_UNIFIED: allow the arena on a shared host/device pool
bool                                g_preflight_done = false; // the early auto floor decision has run
int64_t                             g_min_mib    = 0;      // auto: decline the arena below this many MiB/run
int                                 g_min_res_pct= 0;      // auto: decline the arena below this percent of the host experts
int                                 g_slots_hint = 0;    // 0 => derive from budget
int64_t                             g_arena_bytes= 0;
// wip/flash-next-prefill: a lock-free mirror of `g_arena_bytes`, i.e. the RESIDENT expert bytes, PER DEVICE.
// The slab's stats line is per device and the cache calls into the slab with `g_mutex` held, so the slab must not
// take `g_mutex` back (`moe_cache_resident_bytes`).  Every mutation of `g_arena_bytes` syncs the mirror for its own
// device; the total is the sum, which on a tensor split is NOT the device's residency (each device holds a shard)
// -- the single `g_arena_bytes` cannot answer that, which is why the mirror is an array and why the census'
// `resident=` is process-wide while the slab's is per device.
static int64_t                      g_arena_dev_bytes[GGML_CUDA_MAX_DEVICES] = {};
static std::atomic<int64_t>         g_arena_dev_bytes_mirror[GGML_CUDA_MAX_DEVICES];
// wip/flash-next-prefill: the transport selector's input, mirrored lock-free for the same reason as the residency
// figure -- it is read once per host-weight input of every split, and `g_mutex` is held for whole-table fills, so
// taking it in that path would stall the fill pipeline.
//
// `covered` needs NO mirror of its own -- it is exactly `g_arena_dev_bytes`, the per-device resident figure
// `arena_bytes_delta` keeps O(1) (covered = sum(slots x expert_bytes) = the resident bytes; the arena's capacity IS
// what the cache keeps).  The host total only changes when a table is REGISTERED (`g_tables` never shrinks), so it
// is refreshed there and read here.  Both are therefore O(1) per change.
static std::atomic<int64_t>         g_res_host_mirror[GGML_CUDA_MAX_DEVICES];
static void residency_host_refresh_locked(int device);
static inline void                  arena_bytes_changed(int device) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        g_arena_dev_bytes_mirror[device].store(g_arena_dev_bytes[device], std::memory_order_relaxed);
    }
}
// One table's residency moved: keep the total (the census' figure) and this device's share (the slab's) in
// step, and clamp both at 0.  Callers hold `g_mutex`.
static inline void arena_bytes_delta(int device, int64_t slots, int64_t expert_bytes, int sign) {
    const int64_t d = slots * expert_bytes * (int64_t) sign;
    g_arena_bytes += d;
    if (g_arena_bytes < 0) {
        g_arena_bytes = 0;
    }
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        g_arena_dev_bytes[device] += d;
        if (g_arena_dev_bytes[device] < 0) {
            g_arena_dev_bytes[device] = 0;
        }
    }
    arena_bytes_changed(device);
}
// wip/apu-expert-gtt P3: how many times a table handed its arena BACK (the GTT store's `release`).  A
// steady-state residency arm must show 0: a slot is reused, never returned, and a non-zero count means
// the table set was re-sized under a live graph (the state the tier must not reach).
int64_t                             g_arena_releases = 0;
// OPEN 2 re-arm: the per-layer slot count `alloc_all_locked` settled on, so a later re-arm can restore
// it after a compute-buffer drop returned the VRAM.  -1 = the layer was not cacheable at sizing time.
int                                 g_rearm_slots[512];
bool                                g_steady_rearm    = true;
int64_t                             g_steady_raised   = 0;   // layers whose slot count grew at a drop
int64_t                             g_steady_skipped  = 0;   // drops where the capacity did not grow (no-op)
// wip/arena-steady-sizing: the settle is DEMAND-GATED.  Filling the band the next prefill reclaims is only
// a win when the decode band is actually short of it: on a 2-device `-sm tensor` split the sizing pass
// already holds 437/512 experts per table and covers 99.6 % of the routed mass, so the extra 75 slots buy
// ~0.02 pp of decode and cost a whole-table prefill eviction (measured: prefill 1625 -> 903 t/s, decode
// -5 %).  On a 1-device run the same arena holds 201/512 and covers 86.6 %, so the band is worth +9 %.
// Decide from the PERSISTED decode-band prior at sizing: the mass gain of going to full residency.  A
// growth below `g_steady_min_gain_pp` (1.0 pp) is not attempted; a growth above it is settled to whatever
// the drop actually returns.  Measured static gains: 17.32 pp on 1 R9700, 0.44 pp on the 2-device tensor
// split (which costs 44 % pp to take), 0.00 pp on the 2-device layer split.  `MOE_EXPERT_CACHE_STEADY_REARM=0` still restores the pre-change behaviour exactly.
double                              g_steady_gain_pp  = 0.0; // prior mass the ACTUAL growth buys (pp)
double                              g_steady_full_gain_pp = 0.0; // what full residency would buy (pp, info)
double                              g_steady_min_gain_pp = 1.0;  // threshold (tuning)
bool                                g_steady_allow    = false; // the prior says the band is worth taking
bool                                g_steady_decided  = false; // the first drop made the call
// The count each layer actually SETTLED to (the sizing count is the floor).  Sticky so a drop whose
// capacity is smaller (a second sequence's wider verify band, a live prefill) cannot ratchet the count
// DOWN and start an oscillation: the achieved count is remembered and only a capacity that GROWS retries.
int                                 g_settle_slots[512];
// The arena capacity (min over the layer's devices) at which `g_settle_slots` was achieved.  Growth is
// measured from THIS, not from the sizing capacity, so a shortfall cannot be mistaken for a permanent
// smaller arena: a later drop whose capacity GROWS past it re-derives the count from what the layer
// actually holds.  This is the multi-session guard -- decode plus prefill, then the reverse transition,
// re-arms at the achieved count unless the returned arena really is bigger.
int                                 g_size_slots [GGML_CUDA_MAX_DEVICES];
bool                                g_sized           = false;  // the deferred sizing has run
// WIP moe-upload-overlap: the per-device host-expert bytes the preflight reported, so the deferred
// arena sizing can WAIT until every host table has registered.  Without this, a pass that primes only a
// SUBSET of the host tables latches the sizing on that subset -- e.g. a prefill's bulk ubatch is served
// by the H2D staging transport (which does not register cache tables) while the final 1-token ubatch reaches
// the decode hook and primes only the last host layer.  See `moe_cache_tables_complete_locked`.
int64_t                             g_preflight_device_bytes[GGML_CUDA_MAX_DEVICES] = {0};
// r507: the largest host-expert byte count ever preflighted for this device, never reduced (unlike
// `g_preflight_device_bytes`, which the host pool's takeover lowers as it pins a master).  This is the
// weighting source for a TOTAL budget: it is the split's own outcome, i.e. the same per-device figure
// `model->moe_host_expert_bytes` holds at load, and it cannot be moved by a later pool decision.
bool                                g_preflight_device_seen [GGML_CUDA_MAX_DEVICES] = {false};
// The aux (draft/MTP) estimate the early auto floor last used.  The preflight now runs once at model
// load (aux 0, before the speculative params are known) and again from `common` with the real estimate;
// a LARGER estimate re-runs the floor instead of latching the load-time answer.
static std::set<std::pair<const void *, int>> g_unregisterable_keys;
static void moe_cache_note_unregisterable(const ggml_tensor * weight, int device, int n_experts, size_t expert_bytes) {
    if (weight == nullptr || device < 0 || device >= GGML_CUDA_MAX_DEVICES || n_experts <= 0 || expert_bytes == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_unregisterable_keys.insert(std::make_pair((const void *) weight->data, device)).second) {
        return;   // already subtracted
    }
    const int64_t b = (int64_t) n_experts * (int64_t) expert_bytes;
    if (g_preflight_device_bytes[device] > b) {
        g_preflight_device_bytes[device] -= b;
    } else {
        g_preflight_device_bytes[device] = 0;
    }
}
// Bumped by every entry point that can write an arena or a device slot map (the decode-band hooks, sizing, re-arm,
// eviction).  The cache-aware staging orders its copy stream after the compute stream only when this moved since its
// last staging on that device: during a prefill nothing writes, so the staging keeps overlapping the compute.
std::atomic<uint64_t>               g_write_seq{1};
bool                                g_cold_uva        = false;  // MOE_EXPERT_CACHE_COLD=uva: serve rejected misses from the host alias
// Whole-table staging from the arena (PRS) + pinned host alias.  DEFAULT ON (kill switch
// `GGML_MOE_CACHE_STAGE=0`): the staged bytes are unchanged, so the output is bit-identical and `0`
// restores the plain whole-table upload.
bool                                g_stage_cache     = true;
// Whole-table used-expert prefill staging on the compute stream (`MOE_PREFILL_STAGE_USED=1`, default on;
// `=0` restores the legacy fragmented `copy_experts` loop verbatim).
int64_t                             g_stage_ok        = 0;
// wip/flash-next-prefill: of `g_stage_ok`, the calls served by ONE copy-engine DMA out of the pool's covering
// mirror instead of the staging kernel (or the per-expert bounce).
int64_t                             g_stage_bulk_calls = 0;
int64_t                             g_stage_bulk_bytes = 0;
int64_t                             g_stage_bulk_runs  = 0;   // host DMAs issued by the current fill
int64_t                             g_stage_bulk_runs_total = 0;
int64_t                             g_stage_overfetch_experts = 0;
// Gather accounting (wip/host-pool-speed mechanism (b)): `calls` = gather invocations that returned true,
// `pool` = of those, the ones served from a POOL-backed table (the new third source), `miss_fills` = routed
// experts that were in neither tier and were copied into the destination before the kernel.
int64_t                             g_uploadp_calls   = 0;   // moe_cache_upload_pageable serviced ranges
int64_t                             g_bounce_bytes    = 0;   // pinned ring bytes ever allocated (freed at teardown)
// Demand-fill cost accounting (README §16): wall time spent INSIDE the synchronous fill, split by source, and
// the bytes it moved.  Read against the run's token count to size the overlap/coalesce candidate.
int64_t                             g_fill_read_calls   = 0;   // fills that hit storage (O_DIRECT / pread)
int64_t                             g_fill_read_us      = 0;
int64_t                             g_fill_memcpy_calls = 0;   // fills served by a memcpy out of the mapping
int64_t                             g_fill_memcpy_us    = 0;
int64_t                             g_fill_total_bytes  = 0;   // (bytes; `g_fill_bytes` is the pre-existing traffic counter)
static uint64_t                     g_bounce_seq      = 0;
// issue #274 follow-up (@DanoPTT): the PINNED tier is latched OFF by the first refused `cudaHostAlloc`.  A
// pinned-allocation failure is not a transient on every platform: on Windows ROCm a `hipHostMalloc` refusal
// surfaces as `hipErrorLaunchFailure` and LATCHES process-wide, so every later HIP call (including the fill
// copies and `hipHostFree`) fails too -- one refusal then looks like a cascade of unrelated defects
// (ROCM-33542 / rocm-systems#14578, ROCm/TheRock#9339).  The bounce ring is the last pinned consumer, so its
// first refusal latches: every later source resolution takes the pageable fallback or declines (slow but
// correct) instead of hammering a driver that is no longer answering.  Nothing clears it: a source that
// failed once does not come back (the same policy as `table_t::fill_failed`).
static bool                         g_pinned_off       = false;
// TODO #282: has a ROUTED op reached the cache yet?  `MOE_HOST_POOL_PIN_FAULT=late` keys its latch on this
// as well as on `g_sized`, because sizing moved to REGISTRATION (r254/r292) and a `g_sized`-only latch now
// fires while the pool tier is still being built -- one pool out of 141 on the field config, so the arm
// stopped reproducing the shape it exists for (issue #278: the pools are built, the run is live, and then a
// grow is refused).  The first routed op is the first moment the run is live; the pools are built at
// placement, before it.
static bool                         g_routed_op_seen   = false;
// Why the tier is closed, when it was closed by a run-time decision rather than a refused allocation
// (`MOE_HOST_POOL_PIN=0`, r233).  Null for a real refusal, whose cause is `g_pinned_alloc_err`.
static const char *                 g_pinned_off_why   = nullptr;
static cudaError_t                  g_pinned_alloc_err = cudaSuccess;
// How much pinned memory the pool/ring/span tiers hold: the number that names the platform's real ceiling
// (on the reporter's box it stops at ~9.3 GiB of shared usage whether the machine has 47 or 64 GiB of RAM,
// which is why MemAvailable is not consulted for it).  The bounce and span rings subtract what they free
// (`pinned_tier_release`) on a regrow and at teardown, so this is the LIVE held figure (an earlier monotone
// cumulative counter kept freed regrowth bytes: ~521 MiB on 1x IQ3_S and ~1.59 GiB on 2x Q4_K_M on the
// contributor's Windows box).  The host pool is only freed at model teardown and is not subtracted.
static int64_t                      g_pinned_tier_bytes = 0;
static int64_t                      g_pool_after_latch   = 0;
int64_t                             g_gather_calls    = 0;
int64_t                             g_gather_pool     = 0;
int64_t                             g_gather_fills    = 0;
// issue #368: the HOST BYTES a device gather read -- the one quantity that decides whether a staged whole-table
// fill is worth it, because it is what the gather would move instead.  Staging's only advantage is that the copy
// engine overlaps it, and the overlap can save at most this read, so a fill that moves much more than it has
// nothing left to win (Dano's box: 9x, and staging lost 38 %).  Coverage cannot stand in for it -- coverage is
// the capacity the arena KEEPS, this is what the routing MISSES -- so it is COUNTED, in the gather kernel, where
// the arena/pool/master decision is made.  Device-side because that decision is device-side: the kernel adds one
// `expert_bytes` per expert it reads from host memory, and the host reads it back through a pinned mirror one
// graph later (no synchronize; a one-graph-stale sample is exactly right for a monotone decision input).
int64_t                             g_gather_read_bytes = 0;   // the last COMPLETE snapshot (host, monotone)
int64_t                             g_gather_read_host  = 0;   // the host-side part (neither tier: a bounce copy)
static int64_t *                    g_gather_read_dev[GGML_CUDA_MAX_DEVICES]  = {};   // device counter
static int64_t *                    g_gather_read_pin[GGML_CUDA_MAX_DEVICES]  = {};   // pinned mirror
static void *                       g_gather_read_ev [GGML_CUDA_MAX_DEVICES]  = {};   // after the mirror's copy
int64_t                             g_stage_arena_bytes = 0;
int64_t                             g_stage_host_bytes  = 0;
int64_t                             g_stage_decline_geom = 0;
int64_t                             g_stage_decline_usable = 0;
// Split out of `unusable` (TODO #271) so the number keeps its meaning, "this table will never be staged":
// the priming pass declines by design (the arena does not exist yet), and counting it as unusable made a
// prompt-only run's very first ubatch look like a defect.
int64_t                             g_stage_decline_unsized = 0;
// The deduped per-table record of a staging decline (layer, role, reason), for the exit census.  One entry
// per affected TABLE, not per call: a declined table declines on every ubatch of the prefill.
struct stage_decline_t {
    int         layer = -1;
    std::string role;
    std::string why;
    int         device = -1;   // a tensor split registers one table per device; the reason is the same
};
std::vector<stage_decline_t>        g_stage_declined;
int64_t                             g_stage_decline_nomatch = 0;
// W4 span-read accounting (see `moe_cache_stage_table`): `span_reads` = storage reads issued for a run,
// `span_bytes` = the bytes they covered, `span_experts` = experts a span served, `span_fallback` = chunks
// whose span read came up short and were then served one expert at a time (a short read never fails the
// stage: the mapping is still a valid source, so this is a slowdown and not a correctness event).
int64_t                             g_stage_span_reads    = 0;
int64_t                             g_stage_span_bytes    = 0;
int64_t                             g_stage_span_experts  = 0;
int64_t                             g_stage_span_fallback = 0;
int64_t                             g_stage_span_read_us  = 0;   // time inside the span pread itself
int64_t                             g_stage_span_wait_us  = 0;   // time waiting for a ring buffer's copies
int64_t                             g_span_ring_wait_us   = 0;   // (P5) the same, per prefill-stream call
// wip/apu-expert-gtt P5 (prefill streaming): the census of the tier's prefill-band fill path.  It separates the
// ways a used expert can be served: `arena` (a D2D from the GTT store, no storage read), `read` (a coalesced
// span read of the file) and `fallback` (a per-expert source, i.e. a span the reader could not serve), against
// `used` -- which is exactly what the delivery's used-expert copy reads ("fetch every used expert").
//
// `pass_read`/`pass_used` are indexed by PASS (the Nth prefill stream call a table serves): it is the only way
// to see whether a repeated prompt re-reads bytes the previous chunk already had.
#define PF_PASS_REPORT 8
int64_t                             g_pf_calls          = 0;
int64_t                             g_pf_declined       = 0;
int64_t                             g_pf_used_bytes     = 0;
int64_t                             g_pf_read_bytes     = 0;
int64_t                             g_pf_arena_bytes    = 0;
int64_t                             g_pf_fallback_bytes = 0;
int64_t                             g_pf_pass_used[PF_PASS_REPORT] = {0};
int64_t                             g_pf_pass_read[PF_PASS_REPORT] = {0};
int64_t                             g_pf_head_zeroes    = 0;   // finite-head guard writes (the MMQ over-read)
// TODO #317 (wip/prefill-in-place-arena P1): the IN-PLACE prefill arm's own census.  It replaces the P5 span
// staging on the arena tier, so without these the mechanism is invisible -- a copy removal changes no text.
int64_t                             g_pfip_calls        = 0;   // one per (pass, table) served in place
int64_t                             g_pfip_tables       = 0;   // distinct tables
int64_t                             g_pfip_admits       = 0;   // slot admissions made by a prefill pass
int64_t                             g_pfip_land_reuse   = 0;   // of those, landing slots reused (never a resident)
int64_t                             g_pfip_evicted      = 0;   // of those, COLDEST non-routed residents reclaimed
int64_t                             g_pfip_remap_bytes  = 0;   // remap staging uploaded (int32 elements * 4)
int64_t                             g_pfip_head_zeroes  = 0;   // finite-head guard writes, over SLOT order
int64_t                             g_pfip_declined     = 0;   // tables that kept the scheduler's copy
int64_t                             g_pfip_no_room      = 0;   // declined: would have had to evict a resident
int64_t                             g_pfip_short        = 0;   // declined: a coalesced read came up short
int64_t                             g_pfip_fail         = 0;   // declined: a CUDA call failed
int64_t                             g_pfip_read_bytes   = 0;   // the misses this arm really read
int64_t                             g_pfip_used_bytes   = 0;   // the used set it served (0 copies of it)
int64_t                             g_pfip_us           = 0;   // wall time in the hook
int64_t                             g_pf_fail           = 0;   // a fill failed -> the caller's own copy serves the op
int64_t                             g_pf_span_reads     = 0;   // coalesced spans issued
int64_t                             g_pf_span_bytes     = 0;   // bytes they covered
int64_t                             g_pf_span_fallback  = 0;   // spans the ring could not serve
int64_t                             g_pf_us             = 0;   // wall time inside the hook (issue + read)
int64_t                             g_pf_read_us        = 0;   // wall time waiting for a batch's reads
int64_t                             g_pf_ring_us        = 0;   // wall time waiting for a ring buffer to drain
std::string                         g_pf_verify_silent;        // the first file-vs-mapping mismatch (verify mode)
int                                 g_pf_readers        = 8;   // MOE_EXPERT_GTT_PREFILL_READERS (1 = inline)
int64_t                             g_pf_n_tok_min      = 0;
int64_t                             g_pf_nexp_max       = 0;   // the most distinct used experts one call served
// The per-expert storage read that the span path exists to replace: every `expert_host_src` fill that had to
// go to the file (O_DIRECT) instead of a pool slot or the mapping.  Reported beside the pool fills so the
// prefill band's storage traffic can be read off a counter instead of inferred from a wall clock.
// wip/apu-expert-gtt P4b: the DIRECT fill -- a buffered `pread` straight into the arena slot, no bounce entry
// and no H2D.  Only reachable on the GTT arena tier with the `file` (buffered) arm, because that arm has no
// alignment constraint; `dio` would need the 4096 round-out plus a tail splice, and `map` would need a host
// write ordered behind the slot's previous consumer (the stream-ordered copy gets that for free).
// `MOE_EXPERT_GTT_FILL_DIRECT=0` is the A/B arm and the kill switch.
int64_t                             g_fill_direct_calls = 0;
int64_t                             g_fill_direct_bytes = 0;
int64_t                             g_fill_direct_us    = 0;   // the read itself
int64_t                             g_fill_direct_sync_us = 0; // the ordering drain in front of it
int64_t                             g_fill_direct_capture = 0;  // declined because the stream was capturing
// P4e (the overlap experiment): the drain in front of a direct fill IS the measurement.  A fill that has work to
// hide behind waits for it, so the drain's distribution says how much GPU work is in flight when the demand fills
// are issued -- which is exactly the question "is a fill worker worth building".
int64_t                             g_fill_direct_sync_max   = 0;   // the longest single drain, us
int64_t                             g_fill_direct_sync_1ms   = 0;   // drains >= 1 ms
int64_t                             g_fill_direct_sync_5ms   = 0;   // drains >= 5 ms
int64_t                             g_fill_direct_sync_tokens = 0;  // fills that drained > 100 us
int64_t                             g_bounce_read_calls = 0;
int64_t                             g_bounce_read_us    = 0;
int64_t                             g_bounce_read_bytes = 0;
// wip/host-read-transport: the SAME read served out of the model mapping instead (the delivered arm, and the
// control).  Without it the map arm has no bounce counter at all, so an A/B cannot prove which transport an
// arm actually took (`pool fills:` covers the pool fill, not this one).
int64_t                             g_bounce_map_calls  = 0;
int64_t                             g_bounce_map_us     = 0;
int64_t                             g_bounce_map_bytes  = 0;
int64_t                             g_prs_rebuilds     = 0;   // immutable snapshot refreshes (churn indicator)
int64_t                             g_cold_reaches    = 0;
// Phase 1b fill-vs-cold admission policy (only consulted when a cold read is available):
//   0 = always : fill every miss (LFRU eviction is the whole admission control)
//   1 = value  : fill only if the incoming's decaying DEMAND beats the victim's decaying VALUE
//   2 = touch  : fill only on the expert's 2nd+ use since it was last resident (doorkeeper)
int                                 g_admit           = 0;
int64_t                             g_cold_admits     = 0;  // misses served cold by the admission rule (not by a full/declined table)
int64_t                             g_touch           = 2;  // `admit=touch`: uses since last resident before a fill is allowed
int64_t                             g_takeover        = 0;
int64_t                             g_decline_all     = 0;
// r362 (issue #368): the per-LAYER stand-down / re-arm tally.  `MOE_EXPERT_CACHE_TABLES=1` prints it with
// the per-layer residency map at exit, so "which tables stood down in THIS run" is a reading rather than a
// question: the eviction and re-arm messages carry only counts, and a state that differs run to run differs
// in exactly this set.
std::vector<int64_t>                g_diag_standdown(512, 0);
std::vector<int64_t>                g_diag_rearm(512, 0);
static bool moe_diag_tables() {
    static const bool on = [] { const char * e = getenv("MOE_EXPERT_CACHE_TABLES"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
int64_t                             g_get_ok          = 0;
// TODO #388: the in-place staged consume's own census.  `set` = views registered by the transport, `served` =
// table reads served off a staged slot (one per routed op that resolved one), `declined` = slots the cache owned
// but refused to serve (a geometry it cannot express -- the transport then drained, as before).
int64_t                             g_total_one_expert_bytes = 0;  // sum of one expert per table (the zero-slot reserve)
// TODO #335/#336: how many times a take-over's promise was BROKEN (the table could no longer be served when
// the op that took it over reached its launch, because the slab evicted it in between) and how many of those
// the repair re-filled the skipped `input_cpy` for.  A nonzero `broken` on a run means the scheduler's copy
// would otherwise have been read stale; `repaired` must then equal it (a repair only skips for a table with
// no usable host master or a mismatched copy geometry, which logs).
int64_t                             g_takeover_broken = 0;
int64_t                             g_takeover_repaired = 0;
// issue #327: promises that died at the end of the staging pass that made them, i.e. promises whose consumer
// never came.  Nonzero is NORMAL -- a captured decode graph replays its launches without dispatching, so it
// never reaches the consumer -- and it must NOT be folded into `broken`, which means a repair was owed.  Before
// the pass scoping these were the promises a later pass could mistake for its own.
int64_t                             g_takeover_stale = 0;
// Lock-free count of tables with a live `taken_cpy != nullptr` promise.  Every mutation of `t.taken_cpy`
// goes through `set_taken_cpy_locked` (under `g_mutex`), so `moe_cache_has_pending_promises()` stays exact
// with zero mutex traffic on steady-state passes and stays active even if `g_enabled` flips false mid-pass.
int64_t                             g_pf_fuse[4][2]   = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
int64_t                             g_pf_fuse_mixed   = 0;  // a fused consumer's lanes disagreed on residency (stood down)
// issue #294: the same census for the DECODE/verify-band MoE fusions (mmvf/mmvq).  They used to launch on the
// scheduler's staged copy without asking the cache, and a take-over promise means that copy may never have
// been filled -- so a nonzero IN-PLACE column is also the proof that the fused read really went through the
// arena.  Kinds: 4 = mmvf gate+up+GLU, 5 = mmvq gate+up+GLU (any of the subgraph / bias / shared-expert
// shapes, and the single routed projection folds, which have no gate lane).
int64_t                             g_dec_fuse[2][2]  = {{0, 0}, {0, 0}};
int64_t                             g_dec_fuse_mixed  = 0;
// Fail-soft / --fit interaction (issue #33).  The arena is the LOWEST-priority VRAM consumer: it is
// sized from what is actually FREE at sizing time (after --fit, the compute reserve and the KV cache
// have taken theirs) minus `g_reserve_mib`, so it cannot over-commit and `--fit` does not need to know
int64_t                             g_reserve_mib     = 1024;
// WIP r42 (TODO #42): extra reserve (bytes) for the post-prefill compute layout.  Set at the prefill ->
// decode transition (llama_context), so the arena does not take the VRAM a later compute growth needs.
// Device-global: the compute reserve is the same projection for every device, and the model's device
// list is a single Meta wrapper under -sm tensor, so a per-device set could miss a device entirely.
int64_t                             g_extra_reserve   = 0;
bool                                g_prefill_seed    = false; // MOE_EXPERT_CACHE_PREFILL_SEED=1: warm the arena from the prefill routing
bool                                g_heat_on         = false; // MOE_EXPERT_HEATMAP=1 (WIP R2): tally the long-horizon per-expert heat

// ---------------------------------------------------------------------------------------------
// TODO #318 (`MOE_EXPERT_SEED`): ONE front-loading policy for BOTH expert tiers.
//
// Every tier in this block starts with a bulk fill at sizing: the arena is seeded from the persisted heat
// prior (`apply_heat_seed_locked`) and the prompt tally (`apply_prefill_seed_locked`), and the discrete host
// pool is prewarmed (`pool_prepopulate_locked`) and then re-laid-out as the arena's complement
// (`pool_rerank_from_heat_locked`).  Those fills are all of a size to dominate a small request: measured on
// `soar` (Flash-Next GSQ-IQ3_XXS, `-ncmoe 47 --host-experts pool`, bounded pool) 42.1 GiB / 77 353 mapping
// memcpys of pool prewarm and 24 GiB / 43 710 arena slots at sizing, against a 57-token prompt eval of
// 0.9 s; on `halo` (APU, GTT arena) 75 GiB / ~30 s against 1.3 s.  r266's in-place prefill band removed the
// reason the arena HAD to be pre-populated (the prompt's own used set is what prefill needs), so the
// question is now: which of these fills are a PLACEMENT and which are a SEED?
//
//   * a PLACEMENT is a tier whose slots cover its whole tensor (`slots == n_experts`): its content is not a
//     choice -- every expert has a slot -- so the fill is the placement itself, and deferring it would only
//     move a read that must happen.  On the discrete tier it is also load-bearing: the covering-pool cold
//     source of the device remap (`GGML_MOE_DEVREMAP`) needs every expert live in the pool at sizing, and a
//     pool with holes makes the remap stand down (`devremap_prep_locked` declines).
//   * a SEED is a tier that holds a SUBSET (`slots < n_experts`): the fill decides WHICH experts are hot,
//     and the demand path re-derives that for free as the run uses them.  The persisted prior is still what
//     ranks an eviction (the prefill ladder's `heat_rank_vec`, the pool's `pool_rank_experts_locked`), and
//     ranking needs no fill.
//
// Hence the default (`eager`): the seed IS the prefetch, and deferring it moves the same bytes into the
// request at a worse rate.  Measured on BOTH tiers (r270, see `benchmarks/2026-11-12-expert-seed-policy.md`):
//   * discrete pool 32 GiB / 40 GiB set (soar, gfx1201): `auto` leaves decode flat, but prompt eval goes
//     0.88 s -> 7.2 s on a 57-token prompt, and total storage reads do not move (45 -> 46 GiB);
//   * discrete pool MIRROR (the whole 40 GiB set): `auto` is INERT (13.3 vs 13.6 s TTFT, 49.44 vs 49.17 t/s --
//     the covering tier is placed, and the deferred arena seed is re-earned by the prefill), while `lazy`
//     costs TTFT +5.1 s, prompt eval 0.68 s -> 8.0 s and decode 49.2 -> 40.0 t/s, because a covering pool with
//     holes stands the device remap's cold source down (`devremap_prep_locked`);
//   * APU GTT arena (halo, gfx1151, 70 GiB store of a 79 GiB set): `auto` buys TTFT -39 % (47.8 -> 29.0 s)
//     and a 32-token answer comes out 12 % cheaper, but decode falls 11.7 -> 4.8 t/s and the run reads
//     70 GiB more, so a 250-token answer is 16 % worse.
// So the two tiers do NOT share a front-loading policy -- they share the QUESTION.  `eager` is the default and
// the pre-r270 behaviour; `auto` is the APU policy ported verbatim (defer a subset, place a covering tier) and
// `lazy` defers everything, both opt-in with the numbers above recorded.  It is one knob either way: the
// alternative is two knobs that drift apart.
enum moe_seed_policy_t { MOE_SEED_EAGER = 0, MOE_SEED_AUTO = 1, MOE_SEED_LAZY = 2 };
int                                 g_seed_policy     = MOE_SEED_EAGER;
// Census: how many tables/pools a run actually deferred (the mechanism must never be invisible).
int64_t                             g_seed_deferred_tables = 0;
int64_t                             g_seed_deferred_pools  = 0;
int64_t                             g_seed_placed_tables   = 0;   // a covering tier, filled at sizing as before

// True when THIS table's sizing fill is a SEED that the policy defers (fill on first miss instead).
// `t.slots`/`t.n_experts` are known by every caller (sizing runs after the slot count is decided).
static bool seed_defer_table(const table_t & t) {
    if (g_seed_policy == MOE_SEED_EAGER) {
        return false;
    }
    if (g_seed_policy == MOE_SEED_LAZY) {
        return true;
    }
    return t.n_experts > 0 && t.slots < t.n_experts;   // auto: place what fits, seed lazily what does not
}

// The same question for the discrete host pool (its own slot count, which is not the arena's).
static bool seed_defer_pool(const host_pool_t & p) {
    if (g_seed_policy == MOE_SEED_EAGER) {
        return false;
    }
    if (g_seed_policy == MOE_SEED_LAZY) {
        return true;
    }
    return p.n_experts > 0 && p.slots < p.n_experts;
}

// wip/moe-heatmap-persistence: the on-disk heat map (sidecar next to the model, geometry-keyed).
// `g_heat_loaded` is keyed by (layer, sem_role, n_experts, host_bytes) and consulted at table
// registration; `g_heat_path` is the chosen sidecar (model dir, else the cache-dir fallback).
// TODO #88: each entry carries both bands -- `all` (prefill + decode, the pool's ranking) and `dec` (the
// decode band alone, the arena seed's ranking).  A version-1 file loads with `dec = all`, which is exactly
// the pre-r115 behaviour; a version-2 file carries the real split.
struct heat_prior_t {
    std::vector<uint32_t> all;
    std::vector<uint32_t> dec;
};
std::string                         g_heat_path;
std::string                         g_heat_path_fallback;   // used when the model dir is read-only
bool                                g_heat_path_set   = false;
bool                                g_heat_write_ok   = false; // the chosen sidecar was probed writable
bool                                g_heat_dead       = false; // too many soft-fails: off for this session
int                                 g_heat_fails      = 0;
int                                 g_heat_max_fails  = 3;
bool                                g_heat_dirty      = false;
std::chrono::steady_clock::time_point g_heat_last_save{};
// TODO #64.2: a FULLY RESIDENT (identity) table's decode routing is never read back, so the eager host
// tally never sees it.  Tally it from the device entry instead, SAMPLED - one in this many decode ops -
// and weight the sample by the period so the counts stay on the same scale as the exact tallies.
// 0 disables it.  `g_heat_op_tick` is the global decode-op counter the sampling rides on.
int                                 g_heat_decode_sample = 64;
std::atomic<int64_t>                g_heat_op_tick{0};
// TODO #64.1: set once the host-pool warm order has been re-derived from the prompt's prefill tally.
bool                                g_pool_rank_done  = false;
// Counts the prefill-band ops the device tally has seen, so the pool re-rank can tell "no prefill yet"
// (the warmup pass) from "the prompt has been tallied".
std::atomic<int64_t>                g_heat_prefill_ops{0};
// Decode-band `MUL_MAT_ID` census.  A routed expert table is touched once per (layer, role, device) per
// token, so `g_band_ops / n_tables` is the token count the traffic report divides by.  The previous
// estimate used `g_takeover / n_tables`, which reads 0 whenever the hook did not take the input over -
// i.e. on the fully-resident identity fast path and on any band the cache serves without a remap - and
// printed the unusable `over ~0 tokens = 0.00 MiB/token` the campaign needed (2026-10-26).
std::atomic<int64_t>                g_band_ops{0};
// The same census's denominator, snapshotted at sizing (see `alloc_all_locked`).
std::atomic<int64_t>                g_band_n_tables{0};
// Decode-band TOKEN census (telemetry fix): `g_band_ops` is counted where the op is DISPATCHED, which a
// replayed CUDA graph skips, so it counts graph captures rather than tokens and inflates MiB/token.  The cache's
// host policy runs once per table per decode call (graph replay or not: driven by the scheduler's per-split
// hooks) and knows the call's width, so `decode_tok_note_locked` sums `n_tok` per table.  Dividing by the number
// of tables that ran the policy gives the run's token count.  Identity (fully resident) tables never run the
// policy and are part of neither sum.
bool                                g_trace_on        = false;
bool                                g_trace_stopped   = false;
std::string                         g_trace_path;
int64_t                             g_trace_max_bytes = 1024LL * 1024 * 1024;
int64_t                             g_trace_bytes     = 0;
int64_t                             g_trace_records   = 0;
FILE *                              g_trace_file      = nullptr;
std::set<std::pair<int, std::string>> g_trace_described;   // (layer, role) table descriptors written
int                                 g_trace_prev_layer = -2;
char                                g_trace_prev_band = '?';
std::string                         g_trace_prev_role;
std::vector<int32_t>                g_trace_prev_ids;     // dedupe across a tensor split (same op, per device)
bool                                g_prov_evict      = false; // MOE_EXPERT_CACHE_PROVISIONAL=1: pre-filled entries are evictable like empty slots until first hit
int                                 g_prefill_seed_n  = 0;     // MOE_EXPERT_CACHE_PREFILL_SEED_N: cap seeded experts/table (0 = all slots)
// V2.0 block 09 (r74): size+seed the arena on the priming pass (the warmup), not the first real decode,
// so the first request does not pay the arena allocation + seed.  DEFAULT ON
// (`MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` restores the deferred sizing).  See ENVIRONMENT.md §2.
bool                                g_size_at_prime   = true;
// V2.0 block 09 (r74): true only for the priming-time sizing, so it does not call `slab_extend_all`
// (which would map the reserve the wide prefill/transients still need).
bool                                g_alloc_priming   = false;
int64_t                             g_alloc_clamped   = 0;
int64_t                             g_alloc_failed    = 0;

// Expert-traffic accounting (per access through the policy): a FILL is one host->device copy of
// `expert_bytes`; a COLD access is the MMVQ kernel reading those bytes in place over PCIe.  Both are
// host->device traffic; only the fill is managed by the cache.
int64_t                             g_acc_hits        = 0;
int64_t                             g_acc_fills       = 0;
int64_t                             g_acc_colds       = 0;
int64_t                             g_fill_bytes      = 0;
int64_t                             g_cold_bytes      = 0;
// issue #274: fills whose source could not be resolved/filled.  A failed fill is rolled back (the slot is
// NOT resident) and the routed op is declined, so this is counted separately from `g_acc_fills`.
int64_t                             g_fill_fail       = 0;
// wip/host-expert-split W2 (MOE_HOST_POOL_SINK): the demote, with the exchange headroom INSIDE the pool.
// The design (maintainer's, 2026-11-06) removes the double copy: instead of staging the victim through a
// separate bounce buffer, the pool plans K slots of *headroom* below its budget and a demote writes the
// victim straight into a free one (ONE D2H).  The promoted expert's slot is retired back into the free list
// when the headroom would otherwise run dry, so the pool's occupancy is constant and nothing grows.  Net
// memory: the same budget, K slots less coverage (K=2 is ~1.7 MiB per 144-table model).
int                                 g_pool_sink       = 0;
int                                 g_pool_sink_spare = -1;   // absolute override; -1 = derive from the table
int                                 g_pool_sink_spare_pct = 4; // % of a table's slots kept free for the exchange (K=16 at 393 slots)
int                                 g_pool_sink_spare_min = 2;
int64_t                             g_sink_copies     = 0;
int64_t                             g_sink_bytes      = 0;
// Split by CAUSE (issue #274's lesson: a counter that names the wrong cause sends the reader looking in
// the wrong place).  `geom` is structural -- a fused/multi-slice table, or one whose pool stride differs
// from its arena stride, can never demote however much headroom the pool has; only `noslot` is about K.
int64_t                             g_sink_decl_noslot = 0;
int64_t                             g_sink_decl_geom   = 0;
int64_t                             g_sink_decl_copy   = 0;
// W1's break-even is ~3 % on this box's NVMe and ~0.2 % on slow storage, so this ratio is the demote's
// verdict: uses of a demoted slot against demotions issued.
int64_t                             g_sink_uses        = 0;
// Tables whose pool can hold EVERY expert: the exchange is inert there (see `pool_sink_active`).
int64_t                             g_sink_mirror_tables = 0;
// Tables with a coverage gap under 4 % of the set: the exchange is DISENGAGED there (TODO #281 -- a near-mirror
// pool pays the decode-band churn at the next prefill and measures no decode gain).
int64_t                             g_sink_near_mirror_tables = 0;
// TODO #334: sub-mirror tables whose demote CANNOT BE EXPRESSED (`demote_ok` false: `n_slices != 0` or
// `host_bytes != expert_bytes`).  On a `-sm tensor` split this is every table, and `pool_sink_active()` then
// disengages the exchange BEFORE any attempt -- so the census reads 0 demoted / 0 declines / 0 retired, which
// is the right answer for the wrong reason: nothing tried.  Naming the count lets a gate require that evidence
// instead of accepting a bare zero.
int64_t                             g_sink_no_demote_tables = 0;
// Slots reclaimed from a RESIDENT because the pool was saturated (see the demote path).
int64_t                             g_sink_evicted     = 0;
// TODO #281: PREFILL coverage fills that took a slot the decode-band exchange headroom would have kept free.
// Non-zero proves the band override fired; it is the counter that tells "the fix ran" from "the arm changed
// nothing".
int64_t                             g_sink_prefill_fills = 0;
int64_t                             g_sink_retire     = 0;
// Split-aware shared L2 D2H eviction sink (`MOE_HOST_POOL_SINK_SPLIT=1`, `=0` kill switch).
int env_int(const char * name, int dflt) {
    const char * e = getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return dflt;
    }
    return atoi(e);
}

// wip/host-expert-dio-cache Phase 1: MOE_HOST_POOL_MIB as a cached integer (0 = off).  Read directly
// rather than from `parse_env` so the loader can call `moe_cache_set_host_source` regardless of init
// ordering.  Unset or 0 leaves the bounded host pool off (the default) and every new code path inert.
static int64_t moe_host_pool_mib() {
    static const int64_t v = [] {
        const char * e = getenv("MOE_HOST_POOL_MIB");
        if (e == nullptr || e[0] == '\0') {
        if (e[0] == 'a' || e[0] == 'A') {
            return (int64_t) -1;  // "auto" = MOE_HOST_POOL_FRAC % of the MoE host expert bytes
        }
        const long long n = atoll(e);
        return (int64_t) (n > 0 ? n : 0);   // 0 = disabled
    }();
    return v;
}

// The bounded host pool is an OPT-IN option for systems that cannot hold the weights resident.  Enabled
// by `MOE_HOST_POOL=1`, or by an explicit `MOE_HOST_POOL_MIB` (a positive MiB value or `auto`); an
// explicit `MOE_HOST_POOL_MIB=0` always disables.  When enabled without a size, the size defaults to
// `MOE_HOST_POOL_FRAC` % of the MoE host expert bytes.
static bool moe_host_pool_on() {
    if (g_pool_requested) {
        return true;   // --host-experts pool
    }
    const int64_t m = moe_host_pool_mib();
    return m != 0 && m != -2;   // explicit MiB / auto; unset off
}

// Scope guard: make `device` current for the allocations/computes inside, restore on exit.  Every
// cudaMalloc/cudaFree/cudaHostGetDevicePointer in this module is device-scoped, so with more than one
// GPU each table's arena must be created while its OWN device is current (otherwise a device-1 kernel
// reads a device-0 pointer and faults in mul_mat_vec_q_moe).  `device < 0` leaves the current device
// alone (used by the self-test before a device is known).
// Switch the runtime's current device to the one `device` names and restore it on scope exit.  `device` is a
// TABLE POSITION -- the index space `t.device`, `g_device` and `ctx.device` live in -- so translate it: the
// runtime API takes the physical ORDINAL, and r401's per-arch filter makes the two differ (issue #415: a
// guard handed table position 0 would have made the iGPU current while the code below allocated and launched
// on the card's behalf).
// Split decode cold-miss peer handoff cache (`MOE_DEVREMAP_SPLIT_COLD_SHARE=1`, `=0` kill switch).
struct device_guard {
    int  prev    = -1;
    bool changed = false;
    explicit device_guard(int device) {
        if (device < 0) {
            return;
        }
        if (cudaGetDevice(&prev) != cudaSuccess) {
            prev = -1;
            return;
        }
        const int physical_device = ggml_cuda_get_physical_device(device);
        if (prev != physical_device) {
            changed = (cudaSetDevice(physical_device) == cudaSuccess);
        }
    }
    ~device_guard() {
        if (changed && prev >= 0) {
            (void) cudaSetDevice(prev);
        }
    }
};

// Sync-free decode device remap (GGML_MOE_DEVREMAP): free a table's map / lag buffers (defined here, inside the
// namespace, for the free sites below).
static void devremap_free_locked(table_t & t) {
    if (t.dr_device < 0) {
        return;
    }
    device_guard dg(t.dr_device);
    if (t.dr_map_dev  != nullptr) { (void) cudaFree(t.dr_map_dev); }
    if (t.dr_map_host != nullptr) { (void) cudaFreeHost(t.dr_map_host); }
    if (t.dr_lag_host != nullptr) { (void) cudaFreeHost(t.dr_lag_host); }
    if (t.dr_map_ev   != nullptr) { (void) cudaEventDestroy(t.dr_map_ev); }
    if (t.dr_lag_ev   != nullptr) { (void) cudaEventDestroy(t.dr_lag_ev); }
    (void) cudaGetLastError();
    t.dr_map_dev = t.dr_lag_dev = t.dr_map_host = t.dr_lag_host = nullptr;
    t.dr_map_ev = t.dr_lag_ev = nullptr;
    ggml_cuda_graph_mem_freed(t.dr_device);   // the map / lag buffers are kernel arguments of captured graphs
    t.dr_cap = 0; t.dr_device = -1; t.dr_lag_n = 0; t.dr_lag_nused = 0; t.dr_map_ok = false;
    t.dr_pool_ptr = nullptr; t.dr_pool_gen = 0;
}

// Resolve the pinned host master's device-accessible alias once.  `t.src_off` is folded in by
// `moe_cache_get_cold`, so the alias is always the base of the host tensor.
//
// Only a host allocation the runtime can map for device access may be used as an in-place kernel-read
// master, and `cudaHostGetDevicePointer` is the runtime's own answer.  A pageable model mapping
// (`--host-experts mmap` -> `CPU_Mapped`) maps to no device address; on a GPU without XNACK (RDNA
// under ROCm reports `XNACK enabled: NO`) a kernel read of it is a fatal "page not present" fault
// (issue #116, `mul_mat_vec_q_moe`'s cold read).  Leave `host_dev` null in that case: the in-place
// cold region requires it and stands down, while the
// fill copies (which source `t.host` through cudaMemcpyAsync, pageable-safe) keep the cache correct.
void bind_host_dev_locked(table_t & t) {
    // Resolve ONCE, whatever the cold path is configured to do: `host_pinned` also decides whether a
    // device read of the master is legal at all, which the pool-backed master (TODO #55) depends on.
    if (t.host == nullptr || t.host_dev_bound) {
        return;
    }
    t.host_dev_bound = true;
    device_guard dg(t.device);
    void * dev = nullptr;
    if (cudaHostGetDevicePointer(&dev, (void *) t.host, 0) == cudaSuccess && dev != nullptr) {
        t.host_dev = dev;
        t.host_pinned = true;
        return;
    }
    (void) cudaGetLastError();
    // A pageable master (`--host-experts pool` places the tensors in the read-only model mapping): the
    // in-place cold read stands down and every GPU read is staged through the pool instead, so the miss
    // cost is a pool fill rather than a fault (issue #116).
    static bool warned = false;
    if (!warned && g_cold_uva) {
        warned = true;
        // wip/apu-expert-gtt (issue #347): the GTT ARENA tier has no host pool at all (pinning is refused on
        // an integrated device) -- its master is the same pageable model mapping, but a miss evicts a slot and
        // refills it from that mapping, so naming `--host-experts pool` here described a tier that is not
        // running (the tier's own preflight line says the pool does not apply to it).
        if (g_gtt_arena) {
            GGML_LOG_INFO("%s: the host expert master is pageable (the GTT arena's fill source); the in-place "
                          "cold read is disabled on this tier and a miss evicts a slot and refills it from the "
                          "model mapping\n", __func__);
        } else {
            GGML_LOG_INFO("%s: the host expert master is pageable (pool-backed `--host-experts pool`); the "
                          "in-place cold read is disabled and misses are served from the pinned host pool\n",
                          __func__);
        }
    }
}

// True when the table can serve a miss by reading the host master in place: the host geometry must be
// representable AND the master must have a device mapping.  A pageable model mapping has none, so the
// table takes the fill-every-miss path instead (issue #116).
static inline bool table_cold_ok(const table_t & t) {
    // wip/apu-expert-gtt P3: the GTT tier has NO in-place cold read.  Its master is the pageable model mapping,
    // and an unregistered page is not in the GPU's page tables at all on this hardware (probe 02: a fatal
    // `HSA_STATUS_ERROR_MEMORY_FAULT`, no XNACK, no retry).  With no cold path `access_locked` fills every
    // miss (`admit` becomes a no-op), which is exactly the P3a policy.
    return g_cold_uva && !g_gtt_arena && t.cold_safe && t.host_dev != nullptr;
}

// MOE_HOST_POOL_COLD (default 1): a pool-backed table (`--host-experts pool`, pageable master, so no in-place
// read of the master) serves a miss whose expert is RESIDENT in the pinned pool by reading the pool slot in place
// through the pool's device alias, instead of filling an arena slot from it first.  The bytes are the ones the
// fill would have copied, so the result is unchanged.  The slot stays valid for the read: the demand path never
// evicts a pool resident (TODO #87) and the scheduler synchronizes the backend before the next hook, i.e.
// before any rerank / retire could touch it.
//
// wip/host-expert-pool-region (TODO #139): the pool IS the expert-indexed region the design calls for -- a
// pinned per-host-tensor allocation addressed by (expert -> slot), with `slot_state` as the presence bitmap --
// so a pool-resident expert can be served IN PLACE by the device kernel at any device count, not only on one
// GPU.  The historical restriction was `device_count == 1 && src_off == 0`; both are geometry accidents, not
// properties of the pool: `base_dev` is a Portable|Mapped UVA alias (already the cross-device D2D source for
// fills), and a tensor split's slice offset is folded into the cold base exactly as it is for a pinned master
// (`moe_cache_get_cold`).  `MOE_HOST_POOL_COLD_MULTIDEV` (default ON) is the kill switch; with it off the old
// restriction holds, which is the A/B arm.
static bool g_pool_cold = true;
static bool g_pool_cold_multidev = true;
static host_pool_t * table_pool_locked(table_t & t);
static int64_t pool_ram_cap_locked();   // wip/host-pool-speed W3: the RAM_PCT ceiling, measured once
// The ONE predicate both the host-side cold decision (`pool_cold_slot_locked`) and the kernel-side cold
// description (`moe_cache_get_cold`) must agree on: if they disagree, the host emits a cold id that the kernel
// resolves from a different base, i.e. a silently wrong matmul.
static bool pool_cold_geometry_ok(const table_t & t, const host_pool_t * p) {
    if (!g_cold_uva || !g_pool_cold || p == nullptr || p->failed || p->base_dev == nullptr) {
        return false;
    }
    if (p->host_bytes != t.host_bytes || t.host == nullptr || t.cold_safe == false) {
        return false;
    }
    // A fused table's slot is the concatenation of several host ranges: one stride cannot express it.
    if (t.n_slices > 0) {
        return false;
    }
    if (t.src_off >= t.host_bytes || t.expert_bytes > t.host_bytes - t.src_off) {
        return false;   // the slice does not lie inside a whole run of the region
    }
    if (!g_pool_cold_multidev && (ggml_cuda_info().device_count != 1 || t.src_off != 0)) {
        return false;
    }
    return true;
}
static int pool_cold_slot_locked(table_t & t, int32_t expert) {
    if (t.host_dev != nullptr) {
        return -1;   // a pinned master serves its own cold ids; the pool is for a pageable master
    }
    host_pool_t * p = table_pool_locked(t);
    if (!pool_cold_geometry_ok(t, p) || expert < 0 || expert >= p->n_experts) {
        return -1;
    }
    const auto it = p->expert_slot.find(expert);
    if (it == p->expert_slot.end()) {
        return -1;
    }
    const int ps = it->second;
static int pool_live_slots(const host_pool_t & p) {
    int n = 0;
            n++;
        }
    }
    return n;
}

// The pool that already serves this table, or null.  Unlike `table_pool_locked` this never CREATES a pool, so
// it is safe on the `check_only` remap path and on any pure query.  Caller holds `g_mutex`.
static host_pool_t * table_pool_peek_locked(table_t & t) {
    if (!g_pool_enabled || t.host_dev != nullptr || !t.src_known || t.host == nullptr) {
        return nullptr;
    }
    const auto it = g_host_pools.find(t.host);
    return (it != g_host_pools.end() && !it->second.failed) ? &it->second : nullptr;
}

static bool pool_covers_table(table_t & t) {
    if (t.host_dev != nullptr) {
        return false;   // a pinned master serves its own cold ids; the pool is for a pageable master
    }
    host_pool_t * p = table_pool_locked(t);
    if (!pool_cold_geometry_ok(t, p) || p->slots < t.n_experts) {
        return false;
    }
    return pool_live_slots(*p) >= t.n_experts;   // every expert is a resident cold source
}

// The same coverage test without the pool-creating lookup: `devremap_ok_locked` is a pure predicate
// (`check_only` must not mutate anything), so it answers only from a pool that already exists.  A table that
// has not built its pool yet has never filled from one either, so declining here cannot strand it -- the
// eager path builds the pool on its next pass and the remap is offered again.
static bool pool_covers_table_peek_locked(table_t & t) {
    host_pool_t * p = table_pool_peek_locked(t);
    if (!pool_cold_geometry_ok(t, p) || p->slots < t.n_experts) {
        return false;
    }
    return pool_live_slots(*p) >= t.n_experts;
}

// wip/host-expert-master-drop (TODO #55): the master is not pinned, so it lives in the read-only model
// mapping and every device-side byte must come through the pinned pool (or the per-table bounce).
static inline bool table_master_pageable(const table_t & t) {
    return t.host != nullptr && !t.host_pinned;
}

// r507: the budget a device is sized against.  A resolved share of a total wins over the per-device form
// (an explicit MOE_EXPERT_CACHE_MIB never gets here: `parse_env` gives it precedence and clears `g_total`).
    static char buf[32];
    if (g_auto) {
        std::snprintf(buf, sizeof(buf), "auto");
    } else {
    return buf;
}

// Run `parse_env()` exactly once, whichever entry point runs first.  The backend may be asked for its
// host-expert preflight (which arms the movable-boundary slab) BEFORE `ggml_backend_cuda_init()` has run
// `moe_cache_init()`, so the env parse must not depend on that ordering (issue #136).  Caller holds
// `g_mutex` (or is single-threaded during startup).
//
// TODO #332: `parse_env()` runs at that first cache call, which on a `--fit` run is inside the FIT PROBE --
// and the probe wraps the logger (`common_fit_log_scope`) so that every level below its own is demoted to
// `GGML_LOG_LEVEL_DEBUG`, which `common_log_add` then drops at every default verbosity.  So every WARN/INFO
// this parse issued reached nobody: measured with `MOE_EXPERT_SEED=bogus`, whose "is not eager|auto|lazy" line
// appears with `--fit off` and is absent with the default `--fit` (a report of "I set it and nothing said
// anything" is the same hole).  The VALUES must still be parsed that early (the preflight reads them), so only
// the REPORTING is deferred: `env_logf` buffers the lines verbatim and the first caller that cannot be inside
// a quiet probe flushes them -- the first routed op, the first pool build, or the exit census, whichever comes
// first.  After the flush `env_logf` forwards straight to ggml (a variable resolved later, e.g. the loader's
// host-expert request, is reported at its own time).
static std::mutex                       g_env_log_mutex;
static std::vector<std::pair<enum ggml_log_level, std::string>> g_env_log_buf;
static bool                             g_env_log_flushed = false;

static void env_logf(enum ggml_log_level level, const char * fmt, ...) {
    char    small[1024];
    va_list args;
    va_start(args, fmt);
    const int len = vsnprintf(small, sizeof(small), fmt, args);
    va_end(args);
    if (len < 0) {
        return;
    }
    std::string line;
    } else {
        va_start(args, fmt);
        va_end(args);
    std::lock_guard<std::mutex> lock(g_env_log_mutex);
    if (g_env_log_flushed) {
        ggml_log_internal(level, "%s", line.c_str());
    } else {
        g_env_log_buf.emplace_back(level, std::move(line));
    }
}

// Print what `parse_env()` buffered, once.  Takes only the env-log mutex, so it is safe on a path that holds
// `g_mutex` (and on one that does not).  Never removes a message: a buffer that is still full at the exit
// census is printed there, which is late but visible (the alternative was losing it).
static void env_log_flush() {
    std::lock_guard<std::mutex> lock(g_env_log_mutex);
    if (g_env_log_flushed) {
        return;
    }
    g_env_log_flushed = true;
    for (const auto & e : g_env_log_buf) {
        ggml_log_internal(e.first, "%s", e.second.c_str());
    }
    g_env_log_buf.clear();
}

void parse_env();
static void ensure_env() {
    static bool done = false;
    if (done) {
        return;
    }
    done = true;
    parse_env();
}

void parse_env() {
    // wip/umem-arena-guard: parsed before the early returns below so the shared-pool guard in
    // `moe_cache_preflight` sees it even when the cache itself is explicitly disabled.
    g_unified = env_int("MOE_EXPERT_CACHE_UNIFIED", 0) != 0;
    const char * mib = getenv("MOE_EXPERT_CACHE_MIB");
    if (mib != nullptr && mib[0] != '\0') {
        // r507: the per-device spelling wins over a total, and the operator has to be told which one ran
        // (the CLI path warns at parse time; this catches the env-only pair and the two env spellings).
        const long long v = atoll(mib);
        g_enabled = v > 0;
        if (!g_enabled) {
            return;
        }
        // Hard floor: an explicit budget below 2048 MiB/device is insufficient for the expert cache.
        // A tiny arena leaves most routed experts non-resident on every token, and the resulting
        // residency churn (evictions, cold/2-D fills) has proven unsafe at these sizes. `0` still
        // disables the cache, and an unset value still auto-sizes from free VRAM.
            GGML_ABORT("%s: MOE_EXPERT_CACHE_MIB=%lld MiB/device is too small; the expert cache needs at "
    } else {
        // Unset == AUTO: enable and let `alloc_all_locked` size each device from its free VRAM
        // (free - reserve).  A model with no host-resident expert table (`-ncmoe 0`) registers no
        // table, so the whole cache stays inert and the run is byte-identical to cache-off.
        g_enabled = true;
        g_auto    = true;
    g_pool_enabled     = moe_host_pool_on();
    g_pool_auto        = g_pool_enabled && (moe_host_pool_mib() < 0);
    // DEFAULT = 80 % of each host expert tensor, still subject to the `MOE_HOST_POOL_RAM_PCT` ceiling below.
    // `MOE_HOST_POOL_FRAC` is a percentage of the model's HOST EXPERT SET, not of RAM, and coverage is the
    // pool's decode lever: at `-ncmoe 48` on the 122B-A10B (1 x R9700, 96 GiB, 67.1 GiB of host experts)
    // decode was 17.76 t/s at 80 %, 20.59 at 100 % against 22.34 `pinned` (2026-11-02, wip/host-pool-speed).
    // Full coverage is nevertheless NOT the shipped default: (a) the ceiling below does not reserve the
    // model's own pageable footprint, so on a multi-device split 100 % pins enough to starve the page cache
    // and measured 9 % SLOWER than 95 % (4 GiB less pinned, 42 GiB less disk per run, 2026-11-03); (b) a
    // FRAC 100 pool over-committed a 91 GiB box once, stalling the prepopulate; (c) the 1-GPU srv cell
    // measured 100 % worse than 80 % (624.5 vs 646.8 prefill).  Raise it when the ceiling learns to reserve
    // the model, and measure per split then.
    g_pool_frac        = env_int("MOE_HOST_POOL_FRAC", 80);
    if (g_pool_frac < 1) {
        g_pool_frac = 1;
    }
    if (g_pool_frac > 100) {
        g_pool_frac = 100;
    }
    g_pool_sizing      = env_int("MOE_HOST_POOL_SIZING", 0);
    g_pool_cov_pct     = env_int("MOE_HOST_POOL_COV_PCT", 90);
    if (g_pool_cov_pct < 1)   { g_pool_cov_pct = 1;  }
    if (g_pool_cov_pct > 100) { g_pool_cov_pct = 100; }
    g_pool_ram_pct     = env_int("MOE_HOST_POOL_RAM_PCT", 85);
    if (g_pool_ram_pct < 0) {
        g_pool_ram_pct = 0;
    }
    if (g_pool_ram_pct > 100) {
        g_pool_ram_pct = 100;
    }
    g_pool_prewarm     = env_int("MOE_HOST_POOL_PREWARM", 1) != 0;
    {
        // wip/host-read-transport: the two per-expert transports, independently (so an arm can isolate the
        // pool fill from the demand read).  Unset/anything else = the delivered mapping arm.
        const char * fs = getenv("MOE_HOST_POOL_FILL_SRC");
        const char * ds = getenv("MOE_HOST_POOL_DEMAND_SRC");
        g_pool_fill_src_file   = fs != nullptr && strcmp(fs, "file") == 0;
        g_pool_demand_src_file = ds != nullptr && strcmp(ds, "file") == 0;
        g_pool_tr_stall_k = (double) env_int("MOE_HOST_POOL_TR_STALL_K", 400) / 100.0;
        if (g_pool_tr_stall_k < 1.5) {
            g_pool_tr_stall_k = 1.5;
        }
        g_pool_tr_stall_n = env_int("MOE_HOST_POOL_TR_STALL_N", 4);
        if (g_pool_tr_stall_n < 1) {
            g_pool_tr_stall_n = 1;
        }
        g_pool_tr_probe_every = env_int("MOE_HOST_POOL_TR_PROBE_FILLS", 128);
        if (g_pool_tr_probe_every < 0) {
            g_pool_tr_probe_every = 0;
        }
        g_pool_tr_probe_gain = (double) env_int("MOE_HOST_POOL_TR_PROBE_GAIN", 150) / 100.0;
        if (g_pool_tr_probe_gain < 1.1) {
            g_pool_tr_probe_gain = 1.1;
        }
        g_pool_tr_probe_gain_dio = (double) env_int("MOE_HOST_POOL_TR_PROBE_GAIN_DIO", 300) / 100.0;
        if (g_pool_tr_probe_gain_dio < g_pool_tr_probe_gain) {
            g_pool_tr_probe_gain_dio = g_pool_tr_probe_gain;
        }
        g_pool_tr_probe_n = env_int("MOE_HOST_POOL_TR_PROBE_N", 3);
        if (g_pool_tr_probe_n < 1) {
            g_pool_tr_probe_n = 1;
        }
    }
    g_pool_stage_batch = env_int("MOE_HOST_POOL_STAGE_BATCH", 1) != 0;
    g_pool_stage_span  = env_int("MOE_HOST_POOL_STAGE_SPAN", 1) != 0;
    g_pool_stage_span_n = env_int("MOE_HOST_POOL_STAGE_SPAN_EXPERTS", 16);
    if (g_pool_stage_span_n < 1) {
        g_pool_stage_span_n = 1;
    }
    // wip/apu-expert-gtt P5: the tier's prefill-band fill path (see `moe_cache_prefill_stream`).  A
    // default-ON kill switch per the delivery's policy: `PREFILL=0` restores the delivery's per-expert
    // used-expert copy exactly, and `PREFILL_READERS` is the reader-pool width (1 = read inline on the caller,
    // which is the A/B for the parallel transport).
    g_gtt_prefill      = env_int("MOE_EXPERT_GTT_PREFILL", 1) != 0;
    g_pf_readers       = env_int("MOE_EXPERT_GTT_PREFILL_READERS", 8);
    if (g_pf_readers < 1) {
        g_pf_readers = 1;
    }
    if (g_pf_readers > 16) {
        g_pf_readers = 16;
    }
    // wip/host-read-transport: the COUPLING, stated where an operator will see it.  A per-expert buffered
    // read at depth 1 is latency-bound where the mapping gets fault-around prefetch, so the file transport
    // is measured at -41 % with the coalesced span OFF.  The promotion makes one decision pick both; the
    // instrument only refuses to let an arm land in the bad pair silently.
    if ((g_pool_fill_src_file || g_pool_demand_src_file) && !g_pool_stage_span) {
        env_logf(GGML_LOG_LEVEL_WARN, "%s: MOE_HOST_POOL_{FILL,DEMAND}_SRC=file with MOE_HOST_POOL_STAGE_SPAN=0 "
                  "is the LATENCY-BOUND arm (measured -41 %%): a per-expert buffered read without the coalesced "
                  "span.  Leave the span on, or drop back to the mapping transport.\n", __func__);
    }
    if (g_pool_stage_span_n > 64) {
        g_pool_stage_span_n = 64;   // 64 experts is ~43 MiB: past that the pinned ring is the cost, not the read
    }
    g_pool_total_bytes = (g_pool_enabled && !g_pool_auto) ? moe_host_pool_mib() * 1024 * 1024 : 0;
    g_pool_budget_explicit = g_pool_total_bytes > 0;   // MOE_HOST_POOL_MIB=N: typed, so it is honoured
    if (g_pool_enabled) {
        // Report the effective fill mode here as well as at the first pool build (`pool_decide_dio_locked`):
        // this line also serves the `MOE_HOST_POOL_MIB` shape, which never goes through `--host-experts pool`.
        const char * fill_mode = "per --load-mode";
        if (g_pool_auto) {
            env_logf(GGML_LOG_LEVEL_INFO, "%s: MoE host expert pool: AUTO = %d%% of the MoE host expert "
                      "bytes, pinned; fill mode %s\n", __func__, g_pool_frac, fill_mode);
        } else {
            env_logf(GGML_LOG_LEVEL_INFO, "%s: MoE host expert pool: %lld MiB PROCESS-WIDE, pinned; fill "
                      "mode %s\n", __func__, (long long) moe_host_pool_mib(), fill_mode);
        }
    }
    g_slots_hint  = env_int("MOE_EXPERT_CACHE_SLOTS",   0);
    g_period      = env_int("MOE_EXPERT_CACHE_PERIOD",  32);
    g_fill        = env_int("MOE_EXPERT_CACHE_FILL",     1) != 0;
    // Phase 1b/3 cold transport: the per-op MoE consumer AND the cache-band gate+up+GLU / down-fold
    // kernels do the cold-region lookup, so a cold id is safe with fusions on.  A miss served cold
    // reads the pinned host slice in place (the same bytes the H2D fill would have placed in the
    // slot), and it also lets a small arena represent an overflow (`id = slots + e`).
    g_cold_uva = env_int("MOE_EXPERT_CACHE_COLD_UVA", 1) != 0;
    g_pool_cold = env_int("MOE_HOST_POOL_COLD", 1) != 0;
    g_pool_cold_multidev = env_int("MOE_HOST_POOL_COLD_MULTIDEV", 1) != 0;
    g_stage_cache = env_int("GGML_MOE_CACHE_STAGE", 1) != 0;
    g_admit = env_int("MOE_EXPERT_CACHE_ADMIT", 2);
    // ON by default (2026-11-06, maintainer's decision): safe in every cell measured -- +7.5 % single-stream,
    // +1.8/-0.9/+0.3 % at npl 1/4/8 -- and `MOE_HOST_POOL_SINK=0` is the kill switch.
    g_pool_sink = env_int("MOE_HOST_POOL_SINK", 1) != 0;
    g_pool_sink_spare = env_int("MOE_HOST_POOL_SINK_SPARE", -1);
    g_pool_sink_spare_pct = env_int("MOE_HOST_POOL_SINK_SPARE_PCT", 4);
    g_pool_sink_spare_min = env_int("MOE_HOST_POOL_SINK_SPARE_MIN", 2);
    g_touch = env_int("MOE_EXPERT_CACHE_TOUCH", 2);
    if (g_touch < 1) {
        g_touch = 1;
    }
    g_reserve_mib      = env_int("MOE_EXPERT_CACHE_RESERVE_MIB", 1024);
    if (g_reserve_mib < 0) {
        g_reserve_mib = 0;
    }
    // Auto floor (opt-in): below this total arena the fixed per-op cost outweighs the CPU bytes it
    // saves, so disable the cache and take the CPU expert path.  Default 0 (always arm) because a
    // small arena is worse than the CPU path but the disable also has an MTP regression -- see the
    // warning below and `wip/moe-cache-autosize/README.md`.  Only meaningful in auto mode; an explicit
    // MIB is used verbatim.
    g_min_mib = env_int("MOE_EXPERT_CACHE_MIN_MIB", 0);
    if (g_min_mib < 0) {
        g_min_mib = 0;
    }
    // Auto preflight floor as a residency fraction: below this the arena is a net loss under MTP
    // (measured crossover ~18 % on IQ3_XXS, i.e. ~8 GiB of a 46 GiB host set).  `0` disables it.
    g_min_res_pct = env_int("MOE_EXPERT_CACHE_MIN_RES_PCT", g_auto ? 18 : 0);
    if (g_min_res_pct < 0) {
        g_min_res_pct = 0;
    }
    // Prefill seed: use the prompt's prefill routing to bulk-admit its hot experts as provisional slots
    // before decode starts (session 14).  Default ON (kill switch `MOE_EXPERT_CACHE_PREFILL_SEED=0`).
    g_prefill_seed   = env_int("MOE_EXPERT_CACHE_PREFILL_SEED", 1) != 0;
    // TODO #318: which sizing fills happen up front (see `moe_seed_policy_t` above).  `auto` = place a tier
    // that covers its tensor, seed a tier that holds a subset lazily; `eager` = the pre-r270 behaviour on
    // every tier (the A/B and bisect arm); `lazy` = no front-loading anywhere, including a covering tier.
    {
        const char * sp = getenv("MOE_EXPERT_SEED");
        if (sp == nullptr || sp[0] == '\0' || strcmp(sp, "eager") == 0 || strcmp(sp, "1") == 0) {
            g_seed_policy = MOE_SEED_EAGER;
        } else if (strcmp(sp, "auto") == 0) {
            g_seed_policy = MOE_SEED_AUTO;
        } else if (strcmp(sp, "lazy") == 0 || strcmp(sp, "0") == 0) {
            g_seed_policy = MOE_SEED_LAZY;
        } else {
            env_logf(GGML_LOG_LEVEL_WARN, "%s: MOE_EXPERT_SEED=%s is not eager|auto|lazy; using eager\n", __func__, sp);
            g_seed_policy = MOE_SEED_EAGER;
        }
        if (g_seed_policy != MOE_SEED_EAGER) {
            env_logf(GGML_LOG_LEVEL_INFO, "%s: expert seed policy %s: a tier that holds a SUBSET fills on first "
                      "miss and keeps the persisted prior for RANKING%s.  This is a measured arm, not the "
                      "default: the seed is the prefetch the demand path would otherwise pay inline (see the "
                      "block-16 note).\n",
                      __func__, g_seed_policy == MOE_SEED_LAZY ? "lazy" : "auto (place what fits, defer a subset)",
                      g_seed_policy == MOE_SEED_LAZY ? ", a covering tier too" : ", a covering tier is PLACED");
        }
    }
    // wip/moe-heatmap-persistence -> V2.0 block 09 (r60): the long-horizon per-expert heat map.
    // DEFAULT ON (kill switch `MOE_EXPERT_HEATMAP=0`): it only has an effect when the cache is active on
    // host-expert tables, and it turns a cold start into a warm one (measured +34 % decode over a
    // 48-token turn, +10.3 % over 256, fills down 2.8-4x).  It is a placement prior only - the expert
    // bytes are unchanged, so the output is bit-identical and `MOE_EXPERT_HEATMAP=0` restores the exact
    // pre-change behaviour.
    // `MOE_EXPERT_HEATMAP=load` (alias `ro`, `read-only`) keeps the load+seed but never writes, so a
    // curated map can be frozen explicitly; a read-only map file (or a read-only model directory) is
    // also honoured as frozen at open time.
    {
        const char * hm = getenv("MOE_EXPERT_HEATMAP");
        if (hm != nullptr && (strcmp(hm, "load") == 0 || strcmp(hm, "ro") == 0 || strcmp(hm, "read-only") == 0)) {
            g_heat_on     = true;
            g_heat_frozen = true;
        } else {
            g_heat_on     = env_int("MOE_EXPERT_HEATMAP", 1) != 0;
            g_heat_frozen = false;
        }
    }
    g_heat_max_fails  = env_int("MOE_EXPERT_HEATMAP_MAX_FAILS", 3);
    if (g_heat_max_fails < 1)  { g_heat_max_fails = 1; }
    if (g_heat_debounce_s < 0) { g_heat_debounce_s = 0; }
    g_prov_evict     = env_int("MOE_EXPERT_CACHE_PROVISIONAL", 1) != 0;
    g_prefill_seed_n = env_int("MOE_EXPERT_CACHE_PREFILL_SEED_N", 0);
    g_size_at_prime  = env_int("MOE_EXPERT_CACHE_SIZE_AT_PRIME", 1) != 0;
    // wip/arena-steady-sizing: settle the per-layer slot count against the arena a prefill -> decode drop
    // returns, rather than only restoring the count the sizing pass froze while the wide prefill view was
    // live.  Kill-switch only (the default-on policy): `=0` restores the frozen behaviour for an A/B.
    g_steady_rearm   = env_int("MOE_EXPERT_CACHE_STEADY_REARM", 1) != 0;
    {
        // the prior-mass gain (percentage points) that makes taking the prefill band worth its eviction
        const char * e = getenv("MOE_EXPERT_CACHE_STEADY_MIN_GAIN_PP");
        g_steady_min_gain_pp = e != nullptr ? atof(e) : 1.0;
        if (g_steady_min_gain_pp < 0.0) {
            g_steady_min_gain_pp = 0.0;
        }
    }
    // TODO #64.2: sampled decode-band heat tally for a fully-resident (identity) table (0 = off).
    g_heat_decode_sample = env_int("MOE_EXPERT_HEATMAP_DECODE_SAMPLE", 64);
    if (g_heat_decode_sample < 0) {
        g_heat_decode_sample = 0;
    }
    // wip/host-expert-split: which counter ranks the host pool's content.  `combined` (default) is the
    // shipped behaviour; `decode` is the counter the arena seeds from; `floor` keeps the prefill-hot
    // MOE_HOST_POOL_RANK_FLOOR % ahead of the decode ranking so the pool's staging duty is preserved.
    {
        // DEFAULT `decode` (2026-11-06, maintainer's decision): +11.1 % single-stream for -5.1 % at npl 1 and
        // -13.2 % at npl 4.  The 4-slot cost is an ACCEPTED LIMITATION -- a single-user stream is the common
        // case -- and `MOE_HOST_POOL_RANK=combined` is the kill switch that restores the previous behaviour.
        const char * pr = getenv("MOE_HOST_POOL_RANK");
        if (pr == nullptr || pr[0] == '\0') {
            g_pool_rank = 1;
        } else if (strcmp(pr, "decode") == 0 || strcmp(pr, "dec") == 0 || strcmp(pr, "1") == 0) {
            g_pool_rank = 1;
        } else if (strcmp(pr, "floor") == 0 || strcmp(pr, "2") == 0) {
            g_pool_rank = 2;
        } else {
            g_pool_rank = 0;   // combined / all / anything else
        }
        g_pool_rank_floor = env_int("MOE_HOST_POOL_RANK_FLOOR", 50);
        if (g_pool_rank_floor < 0)   { g_pool_rank_floor = 0; }
        if (g_pool_rank_floor > 100) { g_pool_rank_floor = 100; }
    }
    // TODO #61 P1: the offline routing trace.  `MOE_EXPERT_TRACE_MIB` caps the file (default 1024); a run
    // that reaches the cap keeps the records it has and stops.
    {
        const char * tr = getenv("MOE_EXPERT_TRACE");
        g_trace_on = tr != nullptr && tr[0] != '\0';
        if (g_trace_on) {
            g_trace_path      = tr;
            g_trace_max_bytes = (int64_t) env_int("MOE_EXPERT_TRACE_MIB", 1024) * 1024 * 1024;
            if (g_trace_max_bytes < 1024 * 1024) {
                g_trace_max_bytes = 1024 * 1024;
            }
            env_logf(GGML_LOG_LEVEL_WARN, "%s: MoE routing trace ON -> %s (cap %.0f MiB; "
                      "MOE_EXPERT_TRACE_MIB).  This is a diagnostic: the prefill band pays a device readback "
                      "per op, so expect a slower run.  Replay it with scripts/moe-trace-replay.py.\n",
                      __func__, g_trace_path.c_str(), (double) g_trace_max_bytes / (1024 * 1024));
        }
    }
    if (g_prefill_seed_n < 0) {
        g_prefill_seed_n = 0;
    }
    if (g_period < 1) {
        g_period = 1;
    }
}

int name_layer(const ggml_tensor * t) {
    const char * n = (t != nullptr) ? t->name : "";
    const char * d = strrchr(n, '-');
    if (d != nullptr && d[1] != '\0') {
        return atoi(d + 1);       // op output name: ffn_moe_gate-12
    }
    if (strncmp(n, "blk.", 4) == 0) {
        return atoi(n + 4);       // weight name: blk.12.ffn_gate_exps.weight
    }
    return -1;
}

std::string name_role(const ggml_tensor * t) {
    std::string n = (t != nullptr) ? t->name : "?";
    if (d != std::string::npos) {
        n.resize(d);
    }
    return n;
}

// Canonical role token shared by the host master and the (meta-copy-named) simple tensor:
// `blk.5.ffn_gate_exps.weight` and `Meta(ROCm0,ROCm1)#blk.5.ffn_gate_exps.weight#0` both normalize to
// `ffn_gate_exps.weight`.  Used only as the semantic consumer-lookup key.
std::string sem_role(const ggml_tensor * t) {
    std::string n = (t != nullptr) ? t->name : "?";
        if (split_copy && last > first + 1) {
            n = n.substr(last + 1);
        } else if (last > first + 1) {
            n = n.substr(first + 1, last - first - 1);
        }
    }
    if (n.compare(0, 4, "blk.") == 0) {
        if (d != std::string::npos) {
            n = n.substr(d + 1);
        }
    }
        n.resize(dash);
    }
    return n;
}

    for (auto it = t.count.begin(); it != t.count.end(); ++it) {
        *it >>= 1;
    }
    for (auto it = t.ghost.begin(); it != t.ghost.end(); ++it) {
        *it >>= 1;
    }
}

// per routed id (the access paths): a halving every g_period ids; a no-op under MOE_EXPERT_CACHE_DECAY_PER_CALL,
// where decay_call_locked decays
    t.last_decay = t.clock - (t.clock % g_period);
}

// once per decode policy call, before its accesses: `step` = n_used (one token's routed ids) whatever the call's
// width, so one halving every g_period / n_used calls.  At T = 1 that is the per-id clock's schedule; a verify call of
// T tokens advances it as one token, so the window is T times longer in tokens than the per-id clock's.
typedef intptr_t pool_ssize_t;

#if defined(_WIN32)
static bool pool_file_io_available() {
    static const bool faulted = getenv("MOE_HOST_POOL_DIO_FAULT") != nullptr;
    return !faulted;
}
static pool_fd_t pool_open_file(const char * path, bool dio) {
    if (!pool_file_io_available()) {
        return (pool_fd_t) -1;
    }
    DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN;
    if (dio) {
        flags |= FILE_FLAG_NO_BUFFERING;
    }
                                 nullptr, OPEN_EXISTING, flags, nullptr);
    return h == INVALID_HANDLE_VALUE ? (pool_fd_t) -1 : (pool_fd_t) (intptr_t) h;
}
static void pool_fd_align(pool_fd_t fd, size_t * align) {
    // `FILE_FLAG_NO_BUFFERING` (the O_DIRECT counterpart) requires the offset, the length AND the buffer to
    // be multiples of the volume's PHYSICAL sector size.  4096 is a multiple of every sector size in use
    // (512e and 4Kn), and the caller treats a zero or non-power-of-two value as 4096 anyway.
    (void) fd;
    *align = 4096;
}
static pool_ssize_t pool_pread(pool_fd_t fd, void * dst, size_t len, size_t off) {
    const HANDLE h = (HANDLE) (intptr_t) fd;
    // Issue #307 (DanoPTT): EVERY overlapping read needs its OWN event.  With `hEvent == NULL` the handle
    // itself is the completion object, and a handle is signalled when ANY I/O on it completes -- while the
    // placement read queue hands the SAME fd to `qd` readers at once.  A reader then wakes on another
    // reader's completion and returns while its own ReadFile is still in flight: its slot is published from a
    // buffer the DMA has not written yet (silently wrong expert bytes -> a run that degenerates into one
    // token), and when the read does land the kernel writes the IO_STATUS_BLOCK into a stack frame that is
    // already gone (the silent exit during the prewarm).  MS documents this against one handle with several
    // outstanding operations.  One manual-reset event per reading thread, reset before each ReadFile, makes
    // `GetOverlappedResult` wait for THIS operation.  (POSIX needs nothing: `pread` is synchronous and
    // offset-explicit, which is why the defect is Windows-only.)
    static thread_local HANDLE pool_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (pool_ev == nullptr) {
        return 0;   // a failed fill: the caller falls back to the mapping
    }
    while (done < len) {
        // `ReadFile` takes a DWORD length; a coalesced prefill span is a few MiB, so this is the whole range.
        OVERLAPPED ov = {};
        const unsigned long long o = (unsigned long long) (off + done);
        ov.Offset     = (DWORD) (o & 0xffffffffull);
        ov.OffsetHigh = (DWORD) (o >> 32);
        ResetEvent(pool_ev);
        ov.hEvent = pool_ev;
        DWORD got = 0;
        if (!ReadFile(h, (char *) dst + done, n, &got, &ov)) {
            // The handle is FILE_FLAG_OVERLAPPED, so a queued read reports ERROR_IO_PENDING.  With `hEvent`
            // set, `GetOverlappedResult(h, ...)` waits on THIS operation, not on the shared handle.
            if (GetLastError() != ERROR_IO_PENDING || !GetOverlappedResult(h, &ov, &got, TRUE)) {
                break;   // short/failed read: the caller falls back to the mapping
            }
        }
        done += got;
        if (got == 0) {
            break;
        }
    }
    return (pool_ssize_t) done;
}
static bool pool_aligned_alloc(size_t align, size_t size, void ** out) {
    if (p == nullptr) {
        return false;
    }
    *out = p;
    return true;
}
static void pool_aligned_free(void * p) {
    if (p != nullptr) {
        _aligned_free(p);
    }
}
static void pool_close_file(pool_fd_t fd) {
    if (fd >= 0) {
        CloseHandle((HANDLE) (intptr_t) fd);
    }
}
#else
static bool pool_file_io_available() {
    static const bool faulted = getenv("MOE_HOST_POOL_DIO_FAULT") != nullptr;
    return !faulted;
}
static pool_fd_t pool_open_file(const char * path, bool dio) {
    if (!pool_file_io_available()) {
        return -1;
    }
static void pool_fd_align(pool_fd_t fd, size_t * align) {
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_blksize > 0) {
static pool_ssize_t pool_pread(pool_fd_t fd, void * dst, size_t len, size_t off) {
    return (pool_ssize_t) pread(fd, dst, len, (off_t) off);
}
static bool pool_aligned_alloc(size_t align, size_t size, void ** out) {
static void pool_aligned_free(void * p) {
    free(p);
}
static void pool_close_file(pool_fd_t fd) {
    close(fd);
}
#endif

// One O_DIRECT read (the debug fallback; the default fill is a plain buffered `pread`) of `len` bytes at
// `off` into `dst`, through an aligned bounce buffer (O_DIRECT needs an aligned buffer, length and offset).
// Caller holds `g_mutex`.
//
// rNNN: WHY THIS IS STILL A WHOLE-BLOB BOUNCE, measured rather than assumed.  A GGUF tensor offset is 32-byte
// aligned rather than 4096, so almost every fill is unaligned at both ends.  Splitting it into "bounce the head,
// read the aligned body straight in, bounce the tail" is the obvious optimisation and it LOSES at every size a
// pool fill uses -- the two tiny 4 KiB O_DIRECT reads cost more than the memcpy they save, because a 4 KiB
// unbuffered read is pure device latency (~70 us):
//
//   chunk     bounce+memcpy   head/body/tail   one aligned window
//   576 KiB   6.64 GiB/s      5.21             6.71
//   1 MiB     6.35           5.79             6.72
//   8 MiB     6.73           6.58             6.76
//
// (2048 MiB, QD8, cold, into a fresh huge-page region; the drive plateaus at ~6.8 GiB/s.)  So an unaligned request
// keeps the bounce, and the path that CAN be fully aligned uses one: the covering MIRROR fill, whose destination
// is a contiguous region and whose base is shifted by `file_offs % POOL_PLACE_ALIGN` (`host_pool_t::base_alloc`)
// so the whole tensor is ONE aligned window -- see `pool_mirror_bulk_fill_locked`.
static bool pool_dio_read(pool_fd_t fd, void * dst, size_t len, size_t off, size_t align) {
    if (align == 0 || (align & (align - 1)) != 0) {
        align = 4096;
    }
    if (off % align == 0 && len % align == 0 && ((uintptr_t) dst % align) == 0) {
        const pool_ssize_t n = pool_pread(fd, dst, len, off);
        return n == (pool_ssize_t) len;
    }
    static thread_local void * bounce      = nullptr;
    if (bounce == nullptr || bounce_size < blen) {
        pool_aligned_free(bounce);
        bounce = nullptr;
        bounce_size = 0;
        void * p = nullptr;
        if (!pool_aligned_alloc(align, blen, &p)) {
            return false;
        }
        bounce = p;
        bounce_size = blen;
    }
    const pool_ssize_t n = pool_pread(fd, bounce, blen, aoff);
        return false;
    }
    memcpy(dst, (const char *) bounce + skip, len);
    return true;
}

// ---- rNNN: the PLACEMENT read queue (a small pool of concurrent readers) -----------------------------
//
// Every placement fill in this block is the same shape: a LIST of byte ranges whose destinations are known
// up front, issued one at a time.  One read at a time is a latency wall, not a bandwidth one -- measured on
// this box's SN7100 (`/llm`, real GGUF, O_DIRECT, cold): a 576 KiB read is 2 219 MiB/s at depth 1, 3 896 at
// 2, 5 307 at 3, 6 348 at 4 and 6 937 at 8, and a 1 MiB read 3 103 -> 6 865.  The drive saturates at ~6.8
// GiB/s either way; depth is the whole difference.  A placement fill has no decode latency to lose and its
// work list is complete before the first read, so it can run at depth -- unlike a DEMAND miss, whose next
// read is not known until the routing arrives (that one needs the scheduler change recorded in
// `archive/work/host-pool-demand-overlap/`, not this queue).
//
// The workers are the SAME persistent reader threads block 16's GTT prefill stream already uses
// (`pf_read_pool` below: deliberately leaked, so nothing here creates a thread per fill).  This struct is the
// transport-agnostic job they read; `pool_run_reads` is the submit-and-drain.  Placement fills only, and
// every counter/bookkeeping change stays on the CALLING thread: the workers do the `pread` and nothing else.
struct pool_read_job {
    char * dst = nullptr;
    bool   ok  = true;
};

// The placement queue's depth.  TUNING (not a kill switch): `1` restores the old one-read-at-a-time arm and// is the A/B.  Measured on the two drives this ran on (see the note above): 8 readers is within 5 % of the
// plateau on a 6.8 GiB/s SN7100 and 19 % past 4 on a ~14 GB/s SN8100, and it is the same width block 16's
// prefill span stream already uses (`MOE_EXPERT_GTT_PREFILL_READERS`, default 8), so one run has one story
// about how many readers it has.  The helpers are persistent and parked between fills.
static int pool_fill_qd() {
    static const int qd = [] {
        const int v = env_int("MOE_EXPERT_FILL_QD", 8);
        return v < 1 ? 1 : (v > 16 ? 16 : v);
    }();
    return qd;
}

// `MOE_HOST_POOL_BULK_DIO` (r273): the PLACEMENT read transport.  Defined at the mirror fill below; declared
// here because `pool_decide_dio_locked` reports it (once, at the first pool build) alongside the DEMAND transport.
static bool pool_bulk_fill_dio();

// Run `jobs[0..n)` (all independent, all already reserved) through the reader pool and report how many
// failed.  `dio` selects the O_DIRECT transport (which round-outs through each worker's thread-local bounce,
// see `pool_dio_read`); `align` is the fd's alignment.  The calling thread drains the queue too, so a 1-job
// batch never waits for a helper to wake.
static int pool_run_reads(pool_fd_t fd, bool dio, size_t align, pool_read_job * jobs, int n);

// Fill up to `n` wanted experts into FREE slots concurrently, then publish them.  PLACEMENT ONLY: the caller
// owns every destination (load-time prewarm, the one-shot band re-layout, a covering mirror), nothing is
// evicted, and a slot is published only after its read succeeded -- so a failed job leaves the pool exactly
// as it was and the caller's serial loop retries it with the existing fallbacks.  Returns the number filled.
static int pool_fill_batch_locked(host_pool_t & p, const int32_t * want, int n);

static void   pool_prepopulate_locked(host_pool_t & p, const table_t & t);

// The (slot, device) in-flight event, created lazily on `device` (the device whose stream will record
// it).  Returns nullptr when the index is invalid or the event cannot be created (the caller then just
// skips the drain marker; the slot is conservatively left reusable only after a full sync).
static cudaEvent_t pool_slot_event(host_pool_t & p, int slot, int device) {
    if (slot < 0 || slot >= p.slots || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
        return nullptr;
    }
    if (p.slot_ev[idx] == nullptr) {
        device_guard dg(device);
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        p.slot_ev[idx] = ev;
    }
    return p.slot_ev[idx];
}

// TODO #87: how much can this box actually PIN?  `MOE_HOST_POOL_FRAC` is a percentage of the model's host
// expert set, not of RAM, so on a memory-tight box it can ask for more pinned memory than exists -- and an
// oversized pool does not degrade gracefully: each table's `cudaHostAlloc` fails, that table's pool is
// marked failed, and its reads silently fall back to the per-table bounce (i.e. the disk).  Better to trim
// the pool to what fits and say so.  Measured once, at the first pool build (after the model's own host
// mapping exists, before it is faulted in), so it is stable and order-independent.
static int64_t pool_available_ram_bytes() {
#if defined(__linux__)
    FILE * f = fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return -1;
    }
    char line[256];
    int64_t kb = -1;
    while (fgets(line, sizeof(line), f) != nullptr) {
        long long v = 0;
        if (sscanf(line, "MemAvailable: %lld kB", &v) == 1) {
            kb = (int64_t) v;
            break;
        }
    }
    fclose(f);
    int64_t avail = kb > 0 ? kb * 1024 : -1;
    // wip/host-read-transport (TODO #306 option 3): `MemAvailable` is HOST-WIDE, so inside a memory cgroup
    // (container, systemd scope) the fit test asks about RAM this process may not use -- it answers "the set
    // fits", the run lives in the mapping arm, and the mapping collapses (measured: 898 MiB/s of mapping
    // fills in a 32G scope whose host reported ~57 GiB available).  Take the smaller of the two.
    {
        // The process's OWN cgroup, not the root: `/sys/fs/cgroup/memory.max` is the host's limit ("max"),
        // and reading it is what made the first version of this report "the set fits" inside a 32G scope.
        FILE * cg = fopen("/proc/self/cgroup", "r");
        if (cg != nullptr) {
            char line[512];
            while (fgets(line, sizeof(line), cg) != nullptr) {
                if (strncmp(line, "0::", 3) == 0) {              // cgroup v2: "0::<path>"
                    char * nl = strchr(line, '\n');
                    if (nl != nullptr) {
                        *nl = '\0';
                    }
                    break;
                }
            }
            fclose(cg);
        }
        char fmax[600], fcur[600];
        char line[256];
        int64_t lim = -1, cur = -1;
        FILE * g = fopen(fmax, "r");       // cgroup v2
        if (g != nullptr) {
            if (fgets(line, sizeof(line), g) != nullptr && strncmp(line, "max", 3) != 0) {
                lim = atoll(line);
            }
            fclose(g);
        }
        g = fopen(fcur, "r");
        if (g != nullptr) {
            if (fgets(line, sizeof(line), g) != nullptr) {
                cur = atoll(line);
            }
            fclose(g);
        }
        if (lim > 0 && cur >= 0) {
            const int64_t room = lim - cur;
            if (room > 0 && (avail < 0 || room < avail)) {
                avail = room;
            }
        }
    }
    return avail;
#elif defined(GGML_USE_HIP) && defined(_WIN32)
    return ggml_hip_win_available_ram_bytes();
#else
    return -1;
#endif
}

// wip/host-pool-speed: the slots `t` needs to hold `cov_pct` of its own prior mass, or -1 when there is no
// prior to rank by (the caller then falls back to the uniform ask).  `t.heat` is the persisted long-horizon
// prior applied at registration (`heat_apply_loaded_locked`) -- the same ranking the pool's content uses, so a
// table that has never been seen falls back rather than being sized from noise.  Caller holds `g_mutex`.
static int table_cov_slots_locked(const table_t & t, int cov_pct) {
    if (t.n_experts <= 0) {
        return 1;
    }
        return -1;
    }
    std::vector<uint32_t> h(t.heat.begin(), t.heat.end());
    std::sort(h.begin(), h.end(), std::greater<uint32_t>());
    uint64_t tot = 0;
    for (uint32_t v : h) {
        tot += v;
    }
    if (tot == 0) {
        return -1;   // a prior with no mass at all: nothing to concentrate on
    }
    uint64_t cum = 0;
    for (int i = 0; i < t.n_experts; i++) {
        if (cum * 100 >= tot * (uint64_t) cov_pct) {
            return i + 1;
        }
    }
    return t.n_experts;
}

// One-shot fit of the per-table pool slots by concentration, to the SAME total byte budget the uniform rule
// would spend (`MOE_HOST_POOL_FRAC` of the host expert set).  Runs at the first pool build, when every host
// tensor is registered, so it is order-independent (which is what the per-tensor FRAC rule exists to guarantee).
// `MOE_HOST_POOL_MIB` (an explicit process-wide byte budget) keeps the uniform split.  Caller holds `g_mutex`.
static void pool_fit_cov_locked() {
    if (g_pool_cov_fit) {
        return;
    }
    g_pool_cov_fit = true;
    std::vector<plan_t> plan;
    std::set<const void *> seen;
    int64_t budget = 0;
    int64_t uniform_slots = 0;
    for (const table_t & t : g_tables) {
        if (!t.src_known || t.host == nullptr || t.host_bytes == 0 || t.n_experts <= 0) {
            continue;
        }
        if (!seen.insert(t.host).second) {
            continue;   // one plan per host TENSOR (the pool is shared across a split's per-device tables)
        }
        const int uni = std::max(1, std::min(t.n_experts, (int) ((int64_t) t.n_experts * g_pool_frac / 100)));
        int k = table_cov_slots_locked(t, g_pool_cov_pct);
        if (k < 0) {
            k = uni;    // no prior: ask for what the uniform rule asks for
        }
        k = std::max(1, std::min(k, t.n_experts));
        budget         += (int64_t) uni * (int64_t) t.host_bytes;
        uniform_slots += uni;
        plan.push_back({ t.host, k, t.n_experts, t.host_bytes });
    }
    if (plan.empty() || budget <= 0) {
        return;
    }
    // wip/host-pool-speed W3: the concentration fit is a REDISTRIBUTION at a fixed byte total, so the ceiling
    // has to be applied to the TOTAL it fits to, not afterwards.  Scaling a fitted plan uniformly preserves
    // only the average and collapses the concentration straight back to the uniform rule (measured: FRAC 100
    // + `RAM_PCT=70` gave 144 x 208 slots with and without `MOE_HOST_POOL_SIZING=1`).
    {
        const int64_t cap = pool_ram_cap_locked();
        if (cap > 0 && budget > cap) {
            budget = cap;
        }
    }
    // slots_i = clamp(round(alpha * k_i), 1, n_exp_i); find the largest alpha whose byte total fits.
    auto alloc = [&](double alpha, std::vector<int> * out) {
        int64_t bytes = 0;
        if (out != nullptr) {
            const plan_t & c = plan[i];
            int sl = (int) std::llround(alpha * (double) c.k);
            sl = std::max(1, std::min(c.n_exp, sl));
            bytes += (int64_t) sl * (int64_t) c.bytes;
            if (out != nullptr) {
                (*out)[i] = sl;
            }
        }
        return bytes;
    };
    double lo = 0.0, hi = 1.0;
    while (alloc(hi, nullptr) <= budget && hi < 1e9) {
        hi *= 2.0;
    }
    for (int it = 0; it < 80; it++) {
        const double mid = 0.5 * (lo + hi);
        if (alloc(mid, nullptr) <= budget) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    std::vector<int> slots;
    int64_t used = alloc(lo, &slots);
    // Hand the rounding leftovers to the tables that want the most slots (largest k first) while they fit, then
    // (if a floor overshot) take slots back from the smallest-k tables until the budget is respected.
        order[i] = i;
    }
        while (slots[i] < plan[i].n_exp && used + (int64_t) plan[i].bytes <= budget) {
            slots[i]++;
            used += (int64_t) plan[i].bytes;
        }
    }
    for (auto it = order.rbegin(); it != order.rend() && used > budget; ++it) {
        while (slots[i] > 1 && used > budget) {
            slots[i]--;
            used -= (int64_t) plan[i].bytes;
        }
    }
    int64_t kept = 0;
    int64_t kept_bytes = 0;
        g_pool_cov_slots[plan[i].host] = slots[i];
        kept += slots[i];
        kept_bytes += (int64_t) slots[i] * (int64_t) plan[i].bytes;
    }
    g_pool_cov_bytes = kept_bytes;
    GGML_LOG_INFO("%s: host pool SIZING = cov%d (concentration, %s): %zu host tensors, budget %.1f MiB, "
                  "alpha=%.3f, %lld slots vs %lld uniform (%.1f %%) -- per-table slots now follow each table's "
                  "own routing concentration instead of a flat FRAC (MOE_HOST_POOL_SIZING=0 restores it)\n",
                  __func__, g_pool_cov_pct,
                  "MOE_HOST_POOL_COV_PCT of each table's prior mass",
                  (long long) kept, (long long) uniform_slots,
                  uniform_slots > 0 ? 100.0 * (double) kept / (double) uniform_slots : 0.0);
}

// TODO #87 (1): decide whether the pool fills from the page cache or with O_DIRECT.  Called ONCE, from the
// first pool build, so every pool and every bounce path in the process agrees.
//
// The trade is RAM, not I/O policy: a buffered fill leaves the set in the page cache, which then serves the
// bytes no tier holds (the FRAC remainder, and the whole set for a prefill ubatch's staging) at RAM speed --
// measured on the 2x R9700 field config, `--host-experts pool` went 287 -> 733 t/s prefill and 23.1 -> 53.7
// t/s decode for the switch alone.  But the page cache and the pinned pool compete for the same RAM, so on a
// box where the set does not fit in what the pool leaves, buffering thrashes and O_DIRECT wins (the 30 GiB
// gfx1100 box: DIO=1 is the stable disk-tier shape, FRAC 90 + buffered swapped).
//
// The test is the one `MOE_HOST_POOL_RAM_PCT` already takes: if the planned pinned pool PLUS the whole host
// expert set fits in MemAvailable, the page cache can hold the set and buffering is free; otherwise every
// buffered miss evicts the cache it needs.  The middle band (the set fits, the set + a full pool does not)
// is unmeasured -- a forced `MOE_HOST_POOL_DIO=0|1` is the escape hatch there.
// Caller holds `g_mutex`.
static bool pool_dio_effective(bool want) {
    if (!want || pool_file_io_available()) {
        return want;
    }
    // issue #274: O_DIRECT fills need `pool_open_file`, and a platform without the pool's file I/O reports
    // the tier absent (POSIX has it, Windows has it since the ReadFile arm, and `MOE_HOST_POOL_DIO_FAULT=1`
    // removes it deliberately).  Asking for the disk tier where it is absent used to fail EVERY pool fill,
    // fail every pool, and then fail the bounce fallback as well -- while the demand path still recorded the
    // slot as resident, so the run produced garbage rather than a slow answer.  The tier is an optimisation,
    // not a requirement (the pool's master is the read-only model mapping), so refuse it and keep the pool.
    static bool warned = false;
    if (!warned) {
        warned = true;
        GGML_LOG_WARN("%s: O_DIRECT fills are NOT available on this platform (the pool's file I/O is "
                      "disabled, or MOE_HOST_POOL_DIO_FAULT is set), so the host pool fills through the model "
                      "mapping / page cache instead.  Nothing is disabled: the pool, its pin, the in-place "
                      "cold read and the per-table bounce ring are unchanged.\n", __func__);
    }
    return false;
}

static void pool_decide_dio_locked(int64_t host_total, int64_t planned_pool) {
    if (g_pool_dio_decided) {
        return;
    }
    g_pool_dio_decided = true;
    // r212: mirror the operator's `--load-mode` when the loader told us what it was.  A pool filling from
    // a MAPPED master reads through the page cache, so `--load-mode mmap` is a request for the page cache;
    // bypassing it (the old heuristic: "the set does not fit beside the pool") is both a surprise and
    // slower on the only read that cannot be avoided (the population), measured on a 113 GB model at
    // `-ncmoe 48 -lme 60`: 95.20 GiB of storage reads at 2 785 MiB/s where the mapping was 4x faster and
    // stayed reusable.  `MOE_HOST_POOL_DIO=0|1` (handled above) still forces either arm.
    if (g_pool_load_mode >= 0) {
        g_pool_dio = pool_dio_effective(g_pool_load_mode != 0);
        // The mirror is the POLICY, but the trade-off is worth stating at the moment it is taken: when the
        // set does not fit beside the pinned pool, a buffered fill's page cache competes with the pool for
        // the same RAM (r112 measured O_DIRECT as the right arm there: 18-19 vs 3.2-3.3 t/s on a box whose
        // set overflowed).  An operator who asked for `--load-mode mmap` asked for the page cache, so this
        // is their call, not ours -- say what it costs and leave the override one env var away.
        const int64_t avail_m   = pool_available_ram_bytes();
        const int64_t planned_m = planned_pool;
        const bool    tight     = avail_m > 0 && planned_m > 0 && host_total > 0 &&
                                  planned_m + host_total > avail_m;
#if defined(_WIN32)
        // issue #274 follow-up (@DanoPTT): on Windows the "page cache as L3" model does not hold in the
        // memory-tight band, because a mapped-view fill is a DEMAND FAULT per page (measured ~250 MiB/s
        // while the GPU computed ~2 % of a 4k-token prefill, and the whole expert set re-read per pass)
        // rather than the kernel's readahead.  The direct tier reads the same bytes as large unbuffered
        // `ReadFile`s and does not push the page cache around, so it is the memory-tight arm HERE even when
        // the operator asked for `--load-mode mmap`.  `MOE_HOST_POOL_DIO=0` is the escape hatch.
        if (!g_pool_dio && tight) {
            g_pool_dio = pool_dio_effective(true);
            GGML_LOG_INFO("%s: host pool fill mode: O_DIRECT -- Windows takes the direct tier in the "
                          "memory-tight band even with --load-mode mmap (a mapped fill is a demand fault per "
                          "page there; --load-mode buffered|none asks for the page cache)\n", __func__);
        }
#endif
        GGML_LOG_INFO("%s: host pool fill mode: %s -- mirroring --load-mode %s%s\n", __func__,
                      g_pool_dio ? "O_DIRECT (page cache bypassed)" : "buffered (page cache as L3)",
                      g_pool_dio ? "direct-io" : "mmap/mlock",
                      (!g_pool_dio && tight) ? "; NOTE MemAvailable does not hold the pool AND the host expert set, "
                      "so the page cache cannot keep it -- --load-mode dio is the memory-tight arm (or auto, for "
                      "the adaptive ladder)" : "");
        if (!g_pool_dio && tight) {
            GGML_LOG_INFO("%s: host pool memory: MemAvailable %.1f MiB, planned pool %.1f MiB, host expert set "
                          "%.1f MiB (buffered fills follow --load-mode mmap; the fills may re-read after reclaim)\n",
                          __func__, (double) avail_m / (1024.0 * 1024.0), (double) planned_m / (1024.0 * 1024.0),
                          (double) host_total / (1024.0 * 1024.0));
        }
        return;
    }
    const int64_t avail = pool_available_ram_bytes();
    if (avail <= 0 || host_total <= 0) {
        g_pool_dio = pool_dio_effective(true);   // no MemAvailable to reason with: keep the memory-tight default (r112)
        GGML_LOG_INFO("%s: host pool fill mode: O_DIRECT (no MemAvailable, keeping the memory-tight default;"
                      " --load-mode buffered|none asks for the page cache)\n", __func__);
        return;
    }
    int64_t pool = planned_pool;
    if (g_pool_ram_pct > 0) {
        const int64_t cap = (int64_t) ((double) avail * (double) g_pool_ram_pct / 100.0);
            pool = cap;
        }
    }
    g_pool_dio = pool_dio_effective(pool + host_total > avail);
    GGML_LOG_INFO("%s: host pool fill mode: %s -- MemAvailable %.1f MiB, planned pool %.1f MiB, host expert"
                  " set %.1f MiB (%s)\n", __func__,
                  g_pool_dio ? "O_DIRECT (page cache bypassed)" : "buffered (page cache as L3)",
                  (double) avail / (1024.0 * 1024.0), (double) pool / (1024.0 * 1024.0),
                  (double) host_total / (1024.0 * 1024.0),
                  g_pool_dio ? "the set does not fit beside the pool" : "the set fits beside the pool");
}

// ---------------------------------------------------------------------------------------------------------
// wip/host-read-transport: the ADAPTIVE transport (see `wip/host-read-transport/DESIGN.md`).  Caller holds
// `g_mutex` for every function here.

static const char * pool_transport_name(int a) {
    return a == POOL_TR_FILE ? "file" : (a == POOL_TR_DIO ? "dio" : "map");
}

// PR-M2: active unlocked parallel decode-miss I/O counter and deferred transport escalation state.
// Closing open fds in `pool_transport_reopen_locked` while decode workers are reading them is unsafe;
// any runtime escalation requested during an unlocked decode wave is deferred until `g_decode_io_inflight == 0`.
static void pool_transport_reopen_locked() {
    for (auto & kv : g_host_pools) {
        if (kv.second.fd >= 0) {
            pool_close_file(kv.second.fd);
            kv.second.fd = -1;
        }
    }
    for (table_t & t : g_tables) {
        if (t.src_fd >= 0) {
            pool_close_file(t.src_fd);
            t.src_fd = -1;
        }
    }
}

static void pool_transport_apply_locked(int next, const char * why) {
    if (next < 0 || next >= POOL_TR_N) {
        return;
    }
    if (next == POOL_TR_FILE && !g_pool_stage_span) {
        // the coupling above, for an explicit request (`--load-mode buffered`, MOE_HOST_POOL_TRANSPORT=file)
        GGML_LOG_WARN("%s: a buffered per-expert transport needs the coalesced prefill read "
                      "(MOE_HOST_POOL_STAGE_SPAN is 0, and the pair is the measured -41 %% arm): keeping the "
                      "MAPPING transport instead.  Unset MOE_HOST_POOL_STAGE_SPAN to use buffered reads.\n",
                      __func__);
        next = POOL_TR_MAP;
        why  = "the coalesced span is off, so the buffered arm is refused";
    }
    if (next == POOL_TR_DIO && !pool_dio_effective(true)) {
        // r293: `--load-mode dio` PINNS the transport (there is no separate override any more), so this is the one
        // place the "can this platform read the file at all?" question is asked on the pinned path -- it used to be
        // asked only by `pool_decide_dio_locked`, which a pin skips.  `pool_dio_effective` has already WARNed; land
        // on the mapping, which every pool has (its master IS the mapping), rather than half-applying the disk tier.
        next = POOL_TR_MAP;
        why  = "this platform has no pool file I/O, so the disk tier is not available";
    }
    const int prev = g_pool_transport;
    if (g_pool_tr_applied && next == prev) {
        return;
    }
    g_pool_tr_applied = true;
    pool_transport_reopen_locked();
    g_pool_transport        = next;
    g_pool_dio              = next == POOL_TR_DIO;
    g_pool_fill_src_file    = next >= POOL_TR_FILE;
    g_pool_demand_src_file  = next >= POOL_TR_FILE;
    g_pool_tr_stalls        = 0;
    g_pool_tr_probe_wins    = 0;
    g_pool_tr_samples_bounce = 0;
    g_pool_tr_ewma_us       = 0.0;
    g_pool_tr_reads         = 0;
    g_pool_tr_fill_calls    = 0;
    if (prev >= 0 && next != prev) {
        g_pool_tr_switches++;   // a real transition; the initial apply is not one
    }
    GGML_LOG_INFO("%s: host read transport -> %s (%s)\n", __func__, pool_transport_name(next), why);
}

static bool table_direct_readable(const table_t & t);
static bool direct_fill_wanted();

static void pool_transport_init_locked(const table_t & t, int64_t planned_pool) {
    // TODO #332: the first pool build cannot be inside the `--fit` probe's quiet log scope, so it is one of the
    // three points that report what `parse_env()` buffered (a no-op after the first).
    env_log_flush();
    // `MOE_HOST_POOL_DIO=0|1` and `MOE_HOST_POOL_TRANSPORT=map|file|dio` were REMOVED: `--load-mode` IS the
    // demand-transport decision (it reports itself through `moe_cache_set_host_fill_mode`), so a separate
    // override was a second spelling of the same choice.  Say so rather than ignoring them, because a stale
    // `runme` would otherwise silently run an arm it did not ask for.  Reported HERE because it belongs to the
    // transport, one line above the decision it describes; `parse_env`'s own diagnostics are buffered and
    // flushed late instead (`env_logf`, TODO #332), so nothing is lost either way.
    {
        static bool dep_warned = false;
        if (!dep_warned && (getenv("MOE_HOST_POOL_DIO") != nullptr ||
                            getenv("MOE_HOST_POOL_TRANSPORT") != nullptr ||
                            getenv("MOE_HOST_POOL_BULK_DIO") != nullptr)) {
            dep_warned = true;
            if (getenv("MOE_HOST_POOL_DIO") != nullptr || getenv("MOE_HOST_POOL_TRANSPORT") != nullptr) {
                GGML_LOG_WARN("%s: MOE_HOST_POOL_DIO / MOE_HOST_POOL_TRANSPORT are REMOVED and are being ignored: "
                              "`--load-mode` IS the demand transport, and it is the only thing that decides it "
                              "(dio -> O_DIRECT, buffered/none -> a buffered pread, mmap -> the page cache, "
                              "auto -> the adaptive ladder).\n", __func__);
            }
            if (getenv("MOE_HOST_POOL_BULK_DIO") != nullptr) {
                GGML_LOG_WARN("%s: MOE_HOST_POOL_BULK_DIO was RENAMED to MOE_HOST_POOL_PLACEMENT_MODE=dio|buffered "
                              "and is being ignored.\n", __func__);
            }
        }
    }
    // The PLACEMENT transport is its own decision (`MOE_HOST_POOL_PLACEMENT_MODE`) and is reported here, once per
    // load, because it does NOT follow what the demand line below names: a placement read is a copy into the
    // pool's own storage, so the page cache cannot keep the second copy (r273: +33.7 GiB high-water buffered
    // against +3.9 GiB O_DIRECT for the same bytes).
    {
        static bool place_reported = false;
        if (!place_reported) {
            place_reported = true;
            // wip/apu-expert-gtt (issue #347): the ARENA tier has no placement at all -- its reads are demand
            // fills and prefill spans, sized from the load mode below.  Reporting a PLACEMENT transport there
            // named a decision with no consumer (and the tier's preflight says the pool does not apply).
            const bool pdio = pool_bulk_fill_dio() && pool_file_io_available();
            if (!g_gtt_arena) {
                GGML_LOG_INFO("%s: host pool PLACEMENT reads: %s (MOE_HOST_POOL_PLACEMENT_MODE=%s) -- the prewarm, the "
                              "band re-layout and a covering mirror%s\n", __func__,
                              pdio ? "O_DIRECT" : "buffered (the page cache keeps a second copy of the set)",
                              pool_bulk_fill_dio() ? "dio" : "buffered",
                              pool_bulk_fill_dio() && !pool_file_io_available()
                                  ? " would be O_DIRECT but this platform has no pool file I/O"
                                  : "");
            }
        }
    }
    if (g_pool_tr_applied || g_pool_tr_mode < 0) {
        return;
    }
    if (g_pool_tr_mode < 3) {
        // a PIN: no monitoring (an A/B arm must be the arm it names)
        g_pool_transport = -1;
        pool_transport_apply_locked(g_pool_tr_mode, "pinned by --load-mode");
        // r273: `pool_decide_dio_locked()` NEVER RUNS when the transport is pinned, so the one test that asks
        // "can this box afford a buffered fill at all?" was silently skipped for every `--load-mode
        // mmap|buffered|dio` run -- which is how a mirror plan reached a 2x page-cache footprint on a box that
        // the test would have flagged.  The pin still WINS (an operator who named the transport gets it), but
        // the log states the trade it is taking, and names the arm that would avoid it.  The one-shot
        // PLACEMENT read is already O_DIRECT regardless (see `pool_mirror_bulk_fill_locked`), so this is about
        // DEMAND fills re-reading after reclaim.
        const int64_t avail = pool_available_ram_bytes();
        const int64_t host  = g_preflight_host_bytes;
        if (avail > 0 && planned_pool > 0 && g_pool_transport != POOL_TR_DIO && host > 0 &&
            planned_pool + host > avail) {
            GGML_LOG_WARN("%s: the host read transport is PINNED to %s, but MemAvailable (%.1f MiB) does not hold "
                          "the planned pool (%.1f MiB) plus the host expert set (%.1f MiB), so a buffered demand "
                          "fill competes with the pinned pool for the same RAM and may re-read after reclaim.  "
                          "This is the memory-tight band `pool_decide_dio_locked` was written for, and a pinned "
                          "transport skips it: --load-mode dio is that arm, and --load-mode auto lets the "
                          "stall/probe monitor decide.  Keeping %s as asked.\n",
                          __func__, pool_transport_name(g_pool_transport), (double) avail / (1024.0 * 1024.0),
                          (double) planned_pool / (1024.0 * 1024.0), (double) host / (1024.0 * 1024.0),
                          pool_transport_name(g_pool_transport));
        }
        // r344 (issue #347 follow-up): the ARENA tier has no host pool, so `planned_pool == 0` and the
        // memory-tight warning above never fires -- yet a pinned `map` transport is exactly the arm that
        // turns every arena miss into a `memcpy` out of the pageable model mapping, i.e. GGUF pages that
        // become MAPPED page cache and are evicted/re-faulted under a memory cap (the cgroup `memory.max`
        // case in issue #347).  The arena's read transport is `--load-mode`'s decision like any other, so
        // name the arm and the one that reads straight into a slot.  The arena records its set in the
        // per-device preflight bytes (its host-pool accumulator is deliberately not built on this tier).
        const int64_t arena_set = t.device >= 0 && t.device < GGML_CUDA_MAX_DEVICES
                                    ? g_preflight_device_bytes[t.device] : 0;
        if (g_gtt_arena && g_pool_transport == POOL_TR_MAP && arena_set > 0) {
            char budget_note[64];
                snprintf(budget_note, sizeof(budget_note), "a -lme budget");
            } else {
                snprintf(budget_note, sizeof(budget_note), "%.1f MiB of slots",
                         (double) g_budget / (1024.0 * 1024.0));
            }
            GGML_LOG_WARN("%s: this APU's GTT expert store is the MoE ARENA (%s against a %.1f MiB expert set), "
                          "and this load PINNED its read transport to the MAPPING (--load-mode "
                          "mmap/mmap+mlock/mlock).  Every arena miss is then a memcpy out of the pageable model "
                          "mapping, so the expert pages enter the page cache as MAPPED pages; under a memory cap "
                          "(a cgroup memory.max, a model larger than RAM) that cache is the only elastic tier, so "
                          "it churns and each miss is a major fault.  --load-mode buffered keeps the mapped master "
                          "(so --lazy-mode still works) and reads each miss straight into its arena slot (the "
                          "direct fill, no bounce and no H2D); --load-mode auto starts on the mapping and falls to "
                          "that arm on a stall.  The bytes are identical; only the transport differs.\n",
                          __func__, budget_note, (double) arena_set / (1024.0 * 1024.0));
        }
        return;
    }
    // CAMPAIGN INSTRUMENT: start on a named arm (the only way to exercise escalation on demand).
    {
        const char * st = getenv("MOE_HOST_POOL_TR_START");
        if (st != nullptr) {
            int forced = -1;
            if      (strcmp(st, "map")  == 0) forced = POOL_TR_MAP;
            else if (strcmp(st, "file") == 0) forced = POOL_TR_FILE;
            else if (strcmp(st, "dio")  == 0) forced = POOL_TR_DIO;
            if (forced >= 0) {
                g_pool_transport = -1;
                pool_transport_apply_locked(forced, "MOE_HOST_POOL_TR_START (campaign instrument)");
                return;
            }
        }
    }
    // OPTIMISTIC START (maintainer decision, 2026-11-11): always begin on the mapping arm and let the
    // fall-down handle it.  The mapping is the fastest arm whenever the page cache holds the set (17 GiB/s
    // random warm against 7 for a buffered read), it is what every delivered run uses today, and being wrong
    // about it costs one epoch of evidence (64 MiB of reads) before the monitor moves.  So NO capacity prior
    // selects the arm: the cgroup-aware `pool_available_ram_bytes()` stays as the root-cause fix for the other
    // users of that number (the pinned-pool RAM ceiling), not as a transport selector.
    (void) planned_pool;
    g_pool_transport = -1;
    // ---- the ONE deviation, and it is UMA-only (maintainer decision, 2026-11-11) ----------------------
    //
    // On the GTT arena tier the `file` arm is not merely equal to the mapping: it can fill STRAIGHT into the
    // arena slot (P4b), deleting the bounce copy AND the H2D, which no read timer in this ladder can see.  So the
    // probe below cannot discover it (it needs a 1.5x win on per-read times; the end-to-end win is ~1.15x) and
    // with a frozen prior it never latches `file` -- measured 0 of 5 runs, 25.4 against 28.8 t/s, a systematic
    // ~11 % (MEASUREMENTS.md §23.3).  Starting on `file` therefore buys the win deterministically.
    //
    // Deliberately NARROW:
    //   * the GTT arena tier only (`g_gtt_arena`) -- the discrete host pool keeps r262's optimistic map start
    //     exactly, so nothing about a discrete box changes;
    //   * RDNA3_5 only (the maintainer's call: this is a UMA-shaped optimisation, and gfx1151 is the APU this
    //     campaign measures).  A future APU on another family keeps the delivered start until it is measured;
    //   * only when the direct fill is actually available (its kill switch is on and the geometry allows it).
    //     With the direct fill off the two arms are level on the bounce path (measured `file` 24.8-25.1 against
    //     `map` 24.4-25.3 t/s), so nothing is lost by the deviation, but there is nothing to gain either -- and
    //     starting on `file` there would be a fork of r262's decision with no evidence behind it.
    {
        const int  cc = t.device >= 0 ? ggml_cuda_info().devices[t.device].cc : 0;
        const bool uma_start = g_gtt_arena && GGML_CUDA_CC_IS_RDNA3_5(cc) && direct_fill_wanted() &&
                               table_direct_readable(t);
        if (uma_start) {
            pool_transport_apply_locked(POOL_TR_FILE,
                "RDNA3_5 UMA start: the buffered arm fills straight into the arena slot (no bounce, no H2D), "
                "which the probe cannot see and the one-way ladder would otherwise never reach");
            return;
        }
    }
    pool_transport_apply_locked(POOL_TR_MAP, "optimistic start (the mapping is the fast arm when cached)");
}

// The next arm in the ladder (map -> file -> dio) that this platform can serve (-1 = none).  Caller holds
// `g_mutex`.
static int pool_transport_next_arm_locked() {
    for (int a = g_pool_transport + 1; a < POOL_TR_N; a++) {
        // THE COUPLING (TODO #306's second condition): a per-expert buffered read without the coalesced span
        // is the measured -41 % pair, because at depth 1 a 0.6 MiB `pread` is latency-bound where the mapping
        // gets fault-around prefetch.  `MOE_HOST_POOL_STAGE_SPAN=0` is a delivery kill switch, so it WINS: the
        // file arm is not selectable at all and the ladder steps over it to O_DIRECT (which does not pay the
        // fault storm either).  Nothing an operator can type lands in the bad pair.
        if (a == POOL_TR_FILE && !g_pool_stage_span) {
            continue;
        }
        if (a == POOL_TR_MAP || pool_file_io_available()) {
            return a;
        }
    }
    return -1;
}

// Move ONE step down the ladder (map -> file -> dio) and stay there.  One way is the DECISION: a box that
// fell short once is likely to again, and the page cache a reverse switch would rebuild may itself be what
// caused the shortfall, so a slower consistent point beats a flapping optimum.  Caller holds `g_mutex`.
static void pool_transport_escalate_locked(const char * why) {
    const int next = pool_transport_next_arm_locked();
    g_pool_tr_stalls = 0;
    if (next >= 0) {
        pool_transport_apply_locked(next, why);
    }
}

// Read `len` bytes through `arm` into `dst`, timed.  `map_src` is the exact address to memcpy from (the mapping
// arm needs it; a file arm uses `file_off`).  Shared by the probe-fill A/B.  Caller holds `g_mutex`.
                                     char * dst, int arm, int64_t * us_out) {
    if (us_out != nullptr) {
        *us_out = 0;
    }
    if (len == 0 || dst == nullptr) {
        return false;
    }
    if (arm == POOL_TR_MAP) {
        if (map_src == nullptr) {
            return false;
        }
        const int64_t t0 = ggml_time_us();
        memcpy(dst, map_src, len);
        if (us_out != nullptr) {
            *us_out = ggml_time_us() - t0;
        }
        return true;
    }
        return false;
    }
    if (fd < 0) {
        return false;
    }
    pool_fd_align(fd, &align);
    const int64_t t0 = ggml_time_us();
    const bool ok = arm == POOL_TR_DIO
                      ? pool_dio_read(fd, dst, len, file_off, align)
                      : pool_pread(fd, dst, len, file_off) == (pool_ssize_t) len;
    if (us_out != nullptr) {
        *us_out = ggml_time_us() - t0;
    }
    pool_close_file(fd);
    return ok;
}

// One probe sample: the other arm served the same-sized read.  Latch the ladder when it wins by `gain` x,
// `N` samples running, against what the CURRENT arm's reads have been taking.
static void pool_transport_probe_compare_locked(int64_t probe_us, int64_t cur_us, bool from_bounce) {
    if (probe_us <= 0 || cur_us <= 0) {
        return;
    }
    if (from_bounce) {
        g_pool_tr_samples_bounce++;
    }
    // Hold the ladder until the demand path has produced its own samples: until then the evidence is
    // preload-phase fills only, which favour the file arm by construction (see the declaration).
    if (g_pool_tr_bounce_seen && g_pool_tr_samples_bounce < g_pool_tr_probe_n) {
        g_pool_tr_probe_wins = 0;
        return;
    }
    const int    next_arm = pool_transport_next_arm_locked();
    const double need     = next_arm == POOL_TR_DIO ? g_pool_tr_probe_gain_dio : g_pool_tr_probe_gain;
    if ((double) probe_us * need < (double) cur_us) {
        if (++g_pool_tr_probe_wins >= g_pool_tr_probe_n) {
            const int next = next_arm;
            char why[192];
            snprintf(why, sizeof(why), "probe fill: %s served the same read in %lld us against this arm's "
                     "%lld us, %d samples running", next >= 0 ? pool_transport_name(next) : "?",
                     (long long) probe_us, (long long) cur_us, g_pool_tr_probe_wins);
            pool_transport_escalate_locked(why);
        }
    } else {
        g_pool_tr_probe_wins = 0;
    }
}

// Observe ONE read (bytes, wall time) and escalate on a STALL.  Called from the fill and the bounce path.
static void pool_transport_observe_locked(int64_t bytes, int64_t us) {
    if (g_pool_tr_mode != 3 || g_pool_transport >= POOL_TR_DIO || bytes <= 0 || us < 0) {
        return;
    }
    g_pool_tr_reads++;
    if (g_pool_tr_reads > 32 && g_pool_tr_ewma_us > 0.0) {
        if ((double) us > g_pool_tr_stall_k * g_pool_tr_ewma_us) {
            if (++g_pool_tr_stalls >= g_pool_tr_stall_n) {
                char why[160];
                snprintf(why, sizeof(why), "stall: %d consecutive reads over %.1fx this arm's own %.0f us",
                         g_pool_tr_stalls, g_pool_tr_stall_k, g_pool_tr_ewma_us);
                pool_transport_escalate_locked(why);
                return;
            }
        } else {
            g_pool_tr_stalls = 0;
        }
    }
    g_pool_tr_ewma_us = g_pool_tr_ewma_us <= 0.0 ? (double) us : (0.9 * g_pool_tr_ewma_us + 0.1 * (double) us);
}

// Cap this table's `slots` so the WHOLE pinned pool stays under `MOE_HOST_POOL_RAM_PCT` % of MemAvailable.
// Caller holds `g_mutex` (it updates the process-wide running total).
//
// wip/host-pool-speed W3: the ceiling is applied as ONE proportional scale over every table, not as a shave
// of whichever tables happen to register last.  The old form gave the registration-order tail ONE slot each
// once the running total reached the cap -- measured on the 122B at `RAM_PCT=70`: 14 of 144 tables at 1 slot
// and **-40 % decode** for 10 % fewer slots (README §14.6), and on the 3-GPU pair at `FRAC=100` the same
// effect alone dropped the pool's hit rate from 0.91 to 0.78.  A proportional shave costs every table a
// little coverage instead, which is what a memory ceiling should do.
//
// `planned_total` is the pre-ceiling pinned size the caller was aiming for (FRAC / MIB / cov plan), i.e. the
// denominator the ceiling is compared against.  It is a process-wide number, so the scale is too.
// The `MOE_HOST_POOL_RAM_PCT` ceiling in bytes, measured once (0 = no ceiling: disabled, or no MemAvailable).
#if defined(_WIN32) && defined(GGML_USE_HIP)
// On Windows WDDM ROCm (measured on 64 GiB host, 2x R9700, ROCm 10.0), hipHostMalloc(portable|mapped)
// pins non-evictable pages in the WDDM NON_LOCAL (SYSMEM) segment and does not always fail cleanly for
// g_pinned_off to latch: D3DKMT NON_LOCAL AvailableForReservation reports ~24002 MiB (23.44 GiB on a
// 64 GiB / 47.7 GiB shared budget), while empirical pass is 22.15 GiB and TDR trips at 22.26 GiB
// (~1.18 GiB below AvailableForReservation; hipErrorLaunchFailure poisons the HIP context after ~19 s).
static int win32_wddm_shm_pct() {
    static const int pct = env_int("MOE_HOST_POOL_WIN32_SHM_PCT", 70);
    return pct > 100 ? 100 : pct;
}

// Multi-GPU VMM slab accounting paired with multi-adapter `ggml_hip_win_shared_mem_budget()`.
// `ggml_hip_win_shared_mem_budget()` takes `max_d` across discrete adapters for non-spill aperture /
// NON_LOCAL bytes, so at most one adapter's slab (`max_slab`) is already reflected in `shm_resident_mib`.
// Add only the remaining devices' slabs (`sum_d(S_d) - max_d(S_d)`) to avoid 2x overcounting under
// `GGML_CUDA_SLAB=1` with asymmetric slab sizes across GPUs.  Returns 0 immediately when no slab is live.
static int64_t win32_extra_slab_mib() {
    const size_t total = ggml_cuda_slab_mapped_bytes_other(-1);
    if (total == 0) {
        return 0;
    }
    const int n_dev = ggml_backend_cuda_get_device_count();
    size_t max_slab = 0;
    for (int d = 0; d < n_dev && d < GGML_CUDA_MAX_DEVICES; ++d) {
        const size_t other = ggml_cuda_slab_mapped_bytes_other(d);
        const size_t own   = total > other ? (total - other) : 0;
        if (own > max_slab) {
            max_slab = own;
        }
    }
    return (int64_t) ((total > max_slab ? (total - max_slab) : 0) >> 20);
}

// Minimum Windows system commit headroom (MiB) kept free below CommitLimit before refusing implicit
// pinned growth (default 4096 MiB; 0 disables).  WDDM charges ~1:1 commit for VRAM, so pushing
// CommitTotal close to CommitLimit triggers Windows pagefile.sys swap-write storms.
static bool win32_wddm_pin_headroom_ok(size_t need_bytes,
                                       int64_t * out_ceil_mib      = nullptr,
                                       int64_t * out_hard_ceil_mib = nullptr,
                                       int64_t * out_res_mib       = nullptr) {
        return true;
    }
    const int64_t need_mib = (int64_t) ((need_bytes + (1ull << 20) - 1) >> 20);
    static int64_t s_refused_us   = 0;
    static int64_t s_refused_ceil = 0;
    static int64_t s_refused_hard = 0;
    static int64_t s_refused_res  = 0;
    const int64_t now_us = ggml_time_us();
    if (s_refused_us > 0 && now_us - s_refused_us < 50000 && s_refused_res + need_mib > s_refused_hard) {
        if (out_ceil_mib      != nullptr) { *out_ceil_mib      = s_refused_ceil; }
        if (out_hard_ceil_mib != nullptr) { *out_hard_ceil_mib = s_refused_hard; }
        if (out_res_mib       != nullptr) { *out_res_mib       = s_refused_res; }
        return false;
    }
    int64_t shm_budget_mib = -1, shm_avail_res_mib = -1, shm_resident_mib = -1;
    if (!ggml_hip_win_shared_mem_budget(&shm_budget_mib, &shm_avail_res_mib, &shm_resident_mib)) {
        return true;
    }
    const int64_t ceiling_mib = shm_avail_res_mib > 0
        ? shm_avail_res_mib
        : (shm_budget_mib > 0 ? shm_budget_mib / 2 : 0);
    if (ceiling_mib <= 0) {
        return true;
    }
    const int64_t cliff_reserve_mib = moe_cache_min_i64(ceiling_mib / 8, 2560);
    const int64_t hard_ceil_mib     = ceiling_mib > cliff_reserve_mib ? (ceiling_mib - cliff_reserve_mib) : 0;
    const int64_t extra_slab_mib    = win32_extra_slab_mib();
    const int64_t res_mib           = (shm_resident_mib > 0 ? shm_resident_mib : 0) + extra_slab_mib;
    if (out_ceil_mib      != nullptr) { *out_ceil_mib      = ceiling_mib; }
    if (out_hard_ceil_mib != nullptr) { *out_hard_ceil_mib = hard_ceil_mib; }
    if (out_res_mib       != nullptr) { *out_res_mib       = res_mib; }
    if (res_mib + need_mib > hard_ceil_mib) {
        s_refused_us   = now_us;
        s_refused_ceil = ceiling_mib;
        s_refused_hard = hard_ceil_mib;
        s_refused_res  = res_mib;
        return false;
    }
    s_refused_us = 0;
    return true;
}
#endif

static int64_t pool_ram_cap_locked() {
#if defined(_WIN32) && defined(GGML_USE_HIP)
    // An unrelated switch must not silently take the platform CRASH guard with it: `MOE_HOST_POOL_RAM_PCT=0`
    // disables upfront proportional pool scaling (including the Windows non-local sizing cap), while the live
    // WDDM hard ceiling still stops pinned growth before the TDR cliff unless `MOE_HOST_POOL_WIN32_SHM_PCT=0`
    // is also set.  Say so once.
    {
        static bool warned = false;
        if (!warned && g_pool_ram_pct <= 0 && win32_wddm_shm_pct() > 0) {
            warned = true;
            GGML_LOG_WARN("%s: MOE_HOST_POOL_RAM_PCT=0 disables upfront proportional pool scaling (including "
                          "the Windows non-local sizing cap), so early tables may fill up to the live WDDM hard "
                          "ceiling and starve later tables; keep MOE_HOST_POOL_RAM_PCT > 0 for even scaling, or "
                          "set MOE_HOST_POOL_WIN32_SHM_PCT=0 to disable the live TDR guard as well\n",
                          __func__);
        }
    }
#endif
    if (g_pool_ram_pct <= 0) {
        return 0;
    }
    if (g_pool_ram_cap < 0) {
        const int64_t avail = pool_available_ram_bytes();
        // issue #274 follow-up (@DanoPTT): on Windows this figure is NOT the pinned ceiling.  WDDM charges
        // pinned host pages against the adapter's SHARED (aperture) segment, and the published model for that
        // is roughly (total RAM / 2) / visible GPUs (ROCM-33542 / rocm-systems#14578, ROCm/TheRock#9339:
        // ~13.4 GiB on a 27.6 GiB box with one adapter, ~6.5 GiB with two).  The reporter's box REFUTES that
        // model as a predictor: shared usage stops at 9.3-9.4 GiB on both a 47 GiB and a 64 GiB machine with
        // one visible adapter, so something already counts against the budget before the pool does.  A ceiling
        // derived from that model was considered and deliberately NOT shipped (r223): it is unmeasured here, and
        // getting it wrong caps a healthy box.  The guards that do not guess are `g_pinned_off` (the first
        // refused cudaHostAlloc latches the pinned tier off with one WARN naming the platform cause) and the
        // exit census, which reports the pinned tier's total AND, on Windows, the segment group's budget /
        // reservation / resident figures through `ggml_hip_win_shared_mem_budget`.
        //
        // r493 (contributor PR #484): the ceiling below IS derived, but from the driver's own figure rather
        // than from the refuted model -- `D3DKMTQueryVideoMemoryInfo(NON_LOCAL).AvailableForReservation` -- and
        // only on Windows HIP, because that is the platform where crossing it is a TDR rather than a refusal.
        g_pool_ram_cap = avail > 0 ? (int64_t) ((double) avail * (double) g_pool_ram_pct / 100.0) : 0;
        if (g_pool_ram_cap > 0) {
            GGML_LOG_INFO("%s: host pool RAM ceiling: %d%% of MemAvailable = %.1f MiB (MOE_HOST_POOL_RAM_PCT)\n",
                          __func__, g_pool_ram_pct, (double) g_pool_ram_cap / (1024.0 * 1024.0));
        }
#if defined(_WIN32) && defined(GGML_USE_HIP)
        // Reserve a fixed WDDM floor (20% of ceiling, up to 4096 MiB) BEFORE scaling by
        // MOE_HOST_POOL_WIN32_SHM_PCT: the empirical TDR cliff sits ~1.18 GiB below AvailableForReservation
        // (22.26 GiB vs 23.44 GiB / 24002 MiB on 64 GiB hosts), and MoE's own pinned bounce/span rings plus
        // ROCm/DWM staging consume another ~2-3 GiB.  A purely proportional 30% margin shrinks below that
        // fixed overhead whenever external shared usage (e.g. a large KV pool mirror) is already high.
        const int shm_pct = win32_wddm_shm_pct();
        if (shm_pct > 0) {
            const int pct_clamped = shm_pct;
            int64_t shm_budget_mib = -1, shm_avail_res_mib = -1, shm_resident_mib = -1;
            if (ggml_hip_win_shared_mem_budget(&shm_budget_mib, &shm_avail_res_mib, &shm_resident_mib)) {
                const int64_t ceiling_mib = shm_avail_res_mib > 0
                    ? shm_avail_res_mib
                    : (shm_budget_mib > 0 ? shm_budget_mib / 2 : 0);
                // `ggml_hip_win_shared_mem_budget()` now aggregates across all visible discrete adapters
                // taking `max_d` of non-spill aperture / NON_LOCAL bytes, so at most one adapter's VMM slab
                // is reflected in `shm_resident_mib`.  Add `win32_extra_slab_mib()` (`sum - max`) so multi-GPU
                // `GGML_CUDA_SLAB=1` stays under the WDDM cliff without double-counting asymmetric slabs.
                const int64_t extra_slab_mib = win32_extra_slab_mib();
                const int64_t reserve_mib    = moe_cache_min_i64(ceiling_mib / 5, 4096);
                const int64_t safe_ceil_mib  = ceiling_mib > reserve_mib ? (ceiling_mib - reserve_mib) : 0;
                const int64_t res_mib  = (shm_resident_mib > 0 ? shm_resident_mib : 0) + extra_slab_mib;
                const int64_t free_mib = safe_ceil_mib > res_mib ? (safe_ceil_mib - res_mib) : 0;
                const int64_t raw_cap  = (int64_t) ((double) free_mib * (double) pct_clamped / 100.0) * 1024 * 1024;
                // Keep >= 1 byte when ceiling_mib > 0 so pool_ram_cap_locked() > 0 stays armed even if
                // external shared usage has already exhausted safe WDDM headroom (0 means disabled).
                const int64_t shm_cap  = ceiling_mib > 0 ? (raw_cap > 0 ? raw_cap : 1) : 0;
                if (free_mib <= 0) {
                    // The cap is in force and there is nothing left to pin.  Without this line the pool would
                    // collapse to a single slot with no explanation -- the numbers are in the log either way.
                    GGML_LOG_WARN("%s: the WDDM non-local segment group has no safe reservation headroom left "
                                  "(%lld MiB available for reservation - %lld MiB cliff/ring reserve, %lld MiB in "
                                  "shared use): the auto-sized pinned host pool is effectively disabled for this "
                                  "run (MOE_HOST_POOL_WIN32_SHM_PCT)\n",
                                  __func__, (long long) ceiling_mib, (long long) reserve_mib, (long long) res_mib);
                }
                if (shm_cap > 0 && (g_pool_ram_cap <= 0 || shm_cap < g_pool_ram_cap)) {
                    g_pool_ram_cap = shm_cap;
                    g_pool_ram_cap_src = 1;
                    g_pool_ram_cap_win32_pct = pct_clamped;
                    GGML_LOG_INFO("%s: Windows WDDM non-local reservation cap: %d%% of (%lld - %lld reserve - %lld resident) "
                                  "MiB = %.1f MiB (shared budget %lld MiB; MOE_HOST_POOL_WIN32_SHM_PCT; 0 disables)\n",
                                  __func__, pct_clamped, (long long) ceiling_mib, (long long) reserve_mib, (long long) res_mib,
                                  (double) g_pool_ram_cap / (1024.0 * 1024.0), (long long) shm_budget_mib);
                }
            } else if (avail > 0) {
                // Fallback when D3DKMT query is unavailable: cap at 30% of MemAvailable.
                const int64_t fb_cap = (int64_t) ((double) avail * 0.30);
                if (fb_cap > 0 && (g_pool_ram_cap <= 0 || fb_cap < g_pool_ram_cap)) {
                    g_pool_ram_cap = fb_cap;
                    g_pool_ram_cap_src = 2;
                    GGML_LOG_INFO("%s: Windows WDDM non-local query unavailable; fallback cap 30%% of "
                                  "MemAvailable = %.1f MiB (MOE_HOST_POOL_WIN32_SHM_PCT=0 disables)\n",
                                  __func__, (double) g_pool_ram_cap / (1024.0 * 1024.0));
                }
            }
        }
#endif
    }
    return g_pool_ram_cap;
}

static void pool_ram_cap_desc(char * out, size_t sz) {
    if (g_pool_ram_cap_src == 1) {
        snprintf(out, sz, "MOE_HOST_POOL_WIN32_SHM_PCT %d %% of WDDM non-local reservation", g_pool_ram_cap_win32_pct);
    } else if (g_pool_ram_cap_src == 2) {
        snprintf(out, sz, "Windows WDDM fallback cap 30 %% of MemAvailable (MOE_HOST_POOL_WIN32_SHM_PCT)");
    } else {
        snprintf(out, sz, "MOE_HOST_POOL_RAM_PCT %d %% of MemAvailable", g_pool_ram_pct);
    }
}

static int pool_clamp_slots_to_ram(int slots, size_t host_bytes, int64_t planned_total, const table_t & t) {
    // Do NOT test `g_pool_ram_pct > 0` here (r495).  `MOE_HOST_POOL_RAM_PCT=0` means "no ceiling", and the two
    // things that must still run for it are the ones that TELL the operator what that costs: `pool_ram_cap_locked()`
    // (the Windows WDDM non-local reservation cap a pinned pool needs regardless -- crossing it is a TDR, not a
    // refused allocation) and the explicit-budget check below.  Both are where the WARNs live, and gating the
    // early return on the very switch those WARNs are about made them unreachable (r493 review, reported r495).
    // `pool_ram_cap_locked()` returns 0 for `RAM_PCT <= 0`, so the sizing arithmetic below is unchanged: this
    // return is only for there being nothing to size.
    if (slots <= 0 || host_bytes == 0) {
        return slots;
    }
    // AN EXPLICIT ABSOLUTE BUDGET IS A RESERVATION, NOT A GUESS.  `g_pool_total_bytes` is only ever set from a
    // number the operator typed -- `MOE_HOST_POOL_MIB=N`, or the loader's `-lme N` / the budget it resolves for
    // `auto` when the set fits -- and the CLI already REFUSES an `-lme N` above 90 % of the available memory at
    // parse time, where the operator sees the error and can change the number.  Shaving it again here, silently
    // and proportionally, is the memory-percentage system overruling a deliberate, already-validated value: it
    // turned `-lme 70` on a 91 GiB box into 52.2 GiB (95.3 % coverage) with no WARN, and that scale is what
    // moved a mirror plan into the one band where the arena exchange is engaged but cannot demote.
    //
    // The FRAC/COV arms keep the ceiling, and they are the arms it was written for: a percentage of the model's
    // host expert set says nothing about whether this box can PIN it.  A refused `cudaHostAlloc` on an honoured
    // budget is loud and self-reporting (`the pinned host pool could not be allocated` WARN, then the bounce
    // ring), which is the correct failure mode for a number the operator chose.
#if defined(_WIN32) && defined(GGML_USE_HIP)
    if (g_pool_budget_explicit) {
        // An explicit absolute budget is honoured in full (the rule below), but on WDDM a pinned allocation past
        // the segment group's AvailableForReservation does not fail cleanly -- it stalls and trips a TDR -- so a
        // typed number above that ceiling gets ONE WARN with the figure it has to stay under.  The cap is not
        // applied: the operator's number is a reservation, not a guess.
        static bool warned = false;
        if (!warned) {
            warned = true;   // one query, not one per table
            int64_t shm_budget = -1, shm_avail_res = -1, shm_resident = -1;
            if (g_pool_total_bytes > 0 &&
                ggml_hip_win_shared_mem_budget(&shm_budget, &shm_avail_res, &shm_resident) && shm_avail_res > 0) {
                const int64_t extra_slab    = win32_extra_slab_mib();
                const int64_t res_mib       = (shm_resident > 0 ? shm_resident : 0) + extra_slab;
                const int64_t cliff_reserve = moe_cache_min_i64(shm_avail_res / 8, 2560);
                const int64_t hard_ceil     = shm_avail_res > cliff_reserve ? (shm_avail_res - cliff_reserve) : 0;
                const int64_t budget_mib    = g_pool_total_bytes / (1024 * 1024);
                if (budget_mib + res_mib > hard_ceil) {
                    GGML_LOG_WARN("%s: the explicit host-pool budget (%lld MiB) is honoured in full, but with "
                                  "%lld MiB already in shared use this exceeds the Windows WDDM non-local safety "
                                  "ceiling (%lld MiB of %lld MiB AvailableForReservation): a pinned pool grown "
                                  "past the cliff can stall and trip a GPU TDR rather than fail the allocation "
                                  "(lower -lme / MOE_HOST_POOL_MIB, or make one GPU visible)\n",
                                  __func__, (long long) budget_mib, (long long) res_mib,
                                  (long long) hard_ceil, (long long) shm_avail_res);
                }
            }
        }
    }
#endif
    if (g_pool_budget_explicit) {
        return slots;   // an explicit absolute budget: honoured in full
    }
    if (pool_ram_cap_locked() <= 0) {
    if (g_pool_ram_scale < 0.0) {
        if (planned_total > 0 && planned_total > g_pool_ram_cap) {
            g_pool_ram_scale = (double) g_pool_ram_cap / (double) planned_total;
            if (g_pool_ram_scale > 1.0) {
                g_pool_ram_scale = 1.0;
            }
            if (g_pool_ram_cap_src == 1) {
                GGML_LOG_INFO("%s: the host pool does not fit the Windows WDDM non-local ceiling: planned %.1f MiB "
                              "against %.1f MiB (%d%% of WDDM non-local reservation), so EVERY table's slots are "
                              "scaled by %.3f instead of starving the tables that register last (MOE_HOST_POOL_FRAC "
                              "is a percentage of the model's HOST EXPERT SET, not of the WDDM shared reservation; "
                              "lower it, or raise MOE_HOST_POOL_WIN32_SHM_PCT, to size this deliberately)\n",
                              __func__, (double) planned_total / (1024.0 * 1024.0),
                              (double) g_pool_ram_cap / (1024.0 * 1024.0), g_pool_ram_cap_win32_pct, g_pool_ram_scale);
            } else if (g_pool_ram_cap_src == 2) {
                GGML_LOG_INFO("%s: the host pool does not fit the Windows WDDM fallback ceiling: planned %.1f MiB "
                              "against %.1f MiB (30%% of MemAvailable), so EVERY table's slots are scaled by %.3f "
                              "instead of starving the tables that register last (lower MOE_HOST_POOL_FRAC, or set "
                              "MOE_HOST_POOL_WIN32_SHM_PCT=0, to size this deliberately)\n",
                              __func__, (double) planned_total / (1024.0 * 1024.0),
                              (double) g_pool_ram_cap / (1024.0 * 1024.0), g_pool_ram_scale);
            } else {
                GGML_LOG_INFO("%s: the host pool does not fit the RAM ceiling: planned %.1f MiB against %.1f MiB "
                              "(%d%% of MemAvailable), so EVERY table's slots are scaled by %.3f instead of "
                              "starving the tables that register last (MOE_HOST_POOL_FRAC is a percentage of the "
                              "model's HOST EXPERT SET, not of RAM; lower it, or raise MOE_HOST_POOL_RAM_PCT, to "
                              "size this deliberately)\n",
                              __func__, (double) planned_total / (1024.0 * 1024.0),
                              (double) g_pool_ram_cap / (1024.0 * 1024.0), g_pool_ram_pct, g_pool_ram_scale);
            }
        } else {
            g_pool_ram_scale = 1.0;
        }
    }
    int out = slots;
    const int64_t spare = g_pool_ram_cap - g_pool_ram_used;
    if (g_pool_ram_scale < 1.0) {
        out = (int) ((double) slots * g_pool_ram_scale);
        if (out < 1) {
            out = 1;    // the floor is kept only where the ceiling cannot cover even one slot
        }
    }
    // Backstop: the proportional target can still overshoot (the one-slot floor, and slot rounding across
    // 144+ tables).  If this table would cross the ceiling, shave it to what actually fits; only a table that
    // cannot fit at all falls to the floor.
    if (spare <= 0 || (int64_t) out * (int64_t) host_bytes > spare) {
        const int fit = spare > 0 ? (int) (spare / (int64_t) host_bytes) : 0;
        if (fit < out) {
            static bool warned_trim = false;
            if (!warned_trim) {
                warned_trim = true;
                GGML_LOG_INFO("%s: the RAM ceiling still binds after the proportional scale (layer=%d "
                              "role=%s: %d slots wanted, %d fit in the %.1f MiB left); one-slot floor applies "
                              "to the remainder\n",
                              __func__, t.layer, t.role.c_str(), out, fit, (double) spare / (1024.0 * 1024.0));
            }
            out = fit < 1 ? 1 : fit;
        }
    }
    g_pool_ram_used += (int64_t) out * (int64_t) host_bytes;
    return out;
}

// ONE line, once the layout is RESOLVED (i.e. after the RAM ceiling has had its say), naming what this run
// actually got.  The loader's `report_host_expert_placement` runs BEFORE a single pool exists, so it can only
// state the BUDGET it asked for -- it cannot know whether that budget became a mirror, a near-mirror or a
// complement, and printing "a MIRROR" there is a claim about the future (field case: `-lme 70` against a
// 54 750 MiB set on a 91 GiB box, printed as MIRROR, then scaled to 95.3 % by `MOE_HOST_POOL_RAM_PCT` -- the one
// band where the arena exchange is ENGAGED and, on a `-sm tensor` split, can never demote).  This is the
// authoritative line, and it is WARN because a layout decision must not be INFO-only (issue #274).
static void pool_report_layout_once_locked(const table_t & t, int slots, int64_t planned_pool) {
        return;
    }
    const double cov    = 100.0 * (double) slots / (double) t.n_experts;
    const bool   mirror = slots >= t.n_experts;
    const bool   near_mirror = !mirror && (int64_t) (t.n_experts - slots) * 25 < (int64_t) t.n_experts;
    const char * shape  = mirror ? "a MIRROR (every expert of the table is resident)"
                        : near_mirror ? "a NEAR-MIRROR (coverage gap under 4 %)"
                                 : "a COMPLEMENT of the arena (a sub-complement budget)";
    const char * exch   = !g_pool_sink     ? "the arena exchange is OFF (MOE_HOST_POOL_SINK=0)"
                        : (mirror||near_mirror) ? "the arena exchange is INERT for it (no reserve, no demote)"
                                           : "the arena exchange is ENGAGED for it";
    char budget[320];
    if (g_pool_budget_explicit) {
        // A RESOLVED budget in bytes: `MOE_HOST_POOL_MIB=N`, `-lme N`, or the bytes the loader resolved for
        // `-lme auto` (it applies MOE_HOST_LIMIT_FRAC there, i.e. the RAM accounting already happened, on the
        // number, before any pool existed -- see the loader's own placement line for the provenance and the cap).
        // Honoured in full: scaling it again here would be a second, silent ceiling over a resolved number.
        snprintf(budget, sizeof(budget), "a RESOLVED budget of %.1f MiB (MOE_HOST_POOL_MIB / -lme; the loader's "
                 "placement line names which), honoured in full -- MOE_HOST_POOL_RAM_PCT scales only the arms "
                 "that derive their own size (MOE_HOST_POOL_FRAC / _COV_PCT)",
                 (double) g_pool_total_bytes / (1024.0 * 1024.0));
    } else if (g_pool_total_bytes > 0) {
        // DERIVED even though it arrived as bytes: `-lme auto`'s resolution.  The ceiling may still scale it,
        // and the report below says so when it does.
        char scaled[144];
        if (g_pool_ram_scale >= 0.0 && g_pool_ram_scale < 1.0) {
            char cap_desc[112];
            pool_ram_cap_desc(cap_desc, sizeof(cap_desc));
            snprintf(scaled, sizeof(scaled), ", scaled by %.3f by %s", g_pool_ram_scale, cap_desc);
        } else {
            snprintf(scaled, sizeof(scaled), ", under the RAM ceiling");
        }
        snprintf(budget, sizeof(budget), "a DERIVED budget of %.1f MiB (the loader's `-lme auto` resolution)%s",
                 (double) g_pool_total_bytes / (1024.0 * 1024.0), scaled);
    } else if (g_pool_ram_scale >= 0.0 && g_pool_ram_scale < 1.0) {
        char cap_desc[112];
        pool_ram_cap_desc(cap_desc, sizeof(cap_desc));
        snprintf(budget, sizeof(budget), "a derived budget of %.1f MiB, scaled by %.3f by %s",
                 (double) planned_pool / (1024.0 * 1024.0), g_pool_ram_scale, cap_desc);
    } else {
        snprintf(budget, sizeof(budget), "a derived budget of %.1f MiB (MOE_HOST_POOL_FRAC/COV of the host "
                 "expert set), under the RAM ceiling", (double) planned_pool / (1024.0 * 1024.0));
    }
    GGML_LOG_WARN("%s: host pool layout (RESOLVED, first table): %d/%d slots = %.1f %% coverage -> %s; %s.  "
                  "Budget: %s.\n", __func__, slots, t.n_experts, cov, shape, exch, budget);
}

// issue #556: the MES `SET_SHADER_DEBUGGER` op on a FRESH KFD process context is what keeps replayed CUDA
// graphs fast on this stack (the root cause and the in-process route are wip/issue-556-mmproj-speed/README.md
// §10).  A background 500 ms poll arms it from inside the process that owns the MoE host pool -- no helper
// process, no `--mmproj`:
//   open("/dev/kfd") -> AMDKFD_IOC_CREATE_PROCESS -> AMDKFD_IOC_RUNTIME_ENABLE(mode_mask=0) -> close()
// Each cycle is ~1 ms and `close` frees the 4 KiB proc_ctx BO, so GTT is flat across cycles.  Linux + HIP
// only; a no-op where the ioctls are not present (compile time) or the kernel returns ENOTTY/EINVAL/ENOSYS
// (older KFD).  `MOE_HOST_POOL_KFD_REARM=0` is the opt-out kill-switch (default on, per the default-on
// policy).  It is started only once a host pool has actually been built.
static void * pool_mmap_thp_alloc(size_t bytes) {
#if defined(__linux__)
    // issue #556: return a VMA whose start is 2 MiB aligned and whose length is a multiple of 2 MiB (the
    // caller passes an already-rounded `bytes`; round here too so the postcondition does not depend on it).
    // `mmap` only page-aligns, so map the extra alignment unit and trim the head and tail with `munmap`.
        return nullptr;
    }
#endif
    (void) bytes;
    return nullptr;
}

// Pin the (already populated) mirror and resolve its device alias.  Registering an EMPTY anonymous range
// makes the kernel allocate and pin a zero page per page, all of which the fill overwrites; registering it
// after the fill only walks pages that already exist.
static bool pool_mmap_thp_pin(host_pool_t & p) {
#if defined(__linux__)
    if (p.base == nullptr || p.mmap_bytes == 0 || p.registered) {
        return p.registered;
    }
    // rNNN: register the ALLOCATION (`base_alloc`), not the shifted `base` -- `cudaHostRegister` wants a page-
    // aligned start, and the shift exists precisely to make `base` congruent to the GGUF offset instead.  The
    // slack is pinned too (a few KiB); the device alias is then taken at the same shift.
    if (cudaHostRegister(p.base_alloc, p.alloc_bytes,
                         cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    p.registered = true;
    void * dev = nullptr;
    if (cudaHostGetDevicePointer(&dev, p.base_alloc, 0) != cudaSuccess) {
        // UVA: the host pointer IS the device address (the delivered KV pool mirror relies on the same
        // property), so an unavailable alias is not a failure.
        (void) cudaGetLastError();
        dev = p.base_alloc;
    }
    p.base_dev = (char *) dev + (p.base - (char *) p.base_alloc);
    return true;
#else
    (void) p;
    return false;
#endif
}

static void pool_mmap_thp_release(host_pool_t & p) {
#if defined(__linux__)
    if (p.base_alloc == nullptr || p.mmap_bytes == 0) {
        return;
    }
    // rNNN: unregister and unmap the ALLOCATION, which is what was mapped and registered (see the pin).
    if (p.registered) {
        (void) cudaHostUnregister(p.base_alloc);
        p.registered = false;
    }
    munmap(p.base_alloc, p.alloc_bytes);
    p.base_alloc  = nullptr;
    p.alloc_bytes = 0;
    p.mmap_bytes  = 0;
#else
    (void) p;
#endif
}

// Diagnostic (issue #278): emulate the platform's LATCHED pinned refusal -- what a Windows box does when WDDM
// refuses a pinned allocation against the adapter's shared-segment budget (see `g_pinned_off`).  Two shapes,
// because WHEN the tier goes is what the report is about:
//   =1      refuse every pinned allocation from the start: no pool is ever built and no ring ever grows (the
//           "the tier never came up" shape)
//   =late   let the load build its pools and let the arena size, then refuse the FIRST bounce-ring grow
//           after that -- the field's sequence: the pool works, a later fill needs one new ring entry, the
//           driver says no, the tier latches off, and every pool that already exists must keep serving from
//           the memory it already owns
//   =0/unset off.
// Diagnostic only: nothing here changes a default, and it is not part of the shipped environment surface.
static bool pinned_alloc_fault(bool grow) {
    static const char * mode = getenv("MOE_HOST_POOL_PIN_FAULT");
    static const int    kind = mode == nullptr ? 0
                             : (strcmp(mode, "late") == 0 ? 2 : (atoi(mode) != 0 ? 1 : 0));
    // `late` waits until the run holds its pinned tier, has sized the arena AND has routed an op, because
    // that is the field's shape: the pools and the arena exist, the run is live, and a later grow is what is
    // refused.  Refusing the very first grow would instead reproduce the `=1` shape with extra steps, and a
    // `g_sized`-only latch fires while the pool tier is still being built (see `g_routed_op_seen`, TODO #282).
    return kind == 1 || (kind == 2 && grow && g_sized && g_routed_op_seen);
}

// Is the latched-refusal SEMANTICS being emulated on a platform where production code does not latch (POSIX,
// where a refused pinned allocation is transient)?  Any non-zero `MOE_HOST_POOL_PIN_FAULT` asks for the
// Windows rule, which is that the tier refuses to GROW once it has been refused once.
static bool pinned_latch_emulated() {
    static const char * mode = getenv("MOE_HOST_POOL_PIN_FAULT");
    return mode != nullptr && strcmp(mode, "0") != 0;
}

// `MOE_HOST_POOL_PIN=0` (r233, issue #278): close the pinned host tier for the whole run on ANY platform --
// the same state a Windows driver refusal latches into.  Default on; this only ever DISABLES, so it is a
// kill-switch, not an opt-in.  It exists because on Windows the loaded HIP runtime may be the display
// driver's copy in System32, which refuses a pinned allocation at ~9.3 GiB of adapter shared usage and can
// spin in its own wait loop afterwards (see `ggml_hip_runtime_module_info`); a box stuck on that runtime can
// still run the host-expert path (correct, read through the mapping) without touching the pinned tier.
static bool pinned_tier_disabled() {
    static const bool off = [] {
        const char * e = getenv("MOE_HOST_POOL_PIN");
        return e != nullptr && atoi(e) == 0;
    }();
    return off;
}

static host_pool_t * table_pool_locked(table_t & t) {
    if (!g_pool_enabled || !t.src_known || t.host == nullptr || t.host_bytes == 0 || t.n_experts <= 0) {
        return nullptr;
    }
    // An ALREADY-BUILT pool is looked up BEFORE the latch guard below, and that order is the point: the
    // latch stops the pinned tier from GROWING, it does not throw away memory the driver has already
    // granted.  `bounce_acquire` has always drawn that line (it reuses a drained ring entry before its own
    // `g_pinned_off` check); this lookup did not, so ONE late refusal made every pool that had already been
    // built unreachable -- and every fill from then on went through the pageable model mapping, i.e. a
    // driver-staged copy, which is the exact thing the pool exists to avoid, on the exact box where the
    // pinned budget is the scarce resource.  Field shape (issue #278): the pools are built at load, the
    // ceiling is reached during the prefill, and from the latch on every expert copy is pageable.  A pool
    // slot that exists is already pinned, so serving out of it asks the driver for nothing.
    const void * key = t.host;
    const auto it = g_host_pools.find(key);
    if (it != g_host_pools.end()) {
        return it->second.failed ? nullptr : &it->second;
    }
    // P4a: under overflow-only L2 sizing, never commit a pinned host pool before VRAM arena sizing
    // completes across all registered tables, and never allocate one for a 100% VRAM-resident host tensor.
#if defined(_WIN32)
    if (g_pinned_off) {
#else
    if (g_pinned_off && (pinned_latch_emulated() || pinned_tier_disabled())) {
        // POSIX: a refused pinned allocation is transient, so production code keeps trying (the guard above is
        // Windows-only).  The `MOE_HOST_POOL_PIN_FAULT` diagnostic asks for the Windows latch semantics here,
        // and `MOE_HOST_POOL_PIN=0` asks for the tier to be closed from the start on either platform.
#endif
        // issue #274 follow-up (@DanoPTT): the pinned tier was refused once (a latched HIP error on this
        // platform, see `g_pinned_off`) and a pool is entirely pinned memory, so no NEW pool can be built --
        // and asking again is what turned one refusal into a cascade of differently-worded failures.  A
        // table without one then takes the per-table bounce ring / model-mapping path, which is the same
        // policy the arena follows when an allocation fails.  One line, once.
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("%s: the pinned host tier is OFF for this run, so no NEW host pool can be built; "
                          "layer=%d role=%s falls back to the bounce ring / model mapping, and so will every "
                          "table that has no pool yet (pools built before a refusal keep serving).  See the "
                          "pinned-tier line above for the cause.\n",
                          __func__, t.layer, t.role.c_str());
        }
        return nullptr;
    }
    // Process-wide: every distinct host tensor shares the one budget, regardless of which device owns
    // its table(s).
    std::set<const void *> hosts;
    for (const table_t & tt : g_tables) {
        if (tt.src_known && tt.host != nullptr) {
            hosts.insert(tt.host);
        }
    }
    int64_t host_total = g_preflight_host_bytes;
    if (host_total <= 0) {
        std::set<const void *> hs;
        for (const table_t & tt : g_tables) {
            if (tt.src_known && tt.host != nullptr && hs.insert(tt.host).second) {
                host_total += (int64_t) tt.host_bytes * tt.n_experts;
            }
        }
    }
    int slots = 0;
                                                 : (host_total * g_pool_frac) / 100;
    if (g_pool_tr_mode >= 0) {
        pool_transport_init_locked(t, planned_pool);
    } else {
        pool_decide_dio_locked(host_total, planned_pool);
    }
        if (host_total > 0) {
            slots = (int) ((int64_t) t.n_experts * g_pool_total_bytes / host_total);
        } else {
            slots = (int) (((int64_t) g_pool_total_bytes / (int64_t) n_hosts) / (int64_t) t.host_bytes);
        }
    } else if (g_pool_sizing == 1) {
        // wip/host-pool-speed: per-table sizing from routing concentration, same total byte budget.
        pool_fit_cov_locked();
        const auto cs = g_pool_cov_slots.find(key);
        slots = cs != g_pool_cov_slots.end() ? cs->second : (int) ((int64_t) t.n_experts * g_pool_frac / 100);
    } else {
        slots = (int) ((int64_t) t.n_experts * g_pool_frac / 100);
    }
        planned_pool = g_pool_cov_bytes;
    }
    if (slots < 1) {
        slots = 1;   // a pool that cannot hold one expert cannot replace the master
    }
    if (slots > t.n_experts) {
        slots = t.n_experts;
    }
    // RESOLVE, then classify, then report -- in that order.  This used to classify the PLAN and clamp it
    // afterwards, so a pool that had just been scaled to 95 % still printed "sink mirror tables (full coverage
    // -> exchange INERT)" while the exchange was in fact ENGAGED (gap 4.7 % > the 4 % disengage band).  The
    // clamp is identical for every table (`g_pool_ram_scale` is decided once, from the process-wide plan), so
    // the first table's resolved count is already the process-wide answer.
    device_guard pdg(t.device);
    slots = pool_clamp_slots_to_ram(slots, t.host_bytes, planned_pool, t);
    if (g_pool_sink && slots >= t.n_experts) {
        g_sink_mirror_tables++;   // a full mirror: no exchange, no reserve, no demotions
    } else if (g_pool_sink && (int64_t) (t.n_experts - slots) * 25 < (int64_t) t.n_experts) {
        g_sink_near_mirror_tables++;   // gap < 4 % of the set: exchange DISENGAGED (TODO #281)
    }
    pool_report_layout_once_locked(t, slots, planned_pool);
    GGML_LOG_INFO("%s: host pool (%s): %zu host tensors, %lld MiB host expert bytes; layer=%d role=%s -> "
                  "%d/%d slots of %zu B (%.1f MiB)\n",
                  __func__,
                  g_pool_total_bytes > 0 ? "MOE_HOST_POOL_MIB" : "MOE_HOST_POOL_FRAC of the host expert bytes",
                  n_hosts, (long long) (host_total >> 20), t.layer, t.role.c_str(), slots, t.n_experts,
                  t.host_bytes, (double) ((int64_t) slots * (int64_t) t.host_bytes) / (1024.0 * 1024.0));
    host_pool_t p;
    if (slots >= 1 && pinned_alloc_fault(/*grow*/ false)) {
        // Diagnostic `MOE_HOST_POOL_PIN_FAULT` (issue #278): the platform refuses the pinned pool, exactly as
        // a Windows box does when WDDM charges it against the adapter's shared-segment budget.
        p.failed = true;
        if (!g_pinned_off) {
            g_pinned_off       = true;
            g_pinned_alloc_err = cudaErrorMemoryAllocation;
            GGML_LOG_WARN("%s: MOE_HOST_POOL_PIN_FAULT: refusing the pinned host pool for layer=%d role=%s "
                          "(%.1f MiB) to emulate the platform's latched refusal (issue #278); the pinned host "
                          "tier is now OFF for the rest of this run\n", __func__, t.layer, t.role.c_str(),
                          (double) slots * (double) t.host_bytes / (1024.0 * 1024.0));
        }
    } else if (slots >= 1) {
        void * mem = nullptr;
        // PORTABLE + MAPPED pinned memory: the pool is process-wide, so a device other than the one that
        // allocated the pool copies out of it.  Plain `cudaMallocHost` is tied to the allocating ROCm
        // context; a cross-device H2D from it falls back to a pageable staging memmove that crashes on a
        // 2-D strided copy.  The mapped UVA alias is copied from with cudaMemcpyDeviceToDevice instead.
        //
        // wip/host-expert-pool-region: `MOE_HOST_POOL_ALLOC` is the A/B for the pool's MEMORY TYPE, because
        // the pinned master a pool must match is a plain `cudaMallocHost` (ggml_cuda_host_malloc) while the
        // pool is `cudaHostAlloc(Portable|Mapped)`.  On ROCm those are different driver objects and can be
        // mapped with different caching for the device, which would show up as per-byte cost on the in-place
        // cold reads (18 % of accesses, and that fraction DECAYS over a run as the arena warms, i.e. exactly
        // the observed "worse starting state that converges").  `plain` = cudaMallocHost (the master's
        // shape), `mapped` = cudaHostAllocMapped only, `portable` = the historical pair (default).
        static const char * pool_alloc = [] { const char * e = getenv("MOE_HOST_POOL_ALLOC"); return e != nullptr ? e : "thp"; }();
        cudaError_t  alloc_err  = (cudaError_t) -1;   // for HIP, whose enum has no `cudaErrorUnknown`
        /**/ if (strcmp(pool_alloc, "thp") == 0) {
            if (mem != nullptr) {
                p.mmap_bytes = pool_bytes;
                alloc_err    = cudaSuccess;
            } else {
                // No `mmap`/THP (a non-POSIX build, or the reservation was refused): fall back to the
                // historical shape rather than leaving the host tier off.
                alloc_err = cudaHostAlloc(&mem, alloc_bytes, cudaHostAllocPortable | cudaHostAllocMapped);
            }
        }
        else if (strcmp(pool_alloc, "plain") == 0) {
            alloc_err = cudaMallocHost(&mem, alloc_bytes);
        } else if (strcmp(pool_alloc, "mapped") == 0) {
            alloc_err = cudaHostAlloc(&mem, alloc_bytes, cudaHostAllocMapped);
        } else {
            alloc_err = cudaHostAlloc(&mem, alloc_bytes, cudaHostAllocPortable | cudaHostAllocMapped);
        }
        if (alloc_err == cudaSuccess) {
            p.base_alloc  = mem;
            p.base        = (char *) mem + place_pad;
            g_pinned_tier_bytes += (int64_t) pool_bytes;
            void * dev    = nullptr;
            if (p.mmap_bytes == 0) {
                // the CUDA arms are pinned already: take their alias from the ALLOCATION and shift it
                if (cudaHostGetDevicePointer(&dev, mem, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    dev = mem;
                }
                p.base_dev = (char *) dev + place_pad;
            } else {
                p.base_dev = nullptr;   // an mmap pool gets its alias from `pool_mmap_thp_pin`, after the fill
            }
            p.slots       = slots;
            p.host_bytes  = t.host_bytes;
            p.n_experts   = t.n_experts;
            p.demote_ok   = (t.n_slices == 0 && t.host_bytes == t.expert_bytes);
            p.file_offs   = t.src_offs;
            p.src_host    = t.host;
        } else {
            (void) cudaGetLastError();
            p.failed = true;
            // issue #274 follow-up: this used to be SILENT, so a pool that could not be pinned looked
            // exactly like a pool that was never requested (the reporter's "the pool never appeared").
            // Report the real allocation error once, with the size that was asked for.
            static bool warned_pool = false;
            if (!warned_pool) {
                warned_pool = true;
                GGML_LOG_WARN("%s: the pinned host pool could not be allocated (%.1f MiB for layer=%d "
                              "role=%s): %s.  %.1f MiB of the pinned tier was allocated before this refusal; "
                              "the table falls back to the per-table bounce ring / model mapping (correct, "
                              "slower).\n", __func__, (double) pool_bytes / (1024.0 * 1024.0), t.layer,
                              t.role.c_str(), cudaGetErrorString(alloc_err),
                              (double) g_pinned_tier_bytes / (1024.0 * 1024.0));
            }
#if defined(_WIN32)
            // On Windows a refused pinned allocation is not transient -- it can latch a process-wide HIP
            // error (ROCm/TheRock#9339), so the whole pinned tier is turned off for the run, exactly as the
            // bounce ring's first refusal does.
            if (!g_pinned_off) {
                g_pinned_off       = true;
                g_pinned_alloc_err = alloc_err;
            }
#endif
        }
    } else {
        p.failed = true;
    }
    const auto res = g_host_pools.emplace(key, std::move(p));
    if (!res.first->second.failed && g_pool_prewarm) {
        pool_prepopulate_locked(res.first->second, t);   // DIO-fill the slots now, ranked by the prefill routing
    }
    if (!res.first->second.failed && res.first->second.mmap_bytes > 0 &&
            !pool_mmap_thp_pin(res.first->second)) {
        // The pool's device alias is what the in-place cold read and the cross-device fill source need, so
        // an unpinned pool must not be handed to the scheduler: fall back to the per-table bounce ring.
        GGML_LOG_WARN("%s: could not pin the mmap-backed host pool of layer=%d role=%s (%.1f MiB); "
                      "falling back to the per-table bounce ring\n",
                      __func__, t.layer, t.role.c_str(),
                      (double) res.first->second.mmap_bytes / (1024.0 * 1024.0));
        res.first->second.failed = true;
    }
    return res.first->second.failed ? nullptr : &res.first->second;
}

// Non-blocking drain check across all devices for one host-pool slot.  Every caller that frees or
// overwrites a live/retiring pool slot must observe all recorded per-device `slot_ev` events drained
// first, because a process-wide pool slot can be read asynchronously by another stream or another device.
// Caller holds `g_mutex`.
static bool pool_slot_drained_locked(const host_pool_t & p, int s) {
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        const size_t idx = (size_t) s * GGML_CUDA_MAX_DEVICES + (size_t) d;
        if (idx >= p.slot_ev.size() || p.slot_ev[idx] == nullptr) {
            continue;
        }
#if defined(GGML_USE_HIP)
        const bool ready = hipEventQuery((hipEvent_t) p.slot_ev[idx]) != hipErrorNotReady;
#else
        const bool ready = cudaEventQuery(p.slot_ev[idx]) != cudaErrorNotReady;
#endif
        (void) cudaGetLastError();
        if (!ready) {
            return false;
        }
    }
    return true;
}

// ADDITIVE lifecycle: free every pool slot whose arena copy has drained.  The pool holds the experts the
// arena does NOT, so once a block has been copied into the arena its pool entry is dead weight.  Slots
// still in transit (state 2) are skipped; non-blocking.  Caller holds `g_mutex`.
static void pool_reap_locked(host_pool_t & p) {
    for (int s = 0; s < p.slots; s++) {
            continue;
        }
            continue;
        }
        if (e >= 0) {
static bool pool_fill_slot_locked_impl(host_pool_t & p, int expert, char * dst);
static bool pool_fill_slot_locked(host_pool_t & p, int expert, char * dst) {
    // THE PROBE-FILL A/B: every `probe_every` fills, the NEXT arm serves this fill instead.  Same bytes, so the
    // pool content is identical either way, and the sample costs no extra I/O -- it IS a fill that had to happen.
    // The cadence MUST be a counter incremented on this line, not `g_pool_tr_reads`: that one is incremented by
    // `pool_transport_observe_locked`, which the probe path returns BEFORE, so once a probe succeeded the counter
    // stopped moving, `0 % N == 0` stayed true and EVERY fill became a probe (measured: 42 746 probes serving
    // 42 746 fills, 3 106 ms of host read time, and once the ladder reached `file` every probe was a `dio` read
    // -- 67 ms/token instead of 39).  A feedback loop with no reference to the path it gates.
    g_pool_tr_fill_calls++;
    if (g_pool_tr_mode == 3 && g_pool_tr_probe_every > 0 &&
        (g_pool_tr_fill_calls % g_pool_tr_probe_every) == 0) {
        const int next = pool_transport_next_arm_locked();
        if (next >= 0) {
            const char * map_src = p.src_host != nullptr
            int64_t probe_us = 0;
                if (g_pool_tr_ewma_us > 0.0) {
                    pool_transport_probe_compare_locked(probe_us, (int64_t) g_pool_tr_ewma_us, false);
                }
                g_pool_tr_probe_calls++;
                g_pool_tr_probe_us += probe_us;
                g_fill_read_us     += probe_us;             // it really was a fill: keep the census honest
                g_fill_total_bytes += (int64_t) p.host_bytes;
                return true;
            }
        }
    }
    const int64_t t_all = ggml_time_us();
    const bool    ok    = pool_fill_slot_locked_impl(p, expert, dst);
    if (ok) {
        const int64_t us = ggml_time_us() - t_all;
        g_pool_tr_impl_us += us;
        pool_transport_observe_locked((int64_t) p.host_bytes, us);
    }
    return ok;
}

static bool pool_fill_slot_locked_impl(host_pool_t & p, int expert, char * dst) {
    // wip/host-pool-speed: the fill's WALL TIME, by source.  A demand fill is synchronous (the host thread
    // blocks on it), so this is the number that decides whether an overlapped/coalesced fill is worth
    // building at all (README §16).  Two clock reads per fill: fills are ~1 per miss, so this is free.
    const int64_t t0 = ggml_time_us();
    const bool   use_disk = g_pool_dio && pool_file_io_available();
    // wip/host-read-transport: a buffered fill may read the FILE (`MOE_HOST_POOL_FILL_SRC=file`) instead of
    // copying out of the model mapping.  Inert by default (the delivered arm is the mapping memcpy).
    const bool   use_file = use_disk || g_pool_fill_src_file;
    if (!use_file && p.src_host != nullptr) {
        memcpy(dst, (const char *) p.src_host + rel, p.host_bytes);
        g_fill_memcpy_calls++;
        g_fill_memcpy_us += ggml_time_us() - t0;
        g_fill_total_bytes += (int64_t) p.host_bytes;
        return true;
    }
    if (p.fd < 0) {
        if (p.fd < 0) {
            if (p.src_host == nullptr) {
                return false;   // no source at all: a pool that cannot be filled must stay failed
            }
            // The disk tier is gone but the master is mapped: read it directly.  A one-time line, because
            // this is the arm that used to fail the pool outright (issue #274).
            static bool warned_fallback = false;
            if (!warned_fallback) {
                warned_fallback = true;
                GGML_LOG_WARN("%s: the host pool's disk tier is unavailable (%s); filling through the model "
                              "mapping / page cache instead.  The pool contents are identical, only the page "
                              "cache is populated.\n", __func__, g_pool_dio ? "O_DIRECT requested" : "no file handle");
            }
            memcpy(dst, (const char *) p.src_host + rel, p.host_bytes);
            g_fill_memcpy_calls++;
            g_fill_memcpy_us += ggml_time_us() - t0;
            g_fill_total_bytes += (int64_t) p.host_bytes;
            return true;
        }
        pool_fd_align(p.fd, &p.align);
    }
    bool ok = g_pool_dio ? pool_dio_read(p.fd, dst, p.host_bytes, off, p.align)
                         : (pool_pread(p.fd, dst, p.host_bytes, off) == (pool_ssize_t) p.host_bytes);
    if (!ok && p.src_host != nullptr) {
        // A failed disk read (a short pread, an O_DIRECT alignment refusal) is not a reason to fail the fill
        // OR the pool: the master holds the same bytes.  Retry through the mapping and say so once.
        static bool warned_read = false;
        if (!warned_read) {
            warned_read = true;
            GGML_LOG_WARN("%s: a host pool disk read failed (dio=%d); falling back to the model mapping for "
                          "the slot.  The pool stays live.\n", __func__, (int) g_pool_dio);
        }
        memcpy(dst, (const char *) p.src_host + rel, p.host_bytes);
        g_fill_memcpy_calls++;
        ok = true;
    }
    g_fill_read_calls++;
    g_fill_read_us += ggml_time_us() - t0;
    g_fill_total_bytes += (int64_t) p.host_bytes;
    // Diagnostic (`MOE_HOST_POOL_VERIFY=1`): the slot must hold exactly the expert's bytes as they appear in
    // the file mapping.  A mismatch means the pool read landed on the wrong offset/length -- the classic
    // O_DIRECT alignment bug -- and would otherwise surface as corrupt generated text much later.
    static const bool verify_pool = getenv("MOE_HOST_POOL_VERIFY") != nullptr;
    if (ok && verify_pool && p.src_host != nullptr) {
        static int64_t n_bad = 0;
        const char * ref = (const char *) p.src_host + rel;
        if (memcmp(dst, ref, p.host_bytes) != 0 && n_bad++ < 8) {
            while (first < p.host_bytes && dst[first] == ref[first]) {
                first++;
            }
            GGML_LOG_ERROR("POOLREAD MISMATCH expert=%d off=%zu len=%zu align=%zu dio=%d first=%zu got=%02x ref=%02x file_offs=%zu\n",
                           expert, off, p.host_bytes, p.align, (int) g_pool_dio, first,
                           (unsigned char) dst[first], (unsigned char) ref[first], p.file_offs);
        }
    }
    return ok;
}

// TODO #87: the DEMAND path never evicts a pool entry.  The pool and the arena are two tiers of one bounded
// cache (pinned host RAM / VRAM), so the only way a demand miss may change the pool is by consuming an
// EMPTY slot; a full pool means both tiers already cover what they can, and the miss is served from the
// model mapping / the disk (or, on the decode band, swapped with the arena victim).  That is what stops the
// old behaviour -- every miss evicting some other resident -- from turning one cold token into a storm of
// re-reads.  Nothing evicts any more, on either band: the load-time prewarm and the one-shot prompt-tally
// re-rank are PLACEMENT fills, so they take a free slot and stop when the pool is full (`pool_fill_batch_locked`
// reserves destinations up front, `pool_fill_empty_locked` is its serial fallback), which is why the pool's
// census reads `0 evictions` by construction rather than by policy.

// A resident slot for `expert` (state 1), or null.  No state change beyond the LRU clock.
static char * pool_peek_locked(host_pool_t & p, int expert, int * out_slot) {
    if (expert < 0 || expert >= p.n_experts) {
        return nullptr;
    }
    const auto hit = p.expert_slot.find(expert);
    if (hit == p.expert_slot.end()) {
        return nullptr;
    }
    const int hs = hit->second;
        return nullptr;   // never published, or retiring (state 2)
    }
    p.hits++;
        g_sink_uses++;   // a demoted victim was wanted again: the demote earned its bandwidth
    }
    if (out_slot != nullptr) {
        *out_slot = hs;
    }
static void pool_free_locked(host_pool_t & p) {
        if (ev != nullptr) {
            (void) cudaEventDestroy(ev);
        }
    }
    p.slot_ev.clear();
    if (p.base != nullptr) {
        // r215: an `mmap`+THP pool is released with unregister+munmap.  `cudaHostUnregister` ALONE does not
        // give the pages back on this stack (measured in `archive/work/host-expert-eager-push/`, P4 §5:
        // 2.0 of 256 MiB re-readable after unregister, i.e. still pinned; and it is not deferred) -- the pin
        // is tied to the VMA, so the `munmap` is what releases it.  Verified on teardown: AnonHugePages
        // 48.97 GiB -> 0 and MemAvailable back to baseline.
        if (p.mmap_bytes > 0) {
            pool_mmap_thp_release(p);
        } else {
            // rNNN: the CUDA allocator was given `base_alloc` (and `base` is that pointer shifted for
            // alignment congruence), so the raw pointer is what goes back.
            (void) cudaFreeHost(p.base_alloc != nullptr ? p.base_alloc : (void *) p.base);
        }
        p.base       = nullptr;
        p.base_alloc = nullptr;
        p.base_dev   = nullptr;
    }
    if (p.fd >= 0) {
        pool_close_file(p.fd);
        p.fd = -1;
    }
    (void) cudaGetLastError();   // fail soft: a bad free must not abort a model teardown
    p.slots = 0;
    p.failed = true;
}

// The first slot that holds no expert and is not being retired/reserved (-1 when the pool is full).
// `keep_free` is the number of slots the caller must leave untouched.  W2's exchange passes 0 (it may take
// the last one) while every fill path passes the reserve, so the headroom exists for the demote instead of
// being immediately consumed by the next incoming expert.  Measured why this matters: reserving headroom by
// shrinking `slots` instead does nothing at all, because `slots` is the capacity everywhere and the fill
// paths simply fill the smaller pool -- the decline rate was identical at K=2 and K=8.
// The exchange must be INERT against a full mirror.  When the pool can hold every expert of a table its
// coverage is exact, so there is nothing for a demote to fix and the copies are pure cost -- and worse, a
// demote there would find no free slot, ask for one, and RETIRE a resident to make room, destroying the
// mirror it was supposed to improve.  `pool + headroom <= a full mirror` holds by construction: `slots` is
// clamped to `n_experts` at sizing, so the headroom always comes out of that budget and never adds to it.
// TODO #281: a NEAR-MIRROR pool disengages the exchange.  Measured on a 59 GiB field box at `-lme auto`
// (97.7 % coverage = a 12-expert gap per 512-expert table, one R9700): decode 75.6 (`SINK=0`) against 76.2
// (`SINK=1`) -- no gain -- while the first-pass 50k prefill fell from 1 238 to 708 t/s, because the decode-band
// demote moves the pool's content away from the complement the next prefill has to read (the gather's
// "neither tier" volume went 10.1 k -> 32.5 k experts).  At `-lme 44` (93.7 %, a 32-expert gap) the same demote
// is worth **+21 %** decode and +10 % prefill.  So the boundary is the GAP, not the budget: below 4 % of the set
// the pool is a near-mirror whose few holes are cheaper to pay than to learn.
static bool pool_sink_near_mirror(const host_pool_t * p) {
    if (p == nullptr || p->n_experts <= 0 || p->slots >= p->n_experts) {
        return false;
    }
    return (int64_t) (p->n_experts - p->slots) * 25 < (int64_t) p->n_experts;   // gap < 4 % of the set
}

static bool pool_sink_active(const host_pool_t * p) {
    return g_pool_sink && p != nullptr && p->n_experts > 0 && p->slots < p->n_experts &&
           p->demote_ok &&               // r273: a table whose demote cannot be expressed has no exchange
           !pool_sink_near_mirror(p);    // TODO #281
}

// The exchange headroom for one pool: an absolute override if one was given, else ~3 % of that table's
// slots with a floor of 2 and a 1/8 cap (a reserve that large would starve the layout).
//
// TODO #281: the headroom is a DECODE-BAND notion, and it is capped by the pool's coverage gap.  Measured on a
// 59 GiB field box at `-lme auto` (97.7 % coverage, one R9700): the derived K was ~20 slots/table against a
// 12-expert gap, so the reserve held free the very slots the complement needed, every prefill fill was refused,
// and each prefill ubatch re-read the missing experts through the bounce ring -- first-pass 50k prefill
// 1837 t/s with `MOE_HOST_POOL_SINK=0` against 867 with it, decode flat (76.6 vs 76.1).  Two rules follow and
// both are load-bearing:
//   * a PREFILL fill passes `prefill=true` and ignores the headroom entirely (`pool_fill_empty_locked`,
//     `stage_span_fill`): it is the coverage path, and leaving slots free for a demote is meaningless while a
//     ubatch is staging the whole host table, and
//   * K never exceeds the gap, so a near-mirror pool cannot reserve slots it could never refill.
static int pool_sink_reserve(const host_pool_t & p) {
    if (!pool_sink_active(&p)) {
        return 0;   // no reserve against a mirror: the layout may use every slot
    }
    int k = g_pool_sink_spare;
    if (k < 0) {
        k = (int) ((int64_t) p.slots * g_pool_sink_spare_pct / 100);
        if (k < g_pool_sink_spare_min) {
            k = g_pool_sink_spare_min;
        }
    }
    // Keep base static reserve (~4 %) by default so L2 capacity is not statically lost during prefill or
    // sparse No-MTP decode; heavy split-sink bursts borrow live L2 slots on demand via drained LRU reclaim.
    const int gap = p.n_experts - p.slots;
    if (gap > 0 && k > gap) {
        k = gap;   // TODO #281: a reserve larger than the gap starves the complement it is meant to protect
    }
    return k;
}

    if (keep_free <= 0) {
        for (int s = 0; s < p.slots; s++) {
                return s;
            }
        }
        return -1;
    }
    int n_free = 0;
    for (int s = 0; s < p.slots; s++) {
            return s;   // more than `keep_free` spare: this one is usable
        }
    }
    return -1;
}

// Publish `expert` as the resident content of `slot` (replacing whatever the map said it held).  The SLOT
// BYTES are the caller's business -- used by `pool_fill_empty_locked` (filled from the file) and by the
// arena->pool exchange in `access_locked` (filled from the victim's arena slot).
//
// INVARIANT: `slot_expert` and `expert_slot` must describe the same occupancy, in BOTH directions and with no
// stale index left behind.  A desync is exactly the class of bug that makes one expert's remap point at
// another expert's bytes under eviction, so this is the only place that may mutate the pair (it was a
// separate `check_invariant()` helper before; keeping the mutation in one function is what made the checker
// dead code).
static void pool_slot_assign_locked(host_pool_t & p, int slot, int32_t expert) {
    if (slot < 0 || slot >= p.slots || expert < 0) {
        return;
    }
    if (old >= 0) {
        const auto it = p.expert_slot.find(old);
        if (it != p.expert_slot.end() && it->second == slot) {
            p.expert_slot.erase(it);
        }
    }
    const auto pre = p.expert_slot.find(expert);
    if (pre != p.expert_slot.end() && pre->second != slot) {
        p.expert_slot.erase(pre);   // never leave two indices for one expert
    }
    p.expert_slot[expert]        = slot;
    if (!pool_fill_slot_locked(p, expert, dst)) {
        p.failed = true;
        return nullptr;
    }
    pool_slot_assign_locked(p, slot, expert);
    p.fills++;
    if (out_slot != nullptr) {
        *out_slot = slot;
    }
    return dst;
}

// Pre-warm a freshly created pool: fill every slot from the GGUF with O_DIRECT while there is no decode
// latency to lose.  Experts are ranked by the prefill routing (`t.prefill_count`) when it is available, so
// the decode's hot set is resident; otherwise experts are taken in order.  This is the whole point of a
// DIO tier: the SSD bandwidth is spent once, up front, not in per-token stalls.  Caller holds `g_mutex`.
// r215: a FULL-MIRROR pool (every expert of the tensor) is one contiguous allocation of
// `n_experts * host_bytes`, and the GGUF expert layout is expert-major at exactly that stride -- the slot
// for expert `e` is `base + e*host_bytes` at file offset `file_offs + e*host_bytes`.  So the whole mirror is
// ONE sequential pass over the tensor, the same read the `--load-mode none` host-master path issues,
// instead of one `host_bytes` memcpy per ranked slot out of the page-cache-backed model mapping.
//
// Measured (Qwen3.8-Flash-Next IQ3_S, `-ncmoe 48 -lm mmap`, cold page cache): the 48 GiB mirror went from
// ~10.8 s to ~7.4 s -- 4.5 -> 6.5 GB/s, the rate the direct load gets -- and it stops faulting a second
// 48 GiB into the page cache that cannot be kept beside the pinned mirror.  The fill ORDER is content-free
// here (`slots == n_experts`, so every expert is resident either way); the prior still decides the layout
// whenever the budget is smaller than the tensor, via the ranked path below.  `MOE_HOST_POOL_BULK=0`
// restores the per-slot fill (the A/B arm).
//
// THE PLACEMENT READ IS O_DIRECT, WHATEVER `--load-mode` SAYS.  A covering fill is a PLACEMENT, not a cache
// miss, and a buffered one is a 2x over-commit: the pinned pool is not the read buffer, so `pread` still
// materialises the whole expert set in the PAGE CACHE first (the file pages the block layer DMAs into) and
// only then copies it into the pool.  Measured on the 2x R9700 box with `--load-mode buffered` + `-lme 70`
// against a 54 750 MiB set: the fill adds up to 54 750 MiB of page cache on top of 54 750 MiB of pinned pool
// (~110 GiB on a 91 GiB box), and because the expert tensors stay MAPPED as the pool-backed master,
// `posix_fadvise(DONTNEED)` cannot drop those pages afterwards (it skips mapped pages -- see the transport
// declarations).  The box then reclaims anonymous pages to make room, i.e. zram/swap, and the fill runs at
// 6.5 GB/s while the UI freezes.  r215 built this path for O_DIRECT for exactly this reason; r262 made the
// fill mode follow `--load-mode` and silently re-enabled the amplification for every `buffered`/`mmap` load.
// `--load-mode` stays the DEMAND-read transport (a per-expert miss is a few hundred KiB, where buffering
// through the page cache is the measured win); the one-shot placement read never wants the page cache.
// `MOE_HOST_POOL_PLACEMENT_MODE` (renamed from `MOE_HOST_POOL_BULK_DIO`) is the ONE switch that deliberately
// does NOT follow `--load-mode`, and the reason is above: a placement read is a copy into the pool's own
// storage, so the load mode's caching choice is the wrong question to ask.  `dio` (default) = O_DIRECT;
// `buffered` = a buffered `pread`, which also lands the set in the page cache (the A/B arm).
// There is deliberately no third `map` value: the placement loader reads the FILE (that is what makes it one
// sequential/threaded read per tensor), and `buffered` is already the arm that goes through the page cache.
static bool pool_bulk_fill_dio() {
    static const int mode = [] {
        const char * e = getenv("MOE_HOST_POOL_PLACEMENT_MODE");
        if (e == nullptr) {
            return 0;   // dio
        }
        if (strcmp(e, "buffered") == 0) {
            return 1;
        }
        if (strcmp(e, "dio") != 0) {
            GGML_LOG_WARN("%s: MOE_HOST_POOL_PLACEMENT_MODE=%s is not dio|buffered; using dio\n", __func__, e);
        }
        return 0;
    }();
    return mode == 0;
}

static bool pool_mirror_bulk_fill_locked(host_pool_t & p, const table_t & t) {
        return false;
    }
    bool dio = pool_bulk_fill_dio() && pool_file_io_available();
    if (p.fd < 0 && dio) {
        dio = false;   // no O_DIRECT here: keep the placement (a buffered fill still produces correct bytes)
    if (p.fd < 0) {
        return false;
    }
    pool_fd_align(p.fd, &p.align);
    const int64_t t0    = ggml_time_us();
    const char *  win   = p.base_alloc != nullptr ? (const char *) p.base_alloc : p.base - pad;
    const int     ntail = walen < want ? 1 : 0;
    const int     njobs = (int) nwin + ntail;
        jobs[i].off = woff + off;
        jobs[i].len = std::min(chunk, walen - off);
        jobs[i].dst = (char *) win + off;
    }
    if (ntail != 0) {
        jobs[nwin].off = woff + walen;
        jobs[nwin].len = want - walen;
        jobs[nwin].dst = (char *) win + walen;
    }
    int bad = pool_run_reads(p.fd, dio, p.align, jobs.data(), njobs);
    if (bad > 0 && dio) {
        // A mid-stream refusal (a filesystem without O_DIRECT support, an alignment the geometry cannot meet):
        // finish the units that failed through the page cache instead of failing a placement that has already
        // read bytes.
        static bool warned_dio = false;
        if (!warned_dio) {
            warned_dio = true;
            GGML_LOG_WARN("%s: O_DIRECT placement read refused at layer=%d role=%s (%d of %d unit(s) failed); "
                          "the rest of this mirror is filled BUFFERED, so the expert set lands in the page cache "
                          "as well as in the pool.  Nothing is wrong with the bytes; the run needs that much more "
                          "free RAM until the fill finishes.\n",
                          __func__, t.layer, t.role.c_str(), bad, njobs);
        }
        pool_close_file(p.fd);
        if (p.fd < 0) {
            return false;
        }
        dio = false;
        pool_fd_align(p.fd, &p.align);
        bad = 0;
        for (int i = 0; i < njobs; i++) {
            if (j.ok) {
                continue;   // already read on the direct tier
            }
            j.ok = pool_pread(p.fd, j.dst, j.len, j.off) == (pool_ssize_t) j.len;
            if (!j.ok) {
                bad++;
            }
        }
    }
    if (bad > 0) {
        // A half-filled mirror must never be handed to the scheduler: leave it unpublished and let the
        // caller fall back to the per-slot fill, which reports its own failures.
        GGML_LOG_WARN("%s: bulk mirror fill failed layer=%d role=%s (%d of %d unit(s))\n",
                      __func__, t.layer, t.role.c_str(), bad, njobs);
        // Close it: the per-slot fallback opens in ITS OWN mode (a buffered `pread` on an O_DIRECT fd is
        // EINVAL for any offset the geometry does not align, which would fail every slot).
        pool_close_file(p.fd);
        p.fd = -1;
        return false;
    }
    const int64_t us = ggml_time_us() - t0;
    for (int e = 0; e < p.n_experts; e++) {
        // slot == expert: the file layout IS the slot layout
        p.expert_slot[e]          = e;
        p.fills++;
    }
    GGML_LOG_INFO("%s: host pool mirror layer=%d role=%s: %d experts, %.1f MiB sequential in %.0f ms "
                  "(%.0f MiB/s, %s)\n", __func__, t.layer, t.role.c_str(), p.n_experts,
                  (double) total / (1024.0 * 1024.0), us / 1000.0,
                  // `us / 1000000` is an INTEGER division, so any fill under one second printed its MiB
                  // count where the rate belongs (a 272 MiB tensor in 57 ms printed "272 MiB/s").  Fixed
                  // here, in seconds as a double, because this line is how a placement fill is measured.
                  (double) total / (1024.0 * 1024.0) / std::max((double) us / 1e6, 1e-6),
                  dio ? "O_DIRECT placement read, no page-cache copy"
                      : "buffered placement read (page cache as well as the pool)");
    // The placement is done: drop the fd so every later DEMAND fill opens in the transport `--load-mode` asks
    // for.  Leaving an O_DIRECT fd here would make an unaligned demand `pread` fail with EINVAL.
    pool_close_file(p.fd);
    p.fd = -1;
    return true;
}


// TODO #87: the ONE ranking that decides the host pool's content -- and therefore how much of the
// decode band is served from pinned RAM instead of the mapping/disk.  Order: the persisted long-horizon
// heat prior first (it is the only signal that has seen DECODE routing from previous sessions; a prefill
// tally is nearly flat, because a prefill routes every expert many times), then the in-run prefill tally
// as the tie-break, then expert id.  Measured offline on a real 10.5K-prompt trace (`scripts/moe-trace-
// replay.py --pool-frac 80 --pool-init sidecar-complement:<sidecar>`), same arena and pool:
//   pool ranked by expert id (the pre-r113 behaviour): h 0.9367, pool_h 0.7995, 3571 MiB L3 reads
//   pool ranked by the persisted heat prior:            h 0.9994, pool_h 0.3923,   237 MiB L3 reads
// i.e. the pool's CONTENT is worth ~15x the disk traffic, while every eviction/hand-over policy scores
// within 250 MiB of the others -- which is why the demand path below never churns it (r113).
static void pool_rank_experts_locked(const table_t & t, std::vector<int32_t> & out) {
    out.clear();
    for (int e = 0; e < t.n_experts; e++) {
        out.push_back(e);
    }
    if (!have_heat && !have_tally) {
        return;   // expert id order (a cold start: nothing to rank by)
    }
    // wip/host-expert-split (2026-11-05): WHICH counter ranks the complement.  The historical choice is
    // `t.heat`, the combined prefill+decode counter -- defensible, because the pool also stages whole tables
    // for the prefill band.  But the ARENA seeds from the DECODE counter for exactly the reason this pool
    // exists (TODO #88), and measured on a Flash-Next prose trace the combined counter overlaps the
    // workload's own top-64 expert set at 10.5 % against a 12.5 % chance level -- WORSE than chance -- while
    // the decode counter is 24.2 %.  Modelled worth (same arena and pool, zero extra copies): 26.1 -> 23.3
    // MiB/token of L3 at `always` admission, 46.8 -> 39.0 at FRAC 40 (`wip/host-expert-split/
    // STEP1-REPLAY.md` §7).  Default 0 keeps the shipped behaviour byte-identical; the A/B is one env var.
    //   0 combined  `t.heat` (historical)
    //   1 decode    `heat_rank_vec()` -- the vector the arena seeds from
    //   2 floor     the prefill-hot `g_pool_rank_floor` % first (the staging duty), the rest by decode
    if (g_pool_rank != 0 || !have_heat) {
        const std::vector<uint32_t> & rv = heat_rank_vec(t);
        bool floor_hot_ok = false;
        uint32_t floor_thr = 0;
        if (g_pool_rank == 2 && have_heat && g_pool_rank_floor > 0) {
            std::vector<uint32_t> sorted = t.heat;
            std::nth_element(sorted.begin(), sorted.begin() + (keep > 0 ? (long) keep - 1 : 0), sorted.end(),
                             std::greater<uint32_t>());
            floor_thr = keep > 0 ? sorted[keep - 1] : 0;
            floor_hot_ok = floor_thr > 0;   // an all-zero prior has no floor to keep
        }
        std::sort(out.begin(), out.end(), [&](int32_t a, int32_t b) {
            if (floor_hot_ok) {
                if (ha != hb) {
                    return ha;   // the prefill-hot floor stays ahead of the decode ranking
                }
            }
            return a < b;
        });
        return;
    }
    std::sort(out.begin(), out.end(), [&](int32_t a, int32_t b) {
        if (have_heat) {
            if (ha != hb) {
                return ha > hb;
            }
        }
        if (have_tally) {
            if (ta != tb) {
                return ta > tb;
            }
        }
        return a < b;
    });
}

// `MOE_HOST_POOL_FILL_ORDER` (r231, block 12): the order the bulk pool fills are ISSUED in.  `offset` (default) =
// ascending expert id, which is ascending file offset, because one table's experts are contiguous in the GGUF;
// `rank` = the pre-r231 order (the prior's), i.e. a random walk over the file.  The SET is identical either way
// (only where an expert lands changes, and the slot an expert lands in is arbitrary by construction), so this
// is pure ordering.  r231 gave the rule to the band-transition re-layout; r270 (`TODO` #318) extends it to the
// load-time prewarm, which was still walking the file at random -- see the measured note in
// `pool_prepopulate_locked`.
static bool pool_fill_in_file_order() {
    static const bool offset = [] {
        const char * e = getenv("MOE_HOST_POOL_FILL_ORDER");
        return e == nullptr || strcmp(e, "rank") != 0;   // `rank` = the pre-r231 order, for the A/B
    }();
    return offset;
}

static void pool_prepopulate_locked(host_pool_t & p, const table_t & t) {
    // TODO #318 (`MOE_EXPERT_SEED`): a pool that holds a SUBSET of its tensor is SEEDED -- the layout is a
    // choice (which experts to front-load) and the demand path makes the same choice for free, in the order
    // the run actually wants them.  A pool that COVERS its tensor is a PLACEMENT: every expert has a slot, so
    // the fill is the placement, and the device remap's covering-pool cold source needs it complete.
    if (seed_defer_pool(p)) {
        g_seed_deferred_pools++;
        static bool told = false;
        if (!told) {
            told = true;
            GGML_LOG_INFO("%s: the host pool's prewarm is DEFERRED (MOE_EXPERT_SEED=%s): layer=%d role=%s fills "
                          "%d of %d slots on demand instead of at load; `pool_rank_experts_locked` still ranks "
                          "whatever the demand path leaves room for.  The rest of this run's pools say nothing "
                          "more.\n",
                          __func__, g_seed_policy == MOE_SEED_LAZY ? "lazy" : "auto", t.layer, t.role.c_str(),
                          p.slots, p.n_experts);
        }
        return;
    }
    // r273: STOP PINNING WHEN THE BOX IS OUT OF HEADROOM.  The pool is a fixed layout, but it is built one host
    // tensor at a time, so the only decision that has to be made per tensor is "is there room to place this
    // one now?".  Without this gate an `eager` prewarm places the whole budget regardless of what is left --
    // which is correct for a budget the box can hold and a slow slide into swap for one it cannot (the pinned
    // pages can never be given back).  Deferring does not lose the layout: the demand path fills the same
    // experts in the order the run wants them, which is the `MOE_EXPERT_SEED=auto` argument applied to the
    // one resource the policy cannot create.  `MOE_HOST_POOL_PREWARM_RESERVE_MIB` (default 1024) is the floor
    // kept for the rest of the process.
    {
        static const int64_t reserve = (int64_t) env_int("MOE_HOST_POOL_PREWARM_RESERVE_MIB", 1024) * 1024 * 1024;
        const int64_t want    = (int64_t) p.slots * (int64_t) p.host_bytes;
        const int64_t avail   = pool_available_ram_bytes();
        if (avail > 0 && reserve > 0 && avail - want < reserve) {
            g_seed_deferred_pools++;
            static bool told_room = false;
            if (!told_room) {
                told_room = true;
                GGML_LOG_WARN("%s: the host pool's prewarm STOPS here: placing this pool needs %.1f MiB and "
                              "MemAvailable is %.1f MiB, leaving less than the %.1f MiB reserve "
                              "(MOE_HOST_POOL_PREWARM_RESERVE_MIB).  layer=%d role=%s keeps its %d slots and grows "
                              "on demand instead; no pinned memory is given back, and the rest of this run's "
                              "pools say nothing more.\n", __func__, (double) want / (1024.0 * 1024.0),
                              (double) avail / (1024.0 * 1024.0), (double) reserve / (1024.0 * 1024.0),
                              t.layer, t.role.c_str(), p.slots);
            }
            return;
        }
    }
    static const bool bulk = [] { const char * e = getenv("MOE_HOST_POOL_BULK"); return e == nullptr || atoi(e) != 0; }();
    if (bulk && pool_mirror_bulk_fill_locked(p, t)) {
        return;
    }
    // Load-time warm: fill every slot from the ranked order.  It runs BEFORE the arena is sized/seeded,
    // so it can only use the persisted prior; `pool_rerank_from_heat_locked` re-derives the pool as the
    // arena's complement once the arena content is known.  `pool_slot_locked` is the eviction-capable
    // helper -- it is a bulk, one-shot layout decision, not demand churn.
    std::vector<int32_t> rank;
    pool_rank_experts_locked(t, rank);
    const int k = p.slots < p.n_experts ? p.slots : p.n_experts;
    // TODO #318: the SET is the prior's top `k` (unchanged), the ISSUE ORDER is the file's -- the same rule
    // r231 gave the band-transition re-layout, now for the load-time prewarm.  Measured on `soar` (Flash-Next
    // GSQ-IQ3_XXS, `-lme 32`, cold page cache, 80 % coverage): the prewarm is 43 GiB of ~0.55 MiB reads, and
    // walking the file at random under a full page cache costs ~30 % more than walking it forwards.
    if (pool_fill_in_file_order()) {
        std::sort(want.begin(), want.end());
    }
    int filled = 0;
    const int64_t t_fill = ggml_time_us();
    // rNNN: the QUEUE first (one read per expert, at `MOE_EXPERT_FILL_QD` depth), then the serial loop for
    // anything it did not place -- a refusal, a transport it will not batch, or a pool with no free slot left.
    // A placement fill has no decode latency to lose and its work list is complete up front, which is what makes
    // depth available here at all; the serial loop is unchanged and remains the fallback and the A/B (`QD=1`).
    for (int32_t e : want) {
        if (p.expert_slot.find(e) != p.expert_slot.end()) {
            continue;   // the batch already placed it
        }
        if (pool_fill_empty_locked(p, e, nullptr) == nullptr) {
            break;
        }
        filled++;
    }
    if (filled > 0) {
        const int64_t us        = ggml_time_us() - t_fill;
        const double  mib       = (double) filled * (double) p.host_bytes / (1024.0 * 1024.0);
        GGML_LOG_INFO("%s: prewarmed host pool layer=%d role=%s: %d/%d slots (ranked by %s), %.1f MiB in "
                      "%.0f ms (%.0f MiB/s)\n",
                      __func__, t.layer, t.role.c_str(), filled, p.slots,
                      have_heat ? "the persisted heat prior" :
                      mib, us / 1000.0, mib / std::max((double) us / 1e6, 1e-6));
    }
}

// TODO #87: put the pool where it belongs -- its slots hold the hottest experts the ARENA does not, ranked
// by `pool_rank_experts_locked`.  This is the layout the offline model says is worth ~15x the disk traffic
// (arena U pool then covers the set); it is a one-shot bulk decision at sizing (after the heat/prefill
// seeds) and at the first decode-band pass (after the prompt's routing is folded into the heat vector), so
// it may evict pool entries -- unlike the demand path, which never does.  Caller holds `g_mutex`.
static void pool_rerank_from_heat_locked(table_t & t) {
    if (t.n_experts <= 0 || t.identity) {
        return;   // an identity table holds everything: its pool is the empty complement
    }
    host_pool_t * pool = table_pool_locked(t);
    if (pool == nullptr || pool->failed || pool->slots <= 0) {
        return;
    }
    // TODO #318: a SUBSET pool is SEEDED, and its one-shot layout decision is exactly what the policy
    // defers -- the demand path fills the same experts in the order the run wants them, and reaps a slot the
    // arena takes (so the pool still converges on the arena's complement).  Deferring also keeps the
    // `-lme auto` mirror band byte-identical in eager mode, where this function is the layout.
    if (seed_defer_pool(*pool)) {
        return;
    }
    // Reap FIRST: a retirement whose copy has drained becomes a free slot (and drops its index), which is
    // what makes the coverage test below see the live set.  TODO #269 relies on it: the remap's cold ids are
    // built from this map, and "a covering pool's layout is write-once after sizing" is the invariant that
    // makes a one-call-late map safe without a device synchronize.
    pool_reap_locked(*pool);
    // A pool that COVERS the tensor has nothing to re-rank -- `want` is every expert, `keep` frees none and
    // the fill loop finds every expert resident, so the expert -> slot map would be unchanged.  Say so
    // instead of relying on that coincidence, and do it BEFORE any bookkeeping so no path (this one
    // included) can move a slot an in-flight remapped kernel may still be reading.
    if (pool->slots >= t.n_experts && pool_live_slots(*pool) >= t.n_experts) {
        return;
    }
    std::vector<int32_t> rank;
    pool_rank_experts_locked(t, rank);
    // Priority order, and it is ONE rule for every budget (wip/host-expert-pool-surplus):
    //   1. the COMPLEMENT -- every expert the arena does not hold -- in rank order, always first;
    //   2. then, while capacity remains, the arena-resident experts in the same rank order: the pool expands to
    //      mirror them, which is what "the budget is big enough" means once the complement is covered.
    // So `slots < |complement|` is a bounded complement (the historical layout), `slots == |complement|` is
    // exactly the complement, and `slots > |complement|` also keeps the hottest arena residents -- a full mirror
    // when the budget covers the tensor.  Un-loading an expert the arena holds forces its next re-admission to be
    // re-staged from the page cache (a synchronous 288 KiB memcpy), so it is only done when the complement needs
    // the capacity.
    std::vector<int32_t> want;
    for (int32_t e : rank) {
        if (t.expert_slot.find(e) == t.expert_slot.end()) {
            want.push_back(e);
        }
    }
    for (int32_t e : rank) {
            break;
        }
        if (t.expert_slot.find(e) != t.expert_slot.end()) {
            want.push_back(e);
        }
    }
    std::unordered_set<int32_t> keep(want.begin(), want.begin() + n);
    int freed = 0;
    for (int sl = 0; sl < pool->slots; sl++) {
            continue;
        }
        pool->expert_slot.erase(e);
        freed++;
    }
    // 2. Fill the wanted experts that are not resident (the pool was already prewarmed from the same
    //    prior, so on a warm start this is a handful of reads; slots freed in 1. are reused, never evicted).
    //
    // r231: the fills are issued in ASCENDING EXPERT ID, not in rank order.  One table's experts are
    // contiguous in the file (`src_offs + e*host_bytes`), so expert order IS file order, and `want` is in
    // rank order -- i.e. this loop used to walk the file at random.  It issues 1 500-6 400 single-expert
    // fills per band transition, all of it charged to the request that triggers the re-layout (measured on
    // the 56 GiB rig: 13.5-18.6 s of a 50k first pass at `-lme 44`, 0.6 s on a mirror, which never
    // re-lays-out).  File order recovers ~30 % of that (13.5-18.6 s -> 9.4-9.7 s, and the generated text is
    // unchanged); the rest is not read latency but page-cache/reclaim pressure under the memory cap -- a
    // microbenchmark of the same fill shape is 0.7-1.6 ms per expert, and `MOE_HOST_POOL_DIO=1` (which reads
    // around the page cache) removes ~90 % of the tail, which is the fill SOURCE's business, not this
    // loop's.  The SLOT an expert lands in is arbitrary by construction (`pool_fill_empty_locked` takes the
    // first empty slot), so this changes nothing but the order the reads are issued in.
    static const bool order_offset = pool_fill_in_file_order();
    std::vector<int32_t> todo;
    for (int i = 0; i < n; i++) {
        if (pool->expert_slot.find(e) == pool->expert_slot.end()) {
            todo.push_back(e);
        }
    }
    if (order_offset) {
        std::sort(todo.begin(), todo.end());
    }
    int filled = 0;
    // rNNN: the same placement queue the load-time prewarm uses (see `pool_fill_batch_locked`): this loop is a
    // one-shot bulk re-layout, not demand churn, so its reads may run at depth.  The serial loop below keeps the
    // existing fallback semantics for whatever the batch could not place.
    for (int32_t e : todo) {
        if (pool->expert_slot.find(e) != pool->expert_slot.end()) {
            continue;   // the batch already placed it
        }
        if (pool_fill_empty_locked(*pool, e, nullptr) == nullptr) {
            break;
        }
        filled++;
    }
    if (freed > 0 || filled > 0) {
        GGML_LOG_INFO("%s: host pool laid out as the arena's %s layer=%d role=%s: "
                      "%d filled, %d freed, %zu wanted non-resident, ranked by the %s prior\n",
                                ? "complement + mirrored residents" : "complement",
                      g_pool_rank == 1 ? "DECODE" : (g_pool_rank == 2 ? "prefill-floor + DECODE" : "combined"));
    // (`invert` -- the ascending-heat inversion probe that established the counter direction -- is deliberately
    // GONE as of 2026-11-06: it was a diagnostic, never a product option, and it must not ship.)
    }
}


// TODO #64.1 / #87: give the host pool the prompt's warm order.  `prefill_count` is only accumulated by
// the EAGER prefill path; the default staged prefill intercepts the expert upload before that hook, so the
// host tally stayed empty.  The DEVICE prefill tally does see every prefill, so fold it into the heat
// vector once (at the first decode-band pass after a prefill) and re-derive the pool's layout from it --
// combined with the persisted prior, which is what ranks better than a flat prompt tally (r113).  Caller
// holds `g_mutex`.
static void pool_rank_from_prefill_locked() {
    heat_pull_locked();   // one pass over the tables: fold + zero every device mirror
    for (table_t & t : g_tables) {
            continue;
        }
        bool any = false;
        for (uint32_t v : t.heat) {
            if (v != 0) {
                any = true;
                break;
            }
        }
        if (!any) {
            continue;
        }
        for (int e = 0; e < t.n_experts; e++) {
        pool_rerank_from_heat_locked(t);
    }
}

// Pinned RAM trim (`MOE_HOST_POOL_SHARED_BOUNCE`, default on): ONE bounce ring per DEVICE, shared by every table
// on it, instead of one grow-only ring per table.  The per-table rings were never shared, so a run kept every
// table's high-water mark pinned at once (measured 865 MiB on 1x IQ3_S and 2.0-2.1 GiB on 2x Q4_K_M) although
// the coalesced span read now serves the prefill misses and a decode step only has a handful of experts in
// flight.  The ring is bounded (`MOE_HOST_POOL_BOUNCE_SLOTS`, default 32 entries per device): a drained entry is
// reused, an entry too small for a table is regrown, and a full ring waits on its OLDEST fitting entry (the same
// `cudaEventSynchronize` drain the per-table ring takes under the WDDM ceiling).  An entry's event is created on
// the ring's device, where every copy out of it runs.  `bounce_acquire` binds the table's `bounce` to the ring,
// so the callers keep the per-table ring's contract unchanged: acquire, copy, record `ev` and set `busy`, all
// under one hold of `g_mutex`, so no other caller can be handed the entry in between.  The bytes copied are
// identical, so the output is bit-exact; `MOE_HOST_POOL_SHARED_BOUNCE=0` restores the per-table rings.
    if (pinned_alloc_fault(/*grow*/ true)) {
        g_pinned_off       = true;
        g_pinned_alloc_err = cudaErrorMemoryAllocation;
        return -1;
    }
    void *      mem = nullptr;
        (void) cudaGetLastError();
        if (mem != nullptr) {
            (void) cudaFreeHost(mem);
        }
            (void) cudaEventDestroy(ev);
        }
        g_pinned_off       = true;
                      __func__, (double) t.host_bytes / (1024.0 * 1024.0), t.layer, t.role.c_str(),
                      cudaGetErrorString(g_pinned_alloc_err),
                      (double) g_pinned_tier_bytes / (1024.0 * 1024.0));
#if defined(GGML_USE_HIP) && defined(_WIN32)
        GGML_LOG_WARN("%s: on Windows the pinned ceiling is the adapter's shared-memory (aperture) budget, "
                      "counted once per VISIBLE GPU; it is far below MemAvailable and it does NOT scale with "
                      "RAM (measured 9.3-9.4 GiB of shared usage on both a 47 GiB and a 64 GiB box, issue "
                      "#274), and a refused pinned allocation can latch a process-wide HIP error, which is "
                      "why the tier is not retried.  The exit census reports the adapter's aperture.",
                      __func__);
#endif
        return -1;
    }
    bounce_t b;
    b.host = (char *) mem;
    b.ev   = ev;
    b.busy = false;
    b.seq  = ++g_bounce_seq;
    t.bounce.push_back(b);
    g_bounce_bytes += (int64_t) t.host_bytes;
    g_pinned_tier_bytes += (int64_t) t.host_bytes;
struct expert_src_t {
static bool pool_fill_fault(table_t & t) {
    static const char * mode = getenv("MOE_HOST_POOL_FILL_FAULT");
    static const bool   late = mode != nullptr && strcmp(mode, "late") == 0;
    static const long long start = (mode == nullptr || late) ? 0LL : atoll(mode);
    static long long seen = 0;
    if (late) {
        return ++t.fill_src_calls >= 2;
    }
    return start > 0 && ++seen >= start;
}

// issue #274 for the DEMOTE (`gate-host-pool.sh`): make every demote copy fail, so the gate can prove that a
// failed demote DECLINES -- the victim is dropped exactly as before the exchange existed, no slot is published,
// and the admitted expert's own copy is unaffected.  A demote that "failed" but still published a victim would
// serve stale bytes from that slot forever, which is the same class of bug as #274's fill that was recorded as
// resident anyway.  Diagnostic only: nothing here changes a default, and `MOE_HOST_POOL_SINK_FAULT` is not part
// of the shipped environment surface.
static bool pool_sink_fault() {
    static const bool on = getenv("MOE_HOST_POOL_SINK_FAULT") != nullptr;
    return on;
}

        return false;
    }
    if (g_pool_tr_mode == 3 && g_pool_tr_probe_every > 0 &&
        (g_pool_tr_bounce_reads % g_pool_tr_probe_every) == 0) {
        const int next = pool_transport_next_arm_locked();
        if (next >= 0) {
            const char * msrc = t.host != nullptr
            int64_t probe_us = 0;
            if (pool_read_via_arm_locked(t.src_path.c_str(), off, msrc, rd_len, rd_dst, next, &probe_us)) {
                filled = true;
                g_pool_tr_probe_calls++;
                g_pool_tr_probe_us += probe_us;
                if (g_pool_tr_ewma_us > 0.0) {
                    pool_transport_probe_compare_locked(probe_us, (int64_t) g_pool_tr_ewma_us, true);
                }
            }
        }
    }
    g_pool_tr_bounce_reads++;
    if (!filled && (g_pool_dio || g_pool_demand_src_file) && pool_file_io_available() && t.src_known &&
        !t.src_path.empty()) {
        device_guard dg(t.device);
        if (t.src_fd < 0) {
            t.src_fd = pool_open_file(t.src_path.c_str(), g_pool_dio);
            if (t.src_fd >= 0) {
                pool_fd_align(t.src_fd, &t.src_align);
            }
        }
        if (t.src_fd >= 0) {
            const int64_t tr0 = ggml_time_us();
            filled = g_pool_dio ? pool_dio_read(t.src_fd, rd_dst, rd_len, off, t.src_align)
                                : (pool_pread(t.src_fd, rd_dst, rd_len, off) == (pool_ssize_t) rd_len);
            if (filled) {
                g_bounce_read_calls++;
                g_bounce_read_us    += ggml_time_us() - tr0;
                g_bounce_read_bytes += (int64_t) rd_len;
            }
        }
    }
    if (!filled && t.host != nullptr) {
        static bool warned_map = false;
        if (!warned_map && g_pool_dio) {
            warned_map = true;
            GGML_LOG_WARN("%s: the host pool's disk tier cannot serve a fill (layer=%d role=%s); staging "
                          "expert bytes through the model mapping instead.  The bytes are identical -- only "
                          "the page cache is populated.\n", __func__, t.layer, t.role.c_str());
        }
        const int64_t tm = ggml_time_us();
        g_bounce_map_calls++;
        g_bounce_map_us    += ggml_time_us() - tm;
        g_bounce_map_bytes += (int64_t) rd_len;
        filled = true;
        pool_transport_observe_locked((int64_t) rd_len, ggml_time_us() - tm);
    }
        return;
    }
        return false;
    }
        return;
    }
        return;
    }
    // TODO #318 (`MOE_EXPERT_SEED`): a tier that holds a SUBSET is seeded lazily -- its slots stay empty and
    // fill on first miss (from this same prior-ranked table when it comes to an eviction).  A tier that
    // COVERS its tensor is a PLACEMENT and keeps its eager fill.
            continue;
        }
        return;
    }
        return false;
    }
        return false;
    }
                continue;
            }
                } else {
                continue;
            }
                continue;
            }
bool moe_cache_update_host(const ggml_tensor * weight, const ggml_tensor * weight_cpy,
                           const int32_t * ids, int64_t n_used, int64_t n_tok,
                           const struct ggml_backend_moe_slice * slices, int n_slices) {
    g_routed_op_seen = true;
    // TODO #332: the first ROUTED op is the first moment a message is certainly not inside the `--fit`
    // probe's quiet log scope (the probe decodes nothing), so it reports what `parse_env()` buffered.
    env_log_flush();
    g_write_seq++;
    if (!g_enabled || weight == nullptr || ids == nullptr || weight->ne[2] < 1) {
        return false;
    }
    const int layer = name_layer(weight);
    if (layer < 0) {
        return false;
    }
    // Decode/verify band only, unchanged: when the prefill seed is off a prefill ubatch returns before
    // the table is even registered, exactly as before this feature existed.
    if (n_tok > MOE_EXPERT_CACHE_MAX_TOK && !g_prefill_seed) {
        return false;
    }

    // TODO #61 P1: the DECODE band's routing trace record.  The scheduler has already read these ids back
    // to the host (that is why this hook exists), so recording them costs no readback and no sync.  A
    // prefill ubatch is not traced from here: its ids never reach this hook under the default staging, so
    // the PREFILL records come from the device entry (`moe_cache_heat_observe`) instead.
    if (g_trace_on && !g_trace_stopped && n_tok <= MOE_EXPERT_CACHE_MAX_TOK) {
        for (int64_t tok = 0; tok < n_tok; tok++) {
            for (int64_t j = 0; j < n_used; j++) {
        moe_trace_emit('D', layer, sem_role(weight).c_str(), (int) n_tok, (int) n_used, ids_host.data(),
    const int table = moe_cache_register_host(weight, weight_cpy, device, slice_off, split_axis, slices, n_slices);
    if (table < 0) {
        return false;
    }
    moe_cache_note_n_used((int) n_used);
    table_t & t = g_tables[table];
    // issue #471: this table's type is not served by the routed-expert MMVQ kernel, so a cold id in its remap
    // would be read as an arena slot by whichever kernel does run -- past the compact arena.  Identity (the
    // full mirror, raw ids) is the only remap-free way to serve it; anything else declines HERE, before the
    // take-over promise is made, so the scheduler's own copy serves the op.
    if (t.need_full && !(t.identity && t.arena != nullptr && t.slots >= t.n_experts)) {
        g_decline_all++;
        return false;
    }
    // issue #294: this is the one path that issues DEVICE copies from a scheduler callback, so it owns the
    // device the copies run on.  `cudaMemcpyAsync`/`cudaMemcpy2DAsync` -- and the `cudaHostAlloc` bounce
    // allocation a pageable master needs -- resolve against the CURRENT device, while the table, its arena
    // and the stream all belong to `t.device`.  The scheduler does not make the backend's device current
    // (the hook does now, see `ggml-cuda-moe-cache-hooks.cu`), and a disagreement copies through the wrong
    // device's transfer engine or errors out where the tail's `cudaGetLastError()` eats it.  On a
    // single-device box the two always agree, which is why this only ever showed up on a multi-device one.
    // Report a disagreement once (a caller that forgets the hook) and make the fill device-correct anyway.
    {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess && cur != ggml_cuda_get_physical_device(t.device)) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                // fprintf and not GGML_LOG_WARN: llama-cli's default threshold is ERROR, so a WARN here is
                // invisible to the operator -- the same reason the `DEGENERATE TENSOR SPLIT` line uses
                // stderr.  A reporter's log is the only place this can be seen.
                fprintf(stderr, "%s: filling the arena for layer=%d role=%s on device %d while device %d is "
                                "the current one; the device is switched here, but a caller that issues these "
                                "fills without making the table's device current is a bug (issue #294).\n",
                        __func__, t.layer, t.role.c_str(), t.device, cur);
            }
        }
    }
    device_guard dg_fill(t.device);
    if (t.fill_failed) {
        // issue #274: this table's fills have failed, so it has no arena it can serve from.  Decline BEFORE
        // anything is remapped: a take-over here would skip the scheduler's `input_cpy` copy and the consumer
        // would read an arena that was never filled.
        g_decline_all++;
        return false;
    }

    // wip/moe-expert-cache prefill seed (MOE_EXPERT_CACHE_PREFILL_SEED=1).  A prefill ubatch is never
    // cache-managed (the arena serves the decode band only), but its routing is the strongest available
    // prior for the decode hot set, and the scheduler has already read it back to the host for its own
    // op-offload pruning, so tallying it here is cheap.  The tally is bulk-admitted at arena sizing by
    // `apply_prefill_seed_locked`.  Only while unsized: after that the arena is fixed and the tally would
    // be wasted CPU.  NOTE: under the default block-06 prefill staging (`stage_consumed`) the expert
    // upload is intercepted before this hook, so the tally is inert there - see the campaign README.
    if (n_tok > MOE_EXPERT_CACHE_MAX_TOK) {
        if (g_prefill_seed && !g_sized && t.n_experts > 0) {
            const auto id_at = [&](int64_t tok, int64_t j) -> int32_t {
            for (int64_t tok = 0; tok < n_tok; tok++) {
                for (int64_t j = 0; j < n_used; j++) {
                    const int32_t e = id_at(tok, j);
                    if (e >= 0 && e < t.n_experts) {
            t.prefill_tokens += n_tok;
        }
        // TODO #317 (wip/prefill-in-place-arena P1): serve this table's USED set in place out of the arena --
        // admit what is missing, publish the slot-remapped routing, and let `MUL_MAT_ID` read the arena.  A
        // decline (no room without evicting a decode resident, an ineligible geometry, a short read) leaves
        // `remap_n_used` at 0, so the op reads the scheduler's copy exactly as before this existed, and the P5
        // span staging below then decides whether IT wants the ubatch.
        //
        // This branch is reached at all only because the prefill SEED path keeps a prefill ubatch registered
        // (`MOE_EXPERT_CACHE_PREFILL_SEED`, default 1, and `apply_heat_seed_locked` is what sizes the arena):
        // with the seed off, a prefill ubatch returns before the table exists, so there is nothing to admit into
        // and this arm is INERT (never wrong -- the seed and this path are otherwise independent).
        t.remap_n_used  = 0;
        t.remap_prefill = false;
        if (pf_in_place_locked(t, table, weight_cpy, device, ids, n_used, n_tok, ids_nb0, ids_nb1, stream)) {
            return true;   // the op reads the arena; no copy of the used residents is made at all
        }
    if (g_heat_on && g_pool_enabled && !g_pool_rank_done &&
        g_pool_rank_done = true;
        pool_rank_from_prefill_locked();
    }

    // A pageable axis-0 slice (a `-sm tensor` `down_exps` split) has no device mapping and its only
    // cache fill would be a strided 2-D H2D -- the pageable `cudaMemcpy2DAsync` that faults on ROCm 7.14
    // (issue #116's copy-side twin).  wip/host-expert-master-drop (TODO #55): a POOL-BACKED master is no
    // longer a reason to decline -- its fill is a 2-D copy from a pinned pool slot (or the pageable 1-D
    // per-row fallback), never a pageable 2-D transfer -- so the decline only covers a master the runtime
    // failed to pin for any other reason.
    if (t.n_slices == 0 && t.host != nullptr && !table_master_pageable(t) && t.host_dev == nullptr &&
        t.split_axis == 0 && t.host_pitch > 0 && !t.identity) {
        g_decline_all++;
        return false;
    }

    // Per-device arena backstop (Phase 2).  Normally a table is allocated on its owner device (the
    // device is learned on the priming pass, before `alloc_all_locked` runs), so this never fires.
    // It covers the paths where the owner device is learned only after allocation: free the old
    // device's arena/remap and re-create them on `device`.  The old arena's bytes are gone, so the
    // residency map is reset (the next accesses refill from the host master).
    if (t.device >= 0 && t.device != device && t.allocated) {
        const int    old_device   = t.device;
        const int    old_slots    = t.slots;
        void *       old_arena    = t.arena;
        void *       old_remap    = t.remap_dev;
        devremap_free_locked(t);
        free_heat_dev_locked(t);   // the mirror lives on the OLD device; fold + free before the move
        t.arena        = nullptr;
        t.remap_dev    = nullptr;
        t.remap_cap    = 0;
        t.slots        = 0;
        t.arena_reserved = 0;
        arena_bytes_delta(old_device, (int64_t) old_slots, (int64_t) t.expert_bytes, -1);
        {
            device_guard dg(old_device);
            // The arena and the heat mirrors bump for themselves; the remap and the routing staging are
            // raw launch parameters, so bump once for the move.
            ggml_cuda_graph_mem_freed(old_device);
            // Slab-backed arenas go back to the slab's free list; `cudaFree` can unmap the slab.
            if (old_arena != nullptr) { free_arena_backing(old_device, old_arena, old_reserved, old_slots, t); }
            if (old_remap != nullptr) { (void) cudaFree(old_remap); }
            if (t.prs_dev != nullptr) { (void) cudaFree(t.prs_dev); t.prs_dev = nullptr; }
            t.prs_n = 0; t.prs_gen = 0; t.prs_arena = nullptr; t.prs_slots = 0;
            (void) cudaGetLastError();   // fail soft: a bad free must not abort a run
        }
        t.device = device;
        alloc_table_locked(t, old_slots);
        t.slot_expert.assign(t.slots, -1);
        t.slot_land.assign(t.slots, 0);
        t.expert_slot.clear();
        GGML_LOG_WARN("%s: migrated layer=%d role=%s arena from device %d to %d (%d slots)\n",
                      __func__, t.layer, t.role.c_str(), old_device, device, t.slots);
    } else if (t.device < 0) {
        t.device = device;
    }

    // Invalidate the staged remap for this table until this call succeeds.  If the call returns false
    // (priming, no arena, or `!all` below), the scheduler copies the FULL expert table and the op must
    // read that copy - not the previous token's remap.  The consumer only redirects while
    // `remap_n_used > 0`, so zeroing it here turns "hook declined" into "op reads `input_cpy`".
    t.remap_n_used  = 0;
    t.remap_prefill = false;

    // Sizing and priming (see `alloc_all_locked`): with no explicit slot override, the first pass
    // only registers the tables and runs uncached (the scheduler copies the full experts); the
    // second pass sizes every table uniformly and starts filling.
    // Registration (and the priming-time sizing) already ran in `moe_cache_register_host`, which the
    // scheduler calls for every split before the first one computes -- so `t.primed` is set and the arena is
    // normally armed by the time this hook runs.  What is left here is the deferred sizing for a table whose
    // set never completed at registration (a backend without the register hook, or a partial graph), and
    // that keeps the original narrow-band rule.
    if (g_slots_hint <= 0) {
        if (!g_sized) {
            // OPEN 2: size ONLY on a decode-band pass, never mid-prefill.  The arena's capacity is
            // `mapped - boundary`, and the boundary carries the WIDE prefill work layout while that layout
            // is live.  Without this guard the sizing fires on the SECOND prefill UBatch (the first one
            // only primes the tables), i.e. before the drop releases the wide layout, and the cache is
            // permanently under-sized: measured on `-ub 4096 -c 163860` as `work 6.75 GiB + arena 12.31 GiB`
            // where the post-drop boundary gives `work ~1.5 GiB + arena ~17.5 GiB` -- ~5 GiB PER DEVICE left
            // unused, and the reason a 16k request failed at a small headroom.  The drop happens at the
            // prefill -> decode transition, so the first decode-band pass (n_tok <= 8, matching the drop's
            // own condition) always sees the narrow boundary.  With the drop DISABLED the boundary is still
            // wide at that point, which is correct there: the work region really is occupied.
            if (n_tok <= 8) {
                alloc_all_locked();
            }
        }
        if (t.arena == nullptr || t.slots <= 0) {
            return false;   // this table has no arena (fail-soft)
        }
    }

    // OPEN 2: the wholesale-fallback invariant (see `moe_cache_take_over`) must hold for EVERY consumer,
    // not just the fusion guard and the take-over hook.  While any table is stood down (a compute-buffer
    // OPEN 2 slab: the gate is per TABLE, not global.  The movable-boundary slab evicts the tables in the
    // chunks it hands to the work pool, so a PARTIAL cache is the normal state and the survivors must keep
    // serving.  This hook, the take-over hook and `moe_cache_get_table` all require THIS table to have a
    // usable arena (`t.arena`/`t.slots` below), so they still agree per table; the only global decision is
    // the fusion guard (`moe_cache_has_arena()`), which stands the cache-aware fusions down.

    // Alias the scheduler's redirected tensor so the op can find this table from its `src0`.  This
    // must OVERWRITE: the graph allocator reuses the `input_cpy` device pointers, so the same address
    // can serve a different (layer, role) across graphs; `emplace` would keep the first table and the
    // op would read the wrong arena/remap (observed as a residency-dependent divergence after ~100
    // tokens, once the allocator reshuffles).
    if (weight_cpy != nullptr) {
        g_alias_to_id[weight_cpy] = table;
    }
    g_dr_key_to_id[{ (const void *) weight, device }] = table;   // the device remap finds its table by the host master

    if (t.remap_dev == nullptr) {
        const int64_t cap = (int64_t) t.n_experts * 8;
            t.remap_cap = cap;
        } else {
            (void) cudaGetLastError();
            t.remap_dev = nullptr;
        }
    }
    if (t.remap_dev == nullptr || n_used * n_tok > t.remap_cap) {
    if (t.arena == nullptr) {
        g_decline_all++;
        return false;
    }
    // A role that cannot produce a remap can never serve the table, so re-check readiness here too
    // (the sizing-time allocation above normally covers it).

    // `ids` is now a strided view (the scheduler fetched the raw tensor bytes), so index it with
    // the tensor's own strides rather than assuming a contiguous `n_used x n_tok` block.
    const auto id_at = [&](int64_t tok, int64_t j) -> int32_t {
    std::vector<int32_t> & remap = t.remap_host;
    bool all = true;

    std::vector<int32_t> used;
    for (int64_t tok = 0; tok < n_tok; tok++) {
        for (int64_t j = 0; j < n_used; j++) {
            const int32_t e = id_at(tok, j);
            if (e < 0 || e >= t.n_experts) {
                all = false;
                continue;
            }
            used.push_back(e);
        }
    }

    // wip/moe-heatmap-persistence (R2): the DECODE-band host tally.  This eager path is the only one
    // with the true routing on the host, so the tally is free (no extra launch) and exact.  The
    // PREFILL band is deliberately NOT tallied here: it is counted device-side by
    // `moe_cache_heat_observe`, which also covers the staged path that never reaches this hook.
    if (g_heat_on && n_tok <= MOE_EXPERT_CACHE_MAX_TOK && t.n_experts > 0) {
        for (int32_t e : used) {
            if (e >= 0 && e < t.n_experts) {
                    g_heat_dirty = true;
                }
                    g_heat_dirty = true;
                }
            }
        }
    }

    // A cache too small to hold this token's experts cannot guarantee a complete remap; decline
    // DETERMINISTICALLY (this bound is a constant per shape) so a shape never captures the arena and then
    // declines it on a later replay.  With UVA cold reads the overflow is representable (id = slots+e),
    // so a small arena is fine and the decline is not needed.
    //
    // r210: a table whose pinned pool COVERS the tensor has the same property as a pinned master (every
    // expert is a cold source), so it must be exempt from the arena bound for the same reason -- the
    // bound is about REPRESENTABILITY, not about the arena.  Bounding a covering pool by the arena is
    // what made `llama-batched-bench -npl 8` collapse (8 x 8 routed experts against 56 slots: every op
    // declined and the run read the pageable mapping; tg 49.2 against 270.5 pinned, and 362.7 once the
    // arena was merely large enough to dodge the bound).  See `pool_covers_table`.
    if (!table_cold_ok(t) && !pool_covers_table(t) && t.slots < (int) (n_used * n_tok)) {
        g_decline_all++;
        return false;
    }

    // Pass 1: admit every used expert, protecting this token's experts from each other.  A later admission
    // used to be able to evict an earlier one (its freshly-seeded count is the smallest), which is what
    // left an earlier position pointing at a slot a later fill had refilled; the two-pass remap below
    // fixes the value, and the protection makes the success/failure of this hook CONSTANT per table
    // (true whenever `slots >= used.size()`), which is what a CUDA graph replay needs - a decision that
    // flips per token cannot be baked into one captured graph.
        g_decline_all++;
        return false;
    }

    // Pass 2: build the remap from the FINAL map.  Nothing evicts between here and the read.
    //
    for (int64_t tok = 0; tok < n_tok; tok++) {
        for (int64_t j = 0; j < n_used; j++) {
            const int32_t e = id_at(tok, j);
                g_cold_reaches++;
                g_cold_reaches++;
            } else {
                all = false;   // evicted and not re-admitted, or slots == 0: fall back
            }
        }
    }
    if (!all) {
        g_decline_all++;
        return false;
    }
    // Async on the compute stream: the op reads the remap on that stream, and a synchronous copy on
    // the legacy stream is NOT ordered with the (non-blocking) compute stream, so the next graph's
    // hook could overwrite the remap before this graph's op reads it (observed as stale remaps under
    // eviction pressure).  The source is a persistent table member and the scheduler synchronizes the
    // backend before the next hook, so the async read does not race.
                           cudaMemcpyHostToDevice, (cudaStream_t) stream);
    for (int64_t tok = 0; tok < n_tok; tok++) {
        for (int64_t j = 0; j < n_used; j++) {
    g_takeover++;
    return true;
}

// ---- Sync-free decode device remap (GGML_MOE_DEVREMAP) ------------------------------------------------------------
// The eager path reads the routing back to the host (one synchronize per routed op), runs the residency policy and
// uploads the remap.  Here a kernel maps the device routing through a per-table expert -> slot map (slots + e = cold,
// read in place from the pinned master) and writes the routing into mapped pinned memory; the policy runs on that
// routing at the next call (one call late) and re-uploads the map when residency changed.  The bytes each expert is
// read from are the same (arena slot or the pinned master), so the output does not change.  Pinned masters only
// (`table_cold_ok`), single slice, no identity table.  GGML_MOE_DEVREMAP=0: off (the eager path).
#define MOE_DEVREMAP_MAX_JOBS 4
#define MOE_DEVREMAP_SEQ_MASK 0x1fffffff
#define MOE_DEVREMAP_MISS_BIT 0x20000000
#define MOE_DEVREMAP_BAD_BIT  0x40000000
struct moe_devremap_jobs {
    const int32_t * map[MOE_DEVREMAP_MAX_JOBS];
    int32_t *       remap[MOE_DEVREMAP_MAX_JOBS];
    int32_t *       lag[MOE_DEVREMAP_MAX_JOBS];
    int32_t *       seq[MOE_DEVREMAP_MAX_JOBS];      // the lag completion flag (nullptr: the host uses the event)
    int32_t         seq_val[MOE_DEVREMAP_MAX_JOBS];
    uint8_t         check_miss[MOE_DEVREMAP_MAX_JOBS]; // non-zero on sub-mirror tables: encode miss/bad bits into seq flag
};

static __global__ void moe_cache_remap_kernel(const int32_t * __restrict__ ids, int64_t ids_s1, int n_used, int n_tok,
                                              int n_experts, const moe_devremap_jobs jobs) {
    __shared__ int s_flags;
    const bool chk = jobs.check_miss[blockIdx.y] != 0;
    if (chk && threadIdx.x == 0) {
        s_flags = 0;
    }
    if (chk) {
        __syncthreads();
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_used * n_tok) {
        const int32_t raw_e = ids[(int64_t) (i / n_used) * ids_s1 + i % n_used];
        if (raw_e >= 0 && raw_e < n_experts) {
            const int32_t slot = jobs.map[blockIdx.y][raw_e];
            if (chk && slot < 0) {
                atomicOr(&s_flags, MOE_DEVREMAP_MISS_BIT);
            }
            jobs.remap[blockIdx.y][i] = slot;
            jobs.lag[blockIdx.y][i]   = raw_e;
        } else {
            // Router id negative (e.g. skipped multi-GPU arm) or out of range:
            // on sub-mirror, flag BAD_BIT so the eager host path handles it safely.
            if (chk) {
                atomicOr(&s_flags, MOE_DEVREMAP_BAD_BIT);
            }
            jobs.remap[blockIdx.y][i] = jobs.map[blockIdx.y][0];
            jobs.lag[blockIdx.y][i]   = 0;
        }
    }
    // single-block jobs only (the host sets seq only then): every lag write of the job is in this block
    if (jobs.seq[blockIdx.y] != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            const int32_t val = jobs.seq_val[blockIdx.y] | (chk ? s_flags : 0);
            __threadfence_system();
#if defined(GGML_USE_HIP)
            __hip_atomic_store(jobs.seq[blockIdx.y], val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            atomicExch(jobs.seq[blockIdx.y], val);
#endif
        }
    }
}

static bool g_devremap = [] {
    const char * e = getenv("GGML_MOE_DEVREMAP");
    return e == nullptr || atoi(e) != 0;
}();
static bool g_devremap_batch = [] {
    const char * e = getenv("GGML_MOE_DEVREMAP_BATCH");
    return e == nullptr || atoi(e) != 0;
}();
// Sub-mirror hit fast path (GGML_MOE_DEVREMAP_SUBMIRROR): 1 (default) enables GPU remap with miss sentinel
// and inline miss repair on sub-mirror tables; 0 restores exact r574 eager behavior.
static bool g_devremap_submirror = [] {
    const char * e = getenv("GGML_MOE_DEVREMAP_SUBMIRROR");
    return e == nullptr || atoi(e) != 0;
}();
static int64_t g_devremap_calls = 0;
static int64_t g_devremap_offers = 0;   // hosted-expert inputs offered to the remap, and how many it declined
static int64_t g_devremap_declined = 0;
static int64_t g_devremap_submirror_hits = 0;
static int64_t g_devremap_submirror_repairs = 0;
static int64_t g_devremap_submirror_fallbacks = 0;
static int64_t g_devremap_submirror_timeouts = 0;

struct devremap_batch_t {
    const void *     ids    = nullptr;
    int64_t          s1     = 0;
    int64_t          n_used = 0;
    int64_t          n_tok  = 0;
    std::vector<int> pending;   // table ids already served (hit) by this layer's first call
    std::vector<int> repair;    // sub-mirror sibling ids with miss ready for inline repair from dr_lag_host
    std::vector<int> missed;    // sub-mirror sibling ids needing full eager fallback (bad id / timeout)
};
static std::map<int, devremap_batch_t> g_dr_batch;

static void devremap_batch_clear_locked() {
    g_dr_batch.clear();
}

static inline void devremap_cpu_pause() {
#if defined(_WIN32)
    YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#else
    std::this_thread::yield();
#endif
}

static inline void devremap_stream_flush(cudaStream_t s) {
#if defined(GGML_USE_HIP)
    const hipError_t qerr = hipStreamQuery(s);
    if (qerr != hipSuccess && qerr != hipErrorNotReady) {
        (void) hipGetLastError();
    }
#else
    const cudaError_t qerr = cudaStreamQuery(s);
    if (qerr != cudaSuccess && qerr != cudaErrorNotReady) {
        (void) cudaGetLastError();
    }
#endif
}

static inline int32_t devremap_next_seq(table_t & t) {
    int32_t next = (t.dr_lag_seq & MOE_DEVREMAP_SEQ_MASK) + 1;
    if (next <= 0 || next > MOE_DEVREMAP_SEQ_MASK) {
        next = 1;
    }
    t.dr_lag_seq = next;
    return next;
}


static bool devremap_alloc_locked(table_t & t) {
    device_guard dg(t.device);
    t.dr_device = t.device;
    t.dr_cap    = t.remap_cap;
    if (cudaMalloc((void **) &t.dr_map_dev, mb) != cudaSuccess ||
        cudaHostAlloc((void **) &t.dr_map_host, mb, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void **) &t.dr_lag_host, lb, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void **) &t.dr_lag_dev, t.dr_lag_host, 0) != cudaSuccess ||
        cudaEventCreateWithFlags(&t.dr_map_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&t.dr_lag_ev, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        devremap_free_locked(t);
        t.dr_failed = true;
        GGML_LOG_WARN("%s: device remap buffers failed for layer=%d role=%s: the eager path serves it\n",
                      __func__, t.layer, t.role.c_str());
        return false;
    }
    t.dr_map_ok  = false;
    t.dr_pool_ptr = nullptr;
    t.dr_pool_gen = 0;
    t.dr_lag_n   = 0;
    t.dr_lag_nused = 0;
    t.dr_lag_host[t.dr_cap] = 0;
    t.dr_lag_seq  = 0;
    t.dr_lag_flag = false;
    t.dr_last_ids    = nullptr;
    t.dr_last_stream = nullptr;
    return true;
}

// The remap's COLD SOURCE for a table: a pinned master (`table_cold_ok`, cold id = `slots + e`) or a host
// pool that covers the tensor (cold id = `slots + pool slot`).  Both give every expert a valid cold id, which
// is what a device-side map needs: it is built once per residency change and then read blindly by the kernel.
static bool devremap_cold_ok_locked(const table_t & t) {
    return table_cold_ok(t) || t.dr_pool_ok;
}

// A PARTIAL cold-capable table (`table_cold_ok` or a covering host pool, but not every expert resident in
// the arena) cannot use the async mirror map: that map encodes every non-resident expert as a cold id one
// call BEFORE the residency policy sees the current routing, so an admission-rejected miss is read in place
// from the host over PCIe inside the MoE kernel -- and in a multi-token verify batch every token warp reads
// the same host expert.  Route it through the sub-mirror miss/repair path instead: the miss sentinel is
// detected on the CURRENT routing and the repair runs before the GEMM, so the cold read happens at most once
// for the first touch and an admitted expert is in its arena slot before the op that needs it (issue #653;
// extended from pinned masters to covering host pools -- `-lme mirror`/`auto` is the default pool-backed
// host tier and the async map cost the routed up kernel ~1.9x on the NemoChonk MXFP4 verify width).
static bool devremap_partial_repair_locked(const table_t & t) {
    if (table_cold_ok(t)) {
        return t.slots < t.n_experts;   // pinned partial master (issue #653), unchanged
    }
    static const bool pool_repair = [] {
        const char * e = getenv("MOE_HOST_POOL_PARTIAL_REPAIR");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return pool_repair && devremap_cold_ok_locked(t) && t.slots < t.n_experts;
}

static bool devremap_submirror_job_locked(const table_t & t) {
    return !devremap_cold_ok_locked(t) || devremap_partial_repair_locked(t);
}

// Sub-mirror hit fast path: when neither a pinned master nor a covering host pool exists (or the table is
// PARTIAL, see above), still allow single-block GPU remap (<= 256 routed pairs) using L1 (+ L2 pool slots
// when geometry matches) and a -1 miss sentinel.  On miss the host repairs from the current routing before
// any GEMM executes, or falls back to the eager path on a bad id / timeout.
static bool devremap_submirror_ok_locked(const table_t & t, int64_t n_used, int64_t n_tok) {
    return g_devremap_submirror && devremap_submirror_job_locked(t) &&
           n_used * n_tok <= 256 && t.slots >= (int) (n_used * n_tok);
}

// Constant for a table and shape once the cache is sized (a graph replay needs a constant take-over decision).
static bool devremap_ok_locked(const table_t & t, int64_t n_used, int64_t n_tok, int device) {
    return g_sized && !t.dr_failed && !t.fill_failed &&
           ((devremap_cold_ok_locked(t) && !devremap_partial_repair_locked(t)) ||
            devremap_submirror_ok_locked(t, n_used, n_tok)) &&
           t.n_slices == 0 && !t.identity &&
           !t.need_full &&   // issue #471: the map it builds encodes cold ids this table's type cannot resolve
           t.arena != nullptr && t.slots > 0 && t.device == device && t.n_experts > 0 &&
           n_used < t.n_experts && t.remap_dev != nullptr && n_used * n_tok <= t.remap_cap &&
           (t.dr_device < 0 || (t.dr_device == device && t.dr_cap == t.remap_cap));
}

// The one-call-late policy and the map upload for one table.  False: decline (the eager path serves the input).
static bool devremap_prep_locked(table_t & t, void * stream) {
    if (t.dr_device < 0 && !devremap_alloc_locked(t)) {
        return false;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    // 1. The residency policy on the previous call's routing (never block: not back yet = skip this call's policy).
    if (t.dr_lag_n > 0) {
        const bool lag_ready = t.dr_lag_flag
            ? (__atomic_load_n(&t.dr_lag_host[t.dr_cap], __ATOMIC_ACQUIRE) & MOE_DEVREMAP_SEQ_MASK) == t.dr_lag_seq
            : cudaEventQuery(t.dr_lag_ev) == cudaSuccess;
        if (!lag_ready) {
            (void) cudaGetLastError();
            t.dr_lag_n = 0;
    if (t.dr_lag_n > 0) {
        const int n = (int) t.dr_lag_n;
        t.dr_lag_n = 0;
            for (int i = 0; i < n; i++) {
                const int32_t e = t.dr_lag_host[i];
                if (e >= 0 && e < t.n_experts) {
            bool cold = false;
            return false;
        }
        // W3-2 telemetry: the lag routing is token-major (`lag_nused` ids per token); count it only after the
        // table survived the policy check above.
        if (cudaEventQuery(t.dr_map_ev) != cudaSuccess) {   // the previous upload still reads the staging: decline
            (void) cudaGetLastError();
            return false;
        }
                            cudaMemcpyHostToDevice, s) != cudaSuccess) {
            (void) cudaGetLastError();
            t.dr_map_ok = false;
            return false;
        }
        (void) cudaEventRecord(t.dr_map_ev, s);
    return true;
}

bool moe_cache_remap_dev(const ggml_tensor * weight, const ggml_tensor * weight_cpy, const ggml_tensor * ids,
                         void * stream, int device, bool check_only) {
    if (!g_enabled || !g_devremap || weight == nullptr || weight_cpy == nullptr || ids == nullptr ||
        ids->data == nullptr || stream == nullptr || ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    if (n_used <= 0 || n_tok <= 0 || n_tok > MOE_EXPERT_CACHE_MAX_TOK ||
        ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0) {
        return false;
    }
    const auto it = g_dr_key_to_id.find({ (const void *) weight, device });
    const int id = it->second;
    table_t & t = g_tables[id];
    const bool ok = devremap_ok_locked(t, n_used, n_tok, device);
    if (check_only) {
        g_devremap_offers++;
        if (!ok) {
            g_devremap_declined++;
        }
        return ok;
    }
    g_write_seq++;
    const auto decline = [&]() {
        return false;
    };
    const int64_t n  = n_used * n_tok;
    const int64_t s1 = (int64_t) (ids->nb[1] / sizeof(int32_t));
    const auto publish = [&]() {
        g_alias_to_id[weight_cpy] = id;
        g_takeover++;
        g_devremap_calls++;
        return true;
    };
    // A sibling of this layer's first call with the same routing: its remap was already written in that launch.
    devremap_batch_t & b = g_dr_batch[device];
    if (served) {
        b.pending.erase(pit);
    } else {
        b.pending.clear();
    if (!ok) {
        return decline();
    }
    if (served) {
        return publish();
    }
    device_guard       dg(t.device);
    const cudaStream_t s = (cudaStream_t) stream;
    if (!devremap_prep_locked(t, stream)) {
        return decline();
    }
    moe_devremap_jobs jobs = {};
    int               job_id[MOE_DEVREMAP_MAX_JOBS];
    int               n_jobs = 0;
    const auto add_job = [&](table_t & u, int uid) {
        jobs.map[n_jobs]   = u.dr_map_dev;
        jobs.remap[n_jobs] = u.remap_dev;
        jobs.lag[n_jobs]   = u.dr_lag_dev;
        job_id[n_jobs++]   = uid;
    };
    add_job(t, id);
    // The layer's other tables on this device read the same routing (gate / up / down): serve them in this launch.
    if (g_devremap_batch && t.layer >= 0) {
            table_t & u = g_tables[k];
            if (k == id || u.layer != t.layer || u.device != device || u.n_experts != t.n_experts ||
                !devremap_ok_locked(u, n_used, n_tok, device)) {
                continue;
            }
            if (!devremap_prep_locked(u, stream)) {
                u.remap_n_used  = 0;
                u.remap_prefill = false;
                u.dr_lag_n      = 0;
                u.dr_lag_nused  = 0;
                continue;   // its own call retries
            }
            add_job(u, k);
        }
    }
    // Routing -> slot ids; the kernel also writes the routing into the mapped pinned lag buffer for the next call's
    // policy, with a completion flag (one block per job) or, for wider batches, an event per table.
    const bool use_flag = n <= 256;
    for (int j = 0; j < n_jobs; j++) {
        table_t & u = g_tables[job_id[j]];
    moe_cache_remap_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_jobs), 256, 0, s>>>(
            (const int32_t *) ids->data, s1, (int) n_used, (int) n_tok, t.n_experts, jobs);
    if (cudaGetLastError() != cudaSuccess) {
        return decline();
    }
        for (int j = 0; j < n_jobs; j++) {
    b.ids    = ids->data;
    b.s1     = s1;
    b.n_used = n_used;
    b.n_tok  = n_tok;
bool moe_cache_get_cold(const void * arena, void ** cold_base, int64_t * n_res,
    if (!g_enabled || !g_cold_uva || arena == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    for (table_t & t : g_tables) {
        if (t.arena == arena && t.slots > 0 && t.host_dev == nullptr) {
            // MOE_HOST_POOL_COLD: a pool-backed table's cold region is the pinned pool, indexed by pool slot.
            // `pool_cold_geometry_ok` is the SAME predicate the host-side decision uses, and the slice offset
            // is folded in exactly as the master path does below.
            host_pool_t * p = table_pool_locked(t);
            if (pool_cold_geometry_ok(t, p)) {
                *cold_base = (char *) p->base_dev + t.src_off;
                *n_res     = t.slots;
                if (cold_channel_bytes) {
                    *cold_channel_bytes = p->host_bytes;
                }
                if (cold_row_bytes) {
                    *cold_row_bytes = t.host_pitch;
                }
                return true;
            }
        }
        if (t.arena != arena || t.slots <= 0 || t.host_dev == nullptr || !t.cold_safe || t.n_slices > 0) {
            continue;
        }
        // Fold in this device's slice offset so the kernel never needs to know the tensor-split
        // geometry: a cold expert `e` is at `*cold_base + e * *cold_channel_bytes`.
        *cold_base = (char *) t.host_dev + t.src_off;
        // The resident region is `t.slots`, so the cold encoding starts above it.
        *n_res     = t.slots;
        if (cold_channel_bytes) {
            *cold_channel_bytes = t.host_bytes;
        }
        if (cold_row_bytes) {
            *cold_row_bytes = t.host_pitch;   // 0 => the device slice's own row stride
        }
        return true;
    }
    return false;
}



// r258 (TODO #133): is an identity (fully resident) table served in place ABOVE the decode/verify band too?
// Default ON -- it is the fix for the per-ubatch prefill re-copy (measured 1489.6 -> 4033.9 t/s prefill on
// 3 x RDNA4, 35B-A3B Q8_0 `-ncmoe 48 -ub 2048 -sm tensor`, and 3588.8 -> 4072.4 on the pool mirror).  The
// kill switch exists for A/B (`gate-prefill-logits.sh --ab "MOE_EXPERT_PREFILL_IN_PLACE=0"`) and bisection
// only; the two arms read the same bytes, so a logit difference between them is a bug.
bool moe_cache_prefill_in_place_enabled() {
    static const bool on = [] {
        const char * e = getenv("MOE_EXPERT_PREFILL_IN_PLACE");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool moe_cache_prefill_in_place() {
    return moe_cache_prefill_in_place_enabled();
}

// The one width decision: above the band, a prefill may only be served in place when the feature is on.
static bool moe_cache_width_serves_in_place(int64_t n_tok) {
    return n_tok <= MOE_EXPERT_CACHE_MAX_TOK || moe_cache_prefill_in_place();
}

// TODO #388: IN-PLACE consume of a staged table (see the header).  The transport lands this device's whole
// table slice in a ring slot and asks whether the consuming op can read THAT instead of the arena.
//
// Why this is a cache-side feature and not a Meta-side pointer swap: the consumer of a host-offloaded expert
// table does not read it through `simple_tensor->data` -- it asks `moe_cache_get_table` what to read, and that
// answers with the arena (or a remap).  Pointing the tensor at the slot alone leaves whatever the cache would
// have answered in place.  Registered here, the slot IS the answer: it holds every expert at its own index,
// which is exactly the identity geometry the cache already serves at any width -- so no remap is published and
// the raw routing ids index it directly.  The view is keyed on the TENSOR POINTER the transport repoints as
// well, so the consumer's lookup cannot depend on resolving the table a second time.
    if (!g_enabled || weight_cpy == nullptr) {
        return false;
    }
    int id = alias_find_checked(weight_cpy, device, op != nullptr ? name_layer(op) : -1);
    // P7b: a consumer the scheduler left uncopied reads the HOST MASTER, which is the table's registration key --
    // resolve it exactly (the same key moe_cache_nosplit_ok answered from), whatever the op's own name says.
    if (id < 0 && op != nullptr && weight_cpy->buffer != nullptr) {
        const int layer = name_layer(op);
        const auto sit = g_sem_to_id.find(std::make_tuple(layer, sem_role(weight_cpy), device));
        if (sit != g_sem_to_id.end()) {
            id = sit->second;
            // Cache the descriptor pointer as an alias once resolved, so the per-op dispatch does not repeat the
            // semantic lookup (and its std::string build) on every token.  `alias_find_checked` still validates
            // device/layer/role if the address is ever reused across graphs.
    if (id < 0) {
        return false;
    }
    // OPEN 2: per-table, like the other consumers.  Every branch below requires THIS table's arena and
    // slots, and the caller re-checks the remap shape, so a partially-evicted cache still serves its
    // residents.
    table_t & t = g_tables[id];
    if (t.fill_failed) {
        return false;   // issue #274: never hand out the arena of a table whose fills have failed
    }
    // issue #471: a table whose type the routed-expert MMVQ kernel does not serve can only be read from a
    // byte-for-byte mirror of itself (the identity branch below).  Anything else -- a slot remap, a cold id, a
    // prefill landing remap -- would be indexed by a kernel that does not know the id space.
    if (t.need_full && !(t.identity && t.arena != nullptr && t.slots >= t.n_experts)) {
        return false;
    }
    // Identity fast path: slot == expert, the whole table is resident, so the arena is indexed by the
    // raw routing ids and no remap (and no per-token host routing readback) is needed.  AT ANY WIDTH
    // (r258, TODO #133): the arena is byte-for-byte the table (`slot e` holds expert `e` at the same
    // strides), so a prefill op can read it in place exactly like a decode op; the old band restriction
    // here is what made the prefill re-copy the whole table out of VRAM into the split input.  The
    // redirect only moves the base pointer, so every kernel family (MMVQ, MMVF, MMB, MMQ) stays valid and
    // the arithmetic is unchanged -- `gate-prefill-logits.sh` reads KLD 0.000000 across the switch.
    if (t.identity && t.arena != nullptr && t.slots >= t.n_experts &&
        moe_cache_width_serves_in_place(op != nullptr ? op->ne[2] : 0)) {
        if (arena)        *arena        = t.arena;
        if (n_slots)      *n_slots      = t.slots;
        if (expert_bytes) *expert_bytes = t.expert_bytes;
        if (remap_dev)    *remap_dev    = nullptr;
        if (n_used)       *n_used       = 0;
        if (n_tok)        *n_tok        = 0;
        return true;
    }
    // The slot-remapped (eager) path was DECODE/VERIFY BAND ONLY.  It still is, except when THIS table's
    // remap was published for a PREFILL-width routing by `pf_in_place_locked` (TODO #317): then the remap IS a
    // prefill routing, `remap_n_used`/`remap_n_tok` match the op's shape (the caller re-checks it), and the
    // slots it names are the ones that routing was admitted into.  Every other prefill op is refused here: a
    // remap published by the decode band (or left stale) must never serve a wide op by accident.
    if (op != nullptr && op->ne[2] > MOE_EXPERT_CACHE_MAX_TOK &&
        !(t.remap_prefill && moe_cache_prefill_in_place_enabled())) {
        return false;
    }
    // P7b: the consumer reads the HOST MASTER itself (the scheduler left it out of the split), so no hook ran for it
    // in this pass and any remap the table holds was published for some other pass.  Only the identity branch above
    // may serve it; decline, and the caller stages a copy.
    if (t.arena == nullptr || t.slots <= 0 || t.remap_dev == nullptr || t.remap_n_used <= 0) {
        return false;
    }
    if (arena)        *arena        = t.arena;
    if (n_slots)      *n_slots      = t.slots;
    if (expert_bytes) *expert_bytes = t.expert_bytes;
    if (remap_dev)    *remap_dev    = t.remap_dev;
    if (n_used)       *n_used       = t.remap_n_used;
    if (n_tok)        *n_tok        = t.remap_n_tok;
    return true;
}

size_t moe_cache_repair_copy(const ggml_tensor * weight_cpy, int device, void * stream) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (id < 0) {
        return 0;
    }
    table_t & t = g_tables[id];
    // `moe_cache_pass_end` clears every promise at the end of the pass that made it, so a promise still standing
    // here was made by THIS pass: the copy this op reads really was skipped (issue #327's stale-promise repair is
    // no longer reachable by construction).
    if (t.taken_cpy != (const void *) weight_cpy) {
        return 0;   // no promise outstanding for this buffer: the scheduler filled it itself
    }
    g_takeover_broken++;
    if (t.host == nullptr || t.expert_bytes == 0 || t.n_experts <= 0) {
        return 0;
    }
    if (stride != t.expert_bytes ||
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("%s: cannot repair layer=%d role=%s (copy stride %zu vs expert_bytes %zu, %zu bytes);\n"
                          "the scheduler's copy was skipped and the table is no longer servable -- this pass reads "
                          "stale expert bytes\n",
                          __func__, t.layer, t.role.c_str(), stride, t.expert_bytes, ggml_nbytes(weight_cpy));
        }
        return 0;
    }
    for (int e = 0; e < t.n_experts; e++) {
            done += stride;
        }
    }
        g_takeover_repaired++;
        GGML_LOG_WARN("%s: layer=%d role=%s was taken over, then its arena went to the slab before the op ran;\n"
                      "re-filled the skipped copy from the host master (%.1f MiB). This pass would otherwise have "
                      "read a stale expert table (TODO #335/#336)\n",
                      __func__, t.layer, t.role.c_str(), (double) done / (1024 * 1024));
    return done;
}

moe_cache_serve_status moe_cache_fusion_serve(const ggml_tensor * op, const ggml_tensor * src0,
                                             const ggml_tensor * gate, const ggml_tensor * ids,
                                             int device, void * stream,
                                             ggml_tensor * src0_cpy, ggml_tensor * ids_cpy, ggml_tensor * gate_cpy,
        return MOE_CACHE_SERVE_NONE;
    }
    // Probe each lane without consuming its `taken_cpy` promise: if lanes disagree (MIXED), the fusion
    // stands down to the per-op chain and the served lane must keep its promise until its op commits.
    const auto lane_serves = [&](const ggml_tensor * w) -> bool {
        void *    a  = nullptr;
        void *    rm = nullptr;
        int64_t   ns = 0, nu = 0, nt = 0;
            return false;
        }
        // The same routing-shape check the per-op consumer applies before it reads a remap.
        return moe_glu_shape_ok(rm != nullptr, nu, nt, ids->ne[0], ids->ne[1]);
    };
    // A gate-less caller has ONE lane -- the decode down fold, the single-lane routed bias/scale folds and the
    // RDNA3_5 swiglu->down fold all pass `gate == nullptr` -- so `gate_ok` must follow `up_ok` there.  Read as
    // `gate == nullptr || lane_serves(gate)` it was vacuously true, which made a STAGED single-lane caller look
    // one-lane-served and answer MIXED: every gate-less fusion stood itself down for as long as its table was
    // staged, i.e. its kernel set was a function of residency (issue #332, the same impurity TODO #327 removes).
    const bool up_ok   = lane_serves(src0);
    const bool gate_ok = gate == nullptr ? up_ok : lane_serves(gate);
    const moe_glu_serve_action action = moe_glu_serve_classify(gate != nullptr, up_ok, gate_ok);
    if (action == MOE_GLU_SERVE_STAGED) {
        // STAGED: the fused launch reads the scheduler's copies.  A take-over promise can still be outstanding
        // for a lane whose arena the slab took between the hook and this query (TODO #335/#336), and a fused
        // launch never passes the per-op dispatch that repairs it -- so re-fill each staged lane HERE, once, and
        // no call site has to remember (the gate+up pair, the MMB/MMQ triples and the down/swiglu folds all get
        // it from this one place).  No promise outstanding for the lane -> no work, no log.
        moe_cache_repair_copy(src0, device, stream);
        if (gate != nullptr) {
            moe_cache_repair_copy(gate, device, stream);
        }
        return MOE_CACHE_SERVE_NONE;   // staged: the scheduler's copies are what every fused lane reads
    }
    if (action == MOE_GLU_SERVE_MIXED) {
        return MOE_CACHE_SERVE_MIXED;  // one lane in the arena and one on a copy the scheduler may not have filled
    }
    // Both lanes are served: build the shallow arena/remap copies.  The redirect re-resolves under the
    // lock, so a table that flips unserveable in between lands as MIXED (the caller stands down).
    if (!moe_cache_redirect_fused(op, src0, gate, ids, device, stream, src0_cpy, ids_cpy, gate_cpy, gate_ids_cpy)) {
        return MOE_CACHE_SERVE_MIXED;
    }
    return MOE_CACHE_SERVE_IN_PLACE;
}

moe_cache_serve_status moe_cache_fusion_launched(moe_cache_serve_status status, int kind) {
    if (status == MOE_CACHE_SERVE_MIXED) {
        // The same kinds select the same census in both bands, so a mixed prefill and a mixed decode are
        // counted where a reader looks for them.
        if (kind >= 4) {
            g_dec_fuse_mixed++;
        } else {
            g_pf_fuse_mixed++;
        }
    } else if (kind >= 0 && kind < 4) {
        g_pf_fuse[kind][status == MOE_CACHE_SERVE_IN_PLACE ? 1 : 0]++;
    } else if (kind >= 4 && kind < 6) {
        g_dec_fuse[kind - 4][status == MOE_CACHE_SERVE_IN_PLACE ? 1 : 0]++;
    }
    return status;
}

static int moe_cache_table_resolve_locked(const ggml_tensor * op, const ggml_tensor * weight, int device) {
    if (weight == nullptr) {
        return -1;
    }
    int id = alias_find_checked(weight, device, op != nullptr ? name_layer(op) : -1);
    if (id < 0 && op != nullptr && weight->buffer != nullptr) {
        const int layer = name_layer(op);
        const auto sit = g_sem_to_id.find(std::make_tuple(layer, sem_role(weight), device));
        if (sit != g_sem_to_id.end()) {
            id = sit->second;
        return -1;
    }
    return id;
}

static bool moe_cache_nonid_glu_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE_NONID_GLU");
        return moe_glu_nonid_env_on(e);
    }();
    return on;
}

// Per-table identity query.  Mirrors `moe_cache_take_over`'s identity decision for THIS table, with
// no side effects.  P7b and graph-capture guards require identity because an uncopied host master can
// only be served by the identity arena.
bool moe_cache_table_serves(const ggml_tensor * op, const ggml_tensor * weight, int device) {
    if (!g_enabled || weight == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    const int id = moe_cache_table_resolve_locked(op, weight, device);
    if (id < 0) {
        return false;
    }
    const table_t & t = g_tables[id];
bool moe_cache_table_fusion_serves(const ggml_tensor * op, const ggml_tensor * weight, int device) {
    if (!g_enabled || weight == nullptr) {
        return false;
    }
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    const int id = moe_cache_table_resolve_locked(op, weight, device);
    if (id < 0) {
        return false;
    }
    const table_t & t = g_tables[id];
    moe_glu_table_view v;
    v.fill_failed     = t.fill_failed;
    v.need_full       = t.need_full;
    v.identity        = t.identity;
    v.has_arena       = t.arena != nullptr;
    v.has_remap       = t.remap_dev != nullptr;
    v.raw_host_master = !g_gtt_arena && weight->data != nullptr && weight->data == t.host;
    v.slots           = t.slots;
    v.n_experts       = t.n_experts;
    v.remap_n_used    = t.remap_n_used;
    v.remap_n_tok     = t.remap_n_tok;
    if (moe_glu_identity_serves(v)) {
        return true;
    }
    // moe_cache_max_tok_dev(device) is the per-device form of the decode band macro
    // MOE_EXPERT_CACHE_MAX_TOK (moe_cache_max_tok(), current device).  They agree whenever the
    // caller's device is current; using the explicit device here fails safe (stand-down) if a
    // graph is planned while another device is current, rather than admitting a wider band.
    if (op == nullptr || op->op != GGML_OP_MUL_MAT_ID || op->src[2] == nullptr ||
        op->ne[2] > moe_cache_max_tok_dev(device)) {
        return false;
    }
    const ggml_tensor * ids = op->src[2];
    return moe_glu_table_fusable(v, ids->ne[0], ids->ne[1], moe_cache_nonid_glu_enabled());
}

// Caller holds `g_mutex`.  The single identity decision shared by `moe_cache_take_over` (which acts on it)
// and `moe_cache_serves_in_place` (which only reports it), so the scheduler's pre-staging query and its
// take-over can never disagree -- a disagreement would either stage a slot nothing reads or read an arena
// nobody filled.  Keyed on `(host master, device)` exactly like the take-over.
bool moe_cache_identity_locked(const ggml_tensor * weight, int device, int * out_id) {
    const auto it = g_key_to_id.find({ (const void *) weight, device });
    if (it == g_key_to_id.end()) {
    const int id = it->second;
        return false;
    }
    const table_t & t = g_tables[id];
    if (out_id != nullptr) {
        *out_id = id;
    }
    return t.identity && t.arena != nullptr && t.slots >= t.n_experts;
}

bool moe_cache_serves_in_place(const ggml_tensor * weight, int64_t n_tok, int device) {
    if (!g_enabled || weight == nullptr || weight->ne[2] < 1) {
        return false;
    }
    if (!moe_cache_width_serves_in_place(n_tok)) {
        return false;   // the kill switch: above the band, stage as before
    }
    if (name_layer(weight) < 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    return moe_cache_identity_locked(weight, device, nullptr);
}

bool moe_cache_take_over(const ggml_tensor * weight, const ggml_tensor * weight_cpy,
                         int64_t n_tok, int device) {
    g_write_seq++;
    if (!g_enabled || weight == nullptr || weight_cpy == nullptr || weight->ne[2] < 1) {
        return false;
    }
    if (!moe_cache_width_serves_in_place(n_tok)) {
        return false;   // the kill switch: above the band, the scheduler's staged copy serves the op
    }
    if (name_layer(weight) < 0) {
        return false;
    }
    // A partially-failed cache MUST fall back wholesale, exactly as the fusion guard assumes.  The guard
    // stands the cache-aware fusions down as soon as any table is unserveable (`!moe_cache_has_arena()`),
    // and the scheduler hook must agree: if it still took the input over, the scheduler would skip
    // populating `input_cpy` and the fallback per-op path would read a tensor that was never filled --
    // after an arena release its stale `data` can even point into the freed arena (measured: a GPU VM
    // fault in `mul_mat_vec_q_moe` on an address inside a just-freed table arena).
    //
    // OPEN 2 slab: gate per TABLE.  The `identity` check below already requires THIS table's arena
    // and slots, so this hook, the update hook and `moe_cache_get_table` agree per table; only the fusion
    // guard is global (`moe_cache_has_arena()`), so a partial cache loses the fusions but keeps serving.
    int id = -1;
    void * fault_arena = nullptr;
        std::lock_guard<std::mutex> lock(g_mutex);
        if (!moe_cache_identity_locked(weight, device, &id)) {
            return false;
        }
        // Overwrite: the graph allocator reuses these device pointers across graphs (see
        // `moe_cache_update_host`), so the alias must track the current tensor.
        g_alias_to_id[weight_cpy] = id;
        table_t & t = g_tables[id];
        moe_cache_evict_slab_range(device, fault_arena, (char *) fault_arena + fault_bytes);
    return true;
}









bool moe_cache_redirect_fused(const ggml_tensor * op, const ggml_tensor * src0, const ggml_tensor * gate,
                              const ggml_tensor * ids, int device, void * stream,
                              ggml_tensor * src0_cpy, ggml_tensor * ids_cpy, ggml_tensor * gate_cpy,
                              ggml_tensor * gate_ids_cpy) {
    if (!g_enabled || ids == nullptr || src0 == nullptr) {
        return false;
    }
    void *    arena = nullptr;
    void *    remap = nullptr;
    int64_t   ns = 0, nu = 0, nt = 0;
        return false;
    }
    // Resolve the gate lane first so a shape mismatch is caught before either lane is redirected.
    void *    gate_arena = nullptr;
    void *    gr         = nullptr;
    bool      gate_ok    = false;
    int64_t   gnu = 0, gnt = 0;
    if (gate != nullptr) {
        void *  ga = nullptr;
        int64_t gs = 0;
        if (!gate_ok) {
            return false;   // never leave one lane redirected and the other reading a stale copy
        }
        gate_arena = ga;
    }
    const bool up_has_remap   = remap != nullptr;
    const bool gate_has_remap = gate_ok && gr != nullptr;
    if (!moe_glu_redirect_ok(up_has_remap, gate_has_remap, gate != nullptr, gate_ids_cpy != nullptr,
                             nu, nt, gnu, gnt, ids->ne[0], ids->ne[1])) {
        return false;
    }
    // Both lanes committed to IN_PLACE under the same lock: consume their promises and tally hits now.
    *src0_cpy = *src0;
    src0_cpy->data   = arena;
    src0_cpy->buffer = nullptr;
    *ids_cpy = *ids;
    if (up_has_remap) {
        ids_cpy->data  = remap;
        ids_cpy->nb[0] = sizeof(int32_t);
    if (gate != nullptr) {
        *gate_cpy = *gate;
        gate_cpy->data   = gate_arena;
        gate_cpy->buffer = nullptr;
        if (gate_ids_cpy != nullptr) {
            *gate_ids_cpy = *ids;
            if (gate_has_remap) {
                gate_ids_cpy->data  = gr;
                gate_ids_cpy->nb[0] = sizeof(int32_t);
                gate_ids_cpy->nb[1] = (size_t) ids->ne[0] * sizeof(int32_t);
            }
        }
    }
    return true;
}


void moe_cache_init(int device) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        ensure_env();
        if (!g_init_done) {
            g_init_done = true;
            // r233 (issue #278): a run-time kill switch for the pinned tier.  Setting `g_pinned_off` here is
            // the same latch every pinned consumer already honours, so no new code path decides "closed".
            // Applied even when the cache is disabled, so a later enable cannot outrun it.
            if (pinned_tier_disabled()) {
                g_pinned_off     = true;
                g_pinned_off_why = "MOE_HOST_POOL_PIN=0";
            }
            if (!g_enabled) {
                return;
            }
            g_device = device;
            if (g_report) {
                static bool reg = false;
                if (!reg) {
                    reg = true;
                    atexit(moe_cache_report);
                }
            }
#if defined(GGML_USE_HIP) && defined(_WIN32)
            {
                // r233 (issue #278): name the HIP runtime that is really loaded.  The driver's System32 copy
                // and the ROCm/TheRock runtime behave differently enough on the pinned tier that a report
                // without this line is ambiguous (see `ggml_hip_runtime_module_info`).
                bool from_system   = false;
                int  hip_ver       = 0;
                    char ver[32] = "unknown";
                    if (hip_ver > 0) {
                        snprintf(ver, sizeof(ver), "%d.%d.%d",
                                 hip_ver / 10000000, (hip_ver / 100000) % 100, hip_ver % 100000);
                    }
                    if (from_system) {
                        GGML_LOG_WARN("%s: the loaded HIP runtime is the Windows display driver's copy (%s), "
                                      "not the ROCm/TheRock runtime shipped beside the executable.  On this "
                                      "runtime a pinned host allocation is refused at ~9.3 GiB of adapter "
                                      "shared (aperture) usage even on a 64 GiB box (issues #274/#278), so "
                                      "the host pool is capped and the pinned tier latches off.  The same "
                                      "binary with the TheRock `amdhip64_7.dll` beside it pins 16-40 GiB and "
                                      "runs the same arm clean.  Put the ROCm/TheRock runtime DLLs next to "
                                      "llama-server.exe.  To stay on this runtime and still run the "
                                      "host-expert path, set MOE_HOST_POOL_PIN=0 (pinned tier off; correct, "
#endif
            GGML_LOG_INFO("%s: MoE expert cache enabled on device %d: budget=%s MiB/device, period=%lld steps, %s\n",
                          __func__, device, budget_desc(), (long long) g_period,
                          g_slots_hint > 0 ? "explicit slots/table" : "adaptive uniform slots (deferred sizing)");
        }
    }
static void report_locked() {
    env_log_flush();   // TODO #332: last chance -- an env diagnostic must never be lost
    if (!g_report_snap.have) {
        report_snapshot_locked();   // no teardown yet (`--help`, a crash handler, a server shutdown)
    }
    const int64_t hits      = g_report_snap.hits;
    const int64_t misses    = g_report_snap.misses;
    const int64_t fills     = g_report_snap.fills;
    const int64_t evictions = g_report_snap.evictions;
    const int     n_tables  = g_report_snap.n_tables;
    const int     n_slots   = g_report_snap.n_slots;
    const int64_t arena_b   = g_report_snap.arena_bytes;
    const int64_t * dev_slots  = g_report_snap.dev_slots;
    const int64_t * dev_arena  = g_report_snap.dev_arena;
    const int     * dev_tables = g_report_snap.dev_tables;
    const int64_t total = hits + misses;
    const double h = total > 0 ? (double) hits / (double) total : 0.0;
    if (arena_b > 0) {
        // The incrementally kept residency mirrors must agree with the table set: verify once, at the census.
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
            (void) residency_audit_locked(d);
        }
    }
    GGML_LOG_INFO("%s: MoE expert cache: h=%.4f (%lld/%lld reaches), fills=%lld evictions=%lld, tables=%d, slots=%d, "
                  "resident=%.1f MiB total (budget %s MiB/device)\n",
                  __func__, h, (long long) hits, (long long) total, (long long) fills, (long long) evictions,
                  n_tables, n_slots, (double) arena_b / (1024 * 1024), budget_desc());
    // wip/flash-next-prefill: the field above is the RESIDENT expert bytes (`sum(slots * expert_bytes)`), not the
    // arena's REGION.  `arena_region=` on the slab's stats line IS the region, so the two were compared to each
    // other as if they named the same thing -- and at the wide arm they do not (23 488 MiB region against
    // 21 183 MiB resident on the 89k Flash-Next shape).  `resident=` here, `arena_region=`/`arena_resident=` there.
    // r362 (issue #368): WHICH tables, not just how many.  The eviction and re-arm messages carry counts and
    // bytes, so two runs whose numbers agree on `h`/`evictions` can still hold different LAYERS -- which is
    // exactly the state a residency-dependent report cannot otherwise name.  `MOE_EXPERT_CACHE_TABLES=1`
    // prints the per-layer residency map (slots/n_experts, `I` when a table of the layer is on the identity
    // fast path) and the per-layer stand-down / re-arm tally for this run.  Read it first when comparing two
    // runs of a host-expert shape.
    if (moe_diag_tables() && !g_tables.empty()) {
        std::map<int, std::array<int64_t, 4>> by_layer;   // slots(min), n_experts, tables, identity
        for (const table_t & t : g_tables) {
            if (t.layer < 0 || t.layer >= 512) {
                continue;
            }
            auto & v = by_layer[t.layer];
            v[0] = (v[2] == 0 || t.slots < v[0]) ? t.slots : v[0];
            v[1] = t.n_experts;
            v[2] += 1;
            v[3] += t.identity ? 1 : 0;
        }
        std::string map;
        for (const auto & kv : by_layer) {
            char buf[96];
            snprintf(buf, sizeof(buf), "%sL%d %lld/%lld%s", map.empty() ? "" : " ", kv.first,
                     (long long) kv.second[0], (long long) kv.second[1], kv.second[3] > 0 ? "I" : "");
            map += buf;
        }
        GGML_LOG_INFO("%s: residency by layer (report-only: MOE_EXPERT_CACHE_TABLES=1): %s\n", __func__, map.c_str());
        std::string sd, ra;
        for (int l = 0; l < 512; l++) {
                char buf[32];
                snprintf(buf, sizeof(buf), "%sL%dx%lld", sd.empty() ? "" : " ", l,
                sd += buf;
            }
                char buf[32];
                snprintf(buf, sizeof(buf), "%sL%dx%lld", ra.empty() ? "" : " ", l,
                ra += buf;
            }
        }
        GGML_LOG_INFO("%s: slab-reclaim stand-downs this run: %s | re-arms: %s\n", __func__,
                      sd.empty() ? "none" : sd.c_str(), ra.empty() ? "none" : ra.c_str());
    }
    // TODO #318: the front-loading policy that produced this run, and what it actually deferred. A deferred
    // tier is invisible in the numbers above (the same experts are served, only later), so it needs its own
    // line: `deferred` tables/pools start EMPTY and fill on first miss, `placed` ones were filled at sizing
    // because they cover their tensor.
    if (g_seed_policy != MOE_SEED_EAGER && (g_seed_deferred_tables + g_seed_deferred_pools +
                                            g_seed_placed_tables) > 0) {
        GGML_LOG_INFO("%s: expert seed (MOE_EXPERT_SEED=%s): %lld arena table(s) deferred (subset: seed on "
                      "first miss), %lld placed (covers its tensor: filled at sizing); %lld host pool(s) "
                      "deferred\n", __func__, g_seed_policy == MOE_SEED_LAZY ? "lazy" : "auto",
                      (long long) g_seed_deferred_tables, (long long) g_seed_placed_tables,
                      (long long) g_seed_deferred_pools);
    }
    // wip/apu-expert-gtt P3: the tier's own two acceptance numbers, on their own line so nothing that parses
    // the census above has to change.  `arena releases` MUST be 0 on a steady-state arm (see the counter).
    if (g_gtt_arena) {
        GGML_LOG_INFO("%s: GTT arena tier: %lld table(s) resident, %lld arena release(s) (0 = steady state), "
                      "extent budget %.1f MiB (%d MTP/nextn head layer(s) pinned at full residency, %.1f MiB "
                      "outside that budget); read transport %s (%s, %d switch(es))\n", __func__,
                      (long long) n_tables, (long long) g_arena_releases, (double) g_budget / (1024 * 1024),
                      g_gtt_n_head_layers, (double) g_gtt_head_bytes / (1024 * 1024),
                      pool_transport_name(g_pool_transport),
                      g_pool_tr_mode == 3 ? "auto" : (g_pool_tr_mode < 0 ? "unset" : "pinned"),
                      g_pool_tr_switches);
        // wip/apu-expert-gtt P3c: the DRAFT-side invariant, printed as its own line so a reader (and a gate) can
        // assert on it: the MTP/nextn head is never evicted.  `slots == experts` is the other half -- every expert
        // of every head table resident -- and `evictions=0` is the one the maintainer asked for: the draft
        // weights, embedded or a separate file, are not subject to being evicted.
        GGML_LOG_INFO("%s: MTP/nextn head residency: %d table(s), %lld/%lld (tensor, expert) slots resident, "
                      "%lld eviction(s) (MUST be 0: the draft weights are pinned and never evicted)\n", __func__,
                      g_report_snap.head_tables, (long long) g_report_snap.head_slots,
                      (long long) g_report_snap.head_experts, (long long) g_report_snap.head_evictions);
        if (g_report_snap.head_evictions != 0) {
            GGML_LOG_ERROR("%s: the MTP/nextn head LOST residency: %lld eviction(s) on its pinned tables.  That is "
                           "a defect -- a head table holds one slot per expert, so a miss can never need to evict, "
                           "and no pressure path may stand it down.  Please report the config.\n", __func__,
                           (long long) g_report_snap.head_evictions);
        }
        if (g_report_snap.head_tables > 0 && g_report_snap.head_slots != g_report_snap.head_experts) {
            GGML_LOG_ERROR("%s: the MTP/nextn head is not fully resident: %lld of %lld (tensor, expert) slots.  A "
                           "draft step would then miss -- report this config.\n", __func__,
                           (long long) g_report_snap.head_slots, (long long) g_report_snap.head_experts);
        }
        // TODO #317 (wip/prefill-in-place-arena P1): the IN-PLACE prefill arm's census.  It replaces the P5 span
        // staging on the arena tier, so a mechanism that removes 95 % of a prefill pass's traffic would otherwise
        // be invisible -- the text is identical and no existing counter moves.  The acceptance numbers to read
        // here: `admitted` > 0 on a table with a real miss set, `declined` naming why, `arena D2D 0.0 MiB` (this
        // arm copies nothing out of the arena), and `resident evicted 0` (a prefill pass never evicts a decode
        // resident -- that is the policy, so a non-zero value is a defect rather than a tuning result).
        if (g_pfip_calls > 0 || g_pfip_declined > 0) {
            const double mib = 1.0 / (1024.0 * 1024.0);
            GGML_LOG_INFO("%s: GTT prefill in place: %lld call(s) x %lld table(s), %lld slot admission(s) "
                          "(%lld into a landing slot, %lld reclaiming the coldest NON-routed resident), arena "
                          "D2D 0.0 MiB, read %.1f MiB of %.1f MiB used, remap "
                          "%.1f MiB, finite-head zeroes %lld, declined %lld (%lld for want of room, %lld short "
                          "read, %lld failed), %.0f ms in the hook\n", __func__,
                          (long long) g_pfip_calls, (long long) g_pfip_tables, (long long) g_pfip_admits,
                          (long long) g_pfip_land_reuse, (long long) g_pfip_evicted,
                          (double) g_pfip_read_bytes * mib,
                          (double) g_pfip_used_bytes * mib, (double) g_pfip_remap_bytes * mib,
                          (long long) g_pfip_head_zeroes, (long long) g_pfip_declined,
                          (long long) g_pfip_no_room, (long long) g_pfip_short, (long long) g_pfip_fail,
                          (double) g_pfip_us / 1000.0);
        }
        // wip/apu-expert-gtt P5: the prefill stream's census.  `used` is what the delivery's per-expert copy
        // would have read ("fetch every used expert"); `read` is what this path actually read from storage,
        // `arena` came from the GTT store by D2D, and `fallback` is the part the span reader could not serve.
        // `per pass` is the property the plan asks for: it must FALL after the first pass.
        if (g_pf_calls > 0 || g_pf_declined > 0 || g_pf_fail > 0) {
            const double mib = 1.0 / (1024.0 * 1024.0);
            GGML_LOG_INFO("%s: GTT prefill stream: %lld ubatch(es) x table(s), used %.1f MiB | read %.1f MiB "
                          "(%.1f %% of used) in %lld coalesced span(s) of %.2f MiB | arena D2D %.1f MiB, "
                          "fallback %.1f MiB | declined %lld, failed %lld, ring shortfalls %lld, finite-head "
                          "zeroes %lld, %.0f ms in the hook (%.0f ms reads, %.0f ms ring wait; %s, %d reader(s); ubatch %lld-%lld "
                          "tok, up to %lld used "
                          "expert(s))\n", __func__,
                          (long long) g_pf_calls, (double) g_pf_used_bytes * mib,
                          (double) g_pf_read_bytes * mib,
                          g_pf_used_bytes > 0 ? 100.0 * (double) g_pf_read_bytes / (double) g_pf_used_bytes : 0.0,
                          (long long) g_pf_span_reads,
                          g_pf_span_reads > 0 ? (double) g_pf_span_bytes * mib / (double) g_pf_span_reads : 0.0,
                          (double) g_pf_arena_bytes * mib, (double) g_pf_fallback_bytes * mib,
                          (long long) g_pf_declined, (long long) g_pf_fail, (long long) g_pf_span_fallback,
                          (long long) g_pf_head_zeroes, (double) g_pf_us / 1000.0,
                          (double) g_pf_read_us / 1000.0, (double) g_pf_ring_us / 1000.0,
                          g_pool_dio ? "O_DIRECT" : "buffered pread", g_pf_readers,
                          (long long) g_pf_n_tok_min, (long long) g_pf_n_tok_max, (long long) g_pf_nexp_max);
            if (g_pf_calls > 0) {
                std::string pass;
                char buf[160];
                for (int i = 0; i < PF_PASS_REPORT; i++) {
                    if (g_pf_pass_used[i] == 0) {
                        break;
                    }
                    snprintf(buf, sizeof(buf), "%s%.0f/%.0f", i == 0 ? "" : " ",
                             (double) g_pf_pass_read[i] * mib, (double) g_pf_pass_used[i] * mib);
                    pass += buf;
                }
                std::vector<int64_t> pr = g_report_snap.pf_reads;
                std::sort(pr.begin(), pr.end());
                const int64_t mn = pr.empty() ? 0 : pr.front();
                const int64_t mx = pr.empty() ? 0 : pr.back();
                GGML_LOG_INFO("%s: GTT prefill stream per pass (read/used, MiB): %s | per layer read "
                              "min/median/max = %.0f/%.0f/%.0f MiB over %zu layer(s)\n", __func__, pass.c_str(),
    if (g_devremap_offers > 0 || g_devremap_calls > 0) {
        GGML_LOG_INFO("%s: device remap: %lld tables served, %lld of %lld offers declined\n", __func__,
                      (long long) g_devremap_calls, (long long) g_devremap_declined, (long long) g_devremap_offers);
    }
    if (g_devremap_submirror_hits > 0 || g_devremap_submirror_repairs > 0 || g_devremap_submirror_fallbacks > 0) {
        const int64_t sm_total = g_devremap_submirror_hits + g_devremap_submirror_repairs + g_devremap_submirror_fallbacks;
        GGML_LOG_INFO("%s: device remap sub-mirror: submirror_hits=%lld submirror_repairs=%lld submirror_fallbacks=%lld "
                      "(hit=%.2f%%, sync_free=%.2f%%, timeouts=%lld, enabled=%d)\n", __func__,
                      (long long) g_devremap_submirror_hits, (long long) g_devremap_submirror_repairs,
                      (long long) g_devremap_submirror_fallbacks,
                      sm_total > 0 ? 100.0 * (double) g_devremap_submirror_hits / (double) sm_total : 0.0,
                      sm_total > 0 ? 100.0 * (double) (g_devremap_submirror_hits + g_devremap_submirror_repairs) / (double) sm_total : 0.0,
                      (long long) g_devremap_submirror_timeouts, g_devremap_submirror ? 1 : 0);
    }
    // wip/apu-expert-gtt P4: the transport line is the TIER's too.  The gate used to be "the pool did fills",
    // which an APU never satisfies (no pool: pinning is refused on an integrated device), so the arm the tier
    // read through was invisible in the census.  Print it whenever a mode was set and the run read anything.
    if (g_pool_tr_mode >= 0 && (g_fill_read_calls + g_fill_memcpy_calls > 0 || g_bounce_read_calls + g_bounce_map_calls > 0)) {
        GGML_LOG_INFO("%s: host read transport: %s, %s, %d switch(es); probe %lld calls %lld ms, impl "
                      "%lld ms, reads %lld\n", __func__,
                      pool_transport_name(g_pool_transport),
                      g_pool_tr_mode == 3 ? "auto (optimistic start, stall + probe-fill monitor)" : "PINNED (--load-mode)",
                      g_pool_tr_switches, (long long) g_pool_tr_probe_calls,
                      (long long) (g_pool_tr_probe_us / 1000), (long long) (g_pool_tr_impl_us / 1000),
                      (long long) g_pool_tr_reads);
    }
    if (g_fill_read_calls + g_fill_memcpy_calls > 0) {
        const double tb = (double) g_fill_total_bytes / (1024.0 * 1024.0 * 1024.0);
        GGML_LOG_INFO("%s: pool fills: %lld storage reads %.0f ms, %lld mapping memcpys %.0f ms, %.2f GiB total "
                      "(%.1f MiB/fill, %.0f MiB/s effective)\n",
                      __func__, (long long) g_fill_read_calls, g_fill_read_us / 1000.0,
                      (long long) g_fill_memcpy_calls, g_fill_memcpy_us / 1000.0, tb,
                      tb * 1024.0 / (double) (g_fill_read_calls + g_fill_memcpy_calls),
                      tb * 1024.0 / (double) moe_cache_max_i64((g_fill_read_us + g_fill_memcpy_us) / 1000000, 1));
        // rNNN: the PLACEMENT queue's own line.  It is separate because its wall time is deliberately less than the
        // sum of its reads (that is the whole point), and because `%lld` reads of a batched fill are counted by the
        // line above while their time is not -- a placement fill must never be read as demand latency.
        if (g_fill_batch_calls > 0) {
            GGML_LOG_INFO("%s: host pool placement queue: %lld batch(es), %lld read(s), %.0f ms wall, %d reader(s) "
                          "(%s)\n", __func__, (long long) g_fill_batch_calls, (long long) g_fill_batch_jobs,
                          (double) g_fill_batch_us / 1000.0, pool_fill_qd(),
                          pool_fill_qd() > 1 ? "MOE_EXPERT_FILL_QD=1 is the depth-1 A/B" : "depth 1 (serial)");
        }
    }
    if (g_uploadp_calls > 0) {
        GGML_LOG_INFO("%s: scheduler pageable-master fallback: %lld ranges, %.1f MiB served through the per-table "
                      "bounce; pinned bounce ring total %.1f MiB\n",
                      __func__, (long long) g_uploadp_calls, (double) g_uploadp_bytes / (1024 * 1024),
                      (double) g_bounce_bytes / (1024 * 1024));
    }
    if (g_gather_calls > 0) {
        GGML_LOG_INFO("%s: device gather: %lld calls (%lld pool-backed, %lld by the used-expert bitmap), %lld "
                      "routed experts copied into the destination from the bounce/pool-fill path (neither tier)\n",
                      __func__, (long long) g_gather_calls, (long long) g_gather_pool,
                      (long long) g_gather_mask_calls, (long long) g_gather_fills);
    }
    if (g_pool_enabled) {
        const int64_t p_slots  = g_report_snap.p_slots;
        const int64_t p_hits   = g_report_snap.p_hits;
        const int64_t p_misses = g_report_snap.p_misses;
        const int64_t p_fills  = g_report_snap.p_fills;
        const int64_t p_evict  = g_report_snap.p_evict;
        const int64_t p_bytes  = g_report_snap.p_bytes;
        const int64_t ptot = p_hits + p_misses;
        // WARN, not INFO: llama-cli's default threshold filters INFO, so the pool summary was invisible on a
        // plain run (it needs `-lv 4`/`-v`).  The pool is a tuning surface, so its summary must be visible.
    if (g_pool_sink) {
        GGML_LOG_WARN("%s: sink (MOE_HOST_POOL_SINK): %lld demoted, %.1f MiB | declined: %lld no-free-slot, "
                      "%lld geometry (structural), %lld copy-error | %lld promoter slots retired (spare=%d)\n",
                      __func__, (long long) g_sink_copies, (double) g_sink_bytes / (1024 * 1024),
                      (long long) g_sink_decl_noslot, (long long) g_sink_decl_geom,
                      (long long) g_sink_decl_copy, (long long) g_sink_retire,
                      g_pool_sink_spare >= 0 ? g_pool_sink_spare : g_pool_sink_spare_pct);
        GGML_LOG_WARN("%s: sink reclaimed %lld saturated slots (evict duplicate/LRU instead of declining)\n",
                      __func__, (long long) g_sink_evicted);
        GGML_LOG_WARN("%s: sink headroom: %lld prefill fills took the exchange slots (a prefill never honours the "
                      "reserve; TODO #281)\n", __func__, (long long) g_sink_prefill_fills);
        GGML_LOG_WARN("%s: sink reuse: %lld uses against %lld demotions (%.1f %% used; W1 break-even ~3 %% "
                      "on NVMe, ~0.2 %% on slow storage)\n", __func__, (long long) g_sink_uses,
                      (long long) g_sink_copies,
                      g_sink_copies > 0 ? 100.0 * (double) g_sink_uses / (double) g_sink_copies : 0.0);
        GGML_LOG_WARN("%s: sink mirror tables (full coverage -> exchange INERT, spare=0): %lld\n", __func__,
                      (long long) g_sink_mirror_tables);
        // TODO #334: the geometry disengage, named.  A tensor split gives every device a SLICE of each expert
        // (`host_bytes != expert_bytes`) or a fused multi-range one (`n_slices != 0`), and `demote_ok` is false
        // there, so the exchange never attempts anything.  Without this line a census of zeros cannot be told
        // from a gate that reached nothing.
        if (g_sink_no_demote_tables > 0) {
            GGML_LOG_WARN("%s: sink no-demote tables (demote cannot be expressed -- r273 guard, exchange "
                          "DISENGAGED before any attempt): %lld\n", __func__,
                          (long long) g_sink_no_demote_tables);
        }
        if (g_sink_near_mirror_tables > 0) {
            GGML_LOG_WARN("%s: sink near-mirror tables (coverage gap < 4 %% of the set -> exchange DISENGAGED): "
                          "%lld\n", __func__, (long long) g_sink_near_mirror_tables);
        }
    GGML_LOG_INFO("%s: takeover=%lld decline_all=%lld get_ok=%lld cold=%s cold_reaches=%lld\n",
                  __func__, (long long) g_takeover, (long long) g_decline_all, (long long) g_get_ok,
                  g_cold_uva ? "uva" : "off", (long long) g_cold_reaches);
    // TODO #388: the staged in-place consume's census.  `served` > 0 is what says the transport really read a
    // ring slot instead of draining it; `declined` names the slots the cache could not express as an identity
    // mirror (the transport copied those, as before), and `set` how many views the transport registered.
    GGML_LOG_INFO("%s: take-over promises broken=%lld repaired=%lld stale=%lld\n",
                  __func__, (long long) g_takeover_broken, (long long) g_takeover_repaired,
                  (long long) g_takeover_stale);
    // TODO #327: the prefill MoE fusion census.  `staged` = the fusion ran on the scheduler's copy, `in_place` =
    // it ran on an arena table (the redirect).  A residency state that reroutes a kind from one column to the
    // other is exactly what this item removes, so a gate reads both columns and requires the same set of
    // nonzero kinds in both residency states.
    GGML_LOG_INFO("%s: prefill MoE fusions: mmb_glu=%lld/%lld mmq_triple=%lld/%lld pair=%lld/%lld "
                  "swiglu_down=%lld/%lld (in_place/staged) mixed_lanes=%lld\n",
                  __func__, (long long) g_pf_fuse[0][1], (long long) g_pf_fuse[0][0],
                  (long long) g_pf_fuse[1][1], (long long) g_pf_fuse[1][0],
                  (long long) g_pf_fuse[2][1], (long long) g_pf_fuse[2][0],
                  (long long) g_pf_fuse[3][1], (long long) g_pf_fuse[3][0],
                  (long long) g_pf_fuse_mixed);
    // issue #294: the decode/verify band's counterpart.  A nonzero IN-PLACE column says the fused launch read
    // the arena (the take-over's promise is honoured); a nonzero mixed_lanes says a pair was stood down because
    // only one of its lanes was served, which is the state the per-op chain must resolve on its own.
    GGML_LOG_INFO("%s: decode MoE fusions: mmvf_glu=%lld/%lld mmvq_glu=%lld/%lld (in_place/staged) "
                  "mixed_lanes=%lld\n",
                  __func__, (long long) g_dec_fuse[0][1], (long long) g_dec_fuse[0][0],
                  (long long) g_dec_fuse[1][1], (long long) g_dec_fuse[1][0],
                  (long long) g_dec_fuse_mixed);
    if (g_cold_uva) {
        static const char * const admit_names[] = { "always", "value", "touch" };
        GGML_LOG_INFO("%s: cold admission=%s, admission-rejected (served cold)=%lld\n",
                      __func__, admit_names[g_admit < 0 || g_admit > 2 ? 0 : g_admit], (long long) g_cold_admits);
    }
                  __func__,
                  moe_cache_sizing_label(g_sizing_applied),
                  g_sizing_applied ? 1 : 0, g_sizing_n_layers,
                  g_sizing_min_s, g_sizing_med_s, g_sizing_max_s, g_sizing_n_ident,
                  g_sizing_uni_pct, g_sizing_plan_pct,
                  g_decode_dedup ? "on" : "off",
                  (long long) g_dedup_raw, (long long) g_dedup_uniq,
                  g_dedup_raw > 0 ? 100.0 * (double) (g_dedup_raw - g_dedup_uniq) / (double) g_dedup_raw : 0.0);
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        if (dev_tables[d] > 0) {
            GGML_LOG_INFO("%s: device %d: tables=%d slots/table(sum)=%lld arena=%.1f MiB (budget %s MiB/device)\n",
                          __func__, d, dev_tables[d], (long long) dev_slots[d],
                GGML_LOG_WARN("%s: device %d arena %.1f MiB exceeds the %.1f MiB per-device budget "
                              "(an explicit MOE_EXPERT_CACHE_SLOTS override, or per-table expert_bytes varying)\n",
                              __func__, d, (double) dev_arena[d] / (1024 * 1024),
    if (g_heat_on) {
        // Skip both the 288 blocking D2H copies and the disk write when read-only (`=load`),
        // disabled, or clean (`!g_heat_dirty`).
            int64_t  n_slots       = 0;
            uint64_t total_mass    = 0;
            uint64_t resident_mass = 0;
            int64_t  n_resident    = 0;
            int64_t  n_expert_sl   = 0;
            std::vector<uint64_t> all_heat;
            for (const table_t & t : g_tables) {
                    continue;
                }
                n_slots     += t.slots;
                n_expert_sl += t.n_experts;
                for (int e = 0; e < t.n_experts; e++) {
                    all_heat.push_back(v);
                    total_mass += v;
                    if (t.expert_slot.find(e) != t.expert_slot.end()) {
                        resident_mass += v;
                    }
                }
            }
            if (!all_heat.empty() && total_mass > 0) {
                std::sort(all_heat.begin(), all_heat.end(),
                          [](uint64_t a, uint64_t b) { return a > b; });
                uint64_t bound = 0;
                for (int64_t i = 0; i < k; i++) {
                GGML_LOG_INFO("%s: heat coverage (this session): the resident set holds %.2f%% of the routed "
                              "mass; a global top-%lld placement of the same slots would hold %.2f%% "
                              "(static bound); resident %lld of %lld expert-slots (summed over tables/devices)\n",
                              __func__, 100.0 * (double) resident_mass / (double) total_mass,
                              (long long) k, 100.0 * (double) bound / (double) total_mass,
                              (long long) n_resident, (long long) n_expert_sl);
            }
        }
        uint64_t total   = 0;
        int64_t  nonzero = 0, experts = 0;
        struct heat_top_t { uint64_t v; int layer; const char * role; int e; };
        std::vector<heat_top_t> top(5, { 0ull, -1, "", -1 });
        for (const table_t & t : g_tables) {
                continue;
            }
            for (int e = 0; e < t.n_experts; e++) {
                total += v;
                experts++;
                if (v > 0) {
                    nonzero++;
                }
                if (v > top.back().v) {
                    top.back() = { v, t.layer, t.role.c_str(), e };
                    std::sort(top.begin(), top.end(),
                              [](const heat_top_t & a, const heat_top_t & b) { return a.v > b.v; });
                }
            }
        }
        GGML_LOG_INFO("%s: heat (R2): total=%llu (persisted prior + this session), nonzero=%lld/%lld experts "
                      "over %zu tables\n",
                      __func__, (unsigned long long) total, (long long) nonzero, (long long) experts,
        for (const heat_top_t & h : top) {
            if (h.v > 0) {
                GGML_LOG_INFO("%s: heat top: layer=%d role=%s expert=%d count=%llu\n",
                              __func__, h.layer, h.role, h.e, (unsigned long long) h.v);
            }
        }
    }
    // TODO #61 P1: flush (and close) the routing trace so a run always leaves a complete file.
    if (g_trace_on && g_trace_file != nullptr) {
        fflush(g_trace_file);
        fclose(g_trace_file);
        g_trace_file = nullptr;
        GGML_LOG_INFO("%s: routing trace: %lld records, %.1f MiB -> %s\n",
                      __func__, (long long) g_trace_records, (double) g_trace_bytes / (1024 * 1024),
                      g_trace_path.c_str());
    }

    if (!g_stage_declined.empty()) {
        // TODO #271: ONE line naming every table the prefill staging path declined, with the reason, plus
        // the per-table detail at INFO.  A WARN because it is a decision that changes which transport
        // carries the tier's prefill (the same level `report_host_expert_placement` uses for the same class
        // of decision) -- and once per RUN, because a declined table declines on every ubatch.
        const char * first_why = g_stage_declined.front().why.c_str();
        bool same_why = true;
        for (const stage_decline_t & d : g_stage_declined) {
            same_why = same_why && d.why == first_why;
        }
        // A tensor split registers one table per device, so the same layer/role can appear N times.  The
        // summary names each shape once (the reason is a property of the shape, not of the device); the
        // per-table INFO lines below carry the device.
        std::vector<std::pair<int, std::string>> named;
        for (const stage_decline_t & d : g_stage_declined) {
            if (std::find(named.begin(), named.end(), std::make_pair(d.layer, d.role)) == named.end()) {
                named.push_back({ d.layer, d.role });
            }
        }
        std::string tables;
            char buf[160];
            snprintf(buf, sizeof(buf), "%s%d/%s", i ? ", " : "", named[i].first, named[i].second.c_str());
            tables += buf;
        }
            char buf[64];
            tables += buf;
        }
        GGML_LOG_WARN("%s: prefill fill declined %zu of %zu host table(s): %s%s.  Affected: %s.  They are "
                      "served by the scheduler's own whole-table upload instead (not filled, so their bytes "
                      "are missing from the fill census above); a stood-down one is re-armed at the "
                      "compute-buffer drop, so this is a prefill-only state\n",
                      same_why ? first_why : "several reasons --", same_why ? "" : " each listed per table below",
                      tables.c_str());
        for (const stage_decline_t & d : g_stage_declined) {
            GGML_LOG_INFO("%s: prefill fill declined: layer=%d role=%s dev=%d: %s\n", __func__, d.layer,
                          d.role.c_str(), d.device, d.why.c_str());
        }
    }
    if (g_stage_ok + g_stage_decline_geom + g_stage_decline_usable + g_stage_decline_nomatch > 0) {
        const double total = (double) g_stage_arena_bytes + (double) g_stage_host_bytes;
        GGML_LOG_INFO("%s: prefill fills: ok=%lld geom_decline=%lld unusable=%lld nomatch=%lld "
                      "unsized=%lld (the priming pass); arena_copies=%.1f MiB host_copies=%.1f MiB "
                      "(H2D %.1f%% of filled); "
                      "BULK %lld calls %.1f MiB, %lld host DMAs (%lld over-fetched experts); PRS rebuilds=%lld\n",
                      __func__, (long long) g_stage_ok, (long long) g_stage_decline_geom,
                      (long long) g_stage_decline_usable, (long long) g_stage_decline_nomatch,
                      (long long) g_stage_decline_unsized,
                      (double) g_stage_arena_bytes / (1024 * 1024), (double) g_stage_host_bytes / (1024 * 1024),
                      total > 0 ? 100.0 * (double) g_stage_host_bytes / total : 0.0,
                      (long long) g_stage_bulk_calls, (double) g_stage_bulk_bytes / (1024 * 1024),
                      (long long) g_stage_bulk_runs_total, (long long) g_stage_overfetch_experts,
                      (long long) g_prs_rebuilds);
    }
    if (g_stage_span_reads + g_stage_span_fallback > 0) {
        // W4: the coalesced prefill read.  `MiB/read` is the chunk the run structure actually allowed -- if
        // it sits near 0.7 MiB the missing experts are too fragmented for a span to help (the pool covers
        // most of the table) and this is the per-expert shape with extra overhead.  `read` is the time inside
        // the pread, `wait` the time the ring had to wait for a previous chunk's copies to drain.
                      __func__, g_pool_dio ? "O_DIRECT" : "buffered pread",
                      (long long) g_stage_span_reads,
                      (double) g_stage_span_bytes / (1024 * 1024),
                      g_stage_span_reads > 0
                          ? (double) g_stage_span_bytes / 1048576.0 / (double) g_stage_span_reads : 0.0,
                      (long long) g_stage_span_fallback);
        if (g_stage_span_bytes > 0) {
    if (g_fill_direct_capture > 0) {
        // Not an error: a capture cannot be synced, so those fills took the bounce path.  Visible because a large
        // count means most fills happen under capture and the direct path is earning nothing.
        GGML_LOG_INFO("%s: direct slot fills DECLINED under stream capture: %lld (the bounce path served them)\n",
                      __func__, (long long) g_fill_direct_capture);
    }
    if (g_fill_direct_calls > 0) {
        // P4b: a fill that skipped the bounce ring AND the H2D.  The two numbers to read together are the read
        // and the drain in front of it -- the drain is what this optimisation pays for the copy it removes.
        GGML_LOG_INFO("%s: direct slot fills (buffered pread into the arena, no bounce/H2D): %lld fills, %.1f MiB, "
                      "read %.0f ms (%.1f MiB/s), ordering drain %.0f ms (%.2f ms/fill)\n", __func__,
                      (long long) g_fill_direct_calls, (double) g_fill_direct_bytes / (1024 * 1024),
                      g_fill_direct_us / 1000.0,
                      g_fill_direct_us > 0
                          ? (double) g_fill_direct_bytes / 1048576.0 / ((double) g_fill_direct_us / 1e6) : 0.0,
                      g_fill_direct_sync_us / 1000.0,
                      g_fill_direct_calls > 0 ? (double) g_fill_direct_sync_us / 1000.0 / (double) g_fill_direct_calls : 0.0);
        // P4e: the drain distribution.  A fill that had GPU work to hide behind would WAIT for it, so these say
        // how much was in flight when the demand fills were issued.
        GGML_LOG_INFO("%s: fill-side overlap headroom: longest drain %lld us, %lld fill(s) waited >= 100 us, "
                      "%lld >= 1 ms, %lld >= 5 ms (a fill worker could hide at most the waited time, and only "
                      "that much)\n", __func__, (long long) g_fill_direct_sync_max,
                      (long long) g_fill_direct_sync_tokens, (long long) g_fill_direct_sync_1ms,
                      (long long) g_fill_direct_sync_5ms);
    }
    if (g_bounce_read_calls > 0) {
        // The prefill band's storage reads when they are NOT coalesced (a chunk that fell back, the 2-D
        // geometry, a pool with no free slot yet).  Read it against the span line above: `%.1f MiB/read`
        // near 0.7 MiB is the latency-bound shape this campaign set out to remove.
        GGML_LOG_INFO("%s: per-expert storage reads (bounce): %lld reads, %.1f MiB, %.0f ms, %.1f MiB/s, "
                      "%.2f MiB/read\n",
                      __func__, (long long) g_bounce_read_calls,
                      (double) g_bounce_read_bytes / (1024 * 1024), g_bounce_read_us / 1000.0,
                      g_bounce_read_us > 0
                          ? (double) g_bounce_read_bytes / 1048576.0 / ((double) g_bounce_read_us / 1e6) : 0.0,
                      (double) g_bounce_read_bytes / 1048576.0 / (double) g_bounce_read_calls);
    }
    if (g_bounce_map_calls > 0) {
        // wip/host-read-transport: the same reads served by the MODEL MAPPING.  Print it beside the storage
        // line so the two arms of an A/B are both visible (a map arm has zero storage reads and would
        // otherwise report nothing for the demand path at all).
        GGML_LOG_INFO("%s: per-expert mapping reads (bounce): %lld reads, %.1f MiB, %.0f ms, %.1f MiB/s, "
                      "%.2f MiB/read\n",
                      __func__, (long long) g_bounce_map_calls,
                      (double) g_bounce_map_bytes / (1024 * 1024), g_bounce_map_us / 1000.0,
                      g_bounce_map_us > 0
                          ? (double) g_bounce_map_bytes / 1048576.0 / ((double) g_bounce_map_us / 1e6) : 0.0,
                      (double) g_bounce_map_bytes / 1048576.0 / (double) g_bounce_map_calls);
    }
    GGML_LOG_INFO("%s: VRAM budget: requested=%s MiB/device, free-clamped=%lld, arena alloc failures=%lld (fail-soft)\n",
                  __func__, budget_desc(), (long long) g_alloc_clamped, (long long) g_alloc_failed);
    // wip/arena-steady-sizing: the sizing pass samples the arena while the wide (prefill) compute view is
    // live, so it is clamped to `mapped - (narrow + stage + wide)` -- a figure that shrinks as `-ub` grows.
    // The settle at each prefill -> decode drop recovers it, and these counters are what prove the settle ran.
    GGML_LOG_INFO("%s: arena settle: %lld layer(s) raised at a prefill -> decode drop; %lld drop(s) had nothing "
                  "to re-arm; prior gain %.2f pp vs the %.2f pp gate (%s); GPU arena_resident %.1f MiB now\n",
                  __func__, (long long) g_steady_raised, (long long) g_steady_skipped,
                  g_steady_gain_pp, g_steady_min_gain_pp, g_steady_allow ? "taking the band" : "leaving the band",
                  (double) g_arena_bytes / (1024 * 1024));
    if (g_fill_fail > 0) {
        // issue #274: a failed fill rolls the admission back and declines the op, so the run is CORRECT but
        // slow.  Silence here is what let "every fill failed" reach the reporter as broken output instead of
        // a number: say it in the census, once, at the level the operator sees.
        GGML_LOG_WARN("%s: FAILED fills: %lld (each one was rolled back -- the slot is not resident and the "
                      "routed op was declined, so the scheduler served it from the host master)\n",
                      __func__, (long long) g_fill_fail);
    }
    if (g_pinned_tier_bytes > 0) {
        // How much pinned memory the tier holds NOW (live: freed bounce/span entries are subtracted on a
        // regrow), whether or not it was refused: on Windows this is the number that names the platform
        // ceiling (the reporter's stops at ~9.3 GiB of adapter shared usage on both a 47 and a 64 GiB box),
        // and on POSIX it is how much of RAM the pool/ring/span tiers hold.
                      "ring)%s\n", __func__, (double) g_pinned_tier_bytes / (1024.0 * 1024.0),
                      g_pinned_off ? (g_pinned_off_why != nullptr ? " -- the tier is closed, see the line below"
                                                                 : " -- the tier was refused after this, see the line below")
                                   : "");
    }
    if (g_pinned_off) {
        // issue #274 follow-up (@DanoPTT): the pinned tier is closed for the run, so the tier is being served
        // from the pageable mapping.  Say WHY -- a silent fallback reads as "the pool never appeared" all over
        // again.  A `MOE_HOST_POOL_PIN=0` run (r233) closed it deliberately; a refusal on Windows is the
        // platform's aperture budget, which the driver-shipped HIP runtime reaches where TheRock's does not
        // (issue #278).
        if (g_pinned_off_why != nullptr) {
            GGML_LOG_WARN("%s: the pinned host tier is OFF for this run (%s); every fill that needed it went "
                          "through the model mapping/pageable path or declined (correct, slower)\n",
                          __func__, g_pinned_off_why);
        } else {
            GGML_LOG_WARN("%s: the pinned host tier is OFF for this run (the first cudaHostAlloc was refused: "
                          "%s); every fill that needed it went through the model mapping/pageable path or "
                          "declined.  The ceiling is NOT MemAvailable: on Windows it is the adapter's "
                          "shared-memory (aperture) budget, and it does not scale with RAM (measured 9.3-9.4 "
                          "GiB of shared usage on both a 47 and a 64 GiB box, issue #274) -- and the "
                          "driver-shipped HIP runtime reaches it where the ROCm/TheRock runtime does not "
                          "(issue #278, see the runtime line at startup).  Lower MOE_HOST_POOL_RAM_PCT / -lme, "
                          "make one GPU visible (ROCm/TheRock#9339), or put the ROCm/TheRock runtime DLLs "
                          "beside the executable\n",
                          __func__, cudaGetErrorString(g_pinned_alloc_err));
        }
        if (g_pool_after_latch > 0) {
            // issue #278: the complement of a latched refusal.  A pool that was built before the ceiling was
            // hit is pinned memory the run already owns, so it keeps serving; only NEW pools and new ring
            // entries are refused.  Zero here with pools present is the defect (every existing pool thrown
            // away, every expert copy pageable).
            GGML_LOG_WARN("%s: %lld expert fills were served from a host pool built BEFORE the refusal (a pool "
                          "slot is already pinned, so an existing pool keeps serving; only growing the tier is "
                          "refused)\n", __func__, (long long) g_pool_after_latch);
        }
#if defined(GGML_USE_HIP) && defined(_WIN32)
        {
            int64_t shm_budget = -1, shm_avail_res = -1, shm_resident = -1;
            if (ggml_hip_win_shared_mem_budget(&shm_budget, &shm_avail_res, &shm_resident)) {
                GGML_LOG_WARN("%s: WDDM non-local (system-memory) segment group for this process: %lld MiB "
                              "budget, %lld MiB available for reservation, %lld MiB shared in use -- that is "
                              "the ceiling the pinned tier is charged against and what "
                              "MOE_HOST_POOL_WIN32_SHM_PCT caps the pool to (it is not VRAM and not "
                              "MemAvailable)\n",
                              __func__, (long long) shm_budget, (long long) shm_avail_res,
                              (long long) shm_resident);
            } else {
                GGML_LOG_WARN("%s: the adapter's non-local (system-memory) segment figures could not be queried on "
                              "this platform; the pinned ceiling is still not MemAvailable\n", __func__);
            }
        }
#endif
    }
    if (g_acc_hits + g_acc_fills + g_acc_colds > 0) {
        const int64_t acc   = g_acc_hits + g_acc_fills + g_acc_colds;
        const int64_t bytes = g_fill_bytes + g_cold_bytes;
        // One census op per (layer, role, device) table per token; integer division loses at most
        // (n_band_tables - 1) ops.  The denominator comes from the sizing snapshot, not from the live
        // table set (which the model teardown has already freed by the time this report runs).
        GGML_LOG_INFO("%s: expert access: hits=%lld fills=%lld colds=%lld (hit=%.2f%% fill=%.2f%% cold=%.2f%%)\n",
                      __func__, (long long) g_acc_hits, (long long) g_acc_fills, (long long) g_acc_colds,
                      100.0 * (double) g_acc_hits / (double) acc, 100.0 * (double) g_acc_fills / (double) acc,
                      100.0 * (double) g_acc_colds / (double) acc);
                      __func__, (double) g_fill_bytes / (1024 * 1024), (double) g_cold_bytes / (1024 * 1024),
                      (double) bytes / (1024 * 1024), (long long) tokens,
        if (tokens > 0) {
            GGML_LOG_INFO("%s: expert traffic per token: %.1f MiB/token = %.0f KiB/token (fills %.0f, cold %.0f)\n",
                          __func__, (double) bytes / 1048576.0 / (double) tokens,
                          (double) bytes / 1024.0 / (double) tokens,
                          (double) g_fill_bytes / 1024.0 / (double) tokens,
                          (double) g_cold_bytes / 1024.0 / (double) tokens);
        }
    }
}

// The `atexit` hook (registered by `moe_cache_init`).  A run whose model was freed has already printed the
// whole report from `moe_cache_forget_all`; this is the backstop for a run that never tore down (a server
// killed before `llama_model_free`, `--help`, a crash handler), and it prints nothing in the normal case.
void moe_cache_report() {
    if (!g_enabled) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_report_printed) {
        return;
    }
    g_report_printed = true;
    report_locked();
}

// ---------------------------------------------------------------------------------------------
// self-test: synthetic table, known pattern, fill + byte-verify.  Does not need a model.
// ---------------------------------------------------------------------------------------------



void moe_cache_selftest() {
    if (!g_enabled) {
        GGML_LOG_INFO("%s: skipped (cache disabled)\n", __func__);
        return;
    }
    {
    for (int e = 0; e < n_experts; e++) {
    g_slots_hint = slots;
    bool ok = table >= 0;
    if (!ok) {
        GGML_LOG_ERROR("%s: FAIL: table registration returned %d\n", __func__, table);
        g_fill = true;   // the self-test exists to exercise the fill + byte-verify
        std::lock_guard<std::mutex> lock(g_mutex);
        table_t & t = g_tables[table];
        const int pattern[] = { 0, 1, 2, 3, 4, 5, 4, 5, 6, 7, 6, 0, 1, 2, 3, 4 };
        for (int e : pattern) {
            (void) access_locked(t, e, nullptr);
        }
        (void) cudaDeviceSynchronize();   // the fills are async
        std::vector<uint8_t> rd(expert_bytes);
        for (int s = 0; s < t.slots; s++) {
            const int32_t e = t.slot_expert[s];
            if (e < 0) { continue; }
                GGML_LOG_ERROR("%s: FAIL: slot %d expert %d mismatch\n", __func__, s, e);
                ok = false;
            }
        }
        GGML_LOG_INFO("%s: %s: table slots=%d resident=%zu hits=%lld misses=%lld fills=%lld evictions=%lld\n",
                      (long long) t.hits, (long long) t.misses, (long long) t.fills, (long long) t.evictions);

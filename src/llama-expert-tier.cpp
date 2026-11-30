// The host expert tier's loader side -- block 09's placement (a pinned host master, or the bounded pinned
// pool in front of it) and the census that reports it.
//
// (patch-restructure T5 moved it VERBATIM out of `src/llama-model-loader.cpp`, which keeps upstream's loader
// plus the seam lines that call in here; T7 split it into one TU per block -- the UMA GTT store (block 15) went
// to `llama-expert-gtt.cpp`, because a block's patch may carry only its own code.)
//
// These are `llama_model_loader` members, so the move costs no interface; the helpers they need came along, and
// `host_experts_available_bytes` is also declared in `llama-model-loader.h` because `load_all_data`'s seam
// calls it.  The `host_experts_umem` refusal inside `host_expert_selected`/`plan_host_expert_placement` and
// `set_host_experts_umem` itself arrive with block 14 -- a later block amending an earlier block's file.
//
// No behaviour changed.  See `INVARIANTS.md` (r263) and `patches/README.md` block 09 for the design.

#include "llama-model-loader.h"

#include "ggml-alloc.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-hparams.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <regex>
#include <unordered_set>


// wip/host-expert-dio-cache Phase 1 (plumbing, inert): the host-expert on-disk source registry and the
// host-pool enable live in ggml-cuda.  They are routed through the device API (issue #130) instead of a
// direct forward declaration, because libllama must not reference a ggml-cuda symbol on a backend-DL
// build (and a Windows DLL only exports what is marked GGML_API).  Both calls are no-ops unless the host
// pool is requested, and are served by whichever device provides the callback.

// Host-resident expert weights are always pinned (`ROCm_Host`): the GPU reads the host master in
// place, which a pageable `CPU_Mapped` master cannot do without XNACK (issue #116).  The pageable
// `--host-experts mmap` mode and the legacy `LLAMA_MMAP_HOST_EXPERTS=0` were removed for RDNA.
void llama_host_experts_mode_apply(llama_host_experts_mode host_experts_mode, const char * func) {
    if (host_experts_mode == LLAMA_HOST_EXPERTS_MODE_MMAP) {
        LLAMA_LOG_WARN("%s: host_experts_mode=MMAP is unsupported (a pageable host master cannot be read "
                       "by a no-XNACK GPU, issue #116); using pinned instead\n", func);
    }
    if (host_experts_mode == LLAMA_HOST_EXPERTS_MODE_POOL) {
        // issue #130: route through the device API (the pool is global in ggml-cuda, so any device serves;
        // a backend without the callback is a no-op).
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_moe_cache_set_host_pool(ggml_backend_dev_get(i), true);
        }
        LLAMA_LOG_INFO("%s: host_experts_mode=POOL: NO pinned master; the host experts stay in the model "
                       "mapping and every GPU read is served through a bounded pinned pool "
                       "(MOE_HOST_POOL_MIB, default MOE_HOST_POOL_FRAC=80%% of the host expert bytes capped "
                       "by MOE_HOST_POOL_RAM_PCT of MemAvailable, O_DIRECT fills unless MOE_HOST_POOL_DIO=0)\n",
                       func);
    }
}

// wip/host-expert-master-drop (TODO #55): POOL mode drops the FULL PINNED host expert master.  The
// tensors are placed in the read-only model mapping (page cache / GGUF on disk) instead, and every GPU
// read of them goes through the bounded pinned pool, so the non-swappable part of the host expert set
// becomes the pool budget rather than the whole set -- which is what lets a model whose expert set does
// not fit in RAM run at all (the page cache is reclaimable; the pool is the only pinned tier).
ggml_backend_buffer_type_t llama_model_loader::host_expert_buft(ggml_backend_dev_t dev, const std::string & name) const {
    if (dev == nullptr) {
        return nullptr;
    }
    static const bool pin_master = getenv("LLAMA_HOST_MASTER_PINNED") != nullptr;
    // wip/host-expert-tier: with a `-lme` plan the decision is per TENSOR.  A hole keeps the read-only model
    // mapping (pageable, served through the bounded pool or the per-table bounce ring); everything else gets
    // the pinned master, which for a table IS the region: expert `e` lives at `base + e * host_bytes`, so a
    // fully pinned tensor is byte-for-byte today's `pinned` master and keeps the single-launch staging
    // branch, the in-place cold read and the UVA alias.
    const bool want_mapping = host_experts_plan_done ? host_expert_is_hole(name)
                                                     : host_experts_mode == LLAMA_HOST_EXPERTS_MODE_POOL;
    if (want_mapping && host_expert_master_mapped() && !pin_master) {
        ggml_backend_buffer_type_t master = ggml_backend_dev_moe_host_master_buft(dev);
        if (master != nullptr) {
            return master;
        }
    }
    return ggml_backend_dev_host_buffer_type(dev);
}

// ---------------------------------------------------------------------------------------------
// wip/host-expert-tier: the `-lme, --limit-host-experts` budget, spent on WHOLE host-expert tensors
// in descending hotness order.  See `plan_host_expert_placement` in the header for the policy.
//
// Why per tensor and not per expert: a pinned master is addressed by expert index (stride `nb[2]`), so a
// partial one would need holes inside the region and a changed cold-read encoding (the `id - n_res_slots`
// -> slot encoding is shared with the KV/arena paths).  Whole tensors keep the geometry, so a pinned tensor
// is byte-for-byte today's `pinned` master and its table keeps the single-launch staging branch and the
// in-place cold read.  Per-expert residency inside a table remains the pool's job (the fallback below).
// ---------------------------------------------------------------------------------------------

// wip/host-expert-coverage step 1: MemAvailable is HOST-WIDE, so inside a memory cgroup (a container, a
// systemd scope) it reports RAM this process may never use.  The pool side already had a version of this
// check (`pool_available_ram_bytes` in ggml-cuda/moe-expert-cache.cu); the loader's own figure hosts the
// placement plan and the GTT store plan and needed the same treatment.  Read the process's OWN cgroup v2
// path from /proc/self/cgroup and walk up while a level is unlimited (`memory.max` = "max"), taking the
// smallest numeric (memory.max - memory.current) headroom on the way.  A cgroup v1 shape (no `0::` line)
// falls back to today's MemAvailable figure, and so does a box with no cgroup limit at all.
#if defined(__linux__)
static size_t host_experts_cgroup_headroom_bytes() {
    char rel[512] = "";
    FILE * cg = fopen("/proc/self/cgroup", "r");
    if (cg != nullptr) {
        char line[512];
        while (fgets(line, sizeof(line), cg) != nullptr) {
            if (strncmp(line, "0::", 3) == 0) {              // cgroup v2: "0::<path>"
                char * nl = strchr(line, '\n');
                if (nl != nullptr) {
                    *nl = '\0';
                }
                snprintf(rel, sizeof(rel), "%s", line + 3);
                break;
            }
        }
        fclose(cg);
    }
    // No v2 entry (cgroup v1, or /proc/self/cgroup unavailable): the root has no v2 memory.max to read,
    // and the caller keeps MemAvailable.
    if (rel[0] == '\0' || rel[0] != '/') {
        return 0;
    }
    char dir[768];
    if (strcmp(rel, "/") == 0) {
        snprintf(dir, sizeof(dir), "/sys/fs/cgroup");
    } else {
        snprintf(dir, sizeof(dir), "/sys/fs/cgroup%s", rel);
    }
    const char * root = "/sys/fs/cgroup";
    size_t best = 0;
    for (;;) {
        char fmax[900], fcur[900];
        snprintf(fmax, sizeof(fmax), "%s/memory.max", dir);
        snprintf(fcur, sizeof(fcur), "%s/memory.current", dir);
        char line[128];
        long long lim = -1, cur = -1;
        FILE * g = fopen(fmax, "r");
        if (g != nullptr) {
            if (fgets(line, sizeof(line), g) != nullptr && strncmp(line, "max", 3) != 0) {
                char * end = nullptr;
                const long long v = strtoll(line, &end, 10);
                if (end != line && v >= 0) {
                    lim = v;
                }
            }
            fclose(g);
        }
        if (lim >= 0) {
            g = fopen(fcur, "r");
            if (g != nullptr) {
                if (fgets(line, sizeof(line), g) != nullptr) {
                    char * end = nullptr;
                    const long long v = strtoll(line, &end, 10);
                    if (end != line && v >= 0) {
                        cur = v;
                    }
                }
                fclose(g);
            }
            if (cur >= 0 && lim > cur) {
                const size_t room = (size_t) (lim - cur);
                if (best == 0 || room < best) {
                    best = room;
                }
            }
        }
        if (strcmp(dir, root) == 0) {
            break;
        }
        char * slash = strrchr(dir, '/');
        if (slash == nullptr || slash <= dir) {
            break;
        }
        *slash = '\0';
        if (strlen(dir) < strlen(root)) {
            break;
        }
    }
    return best;
}
#endif

// MemAvailable, not MemFree: the pinned tier is allowed to sit on reclaimable page cache, and the kernel
// hands page cache over on demand.  Falls back to the CPU device's free memory on a platform without
// /proc/meminfo.  Returns 0 when nothing can be measured (the caller then refuses to guess).
size_t host_experts_available_bytes() {
    size_t out = 0;
#if !defined(_WIN32)
    FILE * f = fopen("/proc/meminfo", "r");
    if (f != nullptr) {
        char line[256];
        while (fgets(line, sizeof(line), f) != nullptr) {
            long long kib = -1;
            if (sscanf(line, "MemAvailable: %lld kB", &kib) == 1 && kib > 0) {
                out = (size_t) kib * 1024;
                break;
            }
        }
        fclose(f);
    }
#endif
    if (out == 0) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        size_t total = 0;
        if (cpu != nullptr) {
            ggml_backend_dev_memory(cpu, &out, &total);
        }
    }
#if defined(__linux__)
    // A memory cgroup's limit is the contract the process runs under: pinned bytes cannot be reclaimed,
    // so available = min(MemAvailable, memory.max - memory.current).  No cgroup limit -> unchanged.
    const size_t cg_room = host_experts_cgroup_headroom_bytes();
    if (cg_room > 0 && (out == 0 || cg_room < out)) {
        out = cg_room;
    }
#endif
    return out;
}

// issue #439: does a weight placed on `dev` come out of a pool of its own?  The backend answers (a discrete
// card's VRAM, a Windows/WDDM frame-buffer segment: yes; a Linux APU's GTT, which IS system RAM: no), and
// `MOE_EXPERT_GTT_DEV_POOL` is the A/B arm -- `1` forces "a pool of its own" and `0` forces "the same pool
// as RAM", so the WDDM arithmetic can be exercised on a UMA box and the answer it gives on a shared pool can be
// reproduced on one that has a separate pool (DIAGNOSTIC.md section 20).  Read once per process, like every other
// load-time arm.  It lives HERE, with `host_experts_available_bytes`, because the memory-fit arithmetic that asks
// it is the loader's (block 12): the GTT store's plan (block 15) is only a consumer.
bool host_experts_device_pool_separate(ggml_backend_dev_t dev) {
    static const int forced = [] {
        const char * e = getenv("MOE_EXPERT_GTT_DEV_POOL");
        if (e == nullptr) {
            return -1;
        }
        return atoi(e) != 0 ? 1 : 0;
    }();
    if (forced >= 0) {
        return forced != 0;
    }
    return ggml_backend_dev_mem_pool_separate(dev);
}

// `blk.12.ffn_gate_exps.weight` -> 12, or -1.
int host_expert_layer_of(const std::string & name) {
    int layer = -1;
    if (sscanf(name.c_str(), "blk.%d.", &layer) != 1) {
        return -1;
    }
    return layer;
}

// The placement the loader will actually make for `name` on layer `layer`: the `-ncmoe` tail rule, or an
// explicit caller pattern (`--cpu-moe`, `--override-tensor exps=CPU`, `-ncmoe` in the forward placement).
// Mirrors the `create_tensor` override logic, minus the exclusions that can only make it MORE conservative
// (an excluded tensor that this says is hosted simply keeps the pageable master).
void llama_model_loader::set_host_experts_umem(bool on) {
    if (!on || host_experts_umem) {
        return;
    }
    host_experts_umem = true;
    // One message, and only when something actually asked for host experts: the placement is
    // deliberately NOT a silent clamp, because on a shared pool the user's `-ncmoe N` is refused rather
    // than half-honoured, and the run then uses the device's own memory (the whole pool).
    if (n_cpu_moe_from_end > 0 || tensor_buft_overrides != nullptr) {
        // wip/apu-expert-gtt P2: `-lme` is NOT ignored on such a device any more -- it is the size of the
        // registered GTT expert store.  `MOE_EXPERT_GTT=0` prints the pre-P2 sentence instead, byte for byte.
        static const bool gtt_on = [] {
            const char * e = getenv("MOE_EXPERT_GTT");
            return e == nullptr || atoi(e) != 0;
        }();
        if (gtt_on) {
            // issue #439: `-lme` sizes the GTT STORE, and a device that gives a device allocation a pool of its
            // own (a Windows/WDDM dedicated segment) has no such store -- the store needs ONE registered host
            // region that host and device both address.  Saying "it sizes the GTT expert store" there would
            // promise a tier the load cannot have.
            bool separate_pool = false;
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                if (d != nullptr && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_IGPU &&
                        host_experts_device_pool_separate(d)) {
                    separate_pool = true;
                    break;
                }
            }
            if (separate_pool) {
                LLAMA_LOG_WARN("%s: this device is an integrated GPU whose memory is a POOL OF ITS OWN (a "
                               "dedicated segment the CPU cannot allocate from), so host-resident MoE experts "
                               "are refused -- the tier that serves a host master is denied on an integrated "
                               "device, and every weight stays on the device, in the pool this model's bytes "
                               "belong in.  `-lme` sizes the registered GTT EXPERT STORE, which this platform does "
                               "not have (its region needs one address for host and device), so `-lme` has no "
                               "effect here.\n", __func__);
            } else {
                LLAMA_LOG_WARN("%s: this device's memory is a SHARED host/device pool (an integrated GPU), so "
                               "host-resident MoE experts are refused: the weights and host RAM are one pool, and the "
                               "expert staging tier is not available there (it would read a page the GPU cannot "
                               "address).  All expert weights stay on their layer's device; `-ncmoe`/`-cmoe` and "
                               "a CPU `--override-tensor` for `*_exps.*` are ignored on such a device.  `-lme` is "
                               "not: it sizes the registered GTT EXPERT STORE (registered host memory the GPU reads "
                               "in place, spent on the hottest expert tables), and MOE_EXPERT_GTT=0 disables it.\n",
                               __func__);
            }
        } else {
            LLAMA_LOG_WARN("%s: this device's memory is a SHARED host/device pool (an integrated GPU), so "
                           "host-resident MoE experts are refused: the weights and host RAM are one pool, and the "
                           "expert staging tier is not available there (it would read a page the GPU cannot "
                           "address).  All expert weights stay on their layer's device; `-ncmoe`/`-cmoe`/`-lme` and "
                           "a CPU `--override-tensor` for `*_exps.*` are ignored on such a device.\n", __func__);
        }
    }
    // drop the placement outright, so no `blk.<i>` tail patterns are even built
    n_cpu_moe_from_end = 0;
}

bool llama_model_loader::host_expert_selected(const std::string & name, int layer, int n_layer_trunk) const {
    if (host_experts_umem) {
        return false;   // a shared host/device pool: nothing is hosted (see set_host_experts_umem)
    }
    if (layer < 0) {
        return false;
    }
    if (n_cpu_moe_from_end > 0) {
        return layer >= n_layer_trunk - n_cpu_moe_from_end && layer < n_layer_trunk;
    }
    if (tensor_buft_overrides == nullptr) {
        return false;
    }
    std::string tensor_name = name;
    for (const auto * o = tensor_buft_overrides; o->pattern != nullptr; ++o) {
        if (o->buft != ggml_backend_cpu_buffer_type()) {
            continue;
        }
        std::regex pattern(o->pattern);
        if (std::regex_search(tensor_name, pattern)) {
            return true;
        }
    }
    return false;
}

void llama_model_loader::plan_host_expert_placement(int n_layer_trunk) {
    // record the tail bound before any early return: `get_tensor`'s `-ncmoe` rule reads it, and a
    // shared-pool device refuses the placement altogether (issue #420)
    n_layer_trunk_tail = n_layer_trunk;

    if (host_experts_plan_done) {
        return;
    }
    host_experts_plan_done = true;

    if (host_experts_umem) {
        // A shared host/device pool: no host-expert tier at all (see set_host_experts_umem).  The expert
        // residency knob on such a device is `-lme`, which sizes the registered GTT expert store instead.
        plan_gtt_expert_store(n_layer_trunk);
        host_experts_plan_done = false;
        return;
    }

    // --- 1. the candidate set and its byte total ------------------------------------------------
    // The loader owns the whole GGUF index (`weights_map`) before the arch creates a single tensor, which is
    // what makes a budget decidable at all: which tensors to pin depends on the WHOLE set's hotness, not on
    // the order the arch happens to visit them in.
    struct cand_t {
        std::string name;
        int         layer = -1;
        int         n_experts = 0;
        size_t      host_bytes = 0;
        size_t      nbytes = 0;
        int64_t     score = 0;
    };
    std::vector<cand_t> cands;
    size_t total = 0;
    for (const auto & kv : weights_map) {
        const std::string & name = kv.first;
        if (name.find("exps") == std::string::npos) {
            continue;
        }
        const ggml_tensor * t = kv.second.tensor;
        if (t == nullptr || t->ne[2] < 2) {
            continue;   // an expert bank only: a `scale`/`bias` side vector has ne[2] == 1
        }
        const int layer = host_expert_layer_of(name);
        if (!host_expert_selected(name, layer, n_layer_trunk)) {
            continue;
        }
        cand_t c;
        c.name       = name;
        c.layer      = layer;
        c.n_experts  = (int) t->ne[2];
        c.host_bytes = (size_t) t->nb[2];
        c.nbytes     = ggml_nbytes(t);
        total += c.nbytes;
        cands.push_back(std::move(c));
    }
    host_experts_total_bytes = total;
    if (cands.empty()) {
        // Nothing is hosted (`-ncmoe 0`), or the placement is not one this pre-pass can see: keep the
        // historical, mode-keyed decision tensor by tensor.
        host_experts_plan_done = false;
        host_experts_policy    = "no host expert tensors to place";
        return;
    }

    // --- 2. the budget --------------------------------------------------------------------------
    const size_t avail = host_experts_available_bytes();
    // `MOE_HOST_LIMIT_FRAC` (default 80) is the AUTO ceiling as a percentage of MemAvailable.  It is a
    // separate knob from MOE_HOST_POOL_FRAC, which is a percentage of the host EXPERT BYTES (the pool's
    // size); the two answer different questions and must not share a variable.
    int frac = 80;
    if (const char * e = getenv("MOE_HOST_LIMIT_FRAC")) {
        const int v = atoi(e);
        if (v > 0 && v <= 100) {
            frac = v;
        }
    }
    const size_t auto_cap = avail > 0 ? avail * (size_t) frac / 100 : 0;
    size_t cap = 0;
    // wip/host-expert-coverage step 4: the parse-time guard in common/arg.cpp cannot know the host expert
    // set's size (the loader owns the GGUF index).  Make the budget explanation the operator needs visible
    // here, at WARN, for every explicit `-lme N`: the set size, the coverage that N buys, and the smaller N
    // that would cover the whole set.  `avail` now includes the cgroup limit.
    auto report_explicit_budget = [&](size_t budget) {
        if (host_experts_limit_gib <= 0) {
            return;
        }
        const size_t gib = 1024ull * 1024ull * 1024ull;
        const long long set_gib_up = (long long) ((total + gib - 1) / gib);
        const size_t covered = budget < total ? budget : total;
        const double cov_pct = total > 0 ? 100.0 * (double) covered / (double) total : 0.0;
        const double avail_mib = (double) avail / (1024.0 * 1024.0);
        const double avail_gib = (double) avail / (double) gib;
        char msg[640];
        snprintf(msg, sizeof(msg),
                 "-lme %lld (%.1f GiB) against a host expert set of %.1f MiB (%.2f GiB): would cover %.1f %% of "
                 "the set%s; -lme %lld (%.1f GiB) would cover the whole set (a MIRROR).  Available memory: "
                 "%.1f MiB (%.1f GiB)%s.",
                 (long long) host_experts_limit_gib, (double) budget / (double) gib,
                 (double) total / (1024.0 * 1024.0), (double) total / (double) gib,
                 cov_pct, budget >= total ? " (the whole set)" : "",
                 set_gib_up, (double) set_gib_up,
                 avail_mib, avail_gib,
                 avail > 0 && budget >= avail ? " -- NOT less than the available memory; the pin is still "
                                                 "honoured in full, but an allocation may be refused" : "");
        LLAMA_LOG_WARN("%s: host expert budget: %s\n", __func__, msg);
    };
    // `-lme N` with N below the host expert set spends the budget PER EXPERT (the pool), not per tensor: a
    // whole-tensor pinned master is the wrong shape for a partial budget, because MoE routing is spread across
    // every layer, so no single tensor is hot (measured: 8 064 MiB of pinned whole tensors = 505 prefill / 50
    // decode against 713 / 57 for a 9 331 MiB pool at 2 devices, and the pool reads its residents in place
    // since MOE_HOST_POOL_COLD_MULTIDEV).  At or above the set it is the fit case, where a pinned master wins
    // decode outright (1105 / 72).
    auto put = [](size_t b) { return (double) b / (1024.0 * 1024.0); };
    char policy[512];
    // The tier for a partial budget.  Default: per EXPERT (the pool) below 90 % of the host expert set, whole
    // TENSORS at or above it.  Measured anchors (2 devices, 35B-A3B, see `wip/host-expert-eager-push/
    // P5-RESULTS.md` §7): at 86 % of the bytes the two shapes tie on decode (65.6 pool against 65.7 tensors)
    // while the pool is far better prefill; at 100 % the whole-tensor tier wins decode outright (71.9 against
    // 63.9), because only a pinned *master* gets the single-launch staging branch and the native fill.  The
    // exact crossover was not swept -- `MOE_HOST_TIER=pool|tensor` forces either shape, which is the A/B arm.
    // wip/host-expert-pool-surplus: the POOL is the mechanism at every budget.  Its per-tensor slot count comes
    // from the budget, and the pool lays itself out as "the complement of the arena first, then the hottest
    // arena-resident experts while capacity remains" -- so a budget that only covers the complement stays a
    // bounded complement, and a budget that covers the whole set turns it into a mirror (i.e. `pinned`'s memory
    // and transport, measured 19 % better prefill than a pinned master and within 0.4-3 % on decode).  The
    // whole-tensor pinned-master tier is therefore only the explicit `--host-experts pinned` / MOE_HOST_TIER=tensor
    // escape hatch.
    const char * tier_env = getenv("MOE_HOST_TIER");
    const bool force_tensor = tier_env != nullptr && strcmp(tier_env, "tensor") == 0;
    const bool pinned_masters = force_tensor || host_experts_mode == LLAMA_HOST_EXPERTS_MODE_PINNED;
    if (!pinned_masters) {
        for (const auto & c : cands) {
            host_experts_holes.insert(c.name);
        }
        // `auto` in the fit band spends the WHOLE set (that is the mirror = `pinned`'s memory); in the not-fitting
        // band it keeps the historical `MOE_HOST_POOL_FRAC` sizing, which the pool derives on its own.
        // `-lme mirror` (-2): the WHOLE set, stated rather than inferred.  It is the same bytes `auto` lands on
        // in the fit band, but with no MOE_HOST_LIMIT_FRAC and no MOE_HOST_POOL_RAM_PCT in the path -- an
        // explicit request is the operator's call, and a mirror that does not fit is a consequence of it.
        const bool   lme_mirror = host_experts_limit_gib == -2;
        const size_t budget = host_experts_limit_gib > 0
                            ? (size_t) host_experts_limit_gib * 1024ull * 1024ull * 1024ull
                            : lme_mirror ? total
                            : (total <= auto_cap ? total
                                                 : (auto_cap > 0 ? auto_cap : total));
        host_experts_cap_bytes = budget;
        report_explicit_budget(budget);
        if (host_expert_master_mapped()) {
            host_experts_pool_holes = true;
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                // r273: only `-lme N` / `-lme mirror` is the operator's own number.  `auto`'s resolution is
                // DERIVED (it applied MOE_HOST_LIMIT_FRAC here, but the pool's own ceiling still gets to speak
                // for it), and an explicit budget is honoured in full.
                ggml_backend_dev_moe_cache_set_host_pool_budget(d, budget, host_experts_limit_gib > 0 || lme_mirror);
                ggml_backend_dev_moe_cache_set_host_pool(d, true);
            }
        }
        // THE REQUEST, not the layout.  The loader runs before a single pool exists, so it cannot know what
        // the pool will end up holding -- a derived budget is still subject to MOE_HOST_POOL_RAM_PCT when the
        // first table is built.  Claiming "a MIRROR" here was a claim about the future that the pool then
        // contradicted (field case: `-lme 70` against a 54 750 MiB set on a 91 GiB box printed MIRROR and
        // realised 95.3 %).  The pool prints the RESOLVED layout once, at WARN, when the first table is built.
        // `-lme mirror` is the exception: it names the REQUEST explicitly, so its line says MIRROR.
        const char * how = lme_mirror
                             ? "the whole host expert set, stated explicitly -- a MIRROR (every expert resident); "
                               "no MemAvailable ceiling applies to a budget you asked for"
                             : budget >= total
                             ? "the whole host expert set -- a mirror IF the pool can hold it (the pool reports "
                               "its RESOLVED coverage when it is built)"
                             : "the arena's complement, plus mirrored residents while capacity lasts";
        const char * not_applied = host_expert_master_mapped() ? ""
            : " -- NOT APPLIED: this platform has no usable mmap, so the host experts are a materialised copy";
        if (lme_mirror) {
            snprintf(policy, sizeof(policy),
                     "-lme mirror -> a pinned per-EXPERT pool of a %.1f MiB mirror of a %.1f MiB host expert set: "
                     "%s%s", put(budget), put(total), how, not_applied);
        } else if (host_experts_limit_gib > 0) {
            snprintf(policy, sizeof(policy),
                     "-lme %lld -> a pinned per-EXPERT pool of %.1f MiB of %.1f MiB: %s, ranked by the heat "
                     "prior (the masters stay in the model mapping)%s", (long long) host_experts_limit_gib,
                     put(budget), put(total), how, not_applied);
        } else {
            snprintf(policy, sizeof(policy),
                     "auto -> a pinned per-EXPERT pool of %.1f MiB of %.1f MiB (available %.1f MiB = %.1f GiB): "
                     "%s%s", put(budget), put(total), put(avail), (double) avail / (1024.0 * 1024.0 * 1024.0), how,
                     not_applied);
        }
        host_experts_policy = policy;
        LLAMA_LOG_INFO("%s: host experts: %s\n", __func__, host_experts_policy.c_str());
        return;
    }
    if (host_experts_limit_gib > 0) {
        cap = (size_t) host_experts_limit_gib * 1024ull * 1024ull * 1024ull;
        snprintf(policy, sizeof(policy),
                 "-lme %lld -> budget %.1f MiB covers the whole host expert set, so it is spent on whole tensors "
                 "in descending hotness (the fit case: a pinned master is the fastest decode transport)",
                 (long long) host_experts_limit_gib, put(cap));
    } else if (host_experts_mode == LLAMA_HOST_EXPERTS_MODE_PINNED) {
        cap = SIZE_MAX;
        snprintf(policy, sizeof(policy), "host_experts_mode=PINNED -> the whole host expert set");
    } else if (avail == 0) {
        cap = SIZE_MAX;
        snprintf(policy, sizeof(policy), "auto: MemAvailable unknown -> the whole host expert set");
    } else if (total <= auto_cap) {
        cap = total;
        snprintf(policy, sizeof(policy),
                 "auto: the host expert set (%.1f MiB) fits %d%% of MemAvailable (%.1f MiB) -> pin all of it",
                 put(total), frac, put(auto_cap));
    } else {
        cap = 0;
        snprintf(policy, sizeof(policy),
                 "auto: the host expert set (%.1f MiB) does NOT fit %d%% of MemAvailable (%.1f MiB) -> no pinned "
                 "master; every host expert stays in the model mapping and the bounded pinned pool serves the "
                 "reads (size it with MOE_HOST_POOL_MIB/MOE_HOST_POOL_FRAC)",
                 put(total), frac, put(auto_cap));
    }
    host_experts_policy = policy;
    if (cap > 0) {
        report_explicit_budget(cap);
    }

    if (cap == 0) {
        // The not-fitting band: today's pool-backed master (pageable), which is the mode the pool exists for.
        // EVERY candidate is a hole -- without this the per-tensor decision would fall through to the pinned
        // default and pin the whole set, which is exactly what this branch exists to avoid.
        for (const auto & c : cands) {
            host_experts_holes.insert(c.name);
        }
        if (host_expert_master_mapped()) {
            host_experts_pool_holes = true;
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                ggml_backend_dev_moe_cache_set_host_pool(ggml_backend_dev_get(i), true);
            }
        }
        LLAMA_LOG_INFO("%s: host experts: %s\n", __func__, host_experts_policy.c_str());
        return;
    }

    // --- 3. rank by the persisted heat prior, then take what fits --------------------------------
    ggml_backend_dev_t heat_dev = nullptr;
    if (!files.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (d != nullptr && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                ggml_backend_dev_moe_heat_open(d, files.front()->path().c_str());
                if (heat_dev == nullptr) {
                    heat_dev = d;
                }
            }
        }
    }
    if (heat_dev != nullptr) {
        for (auto & c : cands) {
            const int64_t s = ggml_backend_dev_moe_heat_score(heat_dev, c.layer, c.name.c_str(), c.n_experts, c.host_bytes);
            if (s >= 0) {
                c.score = s;
                host_experts_heat_seen = true;
            }
        }
    }
    if (host_experts_heat_seen) {
        std::stable_sort(cands.begin(), cands.end(), [](const cand_t & a, const cand_t & b) {
            return a.score > b.score;
        });
    }

    size_t planned = 0;
    size_t n_pinned = 0;
    for (const auto & c : cands) {
        if (planned + c.nbytes > cap) {
            host_experts_holes.insert(c.name);   // stays in the model mapping; a smaller one below may still fit
            continue;
        }
        host_experts_pinned.insert(c.name);
        planned += c.nbytes;
        ++n_pinned;
    }
    host_experts_cap_bytes = cap;

    // Holes keep the read-only model mapping and are served either by the bounded pinned pool or, when the
    // budget is spent, by the per-table bounce ring (the page cache as the source).  The pool is only given
    // what the budget has left, so `-lme` stays a cap on the whole non-swappable tier rather than a floor.
    // An explicit `MOE_HOST_POOL=1` / `MOE_HOST_POOL_MIB=N` still forces it on -- that is the A/B arm for
    // "the same budget spent per EXPERT (the pool) instead of per TENSOR (a pinned master)".
    if (!host_experts_holes.empty() && host_expert_master_mapped()) {
        // The spare is normally smaller than one host expert tensor (a whole tensor is 90-176 MiB, and the
        // budget buys whole tensors), so it cannot fund a useful pool -- and a pool that fits a small fraction
        // of the holes buys nothing (measured: a 512 MiB or 1 GiB pool is indistinguishable from none).  The
        // holes therefore read the page cache directly through the per-table bounce ring.  An explicit
        // `MOE_HOST_POOL=1` / `MOE_HOST_POOL_MIB=N` still turns the pool on, which is the A/B arm for "the
        // same RAM spent per EXPERT (a pool) instead of per TENSOR (a pinned master)".
        host_experts_pool_holes = getenv("MOE_HOST_POOL") != nullptr || getenv("MOE_HOST_POOL_MIB") != nullptr;
        if (host_experts_pool_holes) {
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                ggml_backend_dev_moe_cache_set_host_pool(ggml_backend_dev_get(i), true);
            }
        }
    }

    snprintf(policy, sizeof(policy),
             "%.1f of %.1f MiB pinned (%zu of %zu tensors, %s); %.1f MiB pageable%s",
             put(planned), put(total), n_pinned, cands.size(),
             host_experts_heat_seen ? "descending hotness" : "model tensor order (no heat prior)",
             put(total - planned),
             host_experts_pool_holes ? " via the bounded pinned pool" : " (per-table bounce ring)");
    host_experts_policy += ": ";
    host_experts_policy += policy;
    LLAMA_LOG_INFO("%s: host experts: %s\n", __func__, host_experts_policy.c_str());
}

void llama_model_loader::report_host_expert_placement() {
    // wip/apu-expert-gtt P2: the GTT expert store's census, once per load, through the device that owns it (the
    // backend knows the region's realised extent, its registration mode and its huge-page granularity; the
    // loader knows how many slots it placed and how many bytes it read in).
    if (host_experts_store_buft != nullptr) {
        ggml_backend_dev_t store_dev = ggml_backend_buft_get_device(host_experts_store_buft);
        if (store_dev != nullptr) {
            ggml_backend_dev_gtt_store_report(store_dev, host_experts_store_filled,
                                              host_experts_store_tables, host_experts_store_slots);
        }
    }
    if (host_experts_total_bytes == 0 && host_experts_pinned.empty() && host_experts_holes_bytes == 0) {
        return;
    }
    // Always at WARN: a user must be able to see which tier they got.  The pageable fallback costs about half
    // the decode throughput and the only other warning (0008's PINNED HOST ALLOCATION FAILED) fires when a
    // pinned allocation is refused, not when the policy chose not to pin.
    //
    // issue #274: it used to be INFO, which is INVISIBLE at the default verbosity (common/log.cpp maps
    // GGML_LOG_LEVEL_INFO to LOG_LEVEL_TRACE against a default threshold of LOG_LEVEL_INFO).  The reporter
    // could see only the WARN lines -- the failures -- and not one of the decisions that produced them.
    const double mib = 1024.0 * 1024.0;
    std::string src = "";
    if (host_experts_sourceable > 0) {
        // The pool is built per host tensor from this registration; a mismatch against the pageable tensor
        // count is the first thing a "the pool never appears" report needs to know.
        src = format(", %zu/%zu pool sources registered", host_experts_sources, host_experts_sourceable);
        if (host_experts_sources < host_experts_sourceable) {
            src += " -- the unregistered tensors cannot use the pool (their buffer names no device); the "
                   "per-table bounce ring serves them";
        }
    }
    LLAMA_LOG_WARN("%s: host experts: pinned %.1f MiB of %.1f MiB (cap %s), pageable %.1f MiB%s%s; %s\n", __func__,
                   (double) host_experts_pinned_bytes / mib,
                   (double) host_experts_total_bytes / mib,
                   host_experts_cap_bytes == SIZE_MAX ? "none (the whole set)"
                       : (host_experts_cap_bytes == 0 ? "0 (mapping + pool)"
                                                      : format("%.1f MiB", (double) host_experts_cap_bytes / mib).c_str()),
                   (double) host_experts_holes_bytes / mib, src.c_str(),
                   host_experts_plan_done && !host_expert_master_mapped() && host_experts_holes_bytes > 0
                       ? " -- realised as the PINNED host master, because this platform builds no model mapping "
                         "(the `pageable` figure above is the plan's hole set, not the backing)"
                       : "",
                   host_experts_policy.empty() ? "legacy mode-keyed placement" : host_experts_policy.c_str());

    // TODO #333: the tier's residency is decided HERE, not by `--load-mode`, and a host tier is wired by
    // necessity -- so say it once, where the tier is reported, instead of letting an operator conclude that the
    // load mode's `mlock` is what keeps the host experts resident (or that leaving it off lets them be reclaimed
    // under the device).  What `mlock` does buy is the tensors the CPU reads (a CPU-only or partly CPU-offloaded
    // run) and the load itself; those are ordinary mapped tensors and are pinned by the loader.
    LLAMA_LOG_INFO("%s: the host-expert tier is PINNED BY NECESSITY whatever --load-mode says: an RDNA GPU has "
                   "no XNACK, so a device read of a host-resident expert must come from a page the kernel has "
                   "already made resident (%s), and every device read of the tier is served from it.  "
                   "`--load-mode mlock`/`mmap+mlock` therefore adds nothing for the host experts -- the pin it "
                   "buys belongs to the tensors the CPU reads (a CPU-only or partly CPU-offloaded run) and to "
                   "the load itself.\n", __func__,
                   host_experts_holes_bytes > 0 ? "the bounded pinned pool in front of the pageable hole set"
                                               : "the pinned host master (ROCm_Host)");
}

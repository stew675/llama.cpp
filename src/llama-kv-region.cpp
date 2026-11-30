// The KV cache's region providers -- see `llama-kv-region.h` for what this file is and why it is its own TU
// (patch-restructure T5; split into one TU per block at T7).  Moved VERBATIM out of `src/llama-kv-cache.cpp`;
// no behaviour changed.  This file is block 14's; the two other groups T5 had parked here moved to their own
// TUs, because a block's patch may carry only its own code: the DERIVED kq mask (block 05) to
// `llama-kv-mask.cpp` and sequence PARKING (block 12) to `llama-kv-park.cpp`.

#include "llama-kv-region.h"

#include "llama-kv-cache.h"
#include "llama-context.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "ggml-qsa.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>  // std::runtime_error (MSVC's STL does not pull it in; issue #406)

//
// wip/kv-residency (TODO #117): provider P1 for the KV cache -- a growable VMM region instead of one
// `cudaMalloc` of the whole context.
//
// The KV buffer is allocated BEFORE the movable-boundary slab exists, so `SLAB_INIT` maps `free VRAM -
// reserve` and every token of context comes out of the MoE expert arena 1:1.  A region reserves the KV's VA
// up front and maps physical only for the cells a run reaches, which keeps that arithmetic exact at any
// context length without touching a kernel: the region's base never moves, so a captured graph's baked
// pointers stay valid, and the graph's existing "view is [0, n_kv) cells" contract is exactly the mapped
// extent.
//
// Gated OFF (`LLAMA_KV_REGION=1` enables).  When the backend cannot provide a region -- no VMM, a driver
// refusal, or no such hook at all -- the plain device buffer type is used and the numbers are the old ones.
//

// `n_cells` = the PADDED extent the graph's views use (what must be MAPPED); `n_used` = the cells that
// actually exist (the windowed KV's spill boundary follows THIS -- issue #314 F7).

// Is the region PROVIDER usable at all?  Default yes: the buffer type is only ever taken when a window is
// actually asked for (`--kv-window`, or its `LLAMA_KV_RESIDENT_CELLS` alias), so the default path is the plain device buffer and this
// switch exists for A/B testing and bisection.  `LLAMA_KV_REGION=0` disables the provider outright.
bool llama_kv_region_enabled() {
    static const bool on = [] {
        const char * s = getenv("LLAMA_KV_REGION");
        return s == nullptr || s[0] == '\0' || strcmp(s, "0") != 0;
    }();
    return on;
}

// The backend reg a device's KV-region proc addresses hang off, or nullptr when the device has none.  A Meta
// (tensor-split) device carries no reg of its own (`device->reg == NULL`), so `ggml_backend_dev_backend_reg`
// must not be fed to `ggml_backend_reg_get_proc_address` for it: every caller below reads nullptr as "the
// backend does not provide this", which is how the window is DECLINED on a tensor split instead of aborting
// inside an assert.  (A Meta device could not host a per-device VMM region anyway: the window is one VA range
// per device, and a tensor split combines the plain buffer types.)
ggml_backend_reg_t llama_kv_region_dev_reg(ggml_backend_dev_t dev) {
    return dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
}

// TODO #124: a Meta (tensor-split) device has no reg of its own (`device->reg == NULL`), so a backend question
// that is not about a per-device buffer type -- the spill ceiling (process-global), the H2D link constant, the
// pinned-RAM reserve -- is asked on the Meta device's FIRST child.  Every child is the same backend, and none
// of these three numbers is per device.  (A per-device buffer type is a different matter: it is built by
// `ggml_backend_meta_kv_region_buft`, one region per child, and never by handing the Meta device to the CUDA
// proc.)
static ggml_backend_reg_t llama_kv_region_answer_reg(ggml_backend_dev_t dev) {
    if (dev != nullptr && ggml_backend_dev_is_meta(dev)) {
        dev = ggml_backend_meta_dev_n_devs(dev) > 0 ? ggml_backend_meta_dev_simple_dev(dev, 0) : nullptr;
    }
    return llama_kv_region_dev_reg(dev);
}

// The backend's region buffer type WITHOUT a window (`cells = 0`, the O1 shape).  Only the `--fit` probe uses
// it: the fit identifies the KV's share of the device tier by this buffer TYPE, and the probe context is a
// `no_alloc` one (so it declines a window), which would otherwise leave the fit unable to see the KV at all --
// and then it reports an over-budget config and aborts instead of sizing the window.  No batch ever runs on a
// probe context, so O1's KNOWN LIMIT (the slab takes the uncommitted VRAM) cannot bite.
typedef ggml_backend_buffer_type_t (*llama_kv_region_buft_fn)(ggml_backend_dev_t dev);

bool g_kv_region_probe = false;

ggml_backend_buffer_type_t llama_kv_region_buft(ggml_backend_dev_t dev) {
    if (!llama_kv_region_enabled() || dev == nullptr) {
        return nullptr;
    }
    if (ggml_backend_dev_is_meta(dev)) {
        // TODO #124: a tensor split needs the Meta build of the same buffer type (one region per child); it
        // declines unless every child answers.
        return ggml_backend_meta_kv_region_buft(dev, 0);
    }
    ggml_backend_reg_t reg = llama_kv_region_dev_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    auto fn = (llama_kv_region_buft_fn) ggml_backend_reg_get_proc_address(reg,
            "ggml_backend_cuda_kv_region_buft");
    return fn != nullptr ? fn(dev) : nullptr;
}


// wip/kv-residency (TODO #118) A2: the same buffer type with the windowed KV -- the newest `cells` cells of
// the used extent are in VRAM, everything older in pinned system RAM.

ggml_backend_buffer_type_t llama_kv_region_buft_split(ggml_backend_dev_t dev, size_t cells) {
    if (!llama_kv_region_enabled() || dev == nullptr || cells == 0) {
        return nullptr;
    }
    if (ggml_backend_dev_is_meta(dev)) {
        // TODO #124: the Meta build of the windowed buffer type (one region per child, every child at the SAME
        // `cells`).  A cell index means the same cell on every device, so a per-device W is not a thing.
        return ggml_backend_meta_kv_region_buft(dev, cells);
    }
    ggml_backend_reg_t reg = llama_kv_region_dev_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    auto fn = (llama_kv_region_buft_split_fn) ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_cuda_kv_region_buft_split");
    return fn != nullptr ? fn(dev, cells) : nullptr;
}

// wip/kv-residency (TODO #118) B-A: the ATTENDANCE POOL's pinned host MIRROR buffer type.  It is a
// device-carrying buffer type whose allocation is pinned host memory (a discrete device reports `is_host`
// false, so the scheduler still places the KV's writer and the FA read on the GPU).  Same proc-address
// discipline as the region: a backend that does not answer declines the pool.
typedef ggml_backend_buffer_type_t (*llama_kv_pool_mirror_buft_fn)(ggml_backend_dev_t dev);

ggml_backend_buffer_type_t llama_kv_pool_mirror_buft(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return nullptr;
    }
    ggml_backend_reg_t reg = llama_kv_region_dev_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    auto fn = (llama_kv_pool_mirror_buft_fn) ggml_backend_reg_get_proc_address(reg,
            "ggml_backend_cuda_kv_pool_mirror_buft");
    return fn != nullptr ? fn(dev) : nullptr;
}

// `--kv-attendance-pool` (alias `--kv-region-pool`): the attendance pool ON/OFF (0 = off).  Page = one
// indexer block (`compress_ratio` cells), so the pool is `ceil(cells / page)` slots.
// The request arrives as an int32: -1 = `auto`, 0 = off, N = N cells.  `auto` is a FITTABILITY decision --
// the pool only pays when the context does not fit without it -- and nothing sizes it yet, so `auto` does
// not take the pool (that is r193-r245's default: the old env var defaulted to unset, i.e. off).  The
// startup line below says so once, so `auto` is never silent about it.
// The attendance pool is a DISTINCT-memory design: a pinned host mirror plus a compact device pool filled by
// DMA, resolved through a page table.  It BUYS device memory back by moving the authoritative KV to the host,
// so it only has a meaning where the host and the device are different tiers.  On a shared host/device pool
// (an integrated GPU -- the RDNA3.5 parts this delivery validates, gfx1151) they are one: the KV is already
// in the memory the GPU reads, there is nothing to buy back, and the resolve has no two-tier model to be
// correct against (measured 2026-11-08: with the WHOLE cache resident the verify oracle reports ~93 million
// byte mismatches against the pool's own mirror and each run gives a different text).  So the pool is NOT
// SUPPORTED there -- refused by design, one line, placement unchanged (TODO #300, retired in r264; the window
// (Goal A) and the sparse decode arm are unaffected and validated on the same box).
bool kv_pool_shared_pool_device(const llama_model & model) {
    for (uint32_t il = 0; il < model.hparams.n_layer_all; ++il) {
        if (!model.hparams.has_kv(il)) {
            continue;
        }
        const ggml_backend_dev_t dev = model.dev_layer(il);
        if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return true;
        }
    }
    return false;
}

uint32_t kv_pool_cells_request(int32_t req) {
    // 0 = off; anything else = ON.  The pool's SIZE is derived from the model below (one decode band of the
    // indexer working set) and is deliberately not a user knob: a numeric request only ever made the cache
    // bigger for a measured +1 point of hit rate, and `auto` had nothing to size it (TODO #313, closed r247).
    return req != 0 ? 1u : 0u;
}

// wip/kv-residency (TODO #118): the windowed KV's resident window, in CELLS.  0/unset = off.
//
// The resident window is the LAST `W` cells of the context, so the spill is the low cells [0, kv_size - W).
// A3 (this session) makes `W` a decision `--fit` can take instead of the user's arithmetic:
//   - a number         -> that window, exactly as before;
//   - `auto`           -> `--fit` sizes it (`llama_kv_region_set_resident_cells` below).  Without `--fit`
//                         there is nobody to decide, so the cache declines the window and says so;
//   - unset / 0        -> no window (today's fully resident cache, today's OOM).
// `--kv-window N` / `LLAMA_KV_RESIDENT_CELLS` (the option's deprecated alias): the REQUEST, in cells.
// 0 = nothing asked (the env alias may still speak), -1 = `auto` (fit decides), N = N cells.  A process
// global, like the fit's decision below and for the same reason: `common_params_fit` runs before any context
// exists, and one W covers every KV cache the process creates.
static int32_t  g_kv_resident_cells_request = 0;

void llama_kv_region_set_window_request(int32_t req) {
    g_kv_resident_cells_request = req;
}

// The legacy `LLAMA_KV_RESIDENT_CELLS` env var, still honoured as `--kv-window`'s deprecated alias (it is
// named in shipped scripts and gate invocations).  `auto` = fit sizes it.
static uint32_t kv_split_resident_cells_env() {
    const char * e = getenv("LLAMA_KV_RESIDENT_CELLS");
    if (e == nullptr || e[0] == '\0') {
        return 0u;
    }
    static bool warned = false;
    if (!warned) {
        warned = true;
        LLAMA_LOG_WARN("%s: LLAMA_KV_RESIDENT_CELLS is the deprecated alias of --kv-window; prefer "
                       "--kv-window %s\n", __func__, strcmp(e, "auto") == 0 ? "auto" : e);
    }
    if (strcmp(e, "auto") == 0) {
        return UINT32_MAX;
    }
    return (uint32_t) strtoul(e, nullptr, 10);
}

// The fit-produced window (`--fit` with `--kv-window auto`), 0 = none decided.  A process
// global on purpose: `common_params_fit` runs before the contexts exist and hands the decision down here,
// and one W covers every KV cache the process creates (the A2 rule: one window for every tensor and
// cache).
static uint32_t g_kv_resident_cells_override = 0;
// ...and whether that 0 is a DECISION (`auto` sized by the fit: the KV fits fully resident, keep it) or just
// "nothing set".  Without the second flag the cache cannot tell them apart, and it reported "--fit did not
// run" after the fit had decided exactly that.
static bool     g_kv_resident_cells_decided  = false;

void llama_kv_region_set_resident_cells(uint32_t cells) {
    g_kv_resident_cells_override = cells;
    g_kv_resident_cells_decided  = true;
}

bool llama_kv_region_resident_cells_decided(uint32_t * cells) {
    if (!g_kv_resident_cells_decided) {
        return false;
    }
    if (cells != nullptr) {
        *cells = g_kv_resident_cells_override;
    }
    return true;
}

bool llama_kv_region_is_enabled(void) {
    return llama_kv_region_enabled();
}

// UINT32_MAX = `auto`: fit sizes it (see above).
// `--fit`'s measurement context: take a region buffer even with no window, purely so the fit can identify
// the KV.  Never set by the runtime; a probe context allocates no window and runs no batch.
void llama_kv_region_set_probe(bool on) {
    g_kv_region_probe = on;
}

uint32_t llama_kv_region_resident_cells_requested(void) {
    if (g_kv_resident_cells_override != 0) {
        return g_kv_resident_cells_override;
    }
    if (g_kv_resident_cells_request < 0) {
        return UINT32_MAX;   // `--kv-window auto`: fit owns the number
    }
    if (g_kv_resident_cells_request > 0) {
        return (uint32_t) g_kv_resident_cells_request;
    }
    return kv_split_resident_cells_env();   // default 0 = off; the legacy alias may still speak
}

// How much pinned host RAM the spill may take (bytes), 0 = no ceiling / unknown.  The backend owns the
// number (`LLAMA_KV_SPILL_RAM_PCT` % of MemAvailable, shared by every cache in the process).
typedef size_t (*llama_kv_spill_budget_fn)(void);

typedef float (*llama_kv_link_gbps_fn)(ggml_backend_dev_t dev);

// The PCIe link constant every spill cost model divides by: the backend's own calibrated H2D number
// (~28.8 GB/s when the campaign was written, ~55 GB/s after the 2026-10 PCIe rework).  0 = unknown.
static float llama_kv_region_link_gbps(ggml_backend_dev_t dev) {
    ggml_backend_dev_t adev = dev;
    if (adev != nullptr && ggml_backend_dev_is_meta(adev)) {
        // the calibration initialises a backend, so it must be asked on a real device, never on the Meta wrapper
        adev = ggml_backend_meta_dev_n_devs(adev) > 0 ? ggml_backend_meta_dev_simple_dev(adev, 0) : nullptr;
    }
    ggml_backend_reg_t reg = llama_kv_region_answer_reg(adev);
    if (reg == nullptr) {
        return 0.0f;
    }
    auto fn = (llama_kv_link_gbps_fn) ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_cuda_kv_region_link_gbps");
    return fn != nullptr ? fn(adev) : 0.0f;
}

// What a spilled cell COSTS per decode step: the device's in-place read rate for a host-location mapping.
// Nothing is copied for a spilled cell -- the attention kernel loads it over PCIe -- so the cost is that read
// path's rate, which is its own measurement (on gfx1201 it lands at the link's ~28-29 GB/s; a card that reads
// its aperture below its DMA rate lands far lower, and that is the case issue #313 reports).  0 = not
// measurable, and the caller then quotes the link rate and says so.
typedef float (*llama_kv_spill_read_gbps_fn)(ggml_backend_dev_t dev);

static float llama_kv_region_spill_read_gbps(ggml_backend_dev_t dev) {
    ggml_backend_dev_t adev = dev;
    if (adev != nullptr && ggml_backend_dev_is_meta(adev)) {
        adev = ggml_backend_meta_dev_n_devs(adev) > 0 ? ggml_backend_meta_dev_simple_dev(adev, 0) : nullptr;
    }
    ggml_backend_reg_t reg = llama_kv_region_answer_reg(adev);
    if (reg == nullptr) {
        return 0.0f;
    }
    auto fn = (llama_kv_spill_read_gbps_fn) ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_cuda_kv_region_spill_read_gbps");
    return fn != nullptr ? fn(adev) : 0.0f;
}

typedef void (*llama_kv_spill_reserve_fn)(size_t bytes);

// What is left of the pinned-spill ceiling for a NEW cache to plan, in bytes (SIZE_MAX = no ceiling).
size_t llama_kv_region_spill_budget(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = llama_kv_region_answer_reg(dev);
    if (reg == nullptr) {
        return SIZE_MAX;
    }
    auto fn = (llama_kv_spill_budget_fn) ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_cuda_kv_region_spill_ram_budget");
    return fn != nullptr ? fn() : SIZE_MAX;
}

// Account this cache's planned worst-case spill against that ceiling.
void llama_kv_region_spill_reserve(ggml_backend_dev_t dev, size_t bytes) {
    if (bytes == 0) {
        return;
    }
    ggml_backend_reg_t reg = llama_kv_region_answer_reg(dev);
    if (reg == nullptr) {
        return;
    }
    auto fn = (llama_kv_spill_reserve_fn) ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_cuda_kv_region_spill_ram_reserve");
    if (fn != nullptr) {
        fn(bytes);
    }
}

// What a spilled cell costs per decode step, on EVERY device (issue #314 F4).
//
// Nothing is copied for a spilled cell: the attention kernel loads it from the host-location mapping IN PLACE,
// over that device's PCIe link, so the per-step cost is the read rate of each device's own aperture.  On a
// tensor split every child keeps its own slice of the window and the children read IN PARALLEL, so the wall
// time is `max_i(share_i x spill_bytes / rate_i)` for the split's shares `share_i` -- not
// `spill_bytes / rate_0`, which charged the whole spill at one card's rate (about 2x too pessimistic on the
// 60/40 pair in #314) and never calibrated the other cards at all.

llama_kv_spill_cost llama_kv_region_spill_cost(const llama_model & model, size_t spill_bytes) {
    llama_kv_spill_cost cost;

    std::vector<ggml_backend_dev_t> devs;
    const ggml_backend_dev_t kv_dev = model.dev_layer(0);
    if (kv_dev == nullptr) {
        return cost;
    }
    if (ggml_backend_dev_is_meta(kv_dev)) {
        const size_t n = ggml_backend_meta_dev_n_devs(kv_dev);
        for (size_t i = 0; i < n; ++i) {
            devs.push_back(ggml_backend_meta_dev_simple_dev(kv_dev, i));
        }
    } else {
        devs.push_back(kv_dev);
    }
    if (devs.empty()) {
        return cost;
    }

    // the loader shards the KV along the head axis by the same ratio it shards the weights by, so the split's
    // shares are the weights' shares; even when tensor_split is unset (which means even)
    std::vector<double> share(devs.size(), 1.0 / (double) devs.size());
    const float * ts = model.tensor_split();
    if (devs.size() > 1 && ts != nullptr) {
        double sum = 0.0;
        for (size_t i = 0; i < devs.size(); ++i) {
            sum += ts[i] > 0.0f ? (double) ts[i] : 0.0;
        }
        if (sum > 0.0) {
            for (size_t i = 0; i < devs.size(); ++i) {
                share[i] = ts[i] > 0.0f ? (double) ts[i] / sum : 0.0;
            }
        }
    }

    char buf[192];
    for (size_t i = 0; i < devs.size(); ++i) {
        const float r = llama_kv_region_spill_read_gbps(devs[i]);
        if (!cost.text.empty()) {
            cost.text += devs.size() == 2 ? " and " : ", ";
        }
        if (r <= 0.0f) {
            snprintf(buf, sizeof(buf), "device %zu could not be calibrated", i);
            cost.text += buf;
            continue;
        }
        cost.any = true;
        const double ms = (double) spill_bytes * share[i] / ((double) r * 1e6);
        cost.ms = cost.any ? std::max(cost.ms, ms) : ms;
        if (devs.size() == 1) {
            snprintf(buf, sizeof(buf), "%.1f GB/s in place, calibrated", (double) r);
        } else {
            snprintf(buf, sizeof(buf), "%.1f GB/s on device %zu (%.0f %% of the split, its share of the "
                     "worst case in %.1f ms)", (double) r, i, 100.0 * share[i], ms);
        }
        cost.text += buf;
    }
    return cost;
}

// The grow hook is the same for every device, so resolve it once.
llama_kv_region_grow_fn llama_kv_region_grow_hook() {
    static llama_kv_region_grow_fn fn = nullptr;
    static bool done = false;
    if (!done) {
        done = true;
        if (llama_kv_region_enabled()) {
            for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
                ggml_backend_reg_t reg = ggml_backend_reg_get(i);
                fn = (llama_kv_region_grow_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_region_grow");
                if (fn != nullptr) {
                    break;
                }
            }
        }
    }
    return fn;
}

// wip/adaptive-kv-stream-comparison (DESIGN §2.5): the overlapped KV stage's declare hook, resolved exactly like
// the grow hook above.  It is null on a build whose backend does not export it, and on a cache that is not
// windowed the caller never asks (llama_memory_context_i::kv_stage_active).
llama_kv_stage_declare_fn llama_kv_stage_declare_hook() {
    static llama_kv_stage_declare_fn fn = nullptr;
    static bool done = false;
    if (!done) {
        done = true;
        if (llama_kv_region_enabled()) {
            for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
                ggml_backend_reg_t reg = ggml_backend_reg_get(i);
                fn = (llama_kv_stage_declare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_stage_declare");
                if (fn != nullptr) {
                    break;
                }
            }
        }
    }
    return fn;
}

llama_kv_stage_note_write_fn llama_kv_stage_note_write_hook() {
    static llama_kv_stage_note_write_fn fn = nullptr;
    static bool done = false;
    if (!done) {
        done = true;
        if (llama_kv_region_enabled()) {
            for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
                ggml_backend_reg_t reg = ggml_backend_reg_get(i);
                fn = (llama_kv_stage_note_write_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_stage_note_write");
                if (fn != nullptr) {
                    break;
                }
            }
        }
    }
    return fn;
}

void llama_kv_stage_dirty_buffer(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr) {
        return;
    }
    const ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    if (dev != nullptr && ggml_backend_dev_is_meta(dev)) {
        return;   // the stage is declined under a row split (the Meta KV path)
    }
    static llama_kv_stage_dirty_fn fn = nullptr;
    static bool done = false;
    if (!done) {
        done = true;
        if (llama_kv_region_enabled()) {
            for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
                ggml_backend_reg_t reg = ggml_backend_reg_get(i);
                fn = (llama_kv_stage_dirty_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_stage_dirty_buffer");
                if (fn != nullptr) {
                    break;
                }
            }
        }
    }
    if (fn != nullptr) {
        fn(buffer);
    }
}

bool llama_kv_cache::kv_stage_active() const {
    // The overlapped stage needs a window that actually SPILLS: `kv_region` is set only where the per-layer region
    // buft was taken (a refused buft, `-nkvo` and `GGML_HIP_NO_VMM=0` all leave it false) and `kv_resident_cells`
    // is the window itself.  The attendance POOL is not covered -- its fills are indexed-page DMAs inside a resolve
    // node, not a prefix (DESIGN §9.5) -- and under a tensor split the backend declines at the declare hook.
    return kv_region && kv_resident_cells != 0 && !has_kv_pool();
}

// TODO #123: the attendance pool's pinned host mirror grows with the cell watermark too.
llama_kv_pool_grow_fn llama_kv_pool_mirror_grow_hook() {
    static llama_kv_pool_grow_fn fn = nullptr;
    static bool done = false;
    if (!done) {
        done = true;
        for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
            ggml_backend_reg_t reg = ggml_backend_reg_get(i);
            fn = (llama_kv_pool_grow_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_pool_mirror_grow");
            if (fn != nullptr) {
                break;
            }
        }
    }
    return fn;
}

// ---------------------------------------------------------------------------------------------
// the window / attendance-pool placement (patch-restructure T5: moved out of the constructor)
// ---------------------------------------------------------------------------------------------
//
// `kv_size` is the requested cell count, `type_k`/`type_v` the cache types and `no_alloc` the construction flag;
// everything else it needs (`model`, `hparams`, `v_trans`, `other`, `kv_pool_capable`-derived state) is a member
// or is recomputed here.  It decides and STORES the placement -- the window extent, the pool geometry and the
// decline warnings -- exactly as the constructor used to.
void llama_kv_cache::kv_window_setup(uint32_t kv_size, ggml_type type_k, ggml_type type_v, bool no_alloc,
                                           bool offload, uint32_t n_layer, const layer_filter_cb & filter,
                                           bool v_enabled, bool kv_pool_capable, int32_t kv_pool_cells) {
    const bool is_mla = hparams.is_mla();
    // wip/kv-residency (TODO #118) A2: the windowed KV.  The RESIDENT WINDOW is the newest `W` cells of the
    // USED extent (`LLAMA_KV_RESIDENT_CELLS`), so the host/VRAM boundary slides forward as the context fills
    // and a token always attends the newest cells from VRAM.  The spill grows with the used extent up to
    // (kv_size - W) cells, i.e. the VRAM the cache never commits is what the expert arena gets.
    //   Default W = kv_size -> no spill, i.e. today's fully resident cache (the opt-in is what spills).
    //   One W covers every tensor, so each operand's cell geometry has to be uniform across the layers this
    //   cache holds (K and V may differ -- e.g. the mixed K=q8_0 / V=q4_0|q5_1 pair).  Anything else DECLINES
    //   the window -- no spill, today's fit-or-fail -- not a guess.
    if (llama_kv_region_enabled() && other == nullptr && !v_trans && !no_alloc) {
        uint32_t w = llama_kv_region_resident_cells_requested();
        // A window needs a per-device VMM region buffer type, and the backend answers for it through the
        // device's own backend reg.  Under `-sm tensor` the KV lives on the Meta wrapper, whose children are
        // the real devices: the window is the SAME window there (one region per child, every child at the same
        // `cells`, committed at its own cell stride -- see `ggml_backend_meta_kv_region_buft`).  Capability is
        // therefore "this device, or every child of this Meta device, answers" (TODO #124).
        // The lookups follow the REQUEST: a cache that asks for no window (every default cache) has no device
        // plan to read, and `dev_layer` is populated by a real weight load, so asking it here aborted a default
        // cache built without one (the synthetic models in tests/test-kv-cache.cpp).
        const ggml_backend_dev_t kv_dev  = w != 0 ? model.dev_layer(0) : nullptr;
        const bool               kv_meta = kv_dev != nullptr && ggml_backend_dev_is_meta(kv_dev);
        const bool region_capable = kv_dev != nullptr &&
                (!kv_meta ? llama_kv_region_dev_reg(kv_dev) != nullptr
                          : ggml_backend_meta_kv_region_buft(kv_dev, 1) != nullptr);
        // A MIRRORED cache (every device holds the whole thing) is declined: `n_devices x W x cell` of VRAM for
        // one window, and the pinned-spill plan below is per logical cache -- it would under-book the spill by
        // the device count and the run-time pinned-RAM ceiling would then refuse a mapping mid-run.
        const bool kv_mirrored = kv_meta && model.get_split_state_ud.n_devices > 1 &&
                model.kv_cache_split_mirrored();
        if (w == UINT32_MAX) {
            // `LLAMA_KV_RESIDENT_CELLS=auto`: `--fit` owns the sizing (it is the only thing that knows the
            // free-VRAM budget the ARENA also draws on, and the RAM budget the spill draws on).  Three states,
            // and they are not the same thing: the fit decided a window, the fit decided the KV fits fully
            // resident (0 -- keep it, say nothing), or nobody decided (decline, and say why).
            uint32_t decided = 0;
            if (llama_kv_region_resident_cells_decided(&decided)) {
                w = decided;
            } else if (region_capable && !kv_mirrored) {
                LLAMA_LOG_WARN("%s: LLAMA_KV_RESIDENT_CELLS=auto is sized by --fit, which did not run (or could not "
                               "decide); the KV stays fully resident.  Pass the window explicitly "
                               "(LLAMA_KV_RESIDENT_CELLS=<cells>) or run with --fit.\n", __func__);
            }
            // ... and when the device cannot host a region, the message below is the whole story.
        }
        if (w != 0 && kv_mirrored) {
            static bool warned_mirrored = false;
            if (!warned_mirrored) {
                warned_mirrored = true;
                LLAMA_LOG_WARN("%s: the windowed KV was declined: under this tensor split the KV cache is MIRRORED "
                               "on every device (dsv4 / HRM / NemoChonk with LLAMA_NC_TP_ATTN), so one resident window would cost one copy per "
                               "device and the pinned spill would be booked once; the KV stays fully resident.  "
                               "Use one device (or -sm layer) for the window (LLAMA_KV_RESIDENT_CELLS).\n", __func__);
            }
            w = 0;
        }
        // Decline a requested window on a region-less device once, naming the reason, instead of letting the
        // per-layer buft lookup decline it silently.
        if (w != 0 && !region_capable) {
            static bool warned_no_region = false;
            if (!warned_no_region) {
                warned_no_region = true;
                if (kv_meta) {
                    LLAMA_LOG_WARN("%s: the windowed KV was declined: it is one VMM region per device, and on this "
                                   "tensor split at least one device does not provide a region buffer type (all "
                                   "devices must answer, or the window would cover only some of them); the KV "
                                   "stays fully resident (LLAMA_KV_RESIDENT_CELLS).\n", __func__);
                } else {
                    LLAMA_LOG_WARN("%s: the windowed KV is one VMM region per device, and this cache's KV lives on a "
                                   "device that does not provide the region buffer type; the KV stays fully "
                                   "resident (LLAMA_KV_RESIDENT_CELLS).\n", __func__);
                }
            }
            w = 0;
        }
        // A window is a DEVICE region plus a pinned host tail.  A cache that is not device-offloaded
        // (`-nkvo`) is pageable host RAM from end to end -- the per-layer buffer is chosen inside
        // `if (offload)` below -- so there is nothing to window, and leaving the plan set would make
        // `is_streaming()` (and with it qwen4exp's sparse decode arm) and the pinned-RAM spill reserve
        // describe a placement this cache does not have.  Decline it, once, with the reason.
        if (w != 0 && !offload) {
            static bool warned_not_offloaded = false;
            if (!warned_not_offloaded) {
                warned_not_offloaded = true;
                LLAMA_LOG_WARN("%s: the windowed KV was declined: it is one VMM region per device plus a pinned "
                               "host tail, and this cache is not device-offloaded (`-nkvo`: the whole KV is already "
                               "pageable host RAM), so there is nothing to window.  The KV cache is unchanged.\n",
                               __func__);
            }
            w = 0;
        }
        const uint32_t n_tail = (w != 0 && kv_size > w) ? kv_size - w : 0;
        size_t cell_k = 0;
        size_t cell_v = 0;
        size_t cell_sum = 0;
        bool   uniform = n_tail != 0;
        for (uint32_t il = 0; uniform && il < n_layer; ++il) {
            if (!hparams.has_kv(il) || (filter && !filter(il))) {
                continue;
            }
            const size_t ck = ggml_row_size(type_k, hparams.n_embd_k_gqa(il));
            const size_t cv = (!is_mla && v_enabled) ? ggml_row_size(type_v, hparams.n_embd_v_gqa(il)) : 0;
            if (cell_k == 0) {
                cell_k = ck;
                cell_v = cv;
            }
            uniform = ck == cell_k && cv == cell_v;
            if (uniform) {
                cell_sum += ck + cv;
            }
        }
        size_t spill_cap_bytes = 0;   // > 0 when the RAM budget clamped the window
        size_t w_eff = w;
        // The budget and the reserve are the SPILL's, so they are read only when there is a tail to spill.
        // Reading them unconditionally asked the model for `dev_layer(0)` on a cache that has no window at
        // all -- which is every cache by default -- and that lookup throws on a model built without a device
        // assignment (the synthetic models tests/test-kv-cache.cpp constructs), so a windowless cache used to
        // abort off-device instead of doing nothing.
        if (uniform && n_tail != 0) {
            // A3/item 3: the spill is PINNED, non-swappable RAM, so the window is clamped UP (fewer spilled
            // cells) until the worst case -- every tail cell of the context -- fits the RAM budget the
            // backend's `LLAMA_KV_SPILL_RAM_PCT` ceiling allows.  This is the creation-time decision; the
            // backend keeps a run-time check for RAM that disappears under a running process.
            const size_t cell_all = cell_sum * n_stream;                   // one cell, every tensor
            const size_t budget   = llama_kv_region_spill_budget(model.dev_layer(0));
            const size_t spill_worst = (size_t) n_tail * cell_all;
            if (budget != SIZE_MAX && spill_worst > budget) {
                spill_cap_bytes = budget;
                const size_t tail_cells = budget / (cell_all != 0 ? cell_all : 1);
                w_eff = kv_size > tail_cells ? (size_t) kv_size - tail_cells : (size_t) kv_size;
                LLAMA_LOG_WARN("%s: the windowed KV's spill would need %.2f MiB of pinned, NON-SWAPPABLE RAM at "
                               "full context (%.0f KiB per cell x %u tail cells in the cache), but only %.2f MiB "
                               "is available (the LLAMA_KV_SPILL_RAM_PCT ceiling on pinned RAM).  The resident "
                               "window is raised from %u to %zu of %u cells, so the spill is %.2f MiB.\n",
                               __func__, (double) spill_worst / 1048576.0, (double) cell_all / 1024.0, n_tail,
                               (double) budget / 1048576.0,
                               w, w_eff, kv_size, (double) ((size_t) kv_size - w_eff) * cell_all / 1048576.0);
                if (w_eff >= kv_size) {
                    LLAMA_LOG_ERROR("%s: even with the whole KV resident the RAM budget leaves no room for this "
                                   "window; the KV stays fully resident (today's fit-or-fail).  Lower -c, raise "
                                   "LLAMA_KV_SPILL_RAM_PCT, or free RAM.\n", __func__);
                }
            }
            // account the plan, so a second cache (Flash-Next has two) sizes against what is left
            llama_kv_region_spill_reserve(model.dev_layer(0), (size_t) ((size_t) kv_size - w_eff) * cell_all);
        }
        if (n_tail == 0) {
            // No window asked for, or it was declined above with its own message: fully resident, nothing to add.
        } else if (!uniform) {
            LLAMA_LOG_WARN("%s: the windowed KV is unavailable for this cache (non-uniform K/V cell geometry "
                           "across layers); the KV stays fully resident\n", __func__);
        } else if (w_eff < kv_size) {
            const size_t tail = (size_t) kv_size - w_eff;
            const size_t cell_all = cell_sum * n_stream;        // one cell: every K/V tensor, every stream
            const double spill_mib = (double) tail * cell_all / 1048576.0;
            // How far ONE STEP actually reads into the spill.  A cache with an indexer attends at most its
            // `top_k` entries per step regardless of depth, so only the attended subset of the tail is read;
            // a dense cache reads the whole spilled prefix.  Dividing the whole spill by the link rate (what
            // this message used to do) overstates a QSA model's cost by an order of magnitude
            // (wip/adaptive-kv-stream-comparison PROGRESS.md §S3.2).
            const size_t reach = hparams.indexer_top_k > 0
                ? std::min<size_t>(tail, (size_t) hparams.indexer_top_k) : tail;
            const double reach_mib = (double) reach * cell_all / 1048576.0;
            const llama_kv_spill_cost cost = llama_kv_region_spill_cost(model, reach * cell_all);
            this->kv_resident_cells = w_eff;
            char reach_line[512];
            if (hparams.indexer_top_k > 0 && reach < tail) {
                snprintf(reach_line, sizeof(reach_line),
                         "a token at the full context reads the entries its attention reaches and no more: this "
                         "cache attends at most %u entries per step (its indexer's top-k), i.e. at most %.1f MiB "
                         "of that spill",
                         hparams.indexer_top_k, reach_mib);
            } else {
                snprintf(reach_line, sizeof(reach_line),
                         "every spilled cell is read IN PLACE over the PCIe link on every step, so a token at the "
                         "full context reads %.1f MiB",
                         spill_mib);
            }
            LLAMA_LOG_WARN("%s: WINDOWED KV ENABLED: the newest %zu of up to %u cells stay in VRAM, everything "
                           "older spills to pinned system RAM (%.1f KiB per cell%s: one cell of EVERY K/V tensor "
                           "in the cache, which is what the spill below is counted in).  The spill grows with the "
                           "used extent, up to %.2f MiB at full context, and %s -- in about %.1f ms, and that is "
                           "linear in how far a request outgrows the window, so judge W against the depth you "
                           "actually run; a card that reads its host aperture below its DMA link scales it up "
                           "from there (%s).  %s  Unset LLAMA_KV_RESIDENT_CELLS or LLAMA_KV_REGION to keep the KV "
                           "fully resident.%s\n",
                           __func__, w_eff, kv_size,
                           (double) cell_all / 1024.0, n_stream > 1 ? ", per stream" : "",
                           spill_mib,
                           reach_line,
                           cost.any ? cost.ms : 0.0,
                           cost.any ? cost.text.c_str()
                                    : "the in-place read rate could not be calibrated on this device",
                           kv_meta ? "  On this tensor split every device keeps its own slice of the window (one "
                                      "VMM region per device, the same cells on each) and reads it in parallel."
                                   : "",
                           spill_cap_bytes != 0 ? "  (The window was widened by the RAM budget -- see above.)" : "");
        }
    }

    // wip/kv-residency (TODO #118) B-A: the ATTENDANCE POOL -- a compact device pool of pages plus a pinned
    // host MIRROR that holds the whole context and is AUTHORITATIVE (see `has_kv_pool()` in the header).
    // Eligibility is narrow on purpose: the pool serves the sparse QSA DECODE read, so it needs a cache whose
    // layers have one indexer block per page (a uniform `compress_ratio`), one stream, K and V both present,
    // and a device that answers for the mirror buffer type.  Anything else keeps today's cache.
    {
        const uint32_t req = kv_pool_capable ? kv_pool_cells_request(kv_pool_cells) : 0u;
        if (kv_pool_capable && req != 0 && hparams.indexer_head_size > 0 && kv_pool_cells != 1) {
            // only a cache that IS pool-eligible has anything to say here (a qwen4exp/glm5-next trunk; every
            // other model has no indexer geometry and never reaches the eligibility checks below).  The legacy
            // spellings (`auto`, a numeric size) are accepted, but the size is the system's now -- say so.
            LLAMA_LOG_WARN("%s: attendance pool: %s is accepted for compatibility and IGNORED -- the pool is "
                           "sized by the system (one decode band of the indexer working set).  Use "
                           "--kv-attendance-pool on / off\n", __func__,
                           kv_pool_cells < 0 ? "'auto'" : "a numeric size");
        }
        if (req != 0) {
            // one page == one indexer block
            uint32_t page = 0;
            bool     uniform_page = true;
            bool     uniform_cell = true;
            size_t   cell_k = 0;
            size_t   cell_v = 0;
            size_t   cell_sum = 0;
            for (uint32_t il = 0; il < n_layer; ++il) {
                if (!hparams.has_kv(il) || (filter && !filter(il))) {
                    continue;
                }
                const uint32_t r = hparams.dsv4_compress_ratios[il];
                if (r == 0) {
                    uniform_page = false;
                    break;
                }
                if (page == 0) {
                    page = r;
                }
                uniform_page = uniform_page && r == page;

                const size_t ck = ggml_row_size(type_k, hparams.n_embd_k_gqa(il));
                const size_t cv = (!is_mla && v_enabled) ? ggml_row_size(type_v, hparams.n_embd_v_gqa(il)) : 0;
                if (cell_k == 0) {
                    cell_k = ck;
                    cell_v = cv;
                }
                uniform_cell = uniform_cell && ck == cell_k && cv == cell_v;
                if (uniform_cell) {
                    cell_sum += ck + cv;
                }
            }

            const char * why = nullptr;
            if (!offload || other != nullptr || v_trans || is_mla || !v_enabled || n_stream != 1) {
                why = "this cache's shape (it needs a device-offloaded, single-stream, non-MLA K/V cache)";
            } else if (kv_resident_cells != 0) {
                why = "the windowed KV is already active (LLAMA_KV_RESIDENT_CELLS)";
            } else if (!uniform_page) {
                why = "the compress ratio (page size) is not uniform across its layers";
            } else if (!uniform_cell) {
                why = "the K/V cell geometry is not uniform across its layers";
            } else if (kv_pool_shared_pool_device(model)) {
                why = "this device's memory is a SHARED host/device pool (an integrated GPU, RDNA3.5 / gfx1151): "
                      "the pool buys device memory back by keeping the authoritative KV in a pinned host mirror, "
                      "which needs the host and the device to be SEPARATE tiers -- here they are one, the KV is "
                      "already in the memory the GPU reads, and there is nothing to buy back.  So the attendance "
                      "pool is NOT SUPPORTED on such a device, by design (TODO #300, retired in r264).  The KV "
                      "stays as it is; the WINDOW (--kv-window / LLAMA_KV_RESIDENT_CELLS) and the sparse decode "
                      "arm are supported";
            }
            // The mirror must be answerable on EVERY device that will hold a pool layer: with `-sm layer` a
            // multi-device cache gets one mirror buffer (and one device pool, page table and counter block)
            // per device, and a device that does not answer would have to fall back to the plain device KV
            // for its layers only -- which the resolve node (one per layer, all sources local) cannot express.
            // A tensor split still declines: its Meta device has no reg, so no per-device mirror exists.
            std::vector<ggml_backend_buffer_type_t> mirror_bufts;
            if (why == nullptr) {
                for (uint32_t il = 0; il < n_layer; ++il) {
                    if (!hparams.has_kv(il) || (filter && !filter(il))) {
                        continue;
                    }
                    ggml_backend_buffer_type_t b = llama_kv_pool_mirror_buft(model.dev_layer(il));
                    if (b == nullptr) {
                        why = "the backend does not provide the pool's pinned host mirror buffer type for every "
                              "device the cache's layers are on (the CUDA backend, one device per layer: a "
                              "tensor split has no per-device mirror)";
                        break;
                    }
                    if (std::find(mirror_bufts.begin(), mirror_bufts.end(), b) == mirror_bufts.end()) {
                        mirror_bufts.push_back(b);
                    }
                }
            }
            // the pinned mirror is bounded by the same ceiling as the windowed KV's spill: it is NON-SWAPPABLE RAM
            size_t mirror_worst = (size_t) kv_size * cell_sum;
            if (why == nullptr) {
                const size_t budget = llama_kv_region_spill_budget(model.dev_layer(0));
                if (budget != SIZE_MAX && mirror_worst > budget) {
                    LLAMA_LOG_ERROR("%s: --kv-attendance-pool needs a %.2f MiB pinned host mirror at full context, "
                                    "but only %.2f MiB is available (the LLAMA_KV_SPILL_RAM_PCT ceiling on pinned, "
                                    "non-swappable RAM).  The pool is disabled and the KV stays as it is.\n",
                                    __func__, (double) mirror_worst / 1048576.0, (double) budget / 1048576.0);
                    why = "no room for the mirror";
                } else {
                    llama_kv_region_spill_reserve(model.dev_layer(0), mirror_worst);
                }
            }

            if (why != nullptr) {
                LLAMA_LOG_WARN("%s: --kv-attendance-pool was declined: %s.  The KV cache is unchanged.\n",
                        __func__, why);
            } else {
                // A resolve must never evict a page it claimed in the same launch (a verify batch resolves
                // several selections at once), so the pool is floored at one full decode band's worth of
                // blocks.  The graph re-checks this per width (`kv_pool_serves`); the floor is what makes the
                // band usable at all.
                const int64_t width = std::min<int64_t>(kv_size, (int64_t) hparams.indexer_top_k + page - 1);
                const uint32_t blocks_row = (uint32_t) ((width + page - 1)/page);
                const uint32_t band = 8;   // the QSA decode band (`QSA_DECODE_BAND` in qwen4exp.cpp)
                uint32_t cells = std::max<uint32_t>(req, band*blocks_row*page);
                // round up to whole pages: the pool is addressed in pages of `page` cells (the old shape
                // padded to the cache's `n_pad`, which #31200 removed -- the cache is no longer padded).
                cells = GGML_PAD(cells, page);
                // a pool bigger than the cache can never be more than 100 % resident, and pages past the
                // cache's last block are never claimed: clamp, or `--kv-region-pool 1000000` on a
                // 262144-cell context took a 12.4 GiB device pool (250000 pages) for 65536 usable ones.
                cells = std::min<uint32_t>(cells, (uint32_t) kv_size);
                const uint32_t n_pages  = (cells + page - 1)/page;
                const uint32_t n_blocks = (uint32_t) ((kv_size + page - 1)/page);

                kv_pool_page = page;
                kv_pool_n_pages    = n_pages;
                kv_pool_n_blocks   = n_blocks;
                kv_pool_blocks_row = blocks_row;
                pool_mirror_bufts  = mirror_bufts;

                const std::string dev_note = mirror_bufts.size() > 1
                        ? "  The cache's layers span " + std::to_string(mirror_bufts.size()) +
                          " devices: each keeps its own mirror, pool and counter block, and a layer's resolve "
                          "node runs entirely on its own device."
                        : "";
                LLAMA_LOG_WARN("%s: ATTENDANCE POOL ENABLED for the attention KV: a %.1f MiB device pool of %u pages "
                               "x %u cells per layer (--kv-attendance-pool, sized by the system to one decode band of "
                               "the indexer working set), with the authoritative copy in a "
                               "pinned host mirror (up to %.2f MiB at full context).  A decode step resolves its "
                               "top-k selection through the page table and fills the pages it missed from the "
                               "mirror (~%.2f MiB/token at a 90%% hit rate); prefill reads the mirror over the "
                               "PCIe link.%s  `--kv-attendance-pool off` keeps the KV fully in VRAM.\n",
                               __func__,
                               (double) n_pages*page*cell_sum / 1048576.0, n_pages, page,
                               (double) mirror_worst / 1048576.0,
                               (double) (width*cell_sum*0.10) / 1048576.0,
                               dev_note.c_str());
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// the pool's cache-side members (patch-restructure T5: moved out of src/llama-kv-cache.cpp)
// ---------------------------------------------------------------------------------------------
// Whole member definitions with no file-local dependency: they read members and the provider above, nothing
// else, so the move costs no interface at all.

void llama_kv_cache::kv_pool_bytes(size_t & vram, size_t & ram) const {
    vram = 0;
    ram  = 0;
    if (kv_pool_page == 0) {
        return;
    }
    // the compact device pool, its page tables and the shared counter block (all in the plain device buffer)
    for (const auto & pl : pool_layers) {
        for (ggml_tensor * t : { pl.pool_k, pl.pool_v, pl.tbl, pl.inv, pl.use }) {
            if (t != nullptr) {
                vram += ggml_nbytes(t);
            }
        }
    }
    for (const auto & pc : pool_ctrs) {
        if (pc.second != nullptr) {
            vram += ggml_nbytes(pc.second);
        }
    }
    // the cell-indexed tensors ARE the mirror in this mode: the authoritative copy of the whole context
    for (const auto & l : layers) {
        if (l.k) {
            ram += ggml_nbytes(l.k);
        }
        if (l.v) {
            ram += ggml_nbytes(l.v);
        }
    }
}

bool llama_kv_cache::is_streaming(uint32_t n_kv) const {
    // The dense decode arm would read `O(depth)` KV bytes per step over the link whenever the cells the
    // graph is about to read are NOT device-resident, so this is the placement question, not the plan one:
    // `kv_region` is set only where the per-layer buffer type was actually taken (see `offload` above), and
    // `kv_resident_cells` alone also names a plan whose buft the backend declined.  Keying on the plan made
    // a `-nkvo` cache (or a refused region buft) pick the streamed arm for a fully host/fully resident KV.
    //
    // wip/kv-residency (TODO #118) B-A: an ACTIVE ATTENDANCE POOL streams too -- the cell-indexed cache is the
    // pinned host mirror there, so the DENSE decode arm would read `O(depth)` bytes per step over the link.
    // The pool exists to serve the sparse arm, so the pool turning the dense arm off is part of its contract.
    return has_kv_pool() || (kv_region && kv_resident_cells != 0 && n_kv > kv_resident_cells);
}

llama_kv_cache::~llama_kv_cache() {
    // wip/kv-residency (TODO #118) B-A: the pool's own accounting -- hit rate per id, fills per resolve,
    // evictions.  `LLAMA_KV_POOL_STATS=1` makes it one line at teardown (never default-on: reading the
    // counters back synchronises the device).
    if (kv_pool_page == 0 || pool_ctrs.empty() || pool_ctrs.front().second == nullptr ||
            pool_ctrs.front().second->data == nullptr) {
        return;
    }
    // the path, not a flag: a line on stderr sits between the generated text and llama-cli's perf line, and
    // `scripts/extract-generated.py` slices exactly that range -- a text hash must never be taken beside it
    const char * e = getenv("LLAMA_KV_POOL_STATS");
    if (e == nullptr || e[0] == '\0') {
        return;
    }
    FILE * f = fopen(e, "a");
    if (f == nullptr) {
        return;
    }
    // one counter block per device: every field is additive across them (the epoch/cursor/miss list are
    // per-device state, so summing reports the same physical events the single block used to count)
    int64_t c[12] = {};
    for (const auto & pc : pool_ctrs) {
        if (pc.second == nullptr || pc.second->data == nullptr) {
            continue;
        }
        int32_t cd[12] = {};
        ggml_backend_tensor_get(pc.second, cd, 0, sizeof(cd));
        for (int i = 0; i < 12; ++i) {
            c[i] += cd[i];
        }
    }
    const double ids = (double) c[3];
    fprintf(f, "%s: KV pool: %u pages x %u cells/layer, %u layers, %u counter blocks, claims %d, misses %d, ids %d, "
            "hits %d (%.2f %%), dirty re-fills %d, resolves %d, bad %d\n",
            __func__, kv_pool_n_pages, kv_pool_page, (uint32_t) layers.size(), (uint32_t) pool_ctrs.size(),
            (int) c[0], (int) c[2], (int) c[3], (int) c[4], ids > 0 ? 100.0*(double) c[4]/ids : 0.0,
            (int) c[5], (int) c[6], (int) c[7]);
    fclose(f);
}

uint32_t llama_kv_cache::kv_pool_page_cells() const {
    return kv_pool_page;
}

uint32_t llama_kv_cache::kv_pool_blocks_per_row() const {
    return kv_pool_blocks_row;
}

bool llama_kv_cache::kv_pool_serves(uint32_t n_rows) const {
    // A resolve must not evict a page it claimed in the same launch, so one launch's worth of DISTINCT
    // blocks has to fit the pool.  `n_rows` selections of `blocks_row` blocks each is the conservative
    // bound (they overlap in practice); a wider batch simply takes the cell-indexed path instead.
    if (kv_pool_page == 0) {
        return false;
    }
    return (uint64_t) n_rows*kv_pool_blocks_row <= (uint64_t) kv_pool_n_pages;
}

void llama_kv_cache::kv_pool_invalidate() {
    if (kv_pool_page == 0) {
        return;
    }
    for (auto & pl : pool_layers) {
        if (pl.tbl == nullptr) {
            continue;
        }
        ggml_backend_tensor_memset(pl.tbl, 0xFF, 0, ggml_nbytes(pl.tbl));
        ggml_backend_tensor_memset(pl.inv, 0xFF, 0, ggml_nbytes(pl.inv));
        ggml_backend_tensor_memset(pl.use, 0xFF, 0, ggml_nbytes(pl.use));
    }
}

bool llama_kv_cache_context::kv_pool_serves(uint32_t n_rows) const {
    return kv->kv_pool_serves(n_rows);
}

void llama_kv_cache::grow_regions(uint32_t n_kv, uint32_t n_kv_used, uint32_t first_written) const {
    // `kv_region` is the windowed KV; a pooled cache grows its pinned host MIRROR through the same cell
    // watermark (TODO #123), so the two providers share this hook site.
    if ((!kv_region && kv_pool_page == 0) || ctxs_bufs.empty()) {
        return;
    }
    // `n_kv` is the PADDED extent (what the graph's views read, so what must be mapped); `n_kv_used` is what
    // exists.  The windowed KV's spill boundary follows the used extent (issue #314 F7): with the padded one a
    // coarse `LLAMA_KV_N_PAD_PREFILL` step (8192 cells on a multi-device split) spilled cells that do not exist
    // into pinned RAM and out of the resident window, so fewer than W used cells stayed in VRAM.
    if (n_kv_used > n_kv) {
        n_kv_used = n_kv;
    }
    llama_kv_pool_grow_fn mirror_fn = kv_region ? nullptr : llama_kv_pool_mirror_grow_hook();
    llama_kv_region_grow_fn fn      = kv_region ? llama_kv_region_grow_hook() : nullptr;
    llama_kv_stage_note_write_fn note_fn = (kv_region && first_written != UINT32_MAX)
            ? llama_kv_stage_note_write_hook() : nullptr;
    for (const auto & [_, buf] : ctxs_bufs) {
        // TODO #124: under a tensor split the KV is ONE Meta buffer over per-device region buffers, and the
        // CUDA grow hook returns 0 (= "not a region buffer") for it -- a silent success on unmapped VA, which
        // the next batch would fault on.  Fan the same grow out to every child instead, and treat a child that
        // cannot be reached as a refusal (never as a 0).
        const ggml_backend_dev_t buf_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf.get()));
        const bool is_meta = buf_dev != nullptr && ggml_backend_dev_is_meta(buf_dev);
        if (note_fn != nullptr && !is_meta) {
            note_fn(buf.get(), first_written);
        }
        const int r = is_meta
                ? ggml_backend_meta_kv_region_grow(buf.get(), n_kv, n_kv_used)
                : (kv_region ? (fn != nullptr ? fn(buf.get(), n_kv, n_kv_used) : 0)
                             : (mirror_fn != nullptr ? mirror_fn(buf.get(), n_kv) : 0));
        if (r < 0) {
            // A refused grow is not something to continue past: the graph this batch would build reads cells
            // above the mapped extent, and that faults the GPU (it does not return an error).  The backend has
            // already logged the numbers; refuse loudly instead of hanging the card.
            GGML_ABORT("%s: the KV region/mirror cannot be grown to %u cells and a batch that needs more than the "
                       "mapped extent would fault the GPU.  Lower -c, raise LLAMA_KV_REGION_MAP_MAX_MIB or "
                       "LLAMA_KV_SPILL_RAM_PCT, or `--kv-attendance-pool off` / `--kv-region 0`.\n", __func__, n_kv);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// the pool's views, and the derived kq mask (patch-restructure T5: moved out of src/llama-kv-cache.cpp)
// ---------------------------------------------------------------------------------------------
// Both groups are whole member definitions with no file-local dependency (`kv_pool_view` moves with its only
// two callers, `get_k_pool`/`get_v_pool`), so the move costs no interface.  The derived kq mask is block 05's:
// it replaces the packed n_kv x n_tps mask with per-token bounds the FA kernel evaluates, and `set_input_attn_mask`
// in the cache TU decides whether to use it.


bool llama_kv_cache_context::is_streaming(uint32_t n_kv_asked) const {
    return kv->is_streaming(n_kv_asked);
}


bool llama_kv_cache_context::kv_stage_active() const {
    return kv->kv_stage_active();
}


bool llama_kv_cache::has_kv_pool() const {
    return kv_pool_page != 0;
}





// the pool's K/V views: the same 4-D layout get_k/get_v return, over `page_cells*n_pages` cells
static ggml_tensor * kv_pool_view(ggml_context * ctx, const ggml_tensor * t, int32_t n_embd_head, int32_t n_head_kv,
        int64_t n_cells) {
    const int64_t n_embd_gqa = t->ne[0];

    return ggml_view_4d(ctx, const_cast<ggml_tensor *>(t),
            n_embd_head, n_head_kv, n_cells, 1,
            ggml_row_size(t->type, n_embd_head),
            ggml_row_size(t->type, n_embd_gqa),
            ggml_row_size(t->type, n_embd_gqa*n_cells),
            0);
}

ggml_tensor * llama_kv_cache::get_k_pool(ggml_context * ctx, int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    GGML_ASSERT(ikv >= 0 && (size_t) ikv < pool_layers.size() && pool_layers[ikv].pool_k != nullptr);

    return kv_pool_view(ctx, pool_layers[ikv].pool_k, hparams.n_embd_head_k(il), hparams.n_head_kv(il),
            (int64_t) kv_pool_page*kv_pool_n_pages);
}

ggml_tensor * llama_kv_cache::get_v_pool(ggml_context * ctx, int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    GGML_ASSERT(ikv >= 0 && (size_t) ikv < pool_layers.size() && pool_layers[ikv].pool_v != nullptr);
    GGML_ASSERT(!v_trans);

    return kv_pool_view(ctx, pool_layers[ikv].pool_v, hparams.n_embd_head_v(il), hparams.n_head_kv(il),
            (int64_t) kv_pool_page*kv_pool_n_pages);
}

ggml_tensor * llama_kv_cache::build_kv_pool_resolve(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * wids, int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    GGML_ASSERT(ikv >= 0 && (size_t) ikv < pool_layers.size() && pool_layers[ikv].pool_k != nullptr);

    const kv_pool_layer & pl = pool_layers[ikv];

    ggml_tensor * res = ggml_kv_pool(ctx, ids, pl.tbl, pl.inv, pl.ctr,
            /* mirror_k */ layers[ikv].k, /* mirror_v */ layers[ikv].v,
            pl.pool_k, pl.pool_v, wids, pl.use);

    ggml_kv_pool_set_page(res, (int) kv_pool_page);

    return res;
}

ggml_tensor * llama_kv_cache::build_kv_pool_drop(ggml_context * ctx, ggml_tensor * wids, int32_t il) const {
    // LLAMA_KV_POOL_DROP=0: the pre-fix behaviour (stale pages after a prefill over resident cells), for A/B only
    static const bool on = [] { const char * e = getenv("LLAMA_KV_POOL_DROP"); return e == nullptr || atoi(e) != 0; }();
    if (!on || kv_pool_page == 0 || wids == nullptr) {
        return nullptr;
    }
    const int32_t ikv = map_layer_ids.at(il);
    GGML_ASSERT(ikv >= 0 && (size_t) ikv < pool_layers.size());
    const kv_pool_layer & pl = pool_layers[ikv];
    if (pl.tbl == nullptr) {
        return nullptr;
    }
    return ggml_kv_pool_drop(ctx, wids, pl.tbl, (int) kv_pool_page);
}

bool llama_kv_cache_context::has_kv_pool() const {
    return kv->has_kv_pool();
}

ggml_tensor * llama_kv_cache_context::get_k_pool(ggml_context * ctx, int32_t il) const {
    return kv->get_k_pool(ctx, il);
}

ggml_tensor * llama_kv_cache_context::get_v_pool(ggml_context * ctx, int32_t il) const {
    return kv->get_v_pool(ctx, il);
}

ggml_tensor * llama_kv_cache_context::build_kv_pool_resolve(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * wids, int32_t il) const {
    return kv->build_kv_pool_resolve(ctx, ids, wids, il);
}


ggml_tensor * llama_kv_cache_context::build_kv_pool_drop(ggml_context * ctx, ggml_tensor * wids, int32_t il) const {
    return kv->build_kv_pool_drop(ctx, wids, il);
}

//
// the KV cache's constructor splices, its placement accounting, the ring placement and the spill boundary
// (patch-restructure T5: moved out of src/llama-kv-cache.cpp, verbatim; T7: the parking entry points left for
// `llama-kv-park.cpp`).
//

// the windowed KV's buffer type, per layer (patch-restructure T5: moved out of the constructor)
// A `const char * func` is the CONTAINING method's name, so a line this block logs keeps naming the
// constructor -- the statement moved, the message did not.
void llama_kv_cache::kv_region_buft_pick(ggml_backend_dev_t dev, ggml_backend_buffer_type_t & buft,
                                        const char * func) {
    // Windowed KV: take the region buffer type ONLY when a window is actually asked for.  It is a
    // device buffer type with the plain type's vtable contract (same device, same name predicate), so
    // everything downstream -- the scheduler's placement, `memory_breakdown()`, `--fit` -- sees a KV
    // buffer of the same size; only WHEN and WHERE its physical is committed changes.
    //
    // With no window (`LLAMA_KV_RESIDENT_CELLS` unset or 0) the plain device buffer is used, so the
    // run is byte-identical to a build without this feature -- including its OOM.  The growable but
    // fully-resident variant (O1) is deliberately NOT selected here: it changes when the KV's physical
    // is committed, the slab takes the difference, and a run that later needs the whole context can
    // then refuse where the plain arm completes (O1's KNOWN LIMIT).
    if (kv_resident_cells != 0) {
        ggml_backend_buffer_type_t buft_region = llama_kv_region_buft_split(dev, kv_resident_cells);
        if (buft_region == nullptr) {
            // A silent fallback here means a warning above that promises a window the buffer does not have.
            static bool warned_split = false;
            if (!warned_split) {
                warned_split = true;
                LLAMA_LOG_WARN("%s: the backend declined the windowed KV buffer type for %zu cells; the KV "
                               "is fully resident (no spill), so the VRAM saving does not happen\n",
                               func, kv_resident_cells);
            }
        } else {
            buft = buft_region;
            kv_region = true;
        }
    } else if (g_kv_region_probe) {
        // the fit's measurement context (see llama_kv_region_set_probe)
        ggml_backend_buffer_type_t buft_probe = llama_kv_region_buft(dev);
        if (buft_probe != nullptr) {
            buft = buft_probe;
            kv_region = true;
        }
    }
}


// the attendance pool's pinned host mirror: the context the cell-indexed cache tensors are created in
// (patch-restructure T5: moved out of the constructor).  `ctx_for` is the constructor's per-buffer-type
// context factory -- the one thing here that is not a member -- and `dev_layer` comes back out because the
// pool's page table and counter block are per DEVICE.
ggml_context * llama_kv_cache::kv_pool_mirror_setup(uint32_t il, ggml_context * ctx,
        const std::function<ggml_context * (ggml_backend_buffer_type_t)> & ctx_for,
        ggml_backend_dev_t & dev_layer) {
    // wip/kv-residency (TODO #118) B-A: in pool mode the CELL-INDEXED cache tensors are the pinned host
    // MIRROR -- every existing path (the writers, the state I/O, the shift, `get_k`/`get_v`) then works on
    // it unchanged, which is exactly the point of making the mirror authoritative.  The pool is a separate
    // device allocation in the ordinary device buffer.
    // The layer's device is read only when the pool is actually on: `dev_layer` exists only for a fully
    // loaded model, and a DEFAULT cache (no pool) has no reason to look it up -- it used to abort a cache
    // built from a model without a device assignment (tests/test-kv-cache.cpp's synthetic models).
    dev_layer = kv_pool_page != 0 ? model.dev_layer(il) : nullptr;

    ggml_context * ctx_kv = ctx;
    if (kv_pool_page != 0) {
        ggml_backend_buffer_type_t buft_mirror = llama_kv_pool_mirror_buft(dev_layer);
        ctx_kv = buft_mirror != nullptr ? ctx_for(buft_mirror) : nullptr;
        if (!ctx_kv) {
            throw std::runtime_error("failed to create ggml context for the KV pool mirror");
        }
        // the eligibility check above walked the same layer set, so this only re-states it (and keeps
        // `memory_breakdown()`'s host bucket honest if the two ever disagree)
        if (std::find(pool_mirror_bufts.begin(), pool_mirror_bufts.end(), buft_mirror) == pool_mirror_bufts.end()) {
            pool_mirror_bufts.push_back(buft_mirror);
        }
    }

    return ctx_kv;
}


// the compact pool + page table + per-device counter block of one layer (patch-restructure T5: moved out of
// the constructor).  `pl` is pushed here, so the constructor's loop keeps only the upstream layers.push_back.
void llama_kv_cache::kv_pool_layer_tables(ggml_context * ctx, uint32_t il, ggml_type type_k, ggml_type type_v,
        uint32_t n_embd_k_gqa, uint32_t n_embd_v_gqa, ggml_backend_dev_t dev_layer, bool has_v,
        const char * name_tag) {
    // the compact pool + page table for this layer (B-A)
    kv_pool_layer pl;
    if (kv_pool_page != 0 && has_v) {
        const int64_t pool_cells = (int64_t) kv_pool_page*kv_pool_n_pages;
        pl.pool_k = ggml_new_tensor_2d(ctx, type_k, n_embd_k_gqa, pool_cells);
        pl.pool_v = ggml_new_tensor_2d(ctx, type_v, n_embd_v_gqa, pool_cells);
        pl.tbl    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kv_pool_n_blocks);
        pl.inv    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kv_pool_n_pages);
        pl.use    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kv_pool_n_pages);
        ggml_format_name(pl.pool_k, "kvpool_%sk_l%d", name_tag, il);
        ggml_format_name(pl.pool_v, "kvpool_%sv_l%d", name_tag, il);
        ggml_format_name(pl.tbl,    "kvpool_%stbl_l%d", name_tag, il);
        ggml_format_name(pl.inv,    "kvpool_%sinv_l%d", name_tag, il);
        ggml_format_name(pl.use,    "kvpool_%suse_l%d", name_tag, il);
        // one counter block per DEVICE, in that device's own context: 12 counters, then the miss list
        // (one entry per claimed block + one per written page)
        {
            ggml_tensor * ctr_d = nullptr;
            for (const auto & pc : pool_ctrs) {
                if (pc.first == dev_layer) {
                    ctr_d = pc.second;
                    break;
                }
            }
            if (ctr_d == nullptr) {
                ctr_d = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 12 + (int64_t) kv_pool_n_pages + 256);
                ggml_format_name(ctr_d, "kvpool_%sctr_%s", name_tag, ggml_backend_dev_name(dev_layer));
                pool_ctrs.emplace_back(dev_layer, ctr_d);
            }
            pl.ctr = ctr_d;
        }
    }
    pool_layers.push_back(pl);
}


// the pool's tables/counters start at -1 (not resident) and 0, and the placement is reported once
// (patch-restructure T5: moved out of the constructor).  `func` is the constructor's name, see
// kv_region_buft_pick.
void llama_kv_cache::kv_pool_init_tables(bool no_alloc, const char * func) {
    // wip/kv-residency (TODO #118) B-A: -1 in the page table and its inverse means "not resident", and the
    // buffers arrive zeroed.  The counters start at zero too (claim cursor, miss list, fills, ids, hits, ...).
    if (kv_pool_page != 0 && !no_alloc) {
        size_t pool_bytes = 0;
        size_t mirror_bytes = 0;
        for (auto & pl : pool_layers) {
            if (pl.tbl == nullptr) {
                continue;
            }
            ggml_backend_tensor_memset(pl.tbl, 0xFF, 0, ggml_nbytes(pl.tbl));
            ggml_backend_tensor_memset(pl.inv, 0xFF, 0, ggml_nbytes(pl.inv));
            ggml_backend_tensor_memset(pl.use, 0xFF, 0, ggml_nbytes(pl.use));
            pool_bytes += ggml_nbytes(pl.pool_k) + ggml_nbytes(pl.pool_v);
        }
        for (const auto & pc : pool_ctrs) {
            ggml_backend_tensor_memset(pc.second, 0, 0, ggml_nbytes(pc.second));
        }
        mirror_bytes = size_k_bytes() + size_v_bytes();
        LLAMA_LOG_INFO("%s: attendance pool: %.2f MiB of device pool, %.2f MiB of pinned host mirror, "
                       "%u pages of %u cells\n", func, (double) pool_bytes / 1048576.0,
                       (double) mirror_bytes / 1048576.0, kv_pool_n_pages, kv_pool_page);
    }
}


// the KV buffers' placement walk: the pool's pinned host mirror, the windowed buffer's committed share and
// everything else (patch-restructure T5: moved out of `memory_breakdown`, which adds the rotation constants).
std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::kv_memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;

    // NOTE: this is `llama_memory_bufs::memory_breakdown()` plus the two placements this block gives the KV
    // (a pool mirror that is really host RAM, and a windowed buffer that only commits its resident share), so
    // it walks the buffers itself instead of calling the helper.
    for (const auto & [ctx, buf] : ctxs_bufs.bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        // wip/kv-residency (TODO #118) B-A: in pool mode the CELL-INDEXED tensors are the pool's pinned host
        // MIRROR -- the authoritative copy of the whole context -- and only the compact device pool is VRAM.
        // Charge the mirror to the host bucket, the same treatment the windowed KV's spill gets above, so
        // `--fit` sizes a context around the pool instead of reserving the mirror (1.6-2.4 GiB at 103k-180k)
        // as if it were device memory; that reservation was giving back the very arena the pool frees.
        const bool is_pool_mirror = kv_pool_page != 0 &&
                std::find(pool_mirror_bufts.begin(), pool_mirror_bufts.end(), buft) != pool_mirror_bufts.end();

        if (ctxs_bufs.no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[is_pool_mirror ? ggml_backend_cpu_buffer_type() : buft] +=
                    ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else if (is_pool_mirror) {
            ret[ggml_backend_cpu_buffer_type()] += ggml_backend_buffer_get_size(buf.get());
        } else if (kv_resident_cells != 0 && get_size() != 0) {
            // wip/kv-residency (TODO #118) A3: a WINDOWED buffer only *commits* its resident window, so report
            // the split instead of the whole reservation (the buffer's size is the VA range).  The geometry is
            // uniform by construction (the ctor declines the window otherwise), so the split is proportional to
            // the cells.  The spill is charged to the host/CPU bucket, which is what makes `--fit` size a
            // context around the window and what makes the memory table show where the KV really lives.
            const size_t bytes  = ggml_backend_buffer_get_size(buf.get());
            const size_t res    = (size_t) std::min<size_t>(kv_resident_cells, get_size());
            const size_t vram   = bytes / get_size() * res + (bytes % get_size()) * res / get_size();
            ret[buft] += vram;
            if (bytes > vram) {
                ret[ggml_backend_cpu_buffer_type()] += bytes - vram;
            }
        } else {
            // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }

    return ret;
}


// find_slot's ring scan: the free-cell search over `n_cells` from `head_cur`, plus the truncating-window
// cache's fallback that evicts the sequence's oldest cells when position-based reclaim cannot place the batch
// (patch-restructure T5: moved out of `find_slot`).  Returns false when nothing could be placed; `head_cur`
// and `idxs` are in/out.  `func` is `find_slot`'s name, see kv_region_buft_pick.
bool llama_kv_cache::find_slot_ring(const llama_ubatch & ubatch, llama_seq_id seq_id, const llama_kv_cells & cells,
        uint32_t n_cells, uint32_t n_test, uint32_t n_tokens, bool cont, uint32_t & head_cur,
        std::vector<uint32_t> & idxs, const char * func) const {
    // A TRUNCATING window cache (`swa_ring`, the MTP drafter's) can run out of position-reclaimable cells
    // while it is NOT full: an M-RoPE image chunk puts ~1k tokens on ONE temporal position, so
    // `seq_pos_max` barely moves while the batch eats cells, and the `win + batch` spare room runs out
    // mid-chunk with every remaining cell still inside the window (issue #297).  The window is a lossy
    // bound by design (the target verifies every proposal), so the second pass below makes it a TRUE
    // ring: when position-based reclaim cannot place the batch, the sequence's OLDEST cells are evicted.
    //
    // Only cells holding a position strictly BELOW every position this batch writes for the sequence are
    // evicted (`pos_first`), so `apply_ubatch`'s purge of the overwritten range can never reach a cell
    // this batch has just written -- which is what makes the eviction safe on a re-decode as well.
    llama_pos pos_first = -1;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] > 0 && ubatch.seq_id[i][0] == seq_id) {
            pos_first = pos_first < 0 ? ubatch.pos[i] : std::min(pos_first, ubatch.pos[i]);
        }
    }

    // one full scan of the ring, collecting cells for this sequence.  `evict_below` >= 0 additionally
    // accepts a cell of THIS sequence holding a position below it (the ring fallback described above).
    auto scan = [&](llama_pos evict_below) -> bool {
        uint32_t n_tested_scan = 0;

        while (true) {
            if (head_cur + n_test > n_cells) {
                n_tested_scan += n_cells - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested_scan++;

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos    pos_cell    = cells.pos_get(idx);
                    const llama_seq_id seq_id_cell = cells.seq_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    // SWA mask (never recycle masked cells in a full-size SWA cache)
                    if (!swa_keep_all && llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                        can_use = true;
                    }

                    // the truncating window's ring fallback (issue #297): the sequence's own oldest cells
                    if (!can_use && evict_below >= 0 && seq_id_cell == seq_id && pos_cell < evict_below) {
                        can_use = true;
                    }
                } else if (!can_use && !swa_keep_all && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask: a cell shared by several sequences is reusable once it is masked for ALL of
                    // them (upstream #32309) -- a shared prompt prefix would otherwise never be recycled and
                    // the SWA cache (n_swa*n_seq_max + n_ubatch) would run out of cells on its account
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    idxs.push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (idxs.size() == n_tokens) {
                break;
            }

            if (cont) {
                idxs.clear();
            }

            if (n_tested_scan >= n_cells) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", func, n_tokens);
                return false;
            }
        }

        return true;
    };

    if (!scan(-1)) {
        idxs.clear();

        // the ring fallback: evict the sequence's oldest cells, but only as many as the batch needs and
        // only from below `pos_first`.  `nth_element` finds the age threshold the batch needs without
        // sorting the cache; cells sharing the threshold position are all eligible, which can evict a
        // few cells more than strictly needed (harmless: they are the oldest ones either way).
        bool ok = false;

        if (swa_ring && pos_first > 0) {
            std::vector<llama_pos> cand;
            cand.reserve(n_tokens + 256);

            for (uint32_t i = 0; i < n_cells; ++i) {
                if (!cells.is_empty(i) && cells.seq_count(i) == 1 && cells.seq_get(i) == seq_id) {
                    const llama_pos p = cells.pos_get(i);
                    if (p < pos_first) {
                        cand.push_back(p);
                    }
                }
            }

            if (cand.size() >= n_tokens) {
                std::nth_element(cand.begin(), cand.begin() + (n_tokens - 1), cand.end());
                const llama_pos thr = cand[n_tokens - 1];

                if (!swa_ring_reported) {
                    swa_ring_reported = true;
                    LLAMA_LOG_INFO("%s: draft window ring eviction is active: the position window could "
                            "not place a %u-token batch of seq %d (compressed / non-advancing positions, "
                            "e.g. an M-RoPE image chunk), so its oldest cells (pos <= %d) were evicted.  "
                            "The drafter's cache is lossy by design; the target verifies every token.\n",
                            func, n_tokens, (int) seq_id, (int) thr);
                } else {
                    LLAMA_LOG_DEBUG("%s: stream[%d], seq %d: ring fallback evicts cells with pos <= %d "
                            "(%zu candidates, %u needed)\n", func, seq_to_stream[seq_id], (int) seq_id,
                            (int) thr, cand.size(), n_tokens);
                }

                head_cur = 0;
                ok = scan(thr + 1);
                if (!ok) {
                    idxs.clear();
                }
            }
        }

        if (!ok) {
            return { };
        }
    }

    return true;
}

//
// the last whole function of this block: `get_n_kv_used` (the windowed KV's spill boundary and the pinned-RAM
// accounting follow the cells that EXIST, never the graph's padded extent -- issue #314 F7).  patch-restructure
// T5, moved VERBATIM; T7: the context's derived-mask forwards (block 05) left for `llama-kv-mask.cpp`.
//

uint32_t llama_kv_cache::get_n_kv_used(const slot_info & sinfo) const {
    // the cells that actually exist, with no padding: the windowed KV's spill boundary and the pinned-RAM
    // accounting follow this, never the graph's padded extent (issue #314 F7)
    uint32_t result = 0;
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];
        const uint32_t used = parked.empty() ? cells.used_max_p1() : cells.used_max_p1_below(park_bound());
        result = std::max(result, used);
    }
    return result;
}

#include "common-context.cuh"
#include "ggml-host-alloc.h"
// wip/kv-residency (TODO #117): the grow-only VMM region -- the O1 "fixed KV region" primitive.
// Contract, driver facts and the two traps: ggml-cuda-vmm-region.h.
//
// Nothing in the delivery calls this yet: the KV buffer type that will consume it is the next slice, and
// until then the only reachable entry point is the GGML_CUDA_VMM_REGION_SELFTEST diagnostic below (the
// same pattern LLAMA_RS_ROLLBACK_DEBUG / MOE_EXPERT_CACHE_VALIDATE / GGML_META_SS_VERIFY use: the
// primitive lives inside the backend library, so a diagnostic is the only way to exercise it in-tree).

#include "ggml-cuda-vmm-region.h"
#include "ggml-cuda-vmm.h"

#include "common.cuh"
#include "ggml-impl.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

// One mapping.  Mixed backing (A2) needs mappings of *different* sizes inside one reservation -- a 2 MiB
// bulk and a 4 KiB-granular segment boundary -- so the extent is a table, not a per-unit bitmap.  `maps` is
// kept sorted by `off` with no overlaps and no two entries touching (a request that would extend an existing
// mapping is coalesced), which is what makes `is_mapped` a scan and `free` one unmap per entry.
struct vmm_mapping {
    size_t off   = 0;
    size_t bytes = 0;
    bool   host  = false;   // backed by pinned system RAM instead of VRAM
    // DIAGNOSTIC (block §3.7.6): fingerprint of a HOST mapping's contents as the flip left them, so a later
    // mutation of the spill can be caught and localised without a full dump.
    uint64_t h_flip  = 0;
    size_t   nz_flip = 0;
    bool     reported = false;
};

struct ggml_cuda_vmm_region {
    int      device  = -1;
    int      phys    = -1;
    size_t   size    = 0;   // the VA reservation
    size_t   unit    = 0;   // bulk map granularity (`unit`-sized steps by default)
    size_t   gran    = 0;   // the driver's MINIMUM granularity (4 KiB): what a boundary must align to
    size_t   mapped  = 0;   // bytes mapped (device + host)
    size_t   mapped_host = 0;
    void *   base    = nullptr;
    std::vector<vmm_mapping> maps;
    // pinned staging for a remap (grow-only, one unit's worth is enough for the sliding window)
    ggml_host_alloc_t stage_alloc = nullptr;
    void *   stage       = nullptr;
    size_t   stage_bytes = 0;
    // device scratch of the same size: a restore into a freshly mapped HOST-location chunk must go through a
    // device write (see `vmm_attach`)
    void *   dev_stage       = nullptr;
    size_t   dev_stage_bytes = 0;
    // Windowed KV slide credits: the VRAM a device->host flip released, kept as VMM physical allocations (the
    // same allocator the mappings use, NOT a cudaMalloc allocation -- the HIP runtime's allocator caches whole
    // segments and fragments the pool the VMM workspace pool needs at the VRAM limit) so the next device
    // mapping of this region takes it back instead of whatever else grabbed it meanwhile (a workspace pool).
    // The window's committed footprint therefore stays this region's across slides.
    std::vector<std::pair<CUmemGenericAllocationHandle, size_t>> credits;
    // DIAGNOSTIC-only scratch for `vmm_fingerprint`: it must NOT use `stage`/`dev_stage`, which hold a flip's
    // live payload (using them silently corrupted the staged bytes and made the instrument lie).
    ggml_host_alloc_t probe_alloc = nullptr;
    void *   probe_host       = nullptr;
    size_t   probe_bytes      = 0;
    void *   probe_dev        = nullptr;
    // Intersection of physical device ordinals granted access across every mapping in this region.
    // Initialized to the owner bit on creation and updated on every `vmm_map` under `g_vmm_region_mtx`.
    uint32_t peer_mask        = 0;
    bool     peer_mask_init   = false;
};

namespace {

std::mutex                          g_vmm_region_mtx;
std::vector<ggml_cuda_vmm_region *> g_vmm_regions;
std::atomic<int>                    g_vmm_region_count { 0 };

__global__ void vmm_copy_kernel(uint4 * __restrict__ dst, const uint4 * __restrict__ src, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

// Copy `bytes` between device addresses (either side may be a HOST-location mapping) with a kernel.
// `cudaMemcpy` is NOT usable here: an H2D into a freshly mapped host-location chunk, and a D2D whose source is
// one, both complete "successfully" and leave zeros (measured 2026-10-30: stage=0x53, read=0x00 at byte 0 of a
// 4 MiB restore).  A kernel read/write of that VA is what the probes measured working (device write 53 GB/s).
static bool vmm_device_copy(void * dst, const void * src, size_t bytes) {
    if (bytes % 16 != 0) {
        return false;   // every mapping is a multiple of the driver's minimum granularity (>= 4 KiB)
    }
    vmm_copy_kernel<<<512, 256>>>((uint4 *) dst, (const uint4 *) src, bytes / 16);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

size_t vmm_up(size_t x, size_t a) {
    return a == 0 ? x : ((x + a - 1) / a) * a;
}

// DEVICE DISCIPLINE (issue #275): every entry point that can reach the driver binds the device FIRST, so the
// VMM traffic (`cuMemAddressReserve`, `cuMemCreate`/`Map`/`SetAccess`, `cuMemUnmap`, `cuMemAddressFree`, the
// cudaMalloc/hostAlloc quarantine and the staging copies) always runs in the region's own context.  Binding
// here rather than at each call site is the invariant: a new caller cannot forget it, and a caller that
// merely *constructs* a buffer type cannot run cross-context driver traffic by accident (which is exactly
// what broke the first kernel launch on Windows/HCC -- see the header).
static void vmm_bind_device(int device) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        ggml_cuda_set_device(device);
    }
}

// The backend already queried this once at init (`ggml_cuda_info().devices[].vmm_granularity`, the
// RECOMMENDED granularity) and latched whether the driver offers VMM at all, so there is no second query
// and no need for the `CUresult`/`CU_MEM_ALLOC_GRANULARITY_MINIMUM` macros -- which `vendors/hip.h` does
// not map (only the RECOMMENDED one), and adding them would touch a header every backend compiles.
// The driver's MINIMUM map granularity (4 KiB on gfx1201).  A mapping must be a whole multiple of it, and a
// mixed-backing segment boundary is aligned to it.  Cached: two driver round trips per process at most.
size_t vmm_granularity_min(int device) {
    static size_t cache[GGML_CUDA_MAX_DEVICES] = {};
    static bool   done [GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !ggml_cuda_info().devices[device].vmm) {
        return 0;
    }
    if (done[device]) {
        return cache[device];
    }
    done[device] = true;
    vmm_bind_device(device);   // the granularity query is a driver call (issue #275)
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = ggml_cuda_get_physical_device(device);
    size_t g = 0;
    if (cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != cudaSuccess || g == 0) {
        (void) cudaGetLastError();
        g = (size_t) 2 << 20;   // conservative fallback: the recommended granularity
    }
    return cache[device] = g;
}

size_t vmm_granularity(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !info.devices[device].vmm) {
        return 0;
    }
    const size_t g = info.devices[device].vmm_granularity;
    return g != 0 ? g : ((size_t) 2 << 20);
}

// ----------------------------------------------------------------------------------------------------------
// THE VMM HOST-MAPPING HAZARD (`A2-MIXED-BACKING.md` §3.7.6 / §3.7.9, TODO #118, measured 2026-10-30)
//
// A kind flip is `cuMemUnmap` of the old mapping followed by `cuMemCreate`/`cuMemMap` of the new one at the
// same VA.  On this driver that pair can DESTROY THE CONTENTS OF A DIFFERENT, LIVE host-location mapping in
// the same reservation: the mapping flipped one step earlier reads back as all zeros (whole 4 MiB mappings,
// exhaustively, with a 0xAB canary overwritten, so it is a real write and not a stale read).  In the windowed
// KV that silently shifted the prefill logits (KLD 0.004973 / 98.761 % on a 27B q8_0 arm) and changed the
// greedy text on every arm that actually spilled -- including the 4B, whose earlier "immunity" was only
// because those arms never reached a flip.  Neither the flip's stage-out nor its restore was at fault: both
// compare byte-exact against an independent copy-engine read.
//
// The trigger is the RELEASE of physical by `cuMemUnmap`: holding the just-released block in the runtime
// allocator's free list for the duration of the following create makes the whole slide byte-exact (32/32
// flips, 0/8 corrupted mappings, KLD -0.000000 / 100.000 %).  Isolated reproducer and its discriminating
// arms: `wip/kv-residency/hostmap-hazard-probe.cc` (default arm FAILS, `--precreate` still fails, `--grab`
// passes).  So `vmm_map` takes a hold first -- on EVERY map site, not only the flip, because the hazard is a
// property of the create that follows a release, and the map-new path (`ensure_span`, `grow_for`, a state
// restore crossing into the spill) can follow one too.
//
// `LLAMA_KV_REGION_QUARANTINE=0` is the kill-switch (A/B and bisection only -- with it off the spill is NOT
// numerically transparent).  The hold is the size of the mapping being created, so it scales with the unit.
// A refused hold FAILS the mapping: proceeding without it is a silent wrong answer, and the region's contract
// is to refuse loudly and let the caller fall back to today's fit-or-fail.

namespace {

struct vmm_quarantine_hold {
    void * p = nullptr;

    bool acquire(size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            p = nullptr;
            return false;
        }
        return true;
    }
    ~vmm_quarantine_hold() {
        if (p != nullptr) {
            (void) cudaFree(p);
        }
    }
};

// Diagnostic switches for the region path: they are read ONCE per process (issue #273's getenv audit) --
// vmm_map/vmm_unmap/vmm_remap run per batch when a KV window is active.
static bool vmm_trace_on() {
    static const bool on = getenv("LLAMA_KV_REGION_TRACE") != nullptr;
    return on;
}

static bool vmm_debug_on() {
    static const bool on = getenv("LLAMA_KV_REGION_DEBUG") != nullptr;
    return on;
}

static bool vmm_canary_on() {
    static const bool on = getenv("LLAMA_KV_REGION_CANARY") != nullptr;
    return on;
}

// The SLIDE RESERVE: one map unit of VRAM per device, taken when a windowed region commits its window
// (`ggml_cuda_vmm_region_prepare_window`) and spent only when the card is otherwise full.  A slide needs one
// spare unit at the moment it runs: the flip frees the trailing unit, the hold (below) takes it, and the new
// unit above the window needs a second one.  At the VRAM limit -- the ggml pools and the optional staging
// buffers take every free byte between batches -- that second unit is not there, the map is refused and the
// batch aborts (grow_regions).  `vmm_map` frees the reserve only after its own first attempt failed and
// takes it back after the hold is released, so the window's footprint is unchanged.
static std::mutex g_vmm_reserve_mtx;
static void *     g_vmm_reserve[GGML_CUDA_MAX_DEVICES]       = {};
static size_t     g_vmm_reserve_bytes[GGML_CUDA_MAX_DEVICES] = {};
static int        g_vmm_window_refs[GGML_CUDA_MAX_DEVICES]   = {};
static std::vector<ggml_cuda_vmm_region *> g_vmm_window_regions;

// Release the reserve of `device` if it covers `bytes`; true = released (the caller retries its allocation).
static bool vmm_reserve_release(int device, size_t bytes) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    vmm_bind_device(device);
    std::lock_guard<std::mutex> lock(g_vmm_reserve_mtx);
    if (g_vmm_reserve[device] == nullptr || g_vmm_reserve_bytes[device] < bytes) {
        return false;
    }
    (void) cudaFree(g_vmm_reserve[device]);
    (void) cudaGetLastError();
    g_vmm_reserve[device] = nullptr;
    return true;
}

// (Re)take the reserve of `device` at its recorded size; false = the card had no room (logged once).
static bool vmm_reserve_take(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    vmm_bind_device(device);
    std::lock_guard<std::mutex> lock(g_vmm_reserve_mtx);
    if (g_vmm_reserve_bytes[device] == 0) {
        return false;
    }
    if (g_vmm_reserve[device] != nullptr) {
        return true;
    }
    void * p = nullptr;
    if (cudaMalloc(&p, g_vmm_reserve_bytes[device]) != cudaSuccess) {
        (void) cudaGetLastError();
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            GGML_LOG_WARN("%s: device %d: the windowed KV's %.2f MiB slide reserve could not be (re)taken; a "
                          "slide at the VRAM limit may be refused\n", __func__, device,
                          g_vmm_reserve_bytes[device] / 1048576.0);
        }
        return false;
    }
    g_vmm_reserve[device] = p;
    return true;
}

// Spends the reserve on demand and gives it back on scope exit.  Declared BEFORE the quarantine hold in
// `vmm_map`, so it is destroyed AFTER it: the unit the hold kept is free again when the reserve is retaken.
struct vmm_reserve_spend {
    int  device = -1;
    bool spent  = false;
    bool spend(int dev, size_t bytes) {
        if (spent || !vmm_reserve_release(dev, bytes)) {
            return false;
        }
        device = dev;
        spent  = true;
        return true;
    }
    ~vmm_reserve_spend() {
        if (spent) {
            (void) vmm_reserve_take(device);
        }
    }
};

static size_t vmm_credit_bytes(const ggml_cuda_vmm_region * r) {
    size_t total = 0;
    for (const auto & c : r->credits) {
        total += c.second;
    }
    return total;
}

// Keep `bytes` of the VRAM a flip just released as a credit (best effort: nothing else runs in between).
// The credit is a VMM physical allocation handle (not a plain cudaMalloc): it lives in the same allocator as
// the mappings and the slide reserve, so spending it returns physical the next cuMemCreate can actually use.
static void vmm_credit_take(ggml_cuda_vmm_region * r, size_t bytes) {
    vmm_bind_device(r->device);
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = r->phys;
    CUmemGenericAllocationHandle h = 0;
    if (cuMemCreate(&h, bytes, &prop, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            GGML_LOG_WARN("%s: device %d: could not keep the %.2f MiB a slide released; a later slide at the VRAM "
                          "limit may be refused\n", __func__, r->device, bytes / 1048576.0);
        }
        return;
    }
    size_t held = 0;
    {
        std::lock_guard<std::mutex> lock(g_vmm_region_mtx);
        r->credits.emplace_back(h, bytes);
        held = vmm_credit_bytes(r);
    }
    if (vmm_debug_on()) {
        GGML_LOG_INFO("%s: device %d: slide credit taken %.2f MiB (held %.2f MiB)\n", __func__, r->device,
                bytes / 1048576.0, held / 1048576.0);
    }
}

// Give back credits until at least `bytes` are free for the device mapping about to be created.  Oldest first,
// so the VRAM the latest flip released is given back last.
static void vmm_credit_spend(ggml_cuda_vmm_region * r, size_t bytes) {
    {
        std::lock_guard<std::mutex> lock(g_vmm_region_mtx);
        if (r->credits.empty()) {
            return;
        }
    }
    vmm_bind_device(r->device);
    size_t freed = 0;
    size_t held  = 0;
    {
        std::lock_guard<std::mutex> lock(g_vmm_region_mtx);
        size_t n = 0;
        while (freed < bytes && n < r->credits.size()) {
            (void) cuMemRelease(r->credits[n].first);
            freed += r->credits[n].second;
            n++;
        }
        if (n > 0) {
            r->credits.erase(r->credits.begin(), r->credits.begin() + n);
        }
        held = vmm_credit_bytes(r);
    }
    if (freed > 0 && vmm_debug_on()) {
        GGML_LOG_INFO("%s: device %d: slide credit spent %.2f MiB for a %.2f MiB mapping (held %.2f MiB)\n",
                __func__, r->device, freed / 1048576.0, bytes / 1048576.0, held / 1048576.0);
    }
}

bool vmm_quarantine_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_KV_REGION_QUARANTINE");
        return e == nullptr || e[0] == '\0' || strcmp(e, "0") != 0;
    }();
    return on;
}

}  // namespace

// Map `bytes` of fresh physical at `addr` and grant READWRITE to the owner, then each peer on its own
// (best effort -- a refused peer descriptor must not fail the mapping; the slab's helper documents the
// `-sm tensor` fault that taught that).  The handle is released after a successful map.
bool vmm_map(ggml_cuda_vmm_region * r, size_t addr_off, size_t bytes, bool host = false) {
    // Take the physical an imminent `cuMemUnmap` released out of the pool before creating this mapping: see
    // the hazard note above.  Held across `cuMemCreate`/`cuMemMap`/`cuMemSetAccess` and released on return.
    const bool quarantine = vmm_quarantine_enabled();
    vmm_reserve_spend   reserve;   // destroyed after `hold`: see vmm_reserve_spend
    vmm_quarantine_hold hold;
    // The hold is always tried FIRST, so a just-released physical that is free still goes into it; only when
    // the card has no unit left (the released physical is not free as a whole, or there was no release) is
    // the slide reserve spent on the hold.
    if (quarantine && !hold.acquire(bytes) && !(reserve.spend(r->device, bytes) && hold.acquire(bytes))) {
        GGML_LOG_ERROR("%s: device %d: could not reserve a %.2f MiB hold for the map at %.2f MiB.  The hold is "
                       "what keeps a VMM host-location mapping in this reservation from being zeroed by the "
                       "driver (LLAMA_KV_REGION_QUARANTINE); mapping without it is a silent wrong answer, so the "
                       "window is refused instead.  Free %.2f MiB of VRAM, or unset LLAMA_KV_REGION.\n",
                       __func__, r->device, bytes / 1048576.0, addr_off / 1048576.0, bytes / 1048576.0);
        return false;
    }
    // a device mapping takes the VRAM an earlier slide released (after the hold, so the hold never gets it)
    if (!host) {
        vmm_credit_spend(r, bytes);
    }
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    // A host-location handle is pinned system RAM granted device access: the device can read AND write it
    // (measured: 28.4 GB/s, both directions, through the copy engine too), which is why mixed backing needs
    // no kernel change.  Same code path otherwise -- a VMM mapping is a VMM mapping.
    prop.location.type = host ? CU_MEM_LOCATION_TYPE_HOST : CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = host ? 0 : r->phys;

    CUmemGenericAllocationHandle handle = 0;
    if (cuMemCreate(&handle, bytes, &prop, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        // a device-located create at the VRAM limit: spend the slide reserve (if the hold did not already) and
        // retry once.  The hold still keeps whatever an unmap released, so the quarantine is unchanged.
        if (host || !reserve.spend(r->device, bytes) || cuMemCreate(&handle, bytes, &prop, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const CUdeviceptr addr = (CUdeviceptr) ((uintptr_t) r->base + addr_off);
    if (cuMemMap(addr, bytes, 0, handle, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cuMemRelease(handle);
        return false;
    }

    CUmemAccessDesc own = {};
    own.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    own.location.id   = r->phys;
    own.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (cuMemSetAccess(addr, bytes, &own, 1) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cuMemUnmap(addr, bytes);
        (void) cuMemRelease(handle);
        return false;
    }
    // The peers are granted BEST EFFORT -- a refused descriptor must not fail the mapping -- and on Windows HIP
    // they are NOT ATTEMPTED AT ALL: `hipMemSetAccess` access-violates (0xC0000005) inside `amdhip64_7.dll` the
    // moment it is handed a NON-OWNER device descriptor (the same driver fault that makes `GGML_CUDA_SLAB` default
    // off there, INVARIANTS.md r493), and WDDM grants no GPU-to-GPU peer access, so there is nothing to grant.  The
    // OWNER access above is the whole requirement; a device that does need to read this range stages through host
    // on that platform (`ggml_cuda_peer_copy_staged`), and the census below is what proves this branch ran.
    uint32_t granted = (r->phys >= 0 && r->phys < 32) ? (1u << (uint32_t) r->phys) : 0u;
#if defined(_WIN32) && defined(GGML_USE_HIP)
    static const bool peer_note = [](const char * fn, int dev) {
        GGML_LOG_INFO("%s: device %d: Windows WDDM/HIP: peer access to a VMM region is not granted "
                      "(hipMemSetAccess access-violates on a non-owner descriptor); owner access only\n",
                      fn, dev);
        return true;
    }(__func__, r->device);
    (void) peer_note;
#else
    const int n_dev = ggml_backend_cuda_get_device_count();
    for (int d = 0; d < n_dev; d++) {
        const int p = ggml_cuda_get_physical_device(d);
        if (p == r->phys) {
            continue;
        }
        CUmemAccessDesc peer = {};
        peer.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        peer.location.id   = p;
        peer.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(addr, bytes, &peer, 1) != cudaSuccess) {
            (void) cudaGetLastError();   // owner access stands; copies from that peer stage via host
        } else if (p >= 0 && p < 32) {
            granted |= 1u << (uint32_t) p;
        }
    }
#endif
    {
        std::lock_guard<std::mutex> lock(g_vmm_region_mtx);
        if (!r->peer_mask_init) {
            r->peer_mask      = granted;
            r->peer_mask_init = true;
        } else {
            r->peer_mask &= granted;
        }
    }
    (void) cuMemRelease(handle);   // the mapping keeps the physical alive
    if (vmm_trace_on()) {
        fprintf(stderr, "MMAP   addr=%8.3f MiB bytes=%7.3f host=%d\n", addr_off / 1048576.0, bytes / 1048576.0, (int) host);
        fflush(stderr);
    }
    return true;
}

void vmm_unmap(ggml_cuda_vmm_region * r, size_t addr_off, size_t bytes) {
    if (bytes == 0) {
        return;
    }
    const CUdeviceptr addr = (CUdeviceptr) ((uintptr_t) r->base + addr_off);
    if (vmm_trace_on()) {
        fprintf(stderr, "MUNMAP addr=%8.3f MiB bytes=%7.3f\n", addr_off / 1048576.0, bytes / 1048576.0);
        fflush(stderr);
    }
    if (cuMemUnmap(addr, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

}  // namespace

// Release up to `bytes` of slide credits held by windowed regions on `device`; see the header.  The workspace
// pool calls this when its own `cuMemCreate` fails, so the region's retained footprint cannot starve a pool
// growth the process needs (it reclaims oldest credits first, the same order vmm_credit_spend uses).
size_t ggml_cuda_vmm_region_reclaim_credits(int device, size_t bytes) {
    if (bytes == 0 || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    vmm_bind_device(device);
    size_t freed = 0;
    std::lock_guard<std::mutex> lock(g_vmm_region_mtx);
    for (ggml_cuda_vmm_region * r : g_vmm_regions) {
        if (r == nullptr || r->device != device) {
            continue;
        }
        size_t n = 0;
        while (freed < bytes && n < r->credits.size()) {
            (void) cuMemRelease(r->credits[n].first);
            freed += r->credits[n].second;
            n++;
        }
        if (n > 0) {
            r->credits.erase(r->credits.begin(), r->credits.begin() + n);
        }
        if (freed >= bytes) {
            break;
        }
    }
    if (freed > 0) {
        GGML_LOG_INFO("%s: device %d: reclaimed %.2f MiB of slide credits for a %.2f MiB request\n", __func__,
                device, freed / 1048576.0, bytes / 1048576.0);
    }
    return freed;
}

ggml_cuda_vmm_region * ggml_cuda_vmm_region_create(int device, size_t bytes, size_t unit, char * err, size_t errsz) {
    auto fail = [&](const char * why) -> ggml_cuda_vmm_region * {
        if (err != nullptr && errsz > 0) {
            std::snprintf(err, errsz, "%s", why);
        }
        return nullptr;
    };
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return fail("bad device");
    }
    if (bytes == 0) {
        return fail("zero size");
    }

    vmm_bind_device(device);   // `cuMemAddressReserve`/`cuMemCreate` are driver calls (issue #275)
    const int phys = ggml_cuda_get_physical_device(device);
    const size_t gran = vmm_granularity(device);
    if (gran == 0) {
        return fail("VMM unavailable on this device");
    }
    size_t u = unit != 0 ? unit : ((size_t) 64 << 20);
    u = vmm_up(u, gran);

    auto * r = new ggml_cuda_vmm_region();
    r->device = device;
    r->phys   = phys;
    r->unit   = u;
    r->gran   = vmm_granularity_min(device);
    if (r->gran == 0) {
        r->gran = gran;   // the recommended granularity: always legal, just coarser
    }
    r->size   = vmm_up(bytes, u);
    r->maps.reserve(1024);

    CUdeviceptr base = 0;
    if (cuMemAddressReserve(&base, r->size, 0, 0, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        delete r;
        return fail("cuMemAddressReserve refused the VA reservation");
    }
    r->base      = (void *) base;
    r->peer_mask = (phys >= 0 && phys < 32) ? (1u << (uint32_t) phys) : 0u;
    {
        std::lock_guard<std::mutex> lock(g_vmm_region_mtx);
        // Publish the count BEFORE the entry: the lock-free fast path reads the count without the mutex, and a
        // reader that saw zero after the push but before the store would skip the guard for a live region.
        // With the store first a reader that sees a non-zero count blocks on the mutex until `push_back` lands.
        g_vmm_region_count.store((int) g_vmm_regions.size() + 1, std::memory_order_release);
        g_vmm_regions.push_back(r);
    }

    if (err != nullptr && errsz > 0) {
        err[0] = '\0';
    }
    return r;   // nothing is mapped yet: mapped == 0
}

namespace {

// Is [off, off + bytes) covered by one mapping, and is that mapping host-backed?  (Mappings never overlap,
// so "covered" means exactly one entry contains the whole range.)
// The mapping whose range contains (or starts at) `off`, or nullptr.  `maps` is sorted by `off` and
// non-overlapping, so this is a binary search: the sliding window calls it once per cell per batch.
const vmm_mapping * vmm_at(const ggml_cuda_vmm_region * r, size_t off) {
    auto it = std::upper_bound(r->maps.begin(), r->maps.end(), off,
            [](size_t v, const vmm_mapping & m) { return v < m.off; });
    if (it == r->maps.begin()) {
        return nullptr;
    }
    --it;
    return off - it->off < it->bytes ? &*it : nullptr;
}

// The first mapping that starts strictly after `off`, or nullptr.
const vmm_mapping * vmm_next(const ggml_cuda_vmm_region * r, size_t off) {
    auto it = std::upper_bound(r->maps.begin(), r->maps.end(), off,
            [](size_t v, const vmm_mapping & m) { return v < m.off; });
    return it == r->maps.end() ? nullptr : &*it;
}

bool vmm_find(const ggml_cuda_vmm_region * r, size_t off, size_t bytes, size_t * end, bool * host) {
    // "Is every byte of [off, off+bytes) mapped?" -- a range may span several mappings (they are one per
    // `cuMemMap`, so a multi-unit extent is a run of them).  `end`/`host` describe the FIRST mapping.
    size_t a = off;
    const size_t b = off + bytes;
    bool first = true;
    while (a < b) {
        const vmm_mapping * m = vmm_at(r, a);
        if (m == nullptr) {
            return false;
        }
        if (first) {
            if (end  != nullptr) { *end  = m->off + m->bytes; }
            if (host != nullptr) { *host = m->host; }
            first = false;
        }
        a = m->off + m->bytes;
    }
    return true;
}

// Insert a mapping and keep the table sorted.  Entries are NOT coalesced: one entry is exactly one driver
// mapping, i.e. exactly one `cuMemMap` -- and that is what a kind flip can safely rewrite.
//
// The table used to coalesce same-kind neighbours, which made a flip move (and re-map) a *range of driver
// mappings* as one: `cuMemUnmap`/`cuMemMap` over several prior map calls, and the H2D copy that restores the
// staged bytes then landed only in the first of them (measured 2026-10-30: a 24 MiB entry re-mapped and
// re-filled read back zeros everywhere except the first 8 MiB).  A table entry that matches the driver's own
// granularity keeps every flip a single, well-defined operation.
void vmm_insert(ggml_cuda_vmm_region * r, size_t off, size_t bytes, bool host) {
    // One entry per DRIVER mapping, i.e. per `cuMemMap`.  The table used to coalesce same-kind neighbours,
    // which looks harmless but makes a kind flip rewrite a *range* of prior map calls as one: the unmap/map
    // pair then spans several mappings and the H2D copy that restores the staged bytes lands only in the first
    // of them (measured 2026-10-30: an 8 MiB unit inside a coalesced 24 MiB entry read back all zeros after its
    // flip).  Keeping the entries 1:1 also makes "does this request coincide with a mapping?" -- the question a
    // flip has to answer -- exact.
    size_t i = 0;
    while (i < r->maps.size() && r->maps[i].off < off) { ++i; }
    r->maps.insert(r->maps.begin() + (long) i, vmm_mapping{off, bytes, host});
    r->mapped += bytes;
    if (host) { r->mapped_host += bytes; }
}

}  // namespace

bool ggml_cuda_vmm_region_map_span(ggml_cuda_vmm_region * r, size_t off, size_t bytes, bool host) {
    if (r == nullptr) {
        return false;
    }
    if (bytes == 0) {
        return true;
    }
    if (off > r->size || bytes > r->size - off) {
        return false;   // outside the reservation -- the caller sized the region for its own extent
    }
    vmm_bind_device(r->device);   // cuMemCreate/Map/SetAccess + the quarantine cudaMalloc (issue #275)
    // Round OUTWARD to the driver's minimum granularity (a host mapping must be a whole multiple of it, and a
    // mixed-backing boundary is 4 KiB-granular), then map in <=`unit` pieces.  Rounding outward can only touch
    // more VA than asked for, never a byte outside the reservation.
    const size_t g  = r->gran != 0 ? r->gran : (size_t) 4096;
    size_t a = (off / g) * g;
    size_t b = vmm_up(off + bytes, g);
    if (b > r->size) { b = r->size; }

    while (a < b) {
        if (const vmm_mapping * cur = vmm_at(r, a)) {
            a = cur->off + cur->bytes;   // already mapped: skip it (the driver refuses a re-map)
            continue;
        }
        size_t n = r->unit;
        if (const vmm_mapping * nxt = vmm_next(r, a)) {
            if (nxt->off - a < n) { n = nxt->off - a; }   // do not step over an existing mapping
        }
        if (b - a < n) { n = b - a; }
        if (!vmm_map(r, a, n, host)) {
            return false;             // leave what did map: those bytes are valid and cleared
        }
        vmm_insert(r, a, n, host);
        if (vmm_trace_on()) {
            fprintf(stderr, "MSETsp addr=%8.3f MiB bytes=%7.3f host=%d\n", a / 1048576.0, n / 1048576.0, (int) host);
            fflush(stderr);
        }
        // A fresh mapping can contain stale bytes (measured), so clear exactly what was just mapped.
        if (cudaMemset((char *) r->base + a, 0, n) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        a += n;
    }
    return true;
}

// Grow the pinned scratch to hold `bytes` (the staged bytes of one mapping).
static bool vmm_ensure_stage(ggml_cuda_vmm_region * r, size_t bytes) {
    if (bytes > r->stage_bytes) {
        if (r->stage_alloc != nullptr) {
            ggml_host_alloc_free(r->stage_alloc);
            r->stage_alloc = nullptr;
            r->stage = nullptr;
            r->stage_bytes = 0;
        }
        ggml_host_alloc_desc desc{};
        desc.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
        desc.size      = bytes;
        desc.alignment = 4096;
        desc.portable  = true;
        desc.mapped    = true;
        desc.tag       = "vmm-stage";
        r->stage_alloc = ggml_host_alloc_new(&desc);
        if (r->stage_alloc == nullptr) {
            return false;
        }
        r->stage = ggml_host_alloc_host_ptr(r->stage_alloc);
        r->stage_bytes = bytes;
    }
    return true;
}

// Grow the device scratch (the staging copy's device-side leg).
static bool vmm_ensure_dev_stage(ggml_cuda_vmm_region * r, size_t bytes) {
    if (bytes > r->dev_stage_bytes) {
        if (r->dev_stage != nullptr) { (void) cudaFree(r->dev_stage); r->dev_stage = nullptr; r->dev_stage_bytes = 0; }
        void * d = nullptr;
        if (cudaMalloc(&d, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        r->dev_stage = d;
        r->dev_stage_bytes = bytes;
    }
    return true;
}

// Allocate what a slide of this region will need up front, while the card still has room: both staging
// scratches at `stage_bytes` (one mapping is at most one unit) and the device's slide reserve of one unit.
// Called when a windowed region commits its window; idempotent.  false = something could not be taken (the
// window still works while the card has free memory).
bool ggml_cuda_vmm_region_prepare_window(ggml_cuda_vmm_region * r, size_t stage_bytes) {
    if (r == nullptr || stage_bytes == 0) {
        return false;
    }
    vmm_bind_device(r->device);
    bool ok = vmm_ensure_stage(r, stage_bytes) && vmm_ensure_dev_stage(r, stage_bytes);
    if (r->device >= 0 && r->device < GGML_CUDA_MAX_DEVICES) {
        {
            std::lock_guard<std::mutex> lock(g_vmm_reserve_mtx);
            if (std::find(g_vmm_window_regions.begin(), g_vmm_window_regions.end(), r) == g_vmm_window_regions.end()) {
                g_vmm_window_regions.push_back(r);
                g_vmm_window_refs[r->device]++;
                if (g_vmm_reserve_bytes[r->device] < r->unit) {
                    if (g_vmm_reserve[r->device] != nullptr) {
                        (void) cudaFree(g_vmm_reserve[r->device]);
                        (void) cudaGetLastError();
                        g_vmm_reserve[r->device] = nullptr;
                    }
                    g_vmm_reserve_bytes[r->device] = r->unit;
                }
            }
        }
        ok = vmm_reserve_take(r->device) && ok;
    }
    return ok;
}

// Retake the device's slide reserve if an earlier retake failed (cheap when it is held).
void ggml_cuda_vmm_region_reserve_retake(ggml_cuda_vmm_region * r) {
    if (r == nullptr || r->device < 0 || r->device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_vmm_reserve_mtx);
        if (g_vmm_reserve_bytes[r->device] == 0 || g_vmm_reserve[r->device] != nullptr) {
            return;
        }
    }
    vmm_bind_device(r->device);
    (void) vmm_reserve_take(r->device);
}

// Stage a mapping's bytes to the pinned scratch, unmap it and drop its table entry (updating the counters).
// A remap is unmap + map, and the driver hands back fresh physical with no relation to what was there
// (measured: stale on device chunks, zero on host ones), so everything that changes a mapping's KIND -- or
// cuts one in two -- goes through this.
static bool vmm_detach(ggml_cuda_vmm_region * r, const vmm_mapping & m) {
    if (!vmm_ensure_stage(r, m.bytes)) {
        return false;
    }
    // nothing may be in flight while the VA is unmapped (the VA stays valid for graphs, the *physical* does not)
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    // mapping -> device scratch -> host stage.  A direct copy whose SOURCE is a host-location mapping is not
    // trusted either (see `vmm_attach`); the device-to-device leg is the one the probes measured as reliable.
    if (!vmm_ensure_dev_stage(r, m.bytes)) {
        return false;
    }
    if (!vmm_device_copy(r->dev_stage, (const char *) r->base + m.off, m.bytes) ||
        cudaMemcpy(r->stage, r->dev_stage, m.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    vmm_unmap(r, m.off, m.bytes);
    const size_t off = m.off, bytes = m.bytes;
    const bool   was_host = m.host;
    r->maps.erase(std::find_if(r->maps.begin(), r->maps.end(),
            [off](const vmm_mapping & e) { return e.off == off; }));
    r->mapped      -= bytes;
    r->mapped_host -= was_host ? bytes : 0;
    return true;
}

// Map [off, off+bytes) from `host` and restore its bytes from the scratch (starting at `stage_off`).
static bool vmm_attach(ggml_cuda_vmm_region * r, size_t off, size_t bytes, bool host, size_t stage_off = 0) {
    if (!vmm_map(r, off, bytes, host)) {
        return false;   // left unmapped: the caller's next batch will refuse loudly rather than read garbage
    }
    // stage -> device scratch -> mapping.  A DIRECT H2D into a freshly mapped HOST-location chunk does not
    // land: measured 2026-10-30, the write is silent and the bytes read back as zeros (stage=0x53, read=0x00 at
    // byte 0 of a 4 MiB restore), which corrupted every spilled KV cell it touched -- a prefill-logit KLD of
    // 0.005 at ctx 8192 and a changed greedy text on the deep arm.  A DEVICE write to the same VA works (the
    // KV's own `set_rows` path writes host-backed cells), so the restore goes through a device scratch.
    if (!vmm_ensure_dev_stage(r, bytes)) {
        return false;
    }
    if (cudaMemcpy(r->dev_stage, (const char *) r->stage + stage_off, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        !vmm_device_copy((char *) r->base + off, r->dev_stage, bytes)) {
        (void) cudaGetLastError();
        return false;
    }
    // The restore must be COMPLETE before any kernel touches the mapping.  The compute graph is enqueued on
    // the backend's own stream, and a copy that is only ordered on the legacy default stream is not ordered
    // against it -- so a batch could read a mapping whose staged bytes are still in flight.
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    vmm_insert(r, off, bytes, host);   // re-insert
    if (vmm_debug_on()) {
        // verify the restore landed (a debug-only readback: an H2D into a freshly mapped VA was measured to
        // land only partially in an earlier revision of this code)
        std::vector<char> chk(bytes);
        if (vmm_device_copy(r->dev_stage, (char *) r->base + off, bytes) &&
                cudaMemcpy(chk.data(), r->dev_stage, bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
            // EXHAUSTIVE (2026-10-30, block §3.7.6): the compare used to step every 512 bytes, which cannot
            // see a corruption smaller than that -- and the open finding is a *small*, deterministic numeric
            // change.  Compare every byte and report the first offset plus how many differ.
            const char * src = (const char *) r->stage + stage_off;
            size_t first_bad = bytes, n_bad = 0;
            for (size_t i = 0; i < bytes; i++) {
                if (chk[i] != src[i]) { if (first_bad == bytes) { first_bad = i; } n_bad++; }
            }
            GGML_LOG_INFO("%s: VERIFY device %d off=%.3f MiB bytes=%.3f MiB -> %s\n", __func__, r->device,
                    off / 1048576.0, bytes / 1048576.0, first_bad == bytes ? "ok (exhaustive)" : "MISMATCH");
            if (first_bad != bytes) {
                GGML_LOG_ERROR("%s: mismatch at byte %zu of %.3f MiB, %zu of %zu bytes differ (stage=%02x read=%02x)\n",
                        __func__, first_bad, bytes / 1048576.0, n_bad, bytes,
                        (unsigned char) src[first_bad], (unsigned char) chk[first_bad]);
            }
        }
    }
    return true;
}

// DIAGNOSTIC (block §3.7.6): read `bytes` at `off` through a device kernel into a host scratch and return a
// FNV-1a hash plus the zero-byte count.  Used to fingerprint a HOST mapping as the flip leaves it and to
// re-check it later, so a mutation of the spill can be caught and localised.
static bool vmm_fingerprint(ggml_cuda_vmm_region * r, size_t off, size_t bytes, uint64_t * h, size_t * nz) {
    if (bytes > r->probe_bytes) {
        if (r->probe_alloc != nullptr) { ggml_host_alloc_free(r->probe_alloc); r->probe_alloc = nullptr; }
        r->probe_host = nullptr;
        if (r->probe_dev  != nullptr) { (void) cudaFree(r->probe_dev);      r->probe_dev  = nullptr; }
        r->probe_bytes = 0;
        ggml_host_alloc_desc desc{};
        desc.scope     = GGML_HOST_ALLOC_SCOPE_DEVICE;
        desc.size      = bytes;
        desc.alignment = 4096;
        desc.portable  = true;
        desc.mapped    = true;
        desc.tag       = "vmm-probe-host";
        r->probe_alloc = ggml_host_alloc_new(&desc);
        if (r->probe_alloc == nullptr) {
            return false;
        }
        r->probe_host = ggml_host_alloc_host_ptr(r->probe_alloc);
        if (cudaMalloc(&r->probe_dev, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            ggml_host_alloc_free(r->probe_alloc); r->probe_alloc = nullptr; r->probe_host = nullptr;
            return false;
        }
        r->probe_bytes = bytes;
    }
    if (!vmm_device_copy(r->probe_dev, (const char *) r->base + off, bytes) ||
            cudaMemcpy(r->probe_host, r->probe_dev, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    // Cross-check: does the COPY ENGINE see the same bytes as a device kernel?  A disagreement would mean the
    // instrument (not the mapping) is wrong, which is exactly the trap that made the sliding-window debug
    // verify blind before.
    if (vmm_debug_on()) {
        std::vector<unsigned char> ce(bytes);
        if (cudaMemcpy(ce.data(), (const char *) r->base + off, bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
            const unsigned char * k = (const unsigned char *) r->probe_host;
            size_t first = bytes, nb = 0;
            for (size_t i = 0; i < bytes; i++) {
                if (k[i] != ce[i]) { if (first == bytes) { first = i; } nb++; }
            }
            if (first != bytes) {
                fprintf(stderr, "READER_DIFF off=%.3f MiB: kernel vs copy-engine differ, %zu of %zu bytes, first at %zu "
                        "(kernel=%02x ce=%02x)\n", off / 1048576.0, nb, bytes, first, k[first], ce[first]);
                fflush(stderr);
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    const unsigned char * p = (const unsigned char *) r->probe_host;
    uint64_t hv = 1469598103934665603ull;
    size_t   z  = 0;
    for (size_t i = 0; i < bytes; i++) {
        hv = (hv ^ p[i]) * 1099511628211ull;
        z += p[i] == 0;
    }
    if (h  != nullptr) { *h  = hv; }
    if (nz != nullptr) { *nz = z;  }
    return true;
}

// DIAGNOSTIC (block §3.7.6): is every host mapping still what the flip left there?  Called from the write
// paths and from the growth points, one line per divergence (which mapping, when, how many bytes changed).
void ggml_cuda_vmm_region_verify_host(ggml_cuda_vmm_region * r, const char * where) {
    if (r == nullptr || !vmm_debug_on()) {
        return;
    }
    for (const vmm_mapping & m : r->maps) {
        if (!m.host || m.h_flip == 0) {
            continue;
        }
        uint64_t h = 0; size_t nz = 0;
        if (!vmm_fingerprint(r, m.off, m.bytes, &h, &nz)) {
            fprintf(stderr, "HOSTMAP_CLOBBER dev=%d at=%s off=%.3f MiB: READBACK FAILED\n",
                    r->device, where, m.off / 1048576.0);
            continue;
        }
        if (h != m.h_flip) {
            vmm_mapping & mm = const_cast<vmm_mapping &>(m);
            if (!mm.reported) {
                mm.reported = true;
                fprintf(stderr, "HOSTMAP_CLOBBER dev=%d at=%s off=%.3f MiB bytes=%.3f MiB: changed (zeros %zu -> %zu)\n",
                        r->device, where, m.off / 1048576.0, m.bytes / 1048576.0, m.nz_flip, nz);
                fflush(stderr);
            }
        }
    }
}

// Preserve a mapping's bytes across a kind change.  Only the sliding window takes this path, once per unit
// per few thousand tokens, so a blocking round trip is the right trade for simplicity here.
//
// This is an `unmap` followed by a `map`, which is exactly the pair the hazard note above `vmm_map` describes;
// `vmm_map` takes the hold that keeps it safe, so nothing here has to.
bool vmm_remap(ggml_cuda_vmm_region * r, const vmm_mapping & m, bool host) {
    const vmm_mapping saved = m;
    const bool dbg = vmm_debug_on();
    if (dbg) {
        GGML_LOG_INFO("%s: FLIP device %d off=%.3f bytes=%.3f -> %s\n", __func__, r->device,
                saved.off / 1048576.0, saved.bytes / 1048576.0, host ? "host" : "vram");
    }
    // STAGE-OUT BLIND SPOT (block §3.7.6, plan step 1, now closed): the restore verify compares the STAGE with
    // the RESTORED bytes, which holds even if the stage itself was filled with the wrong data.  Take an
    // INDEPENDENT read of the mapping first -- the copy engine, the trusted path for a VRAM source -- and
    // compare it against what the flip's own kernel copy put in the stage.  Measured: 32/32 flips byte-exact,
    // so the flip was never the fault; it is kept as the regression test for the copy paths.
    std::vector<char> pre;
    bool pre_ok = false;
    if (dbg && !saved.host) {
        pre.resize(saved.bytes);
        if (cudaDeviceSynchronize() == cudaSuccess &&
                cudaMemcpy(pre.data(), (const char *) r->base + saved.off, saved.bytes,
                    cudaMemcpyDeviceToHost) == cudaSuccess) {
            pre_ok = true;
        } else {
            (void) cudaGetLastError();
        }
    }
    if (!vmm_detach(r, saved)) {
        return false;
    }
    if (pre_ok) {
        const char * st = (const char *) r->stage;
        size_t first_bad = saved.bytes, n_bad = 0;
        for (size_t i = 0; i < saved.bytes; i++) {
            if (pre[i] != st[i]) { if (first_bad == saved.bytes) { first_bad = i; } n_bad++; }
        }
        GGML_LOG_INFO("%s: STAGEOUT device %d off=%.3f MiB -> %s\n", __func__, r->device,
                saved.off / 1048576.0,
                first_bad == saved.bytes ? "ok (copy-engine vs kernel copy, exhaustive)" : "MISMATCH");
        if (first_bad != saved.bytes) {
            GGML_LOG_ERROR("%s: stage-out MISMATCH at byte %zu, %zu of %zu bytes differ (copy-engine=%02x stage=%02x)\n",
                    __func__, first_bad, n_bad, saved.bytes, (unsigned char) pre[first_bad],
                    (unsigned char) st[first_bad]);
        }
    }
    if (!vmm_attach(r, saved.off, saved.bytes, host, 0)) {
        return false;
    }
    if (host && !saved.host) {
        vmm_credit_take(r, saved.bytes);
    }
    if (dbg && host) {
        // CANARY (§3.7.6): overwrite the just-flipped mapping with a known non-zero pattern, so a later change
        // to it is proof that SOMETHING WROTE there, as opposed to a read returning stale bytes.  This is what
        // separated "the spill was written over" from "the reader saw stale bytes" in the hazard hunt.
        if (vmm_canary_on()) {
            if (vmm_ensure_dev_stage(r, saved.bytes)) {
                std::vector<unsigned char> ab(saved.bytes, 0xAB);
                if (cudaMemcpy(r->dev_stage, ab.data(), saved.bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                    (void) vmm_device_copy((char *) r->base + saved.off, r->dev_stage, saved.bytes);
                }
            }
        }
        for (vmm_mapping & e : r->maps) {
            if (e.off == saved.off) {
                e.h_flip = 0; e.nz_flip = 0; e.reported = false;
                (void) vmm_fingerprint(r, e.off, e.bytes, &e.h_flip, &e.nz_flip);
                break;
            }
        }
    }
    return true;
}

bool ggml_cuda_vmm_region_ensure_span(ggml_cuda_vmm_region * r, size_t off, size_t bytes, bool host) {
    if (r == nullptr) {
        return false;
    }
    if (vmm_trace_on()) {
        fprintf(stderr, "ENSURE off=%8.3f MiB bytes=%7.3f host=%d\n", off / 1048576.0, bytes / 1048576.0, (int) host);
        fflush(stderr);
    }
    if (bytes == 0) {
        return true;
    }
    if (off > r->size || bytes > r->size - off) {
        return false;
    }
    vmm_bind_device(r->device);   // a flip is unmap + map + a staged copy (issue #275)
    const size_t g = r->gran != 0 ? r->gran : (size_t) 4096;
    size_t a = (off / g) * g;
    size_t b = vmm_up(off + bytes, g);
    if (b > r->size) { b = r->size; }

    while (a < b) {
        const vmm_mapping * cur = vmm_at(r, a);
        if (cur != nullptr) {
            const size_t cur_end = cur->off + cur->bytes;
            const size_t seg_end = b < cur_end ? b : cur_end;   // the part of [a,b) this mapping covers
            if (cur->host != host) {
                // The kind is wrong for [a, b): flip the mapping, preserving its bytes.
                //
                // A flip is a WHOLE-mapping operation.  The driver refuses a sub-range unmap, and rewriting
                // one mapping as several pieces of mixed kinds (detach, then re-attach head/mid/tail) is NOT
                // safe here: the pieces after the first read back as zeros, i.e. the staged bytes are lost
                // (measured 2026-10-30).  So the spill boundary has to land ON a mapping boundary, and it
                // does by construction -- the window quantises the spilled BYTES down to a whole map unit
                // and every mapping in a windowed region is unit-aligned (`grow_cells`/`init_tensor` round
                // their extents up).  A request may still cover SEVERAL whole mappings (one batch can
                // advance the boundary by more than one unit, and a region whose unit is floored to the
                // driver's granularity has smaller mappings than the unit it was asked for), so flip them
                // one at a time; refuse only a request that covers a mapping in PART, which is a caller bug
                // (silently flipping the whole mapping is how the window once spilled NOTHING at all -- VRAM
                // unchanged, `mapped_host` 0 -- while its warning claimed the tail was in system RAM).
                if (cur->off < a || cur_end > b) {
                    GGML_LOG_ERROR("%s: device %d: refusing to flip [%.2f, %.2f) MiB: the mapping [%.2f, %.2f) "
                                   "MiB covers it only in part, and a partial rewrite of a mapping is not safe on "
                                   "this driver.  A windowed KV keeps every mapping on the map-unit grid; an "
                                   "unaligned request here is a caller bug.\n", __func__, r->device,
                                   a / 1048576.0, b / 1048576.0, cur->off / 1048576.0, cur_end / 1048576.0);
                    return false;
                }
                if (!vmm_remap(r, *cur, host)) {
                    return false;
                }
                a = cur_end;                       // the whole mapping is the kind we want now
                continue;
            }
            a = seg_end;                       // [a, seg_end) is the kind we want now
            continue;
        }
        size_t n = r->unit;
        if (const vmm_mapping * nxt = vmm_next(r, a)) {
            if (nxt->off - a < n) { n = nxt->off - a; }
        }
        if (b - a < n) { n = b - a; }
        if (!vmm_map(r, a, n, host)) {
            return false;
        }
        vmm_insert(r, a, n, host);
        if (vmm_trace_on()) {
            fprintf(stderr, "MSETmap addr=%8.3f MiB bytes=%7.3f host=%d\n", a / 1048576.0, n / 1048576.0, (int) host);
            fflush(stderr);
        }
        if (cudaMemset((char *) r->base + a, 0, n) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        a += n;
    }
    return true;
}

bool ggml_cuda_vmm_region_grow_span(ggml_cuda_vmm_region * r, size_t off, size_t bytes) {
    if (r == nullptr) {
        return false;
    }
    if (bytes == 0) {
        return true;
    }
    if (off > r->size || bytes > r->size - off) {
        return false;
    }
    // O1's form: whole `unit` chunks, rounded outward, VRAM-backed.  Kept for the O1 buffer type and the
    // selftest; mixed backing (A2) calls `map_span` directly with its own granularity.
    const size_t a = (off / r->unit) * r->unit;
    size_t b = vmm_up(off + bytes, r->unit);
    if (b > r->size) { b = r->size; }
    return ggml_cuda_vmm_region_map_span(r, a, b - a, false);
}

bool ggml_cuda_vmm_region_grow(ggml_cuda_vmm_region * r, size_t used_bytes) {
    if (r == nullptr) {
        return false;
    }
    if (used_bytes == 0) {
        return true;
    }
    return ggml_cuda_vmm_region_grow_span(r, 0, used_bytes);
}

bool ggml_cuda_vmm_region_is_mapped(const ggml_cuda_vmm_region * r, size_t off, size_t bytes) {
    if (r == nullptr) {
        return false;
    }
    if (bytes == 0) {
        return off <= r->size;
    }
    if (off > r->size || bytes > r->size - off) {
        return false;
    }
    return vmm_find(r, off, bytes, nullptr, nullptr);
}

size_t ggml_cuda_vmm_region_mapped_host(const ggml_cuda_vmm_region * r) { return r != nullptr ? r->mapped_host : 0; }

size_t ggml_cuda_vmm_region_granularity(int device) { return vmm_granularity_min(device); }

void ggml_cuda_vmm_region_clear(ggml_cuda_vmm_region * r, uint8_t value) {
    if (r == nullptr) {
        return;
    }
    vmm_bind_device(r->device);
    for (const vmm_mapping & m : r->maps) {
        if (cudaMemset((char *) r->base + m.off, value, m.bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
}

size_t ggml_cuda_vmm_region_mapped(const ggml_cuda_vmm_region * r) { return r != nullptr ? r->mapped : 0; }
size_t ggml_cuda_vmm_region_size  (const ggml_cuda_vmm_region * r) { return r != nullptr ? r->size   : 0; }
size_t ggml_cuda_vmm_region_unit  (const ggml_cuda_vmm_region * r) { return r != nullptr ? r->unit   : 0; }
void * ggml_cuda_vmm_region_base  (const ggml_cuda_vmm_region * r) { return r != nullptr ? r->base   : nullptr; }

// DIAGNOSTIC (block §3.7.6): write every mapped byte of the region to `path`, at its own file offset, read
// back through a DEVICE KERNEL -- the access the probes measured as working for a host-location mapping, so
// the dump shows what a kernel (e.g. flash attention) would read rather than what a copy engine returns.
// The VA offset of every cell is identical in every arm, so two arms' dumps are byte-comparable: this is the
// instrument that separates "the bytes in the spill are wrong" from "the reader is wrong".
bool ggml_cuda_vmm_region_dump(ggml_cuda_vmm_region * r, const char * path) {
    if (r == nullptr || path == nullptr) {
        return false;
    }
    vmm_bind_device(r->device);
    FILE * f = fopen(path, "wb");
    if (f == nullptr) {
        GGML_LOG_ERROR("%s: cannot open %s\n", __func__, path);
        return false;
    }
    size_t chunk = r->unit != 0 ? r->unit : (size_t) 4 << 20;
    size_t done = 0;
    for (const vmm_mapping & m : r->maps) {
        for (size_t o = 0; o < m.bytes; o += chunk) {
            const size_t n = m.bytes - o < chunk ? m.bytes - o : chunk;
            if (!vmm_ensure_stage(r, n) || !vmm_ensure_dev_stage(r, n)) {
                fprintf(stderr, "KVREGION_DUMP stage alloc failed (%zu)\n", n);
                fclose(f);
                return false;
            }
            if (!vmm_device_copy(r->dev_stage, (const char *) r->base + m.off + o, n) ||
                    cudaMemcpy(r->stage, r->dev_stage, n, cudaMemcpyDeviceToHost) != cudaSuccess) {
                (void) cudaGetLastError();
                fclose(f);
                return false;
            }
            if (fseek(f, (long) (m.off + o), SEEK_SET) != 0 || fwrite(r->stage, 1, n, f) != n) {
                fclose(f);
                return false;
            }
            done += n;
        }
    }
    fclose(f);
    fprintf(stderr, "KVREGION_DUMP dev=%d wrote=%.2f of mapped=%.2f (host %.2f) maps=%zu -> %s\n", r->device,
            done / 1048576.0, r->mapped / 1048576.0, r->mapped_host / 1048576.0, r->maps.size(), path);
    fflush(stderr);
    return true;
}

void ggml_cuda_vmm_region_free(ggml_cuda_vmm_region * r) {
    if (r == nullptr) {
        return;
    }
    vmm_bind_device(r->device);   // `cuMemUnmap`/`cuMemAddressFree` are driver calls (issue #275)
    {
        std::lock_guard<std::mutex> lock(g_vmm_reserve_mtx);
        auto it = std::find(g_vmm_window_regions.begin(), g_vmm_window_regions.end(), r);
        if (it != g_vmm_window_regions.end()) {
            g_vmm_window_regions.erase(it);
            if (r->device >= 0 && r->device < GGML_CUDA_MAX_DEVICES && g_vmm_window_refs[r->device] > 0) {
                if (--g_vmm_window_refs[r->device] == 0) {
                    if (g_vmm_reserve[r->device] != nullptr) {
                        (void) cudaFree(g_vmm_reserve[r->device]);
                        (void) cudaGetLastError();
                        g_vmm_reserve[r->device] = nullptr;
                    }
                    g_vmm_reserve_bytes[r->device] = 0;
                }
            }
        }
    }
    if (const char * dump = getenv("LLAMA_KV_REGION_DUMP")) {
        if (dump[0] != '\0') {
            fprintf(stderr, "KVREGION_FREE dev=%d maps=%zu mapped=%.2f host=%.2f dump=%s\n", r->device,
                    r->maps.size(), r->mapped/1048576.0, r->mapped_host/1048576.0, dump);
            fflush(stderr);
            (void) ggml_cuda_vmm_region_dump(r, dump);
        }
    }
    // One unmap per mapping, each of a whole mapping -- never a sub-range (which the driver refuses,
    // VMM-PROBE T5).  Mixed backing's small boundary mappings are unmapped exactly like the bulk ones.
    for (const vmm_mapping & m : r->maps) {
        vmm_unmap(r, m.off, m.bytes);
    }
    r->maps.clear();
    r->mapped = 0;
    r->mapped_host = 0;
    if (r->stage_alloc != nullptr) {
        ggml_host_alloc_free(r->stage_alloc);
        r->stage_alloc = nullptr;
        r->stage = nullptr;
        r->stage_bytes = 0;
    }
    if (r->dev_stage != nullptr) {
        (void) cudaFree(r->dev_stage);
        r->dev_stage = nullptr;
        r->dev_stage_bytes = 0;
    }
    if (r->probe_alloc != nullptr) { ggml_host_alloc_free(r->probe_alloc); r->probe_alloc = nullptr; }
    r->probe_host = nullptr;
    if (r->probe_dev  != nullptr) { (void) cudaFree(r->probe_dev);      r->probe_dev  = nullptr; }
    {
        std::lock_guard<std::mutex> lock(g_vmm_region_mtx);
        if (!r->credits.empty() && vmm_debug_on()) {
            GGML_LOG_INFO("%s: device %d: slide credit freed %.2f MiB at region free\n", __func__, r->device,
                    vmm_credit_bytes(r) / 1048576.0);
        }
        for (const auto & c : r->credits) {
            (void) cuMemRelease(c.first);
        }
        r->credits.clear();
    }
    {
        std::lock_guard<std::mutex> lock(g_vmm_region_mtx);
        auto it = std::find(g_vmm_regions.begin(), g_vmm_regions.end(), r);
        if (it != g_vmm_regions.end()) {
            g_vmm_regions.erase(it);
        }
        g_vmm_region_count.store((int) g_vmm_regions.size(), std::memory_order_release);
    }
    if (r->base != nullptr) {
        if (cuMemAddressFree((CUdeviceptr) (uintptr_t) r->base, r->size) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
    delete r;
}

bool ggml_cuda_vmm_region_peer_copy_ok(const void * dst, int dst_physical, const void * src, int src_physical, size_t nbytes) {
    if (nbytes == 0 || (dst == nullptr && src == nullptr)) {
        return true;
    }
    if (g_vmm_region_count.load(std::memory_order_acquire) == 0) {
        return true;
    }
    std::lock_guard<std::mutex> lock(g_vmm_region_mtx);
    if (g_vmm_regions.empty()) {
        return true;
    }
    const uintptr_t d_lo   = (uintptr_t) dst;
    const uintptr_t d_hi   = d_lo + nbytes - 1;
    const uintptr_t src_lo = (uintptr_t) src;
    const uintptr_t src_hi = src_lo + nbytes - 1;

    bool     in_region = false;
    uint32_t common    = ~0u;
    for (const ggml_cuda_vmm_region * r : g_vmm_regions) {
        if (r == nullptr || r->base == nullptr || r->size == 0) {
            continue;
        }
        const uintptr_t r_lo = (uintptr_t) r->base;
        const uintptr_t r_hi = r_lo + r->size - 1;
        if ((dst != nullptr && d_hi >= r_lo && d_lo <= r_hi) ||
            (src != nullptr && src_hi >= r_lo && src_lo <= r_hi)) {
            in_region = true;
            common &= r->peer_mask;
        }
    }
    if (!in_region) {
        return true;
    }
    uint32_t need = 0;
    if (src_physical >= 0 && src_physical < 32) {
        need |= 1u << (uint32_t) src_physical;
    }
    if (dst_physical >= 0 && dst_physical < 32) {
        need |= 1u << (uint32_t) dst_physical;
    }
    if (src_physical < 0 || src_physical >= 32 || dst_physical < 0 || dst_physical >= 32 || (common & need) != need) {
        static std::set<std::pair<int, int>> staged_warned;
        if (staged_warned.insert({ src_physical, dst_physical }).second) {
            GGML_LOG_INFO("%s: peer copy %d -> %d touches VMM region memory whose grants do not cover both ends "
                          "(granted 0x%x, needed 0x%x); staging it through host memory\n",
                          __func__, src_physical, dst_physical, common, need);
        }
        return false;
    }
    return true;
}

bool ggml_cuda_vmm_region_capable(int device) {
    // No driver traffic: the backend latched both facts at init, in the right context.  A buffer type asks
    // THIS (issue #275) -- see the header.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    return device >= 0 && device < GGML_CUDA_MAX_DEVICES && info.devices[device].vmm &&
            info.devices[device].vmm_granularity != 0;
}

bool ggml_cuda_vmm_region_available(int device) {
    // One real probe per device: reserve one unit, map it, unmap it, free it.  Cached, because the answer
    // cannot change inside a process and the probe costs two driver round trips.  The device is BOUND first,
    // so the probe's VMM traffic runs in the probed device's own context (issue #275).
    static bool     ok[GGML_CUDA_MAX_DEVICES] = {};
    static bool     done[GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    if (done[device]) {
        return ok[device];
    }
    done[device] = true;
    vmm_bind_device(device);
    const size_t g = vmm_granularity(device);
    if (g == 0) {
        return ok[device] = false;
    }
    const size_t u = g < ((size_t) 2 << 20) ? ((size_t) 2 << 20) : g;
    char err[128] = {0};
    ggml_cuda_vmm_region * r = ggml_cuda_vmm_region_create(device, u, u, err, sizeof(err));
    if (r == nullptr) {
        GGML_LOG_INFO("%s: device %d: VMM region unavailable (%s)\n", __func__, device, err);
        return ok[device] = false;
    }
    ok[device] = ggml_cuda_vmm_region_grow(r, u);
    ggml_cuda_vmm_region_free(r);
    GGML_LOG_INFO("%s: device %d: VMM region %s (map unit %zu MiB, driver granularity %zu MiB)\n", __func__,
            device, ok[device] ? "available" : "REFUSED a one-unit map", u >> 20, g >> 20);
    return ok[device];
}

// -----------------------------------------------------------------------------------------------
// GGML_CUDA_VMM_REGION_SELFTEST: the primitive's oracle while nothing in the delivery consumes it yet.
// -----------------------------------------------------------------------------------------------

namespace {

__global__ void st_fill_kernel(uint32_t * p, size_t n, uint32_t v) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        p[i] = v;
    }
}

__global__ void st_check_kernel(const uint32_t * __restrict__ p, size_t n, uint32_t v, int * bad) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        if (p[i] != v) {
            atomicAdd(bad, 1);
        }
    }
}

bool st_units_are(const ggml_cuda_vmm_region * r, size_t n_units, uint32_t v, int * d_bad, const char * what) {
    const size_t unit = ggml_cuda_vmm_region_unit(r);
    const size_t n = n_units * unit / 4;
    (void) cudaMemset(d_bad, 0, sizeof(int));
    st_check_kernel<<<256, 256>>>((const uint32_t *) ggml_cuda_vmm_region_base(r), n, v, d_bad);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: %s: check kernel failed\n", __func__, what);
        return false;
    }
    int bad = 0;
    (void) cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
    if (bad != 0) {
        GGML_LOG_ERROR("%s: %s: %d mismatching words (expected 0x%x)\n", __func__, what, bad, v);
        return false;
    }
    return true;
}

}  // namespace

bool ggml_cuda_vmm_region_selftest(int device) {
    // 6 units of 64 MiB = 384 MiB reserved, 3 mapped -- small enough to run at every start, and enough to
    // exercise the watermark contract, the stale-content clear, and a growth step of more than one unit.
    const size_t unit = (size_t) 64 << 20;
    const size_t n_units = 6;

    vmm_bind_device(device);   // the kernels below run in this device's context (issue #275)
    char err[128] = {0};
    ggml_cuda_vmm_region * r = ggml_cuda_vmm_region_create(device, n_units * unit, unit, err, sizeof(err));
    if (r == nullptr) {
        GGML_LOG_ERROR("%s: device %d: create failed (%s)\n", __func__, device, err);
        return false;
    }
    bool ok = true;
    int * d_bad = nullptr;
    if (cudaMalloc(&d_bad, sizeof(int)) != cudaSuccess) {
        (void) cudaGetLastError();
        ggml_cuda_vmm_region_free(r);
        GGML_LOG_ERROR("%s: device %d: scratch alloc failed\n", __func__, device);
        return false;
    }

    auto check = [&](bool cond, const char * what) {
        if (!cond) {
            GGML_LOG_ERROR("%s: device %d: FAILED: %s\n", __func__, device, what);
            ok = false;
        }
    };

    check(ggml_cuda_vmm_region_size(r) == n_units * unit, "reservation size");
    check(ggml_cuda_vmm_region_unit(r) == unit, "unit honoured");
    check(ggml_cuda_vmm_region_mapped(r) == 0, "a fresh reservation maps nothing");

    // grow one unit: it must be mapped AND cleared (a fresh mapping can hold stale bytes)
    check(ggml_cuda_vmm_region_grow(r, 1), "grow to one unit");
    check(ggml_cuda_vmm_region_mapped(r) == unit, "watermark is one unit after grow(1)");
    if (ok) { check(st_units_are(r, 1, 0u, d_bad, "unit 0 cleared on map"), "unit 0 cleared on map"); }

    // write a distinct value into unit 0, grow to three units, and prove unit 0 survived and 1..2 are clear
    st_fill_kernel<<<256, 256>>>((uint32_t *) ggml_cuda_vmm_region_base(r), unit / 4, 0x5a5a5a5au);
    check(cudaDeviceSynchronize() == cudaSuccess, "fill unit 0");
    check(ggml_cuda_vmm_region_grow(r, 3 * unit), "grow to three units");
    check(ggml_cuda_vmm_region_mapped(r) == 3 * unit, "watermark is three units");
    if (ok) {
        check(st_units_are(r, 1, 0x5a5a5a5au, d_bad, "unit 0 preserved across a grow"), "unit 0 preserved across a grow");
        const size_t two_units = 2 * unit / 4;
        (void) cudaMemset(d_bad, 0, sizeof(int));
        st_check_kernel<<<256, 256>>>((const uint32_t *) ((char *) ggml_cuda_vmm_region_base(r) + unit), two_units, 0u, d_bad);
        int bad = -1;
        (void) cudaDeviceSynchronize();
        (void) cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
        check(bad == 0, "newly mapped units 1..2 are cleared");
    }

    // a smaller grow is a no-op, and growing past the reservation must refuse rather than abort
    check(ggml_cuda_vmm_region_grow(r, unit), "a smaller grow is a no-op");
    check(ggml_cuda_vmm_region_mapped(r) == 3 * unit, "watermark unchanged by a smaller grow");
    check(!ggml_cuda_vmm_region_grow(r, n_units * unit + unit), "growing past the reservation is refused");

    // SPAN growth: a KV buffer lays its tensors out consecutively (K0, V0, K1, V1, ...), so what a batch needs
    // is the first n_kv cells of EACH tensor -- disjoint spans -- and never the gaps between them.  A span must
    // map whole units inside itself only, must not re-clear an already mapped unit, and must round a range that
    // starts mid-unit outwards.
    check(ggml_cuda_vmm_region_is_mapped(r, 0, 3 * unit), "a prefix grow maps its units");
    check(!ggml_cuda_vmm_region_is_mapped(r, 0, 4 * unit), "a prefix grow leaves the next unit unmapped");
    check(ggml_cuda_vmm_region_grow_span(r, 4 * unit, unit), "span grow");
    check(ggml_cuda_vmm_region_is_mapped(r, 4 * unit, unit), "the span is mapped");
    check(!ggml_cuda_vmm_region_is_mapped(r, 3 * unit, unit), "the gap between the spans is NOT mapped");
    check(ggml_cuda_vmm_region_mapped(r) == 4 * unit, "4 of 6 units are mapped");
    // data in the spanning unit survives a repeat (a grow is not a re-clear)
    st_fill_kernel<<<256, 256>>>((uint32_t *) ((char *) ggml_cuda_vmm_region_base(r) + 4 * unit), unit / 4, 0xa5a5a5a5u);
    check(cudaDeviceSynchronize() == cudaSuccess, "fill the span");
    check(ggml_cuda_vmm_region_grow_span(r, 4 * unit, unit), "a repeated span grow is a no-op");
    if (ok) {
        check(st_units_are(r, 1, 0x5a5a5a5au, d_bad, "prefix unit 0 is unchanged by a span grow"), "prefix unit 0 unchanged");
        (void) cudaMemset(d_bad, 0, sizeof(int));
        st_check_kernel<<<256, 256>>>((const uint32_t *) ((char *) ggml_cuda_vmm_region_base(r) + 4 * unit), unit / 4,
                0xa5a5a5a5u, d_bad);
        int bad = -1;
        (void) cudaDeviceSynchronize();
        (void) cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
        check(bad == 0, "the spanning unit's data survives a repeated grow");
    }
    // a range that starts mid-unit rounds outwards, and a range past the reservation is refused
    check(ggml_cuda_vmm_region_grow_span(r, 5 * unit + 1, 8), "a mid-unit span grow");
    check(ggml_cuda_vmm_region_is_mapped(r, 5 * unit + 1, 8), "a mid-unit span is mapped");
    check(!ggml_cuda_vmm_region_grow_span(r, 5 * unit, 2 * unit), "a span past the reservation is refused");
    check(!ggml_cuda_vmm_region_is_mapped(r, 0, n_units * unit), "the reserved tail stays unmapped");

    // MIXED BACKING (A2): the same reservation, a span backed by PINNED SYSTEM RAM instead of VRAM.  The
    // device must be able to WRITE it (the KV's set_rows path) and read it back -- that is the whole
    // capability the windowed KV rests on (wip/kv-residency/mixed-backing-probe.cc measured 28.4 GB/s).
    {
        const size_t off = 3 * unit;   // the gap the span checks left unmapped
        const bool mapped_host = ggml_cuda_vmm_region_map_span(r, off, unit, /*host=*/ true);
        check(mapped_host, "a HOST-backed span maps into the same reservation");
        if (mapped_host) {
            check(ggml_cuda_vmm_region_is_mapped(r, off, unit), "the host span reads as mapped");
            check(ggml_cuda_vmm_region_mapped_host(r) == unit, "the host-backed byte count");
            st_fill_kernel<<<256, 256>>>((uint32_t *) ((char *) ggml_cuda_vmm_region_base(r) + off), unit / 4, 0x3c3c3c3cu);
            check(cudaDeviceSynchronize() == cudaSuccess, "the device writes the host-backed span");
            (void) cudaMemset(d_bad, 0, sizeof(int));
            st_check_kernel<<<256, 256>>>((const uint32_t *) ((char *) ggml_cuda_vmm_region_base(r) + off), unit / 4,
                    0x3c3c3c3cu, d_bad);
            int bad = -1;
            (void) cudaDeviceSynchronize();
            (void) cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
            check(bad == 0, "the device reads back what it wrote to the host-backed span");
            // a host span must not disturb its VRAM neighbour
            if (ok) { check(st_units_are(r, 1, 0x5a5a5a5au, d_bad, "VRAM unit 0 after the host span"), "VRAM unit 0 intact"); }
        }
    }

    // SLIDING WINDOW (A2/A3): the spill boundary must land ON a mapping boundary, and a flip must keep every
    // byte.  The first version of the slide assumed the boundary was unit-quantised (it is) and that mappings
    // were too (they were NOT: the VRAM extent was mapped to its exact byte end, and the first growth of a KV
    // tensor is sub-unit, so a coalesced mapping straddled the boundary and the next VRAM step flipped it back
    // WHOLE -- the window silently spilled nothing at all, `mapped_host` 0, VRAM unchanged, measured on a
    // 4B/hybrid KV).  The fix is at the source: the window's resident extent and every growth are rounded up
    // to whole units, so no mapping straddles the (unit-quantised) boundary.  These arms pin both halves: the
    // aligned flip moves exactly its mapping, and a request that still straddles degrades loudly and keeps
    // every byte (never a wrong answer).
    {
        const size_t u2 = (size_t) 8 << 20;
        ggml_cuda_vmm_region * w = ggml_cuda_vmm_region_create(device, 4 * u2, u2, err, sizeof(err));
        check(w != nullptr, "window selftest: create");
        if (w != nullptr) {
            // three adjacent pieces, which `vmm_insert` coalesces into ONE mapping [0, 3*u2)
            check(ggml_cuda_vmm_region_map_span(w, 0,      u2, false), "window: span piece 0");
            check(ggml_cuda_vmm_region_map_span(w, u2,     u2, false), "window: span piece 1");
            check(ggml_cuda_vmm_region_map_span(w, 2 * u2, u2, false), "window: span piece 2");
            st_fill_kernel<<<256, 256>>>((uint32_t *) ggml_cuda_vmm_region_base(w), 3 * u2 / 4, 0x12345678u);
            check(cudaDeviceSynchronize() == cudaSuccess, "window: fill the coalesced span");

            // an ALIGNED flip (a whole unit, the shape the window produces): exactly that unit changes kind
            check(ggml_cuda_vmm_region_ensure_span(w, u2, u2, true), "window: flip a whole mapping to host");
            check(ggml_cuda_vmm_region_mapped_host(w) == u2, "window: only the flipped mapping is host");
            check(vmm_credit_bytes(w) == u2, "window: a slide keeps the VRAM it released as a credit");
            check(ggml_cuda_vmm_region_ensure_span(w, u2, u2, false), "window: flip it back");
            check(ggml_cuda_vmm_region_mapped_host(w) == 0, "window: nothing is host after flipping back");
            check(vmm_credit_bytes(w) == 0, "window: a device mapping spends the credit");

            // every byte survives both flips, in every unit
            for (size_t at = 0; at < 3 * u2; at += u2) {
                (void) cudaMemset(d_bad, 0, sizeof(int));
                st_check_kernel<<<256, 256>>>((const uint32_t *) ((char *) ggml_cuda_vmm_region_base(w) + at),
                        u2 / 4, 0x12345678u, d_bad);
                int bad = -1;
                (void) cudaDeviceSynchronize();
                (void) cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
                check(bad == 0, "window: every byte survives a flip");
            }

            // a request that straddles a mapping (a caller bug -- a windowed KV always lands on the unit grid)
            // is REFUSED: flipping only part of a mapping is not safe on this driver, and flipping all of it
            // silently is how the window once mapped nothing to host
            check(!ggml_cuda_vmm_region_ensure_span(w, u2 + 4096, 4096, true), "window: a straddling request is refused");
            check(ggml_cuda_vmm_region_mapped_host(w) == 0, "window: a refused request changes no kind");
            // ... but SEVERAL WHOLE mappings in one request are flipped one at a time.  One batch can advance
            // the spill boundary by more than one unit, and a region whose unit was floored to the driver's
            // granularity has smaller mappings than the unit it was asked for -- measured on a 2-device
            // tensor split (TODO #124), where refusing this aborted the batch.
            check(ggml_cuda_vmm_region_ensure_span(w, 0, 2 * u2, true), "window: flip two whole mappings at once");
            check(ggml_cuda_vmm_region_mapped_host(w) == 2 * u2, "window: both whole mappings are host");
            check(vmm_credit_bytes(w) == 2 * u2, "window: both released mappings are credited");
            check(ggml_cuda_vmm_region_ensure_span(w, 0, 2 * u2, false), "window: flip them back");
            check(ggml_cuda_vmm_region_mapped_host(w) == 0, "window: nothing is host after flipping back");
            check(vmm_credit_bytes(w) == 0, "window: both credits are spent when mapping devices back");
            for (size_t at = 0; at < 3 * u2; at += u2) {
                (void) cudaMemset(d_bad, 0, sizeof(int));
                st_check_kernel<<<256, 256>>>((const uint32_t *) ((char *) ggml_cuda_vmm_region_base(w) + at),
                        u2 / 4, 0x12345678u, d_bad);
                int bad = -1;
                (void) cudaDeviceSynchronize();
                (void) cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
                check(bad == 0, "window: a refused request moves no byte");
            }
            ggml_cuda_vmm_region_free(w);
        }
    }

    // THE HOST-MAPPING HAZARD (A4, `A2-MIXED-BACKING.md` §3.7.8).  A kind flip is an `unmap` followed by a
    // `map`, and on this driver that pair ZEROES a different, LIVE host-location mapping in the same
    // reservation -- deterministically, from the 6th flip of a 27B-shaped reservation onward.  That is the bug
    // that made a spilled KV silently wrong (a whole 4 MiB mapping of an already-flipped tensor read back as
    // zeros, KLD 0.004973 on a 27B arm); `vmm_map` now holds the physical an unmap released for the duration of
    // its create.  This case replays the shape it was found in -- a per-tensor window flipped to host one tensor
    // at a time -- and re-verifies EVERY earlier window after each flip, so a driver regression, or a hold that
    // stops working, fails here instead of in a model.  Cross-check it with `LLAMA_KV_REGION_QUARANTINE=0`: the
    // case must then FAIL, which is what makes it a test rather than a formality.
    {
        const size_t hz_tens = 8912896;        // one 27B q8_0 KV tensor at -c 8192 (8192 x 1088 B)
        const size_t hz_win  = (size_t) 4 << 20;   // the map unit == the minimum resident window
        const int    hz_nt   = 8;              // >= 6: the hazard needs that many flips to show
        ggml_cuda_vmm_region * hz = ggml_cuda_vmm_region_create(device, hz_nt * hz_tens, hz_win, err, sizeof(err));
        check(hz != nullptr, "hazard: create");
        if (hz != nullptr) {
            for (int t = 0; t < hz_nt; t++) {
                check(ggml_cuda_vmm_region_map_span(hz, (size_t) t * hz_tens, hz_win, false), "hazard: map the window");
                check(ggml_cuda_vmm_region_map_span(hz, (size_t) t * hz_tens + hz_win, hz_win, false),
                        "hazard: map the resident span");
            }
            for (int t = 0; t < hz_nt; t++) {
                st_fill_kernel<<<256, 256>>>((uint32_t *) ((char *) ggml_cuda_vmm_region_base(hz) + (size_t) t * hz_tens),
                        hz_win / 4, 0x1000u + (uint32_t) t);
            }
            check(cudaDeviceSynchronize() == cudaSuccess, "hazard: fill every window");
            for (int t = 0; t < hz_nt; t++) {
                // the real flip path: ensure_span -> vmm_remap -> vmm_detach/attach -> vmm_map (which takes the hold)
                check(ggml_cuda_vmm_region_ensure_span(hz, (size_t) t * hz_tens, hz_win, /*host=*/ true),
                        "hazard: flip a window to host");
                int bad_here = 0;
                for (int v = 0; v <= t; v++) {
                    (void) cudaMemset(d_bad, 0, sizeof(int));
                    st_check_kernel<<<256, 256>>>(
                            (const uint32_t *) ((char *) ggml_cuda_vmm_region_base(hz) + (size_t) v * hz_tens),
                            hz_win / 4, 0x1000u + (uint32_t) v, d_bad);
                    int bad = -1;
                    (void) cudaDeviceSynchronize();
                    (void) cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
                    bad_here += bad;
                }
                check(bad_here == 0, "hazard: every already-flipped window still holds its bytes");
            }
            check(ggml_cuda_vmm_region_mapped_host(hz) == (size_t) hz_nt * hz_win, "hazard: every window is host-backed");
            ggml_cuda_vmm_region_free(hz);
        }
    }

    // Verify peer-copy guard recognizes this live VMM region through `ggml_cuda_slab_peer_copy_ok`.
    const int    r_phys = r->phys;
    void * const r_base = ggml_cuda_vmm_region_base(r);
    check(ggml_cuda_slab_peer_copy_ok(r_base, r_phys, r_base, r_phys, 4096),
            "peer_copy_ok: same-device VMM endpoint allowed");
#if defined(_WIN32) && defined(GGML_USE_HIP)
    int peer_phys = (r_phys + 1) % 32;
    {
        const int n_dev = ggml_backend_cuda_get_device_count();
        for (int d = 0; d < n_dev; d++) {
            const int p = ggml_cuda_get_physical_device(d);
            if (p != r_phys) {
                peer_phys = p;
                break;
            }
        }
    }
    check(!ggml_cuda_slab_peer_copy_ok(nullptr, peer_phys, r_base, r_phys, 4096),
            "peer_copy_ok: Windows owner-only VMM region src forces host staging");
    check(!ggml_cuda_slab_peer_copy_ok(r_base, r_phys, nullptr, peer_phys, 4096),
            "peer_copy_ok: Windows owner-only VMM region dst forces host staging");
#endif
    // A platform-independent negative control through the REAL query: ordinal 31 is outside GGML_CUDA_MAX_DEVICES
    // (16), so no `cuMemSetAccess` grant can ever cover it, and a live region must force host staging.  This is the
    // only non-vacuous arm on Linux, where every real physical ordinal's grant succeeds.
    const int probe_peer = (r_phys == 31) ? 30 : 31;
    check(!ggml_cuda_slab_peer_copy_ok(nullptr, probe_peer, r_base, r_phys, 4096),
            "peer_copy_ok: live VMM region src with an ungranted peer forces host staging");
    check(!ggml_cuda_slab_peer_copy_ok(r_base, r_phys, nullptr, probe_peer, 4096),
            "peer_copy_ok: live VMM region dst with an ungranted peer forces host staging");

    // and it must survive its own teardown (with holes in the mapped set)
    ggml_cuda_vmm_region_free(r);
    check(ggml_cuda_slab_peer_copy_ok(nullptr, probe_peer, r_base, r_phys, 4096),
            "peer_copy_ok: freed VMM region unregisters cleanly");
    (void) cudaFree(d_bad);

    // The VERDICT is WARN/ERROR, never INFO (issue #275 follow-up).  An INFO line is invisible at every
    // default: `common_log_get_verbosity()` maps GGML_LOG_LEVEL_INFO to TRACE, so the release gate that asks
    // for this diagnostic got no verdict at all -- and a FAIL was as quiet as a PASS was.  A FAIL is now an
    // ERROR (always printed, by `llama-cli` too: it lowers the threshold to error-only for its interactive
    // UI), a PASS is a WARN and needs `-lv 2` there, which `ENVIRONMENT.md` block 15 states.
    // Both verdicts name the QUARANTINE state (r236): the hold is a driver workaround, so "the selftest must
    // FAIL without it" is a property of the DRIVER, not of the delivery -- it is true on gfx1201 + ROCm 10.1 and
    // false on gfx1151, where the hazard shape verifies with the hold off.  Naming the state on the verdict line
    // is what lets `gate-kv-residency.sh` grade the two arms mechanically (hold on / hold off, and whether the
    // hazard case ran at all) instead of assuming one driver's behaviour is universal.
    const char * qhold = vmm_quarantine_enabled() ? "on" : "off";
    if (ok) {
        GGML_LOG_WARN("%s: device %d: PASS (reserved %zu MiB in %zu x %zu MiB units, prefix + span growth, "
                "a HOST-backed span, aligned window flips (a partial one is REFUSED), the host-mapping hazard (a whole "
                "flip sequence re-verified), the watermark contract and clear-on-map verified; quarantine hold %s)\n",
                __func__, device, (n_units * unit) >> 20, n_units, unit >> 20, qhold);
    } else {
        GGML_LOG_ERROR("%s: device %d: FAIL (the refused check is the GGML_LOG_ERROR line above; a FAIL here means "
                "the windowed KV must not be used with this driver; quarantine hold %s)\n", __func__, device, qhold);
    }
    return ok;
}

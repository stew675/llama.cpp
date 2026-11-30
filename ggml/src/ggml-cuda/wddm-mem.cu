#include "common-context.cuh"
// Free device memory on Windows (WDDM).
//
// hipMemGetInfo counts only this process's allocations, so when other processes hold memory on the card it reports more
// free memory than WDDM can give.  WDDM does not refuse an allocation past that point: it moves memory to system RAM
// ("shared GPU memory"), which the GPU then reads over PCIe -- slow, and on a large prefill it can end in a device loss
// (issue #216).  The adapter's own statistics count every process: the local (non-aperture) segments' commit limit minus
// their resident bytes.  cudaMemGetInfo (vendors/hip.h) returns the smaller of the two free figures; the total is HIP's.
// GGML_CUDA_WDDM_FREE=0 returns hipMemGetInfo's figures unchanged.
//
// The adapter is found by the LUID HIP reports; D3DKMTQueryStatistics is resolved from gdi32 at run time, so nothing new
// is linked.  The approach follows the WDDM free-memory query of Avalon (github.com/freriadoc/Avalon, MIT).

#include "common.cuh"

#if defined(GGML_USE_HIP) && defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winternl.h>   // NTSTATUS, for d3dkmthk.h
#include <d3dkmthk.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

constexpr int WDDM_MAX_DEVICES = 64;

wddm_query_fn wddm_query() {
    static const wddm_query_fn fn = [] {
        return gdi ? (wddm_query_fn) GetProcAddress(gdi, "D3DKMTQueryStatistics") : nullptr;
    }();
    return fn;
}

bool wddm_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_CUDA_WDDM_FREE");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

// the adapter LUID of each HIP device, read once (hipGetDeviceProperties is slow).  Keyed by the runtime
// ORDINAL, which is the index every caller here has (`hipGetDevice()`), not a table position.
struct wddm_device {
    std::once_flag luid_once;
    std::once_flag log_once;
};

wddm_device g_wddm_device[WDDM_MAX_DEVICES];

    wddm_device & d = g_wddm_device[ordinal];
        hipDeviceProp_t prop;
        // `ordinal` is the runtime's own device id (both callers read it from `hipGetDevice()`), which is what
        // `hipGetDeviceProperties` takes -- so it is passed through UNCHANGED.  It must NOT go through
        // `ggml_cuda_get_physical_device()`, which maps a TABLE POSITION: this backend's per-arch filter
        // renumbers the table (a gfx1036 iGPU at ordinal 0 beside a served gfx1100 leaves a ONE-entry table
        // whose device 0 is ordinal 1), and the ordinal then landed in that function's bounds assert -- aborting
        // `--list-devices` and every model load on a mixed-arch Windows box, since `cudaMemGetInfo` reaches here
        // (GitHub issue #425).  On a library that serves the whole visible set the two index spaces coincide and
        // nothing moves.
        if (hipGetDeviceProperties(&prop, ordinal) != hipSuccess) {
            (void) hipGetLastError();
            return;
        }
        static_assert(sizeof(d.luid) == sizeof(prop.luid), "LUID size");
        memcpy(&d.luid, prop.luid, sizeof(d.luid));
    out = d.luid;
    return d.luid_ok;

// every process's free memory in the adapter's local segments (by runtime ORDINAL)
bool wddm_free(int ordinal, size_t & free_out) {
    const wddm_query_fn query = wddm_query();
    LUID luid;
    if (query == nullptr || !wddm_luid(ordinal, luid)) {
        return false;
    }
    D3DKMT_QUERYSTATISTICS q = {};
    q.Type        = D3DKMT_QUERYSTATISTICS_ADAPTER;
    q.AdapterLuid = luid;
    if (query(&q) != 0) {
        return false;
    }
    unsigned long long limit    = 0;
    unsigned long long resident = 0;
    for (ULONG i = 0; i < q.QueryResult.AdapterInformation.NbSegments; ++i) {
        D3DKMT_QUERYSTATISTICS s = {};
        s.Type                   = D3DKMT_QUERYSTATISTICS_SEGMENT;
        s.AdapterLuid            = luid;
        s.QuerySegment.SegmentId = i;
        if (query(&s) != 0) {
            return false;
        }
        const D3DKMT_QUERYSTATISTICS_SEGMENT_INFORMATION & seg = s.QueryResult.SegmentInformation;
        if (seg.Aperture) {
            continue;   // system memory seen through the GPU's aperture
        }
        limit    += seg.CommitLimit;
        resident += seg.BytesResident;
    }
    if (limit == 0) {
        return false;
    }
    return true;
}

} // namespace

hipError_t ggml_hip_mem_get_info(size_t * free, size_t * total) {
    const hipError_t err = hipMemGetInfo(free, total);
    if (err != hipSuccess || !wddm_enabled()) {
        return err;
    }
    int device = 0;   // the runtime ORDINAL (not a table position): what `wddm_free` and the log line want
    if (hipGetDevice(&device) != hipSuccess) {
        return err;
    }
    if (device < 0 || device >= WDDM_MAX_DEVICES) {
        return err;
    }
    if (!wddm_free(device, free_wddm)) {
        return err;
    }
    std::call_once(g_wddm_device[device].log_once, [&] {
        GGML_LOG_INFO("%s: device %d: free memory %zu MiB by WDDM, %zu MiB by HIP (the smaller is used; "
                      "GGML_CUDA_WDDM_FREE=0 keeps HIP's)\n", __func__, device, free_wddm >> 20, *free >> 20);
    });
    if (free_wddm < *free) {
        *free = free_wddm;
    }
    return err;
}

// Available system RAM on Windows: the counterpart of Linux's MemAvailable (free plus standby pages), which the
// host expert pool (its fill mode and its RAM ceiling) and the windowed KV spill ceiling read from /proc/meminfo.
// Without it they took Windows for a memory-tight box: the pool chose O_DIRECT fills (no MemAvailable) and read
// every miss from disk.  -1 when the call fails, as on a platform without the figure.
int64_t ggml_hip_win_available_ram_bytes() {
    MEMORYSTATUSEX st = {};
    st.dwLength = sizeof(st);
    if (!GlobalMemoryStatusEx(&st) || st.ullAvailPhys == 0) {
        return -1;
    }
    return (int64_t) st.ullAvailPhys;
}

// The adapter's SHARED (system-memory) side for THIS process: where a pinned host allocation (`hipHostMalloc`,
// `cudaHostAlloc`, `cudaHostRegister`) lands on Windows.  It is NOT VRAM (`ggml_hip_mem_get_info` deliberately
// ignores it) and NOT `MemAvailable`: on issue #274's box the shared usage stops at ~9.3 GiB whether the machine
// has 47 or 64 GiB of RAM, far below `(RAM/2)/visible GPUs`.  `budget_mib` is the total this process may use in
// the segment group, `avail_res_mib` what it may still make non-evictable -- the figure a pinned pool has to
// stay under, because on ROCm a pinned allocation does not fail cleanly past it (it stalls ~19 s and trips a
// WDDM TDR, r493) -- and `resident_mib` the shared bytes in use (this process's figure, or the all-process
// aperture sum where that is larger).
//
// `D3DKMTQueryVideoMemoryInfo` is resolved from gdi32 at run time like `D3DKMTQueryStatistics` above (WDDM 2.0+,
// nothing new linked).  The statistics call alone is NOT enough on WDDM 3.x: the implicit system-memory aperture
// segment reports `CommitLimit == ~0ULL`, so summing the aperture `CommitLimit`s wraps unsigned 64-bit
// arithmetic by -1 byte and leaves ~100 % of physical RAM (measured on Windows 11 + RDNA 4: 8190 + 56710 MiB on
// a 64 GiB box, r493).  The segment walk is kept for the all-process RESIDENT figure and as a pre-WDDM-2.0
// fallback whose "budget" (half the aperture limit) is the published model, i.e. a guess.
//
// Returns false (and leaves the outputs at -1) when no figure can be queried, so a caller can report "unknown"
// rather than a made-up number.
// The HIP runtime module that is ACTUALLY loaded, on Windows.  `amdhip64_7.dll` is normally resolved from
// the directory of the executable (the ROCm/TheRock tree dropped beside llama-server), but Windows will
// silently load the Adrenalin driver's copy from `C:\Windows\System32` instead when that directory has no
// copy.  The two are NOT interchangeable for the pinned host tier: the driver-shipped runtime (measured
// 10.0.3661.0 on issue #278's box) refuses a pinned allocation at ~9.3 GiB of adapter shared (aperture)
// usage even on a 64 GiB machine, latches the pinned tier off, and on that box spins two threads inside its
// own yield-wait loop after the post-prefill re-arm; the same binary with the TheRock ROCm 10.1 runtime
// (`amdhip64_7.dll` 10.0.3684.0) beside it pins 16-40 GiB and runs the same arm clean.  So the loaded module
// is the thing to report -- a HIP version alone cannot tell them apart.
//
// Fills `path_out` with the module file name, `system_dir_out` with true when it came from the Windows
// system directory (the driver copy), and `version_out` with `hipRuntimeGetVersion()` in the HIP_VERSION
// encoding (major*1e7 + minor*1e5 + patch).  Returns false when no HIP runtime module can be resolved;
// every output is then left at its neutral value.
bool ggml_hip_runtime_module_info(char * path_out, size_t path_cap, bool * system_dir_out, int * version_out) {
    if (path_out != nullptr && path_cap > 0) { path_out[0] = '\0'; }
    if (system_dir_out != nullptr) { *system_dir_out = false; }
    if (version_out    != nullptr) { *version_out    = 0; }

    static const char * const names[] = { "amdhip64_7.dll", "amdhip64.dll", "libamdhip64.dll" };
    HMODULE mod = nullptr;
    for (const char * name : names) {
        mod = GetModuleHandleA(name);
        if (mod != nullptr) {
            break;
        }
    }
    if (mod == nullptr) {
        return false;
    }

        return false;
        char sys[MAX_PATH] = {};
        const UINT sd = GetSystemDirectoryA(sys, (UINT) sizeof(sys));
            bool prefix = sl > 0;
            for (size_t i = 0; i < sl && prefix; ++i) {
                char b = sys[i];
                if (a >= 'A' && a <= 'Z') { a = (char) (a - 'A' + 'a'); }
                if (b >= 'A' && b <= 'Z') { b = (char) (b - 'A' + 'a'); }
                prefix = a == b;
            }
    int ver = 0;
        *version_out = ver;
    return true;
}

    int device = 0;   // the runtime ORDINAL (not a table position)
        return false;
    if (device < 0 || device >= WDDM_MAX_DEVICES) {
        return false;
    }
        return false;

    // All-process resident shared bytes from D3DKMT_QUERYSTATISTICS_SEGMENT (aperture segments), plus
    // per-adapter LOCAL VRAM overflow demoted to SYSMEM across ALL visible discrete HIP adapters.
    //
    // Why multi-adapter accounting is needed (measured on 2x R9700, Win11 WDDM 3.x):
    //   1. `hipHostMalloc` (pinned host memory) is mirrored in BOTH `seg.Aperture` and `VMI.NON_LOCAL` on
    //      every discrete adapter -- counting it once (`max` across adapters) avoids double-counting both
    //      in-process and cross-process pinned allocations.
    //   2. Dedicated VRAM overflow (`VMI.LOCAL.CurrentUsage > VMI.LOCAL.Budget`, e.g. GPU 0 holding 41 GiB
    //      on a 32 GiB card under `-sm layer -ncmoe 18`) is demoted by WDDM into SYSMEM and appears ONLY
    //      in that overflowing adapter's `seg.Aperture` and `VMI.LOCAL` -- NOT in `VMI.NON_LOCAL` and NOT
    //      on peer adapters.  Querying only GPU 1's LUID therefore missed GPU 0's 9+ GiB of SYSMEM spill
    //      and let GPU 1's pinned host pool push total SYSMEM past the 22.26 GiB TDR cliff.
    //
    // Separating `base_shared = max_d(max(ap_res_d - vram_spill_d, vmi_nonlocal_d))` from
    // `total_vram_spill = sum_d(vram_spill_d)` and taking `max(max_ap_res, base_shared + total_vram_spill)`
    // reduces identically to `max(ap_res, vmi_nonlocal)` on non-overflowing 1-GPU systems, never
    // double-counts cross-process `hipHostMalloc`, and catches single- or multi-GPU VRAM spill from any device.
    //
    // Note on sentinels: on WDDM 3.x the implicit SYSMEM aperture segment reports `CommitLimit == ~0ULL`
    // (UINT64_MAX sentinel); `wddm_query_aperture_stats` skips `~0ULL` and prefers `VMI.NON_LOCAL` for
    // Budget / AvailableForReservation.
        return false;

    return true;

#endif // defined(GGML_USE_HIP) && defined(_WIN32)
